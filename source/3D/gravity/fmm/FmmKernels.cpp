#include "3D/gravity/fmm/FmmKernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif
#ifdef USE_VCL_VECTORIZATION
#include <vectorclass.h>
#endif

#include "misc/universal_error.hpp"

namespace
{
inline double FastHardwareSqrt(double Value)
{
#if defined(__SSE2__)
    return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(Value)));
#else
    return std::sqrt(Value);
#endif
}

template<bool SameParticleSet, bool ComputePotential>
bool AccumulateP2PSimdImpl(const std::vector<Vector3D>& TargetPositions,
                           const std::size_t* ActiveTargets,
                           std::size_t ActiveTargetCount,
                           const Vector3D& TargetOriginOffset,
                           const double* SourceX,
                           const double* SourceY,
                           const double* SourceZ,
                           const double* SourceMass,
                           const std::size_t* SourceIds,
                           std::size_t SourceCount,
                           std::vector<Vector3D>& Acceleration,
                           std::vector<double>* PositiveKernelPotential,
                           std::uint64_t& EvaluatedPairs,
                           std::size_t& CoincidentTarget,
                           std::size_t& CoincidentSource)
{
    if constexpr (!ComputePotential)
        (void) PositiveKernelPotential;

#if defined(USE_VCL_VECTORIZATION) && defined(__AVX512F__) && (INSTRSET >= 9) && (MAX_VECTOR_SIZE >= 512)
    // Uniform Vec8d path for every target (including 1..7 padded tails) so a
    // target produces identical bits regardless of ActiveTargetCount / mask.
    for(std::size_t Ti = 0; Ti < ActiveTargetCount; Ti += 8) {
        const std::size_t Count = std::min<std::size_t>(8, ActiveTargetCount - Ti);
        const std::size_t T[8] = {
            ActiveTargets[Ti],
            Count > 1 ? ActiveTargets[Ti + 1] : ActiveTargets[Ti],
            Count > 2 ? ActiveTargets[Ti + 2] : ActiveTargets[Ti],
            Count > 3 ? ActiveTargets[Ti + 3] : ActiveTargets[Ti],
            Count > 4 ? ActiveTargets[Ti + 4] : ActiveTargets[Ti],
            Count > 5 ? ActiveTargets[Ti + 5] : ActiveTargets[Ti],
            Count > 6 ? ActiveTargets[Ti + 6] : ActiveTargets[Ti],
            Count > 7 ? ActiveTargets[Ti + 7] : ActiveTargets[Ti]};
        const Vec8d Tx(
            TargetPositions[T[0]].x - TargetOriginOffset.x,
            TargetPositions[T[1]].x - TargetOriginOffset.x,
            TargetPositions[T[2]].x - TargetOriginOffset.x,
            TargetPositions[T[3]].x - TargetOriginOffset.x,
            TargetPositions[T[4]].x - TargetOriginOffset.x,
            TargetPositions[T[5]].x - TargetOriginOffset.x,
            TargetPositions[T[6]].x - TargetOriginOffset.x,
            TargetPositions[T[7]].x - TargetOriginOffset.x);
        const Vec8d Ty(
            TargetPositions[T[0]].y - TargetOriginOffset.y,
            TargetPositions[T[1]].y - TargetOriginOffset.y,
            TargetPositions[T[2]].y - TargetOriginOffset.y,
            TargetPositions[T[3]].y - TargetOriginOffset.y,
            TargetPositions[T[4]].y - TargetOriginOffset.y,
            TargetPositions[T[5]].y - TargetOriginOffset.y,
            TargetPositions[T[6]].y - TargetOriginOffset.y,
            TargetPositions[T[7]].y - TargetOriginOffset.y);
        const Vec8d Tz(
            TargetPositions[T[0]].z - TargetOriginOffset.z,
            TargetPositions[T[1]].z - TargetOriginOffset.z,
            TargetPositions[T[2]].z - TargetOriginOffset.z,
            TargetPositions[T[3]].z - TargetOriginOffset.z,
            TargetPositions[T[4]].z - TargetOriginOffset.z,
            TargetPositions[T[5]].z - TargetOriginOffset.z,
            TargetPositions[T[6]].z - TargetOriginOffset.z,
            TargetPositions[T[7]].z - TargetOriginOffset.z);
        Vec8d Ax(
            Acceleration[T[0]].x, Acceleration[T[1]].x,
            Acceleration[T[2]].x, Acceleration[T[3]].x,
            Acceleration[T[4]].x, Acceleration[T[5]].x,
            Acceleration[T[6]].x, Acceleration[T[7]].x);
        Vec8d Ay(
            Acceleration[T[0]].y, Acceleration[T[1]].y,
            Acceleration[T[2]].y, Acceleration[T[3]].y,
            Acceleration[T[4]].y, Acceleration[T[5]].y,
            Acceleration[T[6]].y, Acceleration[T[7]].y);
        Vec8d Az(
            Acceleration[T[0]].z, Acceleration[T[1]].z,
            Acceleration[T[2]].z, Acceleration[T[3]].z,
            Acceleration[T[4]].z, Acceleration[T[5]].z,
            Acceleration[T[6]].z, Acceleration[T[7]].z);
        Vec8d Pot(0.0);
        if constexpr (ComputePotential) {
            Pot = Vec8d(
                (*PositiveKernelPotential)[T[0]], (*PositiveKernelPotential)[T[1]],
                (*PositiveKernelPotential)[T[2]], (*PositiveKernelPotential)[T[3]],
                (*PositiveKernelPotential)[T[4]], (*PositiveKernelPotential)[T[5]],
                (*PositiveKernelPotential)[T[6]], (*PositiveKernelPotential)[T[7]]);
        }
        for(std::size_t Sj = 0; Sj < SourceCount; ++Sj) {
            const Vec8d Dx = Tx - SourceX[Sj];
            const Vec8d Dy = Ty - SourceY[Sj];
            const Vec8d Dz = Tz - SourceZ[Sj];
            const Vec8d R2 = Dx * Dx + Dy * Dy + Dz * Dz;
            const double Sm = SourceMass[Sj];
            if constexpr (SameParticleSet) {
                const std::size_t Sid = SourceIds[Sj];
                const bool S0 = T[0] == Sid;
                const bool S1 = T[1] == Sid;
                const bool S2 = T[2] == Sid;
                const bool S3 = T[3] == Sid;
                const bool S4 = T[4] == Sid;
                const bool S5 = T[5] == Sid;
                const bool S6 = T[6] == Sid;
                const bool S7 = T[7] == Sid;
                if(S0 || S1 || S2 || S3 || S4 || S5 || S6 || S7) {
                    const Vec8db IsSelf(S0, S1, S2, S3, S4, S5, S6, S7);
                    const Vec8db Invalid = (!(R2 > 0.0)) & (!IsSelf);
                    const bool SelfArr[8] = {S0, S1, S2, S3, S4, S5, S6, S7};
                    if(horizontal_or(Invalid)) {
                        double R2Arr[8];
                        R2.store(R2Arr);
                        for(std::size_t Lane = 0; Lane < Count; ++Lane) {
                            if(!SelfArr[Lane] && !(R2Arr[Lane] > 0.0)) {
                                CoincidentTarget = T[Lane];
                                CoincidentSource = Sid;
                                return false;
                            }
                        }
                    }
                    const Vec8d SafeR2 = select(IsSelf, Vec8d(1.0), R2);
                    const Vec8d InvR = select(IsSelf, Vec8d(0.0), 1.0 / sqrt(SafeR2));
                    const Vec8d InvR3 = InvR * InvR * InvR;
                    const Vec8d Scale = Sm * InvR3;
                    Ax -= Dx * Scale;
                    Ay -= Dy * Scale;
                    Az -= Dz * Scale;
                    if constexpr (ComputePotential)
                        Pot += Sm * InvR;
                    for(std::size_t Lane = 0; Lane < Count; ++Lane) {
                        if(!SelfArr[Lane])
                            ++EvaluatedPairs;
                    }
                    continue;
                }
            }
            if(horizontal_or(!(R2 > 0.0))) {
                double R2Arr[8];
                R2.store(R2Arr);
                for(std::size_t Lane = 0; Lane < Count; ++Lane) {
                    if(!(R2Arr[Lane] > 0.0)) {
                        CoincidentTarget = T[Lane];
                        if constexpr (SameParticleSet)
                            CoincidentSource = SourceIds[Sj];
                        else
                            CoincidentSource = (SourceIds != nullptr) ? SourceIds[Sj] : Sj;
                        return false;
                    }
                }
            }
            const Vec8d InvR = 1.0 / sqrt(R2);
            const Vec8d InvR3 = InvR * InvR * InvR;
            const Vec8d Scale = Sm * InvR3;
            Ax -= Dx * Scale;
            Ay -= Dy * Scale;
            Az -= Dz * Scale;
            if constexpr (ComputePotential)
                Pot += Sm * InvR;
            EvaluatedPairs += static_cast<std::uint64_t>(Count);
        }
        double AxArr[8], AyArr[8], AzArr[8];
        Ax.store(AxArr);
        Ay.store(AyArr);
        Az.store(AzArr);
        for(std::size_t Lane = 0; Lane < Count; ++Lane) {
            Acceleration[T[Lane]].x = AxArr[Lane];
            Acceleration[T[Lane]].y = AyArr[Lane];
            Acceleration[T[Lane]].z = AzArr[Lane];
        }
        if constexpr (ComputePotential) {
            double PotArr[8];
            Pot.store(PotArr);
            for(std::size_t Lane = 0; Lane < Count; ++Lane)
                (*PositiveKernelPotential)[T[Lane]] = PotArr[Lane];
        }
    }
#elif defined(USE_VCL_VECTORIZATION)
    // Uniform Vec4d path for every target (including 1..3 padded tails) so a
    // target produces identical bits regardless of ActiveTargetCount / mask.
    for(std::size_t Ti = 0; Ti < ActiveTargetCount; Ti += 4) {
        const std::size_t Count = std::min<std::size_t>(4, ActiveTargetCount - Ti);
        const std::size_t T[4] = {
            ActiveTargets[Ti],
            Count > 1 ? ActiveTargets[Ti + 1] : ActiveTargets[Ti],
            Count > 2 ? ActiveTargets[Ti + 2] : ActiveTargets[Ti],
            Count > 3 ? ActiveTargets[Ti + 3] : ActiveTargets[Ti]};
        const Vec4d Tx(
            TargetPositions[T[0]].x - TargetOriginOffset.x,
            TargetPositions[T[1]].x - TargetOriginOffset.x,
            TargetPositions[T[2]].x - TargetOriginOffset.x,
            TargetPositions[T[3]].x - TargetOriginOffset.x);
        const Vec4d Ty(
            TargetPositions[T[0]].y - TargetOriginOffset.y,
            TargetPositions[T[1]].y - TargetOriginOffset.y,
            TargetPositions[T[2]].y - TargetOriginOffset.y,
            TargetPositions[T[3]].y - TargetOriginOffset.y);
        const Vec4d Tz(
            TargetPositions[T[0]].z - TargetOriginOffset.z,
            TargetPositions[T[1]].z - TargetOriginOffset.z,
            TargetPositions[T[2]].z - TargetOriginOffset.z,
            TargetPositions[T[3]].z - TargetOriginOffset.z);
        Vec4d Ax(Acceleration[T[0]].x, Acceleration[T[1]].x,
                 Acceleration[T[2]].x, Acceleration[T[3]].x);
        Vec4d Ay(Acceleration[T[0]].y, Acceleration[T[1]].y,
                 Acceleration[T[2]].y, Acceleration[T[3]].y);
        Vec4d Az(Acceleration[T[0]].z, Acceleration[T[1]].z,
                 Acceleration[T[2]].z, Acceleration[T[3]].z);
        Vec4d Pot(0.0);
        if constexpr (ComputePotential) {
            Pot = Vec4d((*PositiveKernelPotential)[T[0]],
                        (*PositiveKernelPotential)[T[1]],
                        (*PositiveKernelPotential)[T[2]],
                        (*PositiveKernelPotential)[T[3]]);
        }
        for(std::size_t Sj = 0; Sj < SourceCount; ++Sj) {
            const Vec4d Dx = Tx - SourceX[Sj];
            const Vec4d Dy = Ty - SourceY[Sj];
            const Vec4d Dz = Tz - SourceZ[Sj];
            const Vec4d R2 = Dx * Dx + Dy * Dy + Dz * Dz;
            const double Sm = SourceMass[Sj];
            if constexpr (SameParticleSet) {
                const std::size_t Sid = SourceIds[Sj];
                const bool S0 = T[0] == Sid;
                const bool S1 = T[1] == Sid;
                const bool S2 = T[2] == Sid;
                const bool S3 = T[3] == Sid;
                if(S0 || S1 || S2 || S3) {
                    const Vec4db IsSelf(S0, S1, S2, S3);
                    const Vec4db Invalid = (!(R2 > 0.0)) & (!IsSelf);
                    const bool SelfArr[4] = {S0, S1, S2, S3};
                    if(horizontal_or(Invalid)) {
                        double R2Arr[4];
                        R2.store(R2Arr);
                        for(std::size_t Lane = 0; Lane < Count; ++Lane) {
                            if(!SelfArr[Lane] && !(R2Arr[Lane] > 0.0)) {
                                CoincidentTarget = T[Lane];
                                CoincidentSource = Sid;
                                return false;
                            }
                        }
                    }
                    const Vec4d SafeR2 = select(IsSelf, Vec4d(1.0), R2);
                    const Vec4d InvR = select(IsSelf, Vec4d(0.0), 1.0 / sqrt(SafeR2));
                    const Vec4d InvR3 = InvR * InvR * InvR;
                    const Vec4d Scale = Sm * InvR3;
                    Ax -= Dx * Scale;
                    Ay -= Dy * Scale;
                    Az -= Dz * Scale;
                    if constexpr (ComputePotential)
                        Pot += Sm * InvR;
                    for(std::size_t Lane = 0; Lane < Count; ++Lane) {
                        if(!SelfArr[Lane])
                            ++EvaluatedPairs;
                    }
                    continue;
                }
            }
            if(horizontal_or(!(R2 > 0.0))) {
                double R2Arr[4];
                R2.store(R2Arr);
                for(std::size_t Lane = 0; Lane < Count; ++Lane) {
                    if(!(R2Arr[Lane] > 0.0)) {
                        CoincidentTarget = T[Lane];
                        if constexpr (SameParticleSet)
                            CoincidentSource = SourceIds[Sj];
                        else
                            CoincidentSource = (SourceIds != nullptr) ? SourceIds[Sj] : Sj;
                        return false;
                    }
                }
            }
            const Vec4d InvR = 1.0 / sqrt(R2);
            const Vec4d InvR3 = InvR * InvR * InvR;
            const Vec4d Scale = Sm * InvR3;
            Ax -= Dx * Scale;
            Ay -= Dy * Scale;
            Az -= Dz * Scale;
            if constexpr (ComputePotential)
                Pot += Sm * InvR;
            EvaluatedPairs += static_cast<std::uint64_t>(Count);
        }
        double AxArr[4], AyArr[4], AzArr[4];
        Ax.store(AxArr);
        Ay.store(AyArr);
        Az.store(AzArr);
        for(std::size_t Lane = 0; Lane < Count; ++Lane) {
            Acceleration[T[Lane]].x = AxArr[Lane];
            Acceleration[T[Lane]].y = AyArr[Lane];
            Acceleration[T[Lane]].z = AzArr[Lane];
        }
        if constexpr (ComputePotential) {
            double PotArr[4];
            Pot.store(PotArr);
            for(std::size_t Lane = 0; Lane < Count; ++Lane)
                (*PositiveKernelPotential)[T[Lane]] = PotArr[Lane];
        }
    }
#else
    // Portable 4-target SIMD tile (works on ARM/GH200 and non-VCL x86 without VCL).
    // Pads 1..3 target tails with ActiveTargets[Ti] so every active target gets
    // identical arithmetic regardless of ActiveTargetCount / mask.
    // Hardware 1.0 / std::sqrt(r2) is empirically faster and bit-exact compared to
    // FP64 Newton-Raphson rsqrt under GCC 14 -O2 -ffp-contract=off.
    for(std::size_t Ti = 0; Ti < ActiveTargetCount; Ti += 4) {
        const std::size_t Count = std::min<std::size_t>(4, ActiveTargetCount - Ti);
        const std::size_t T[4] = {
            ActiveTargets[Ti],
            Count > 1 ? ActiveTargets[Ti + 1] : ActiveTargets[Ti],
            Count > 2 ? ActiveTargets[Ti + 2] : ActiveTargets[Ti],
            Count > 3 ? ActiveTargets[Ti + 3] : ActiveTargets[Ti]};
        alignas(32) double Ltx[4];
        alignas(32) double Lty[4];
        alignas(32) double Ltz[4];
        alignas(32) double Lax[4];
        alignas(32) double Lay[4];
        alignas(32) double Laz[4];
        alignas(32) double Lpot[4] = {0.0, 0.0, 0.0, 0.0};
        for(std::size_t Lane = 0; Lane < 4; ++Lane) {
            const std::size_t Target = T[Lane];
            Ltx[Lane] = TargetPositions[Target].x - TargetOriginOffset.x;
            Lty[Lane] = TargetPositions[Target].y - TargetOriginOffset.y;
            Ltz[Lane] = TargetPositions[Target].z - TargetOriginOffset.z;
            Lax[Lane] = Acceleration[Target].x;
            Lay[Lane] = Acceleration[Target].y;
            Laz[Lane] = Acceleration[Target].z;
            if constexpr (ComputePotential)
                Lpot[Lane] = (*PositiveKernelPotential)[Target];
        }
        for(std::size_t Sj = 0; Sj < SourceCount; ++Sj) {
            const double Sx = SourceX[Sj];
            const double Sy = SourceY[Sj];
            const double Sz = SourceZ[Sj];
            const double Sm = SourceMass[Sj];
            alignas(32) double Dx[4];
            alignas(32) double Dy[4];
            alignas(32) double Dz[4];
            alignas(32) double R2[4];
            #pragma omp simd
            for(int Lane = 0; Lane < 4; ++Lane) {
                Dx[Lane] = Ltx[Lane] - Sx;
                Dy[Lane] = Lty[Lane] - Sy;
                Dz[Lane] = Ltz[Lane] - Sz;
                R2[Lane] = Dx[Lane] * Dx[Lane] + Dy[Lane] * Dy[Lane] +
                           Dz[Lane] * Dz[Lane];
            }
            if constexpr (SameParticleSet) {
                const std::size_t Sid = SourceIds[Sj];
                const bool S0 = T[0] == Sid;
                const bool S1 = T[1] == Sid;
                const bool S2 = T[2] == Sid;
                const bool S3 = T[3] == Sid;
                if(S0 || S1 || S2 || S3) {
                    const bool SelfArr[4] = {S0, S1, S2, S3};
                    for(std::size_t Lane = 0; Lane < Count; ++Lane) {
                        if(SelfArr[Lane])
                            continue;
                        if(!(R2[Lane] > 0.0)) {
                            CoincidentTarget = T[Lane];
                            CoincidentSource = Sid;
                            return false;
                        }
                        const double InvR = 1.0 / FastHardwareSqrt(R2[Lane]);
                        const double InvR3 = InvR * InvR * InvR;
                        const double Scale = Sm * InvR3;
                        Lax[Lane] -= Dx[Lane] * Scale;
                        Lay[Lane] -= Dy[Lane] * Scale;
                        Laz[Lane] -= Dz[Lane] * Scale;
                        if constexpr (ComputePotential)
                            Lpot[Lane] += Sm * InvR;
                        ++EvaluatedPairs;
                    }
                    continue;
                }
            }
            if(__builtin_expect(
                   !(R2[0] > 0.0 && R2[1] > 0.0 && R2[2] > 0.0 && R2[3] > 0.0), 0)) {
                for(std::size_t Lane = 0; Lane < Count; ++Lane) {
                    if(!(R2[Lane] > 0.0)) {
                        CoincidentTarget = T[Lane];
                        if constexpr (SameParticleSet)
                            CoincidentSource = SourceIds[Sj];
                        else
                            CoincidentSource = (SourceIds != nullptr) ? SourceIds[Sj] : Sj;
                        return false;
                    }
                }
            }
            #pragma omp simd
            for(int Lane = 0; Lane < 4; ++Lane) {
                const double InvR = 1.0 / std::sqrt(R2[Lane]);
                const double InvR3 = InvR * InvR * InvR;
                const double Scale = Sm * InvR3;
                Lax[Lane] -= Dx[Lane] * Scale;
                Lay[Lane] -= Dy[Lane] * Scale;
                Laz[Lane] -= Dz[Lane] * Scale;
                if constexpr (ComputePotential)
                    Lpot[Lane] += Sm * InvR;
            }
            EvaluatedPairs += static_cast<std::uint64_t>(Count);
        }
        for(std::size_t Lane = 0; Lane < Count; ++Lane) {
            const std::size_t Target = T[Lane];
            Acceleration[Target].x = Lax[Lane];
            Acceleration[Target].y = Lay[Lane];
            Acceleration[Target].z = Laz[Lane];
            if constexpr (ComputePotential)
                (*PositiveKernelPotential)[Target] = Lpot[Lane];
        }
    }
#endif
    return true;
}

template<bool ComputePotential>
inline bool AccumulateP2PSelfPairScalar(
    double xi, double yi, double zi, double mi,
    double& sfx, double& sfy, double& sfz, double& spot,
    const double* __restrict px, const double* __restrict py,
    const double* __restrict pz, const double* __restrict pm,
    double* __restrict ax, double* __restrict ay,
    double* __restrict az, double* __restrict pot,
    std::size_t j)
{
    const double dx = xi - px[j];
    const double dy = yi - py[j];
    const double dz = zi - pz[j];
    const double r2 = dx * dx + dy * dy + dz * dz;
    if(__builtin_expect(!(r2 > 0.0), 0))
        return false;
    const double invR = 1.0 / FastHardwareSqrt(r2);
    const double invR3 = invR * invR * invR;
    const double sj = pm[j] * invR3;
    const double si = mi * invR3;
    sfx -= dx * sj;
    sfy -= dy * sj;
    sfz -= dz * sj;
    ax[j] += dx * si;
    ay[j] += dy * si;
    az[j] += dz * si;
    if constexpr (ComputePotential) {
        spot += pm[j] * invR;
        pot[j] += mi * invR;
    } else {
        (void) spot;
        (void) pot;
    }
    return true;
}

#if defined(USE_VCL_VECTORIZATION)
template<typename VecType, bool ComputePotential>
bool AccumulateP2PSelfLeafVcl(
    const double* __restrict px, const double* __restrict py,
    const double* __restrict pz, const double* __restrict pm,
    const std::size_t* ids, std::size_t count,
    double* __restrict ax, double* __restrict ay,
    double* __restrict az, double* __restrict pot,
    std::size_t& coincidentTarget, std::size_t& coincidentSource)
{
    constexpr std::size_t kWidth = static_cast<std::size_t>(VecType::size());
    for(std::size_t i = 0; i + 1 < count; ++i) {
        const double xi = px[i];
        const double yi = py[i];
        const double zi = pz[i];
        const double mi = pm[i];
        double sfx = ax[i];
        double sfy = ay[i];
        double sfz = az[i];
        double spot = 0.0;
        if constexpr (ComputePotential)
            spot = pot[i];
        std::size_t j = i + 1;
        // Align vector RMW accesses on ax/ay/az/pot across outer iterations
        // to avoid partial-overlap store-to-load forwarding stalls.
        const std::size_t jAligned =
            std::min(count, (j + kWidth - 1) & ~(kWidth - 1));
        for(; j < jAligned; ++j) {
            if(!AccumulateP2PSelfPairScalar<ComputePotential>(
                   xi, yi, zi, mi, sfx, sfy, sfz, spot,
                   px, py, pz, pm, ax, ay, az, pot, j)) {
                coincidentTarget = ids[i];
                coincidentSource = ids[j];
                return false;
            }
        }
        const VecType vxi(xi), vyi(yi), vzi(zi), vmi(mi);
        VecType vfxi(0.0), vfyi(0.0), vfzi(0.0), vpoti(0.0);
        for(; j + kWidth <= count; j += kWidth) {
            const VecType dx = vxi - VecType().load(px + j);
            const VecType dy = vyi - VecType().load(py + j);
            const VecType dz = vzi - VecType().load(pz + j);
            const VecType r2 = dx * dx + dy * dy + dz * dz;
            if(__builtin_expect(horizontal_or(!(r2 > 0.0)), 0)) {
                double r2Arr[kWidth];
                r2.store(r2Arr);
                for(std::size_t lane = 0; lane < kWidth; ++lane) {
                    if(!(r2Arr[lane] > 0.0)) {
                        coincidentTarget = ids[i];
                        coincidentSource = ids[j + lane];
                        return false;
                    }
                }
            }
            const VecType invR = 1.0 / sqrt(r2);
            const VecType invR3 = invR * invR * invR;
            const VecType vmj = VecType().load(pm + j);
            const VecType sj = vmj * invR3;
            const VecType si = vmi * invR3;
            vfxi -= dx * sj;
            vfyi -= dy * sj;
            vfzi -= dz * sj;
            (VecType().load(ax + j) + dx * si).store(ax + j);
            (VecType().load(ay + j) + dy * si).store(ay + j);
            (VecType().load(az + j) + dz * si).store(az + j);
            if constexpr (ComputePotential) {
                vpoti += vmj * invR;
                (VecType().load(pot + j) + vmi * invR).store(pot + j);
            }
        }
        sfx += horizontal_add(vfxi);
        sfy += horizontal_add(vfyi);
        sfz += horizontal_add(vfzi);
        if constexpr (ComputePotential)
            spot += horizontal_add(vpoti);
        for(; j < count; ++j) {
            if(!AccumulateP2PSelfPairScalar<ComputePotential>(
                   xi, yi, zi, mi, sfx, sfy, sfz, spot,
                   px, py, pz, pm, ax, ay, az, pot, j)) {
                coincidentTarget = ids[i];
                coincidentSource = ids[j];
                return false;
            }
        }
        ax[i] = sfx;
        ay[i] = sfy;
        az[i] = sfz;
        if constexpr (ComputePotential)
            pot[i] = spot;
    }
    return true;
}
#endif

template<bool ComputePotential>
bool AccumulateP2PSelfLeafSymImpl(
    const double* __restrict px, const double* __restrict py,
    const double* __restrict pz, const double* __restrict pm,
    const std::size_t* ids, std::size_t count,
    double* __restrict ax, double* __restrict ay,
    double* __restrict az, double* __restrict pot,
    std::size_t& coincidentTarget, std::size_t& coincidentSource)
{
#if defined(USE_VCL_VECTORIZATION) && defined(__AVX512F__) && (INSTRSET >= 9) && (MAX_VECTOR_SIZE >= 512)
    return AccumulateP2PSelfLeafVcl<Vec8d, ComputePotential>(
        px, py, pz, pm, ids, count, ax, ay, az, pot,
        coincidentTarget, coincidentSource);
#elif defined(USE_VCL_VECTORIZATION) && (INSTRSET >= 7)
    return AccumulateP2PSelfLeafVcl<Vec4d, ComputePotential>(
        px, py, pz, pm, ids, count, ax, ay, az, pot,
        coincidentTarget, coincidentSource);
#elif defined(USE_VCL_VECTORIZATION)
    return AccumulateP2PSelfLeafVcl<Vec2d, ComputePotential>(
        px, py, pz, pm, ids, count, ax, ay, az, pot,
        coincidentTarget, coincidentSource);
#else
    constexpr std::size_t kChunk = 64;
    alignas(64) double dxBuf[kChunk];
    alignas(64) double dyBuf[kChunk];
    alignas(64) double dzBuf[kChunk];
    alignas(64) double r2Buf[kChunk];
    for(std::size_t i = 0; i + 1 < count; ++i) {
        const double xi = px[i];
        const double yi = py[i];
        const double zi = pz[i];
        const double mi = pm[i];
        double sfx = ax[i];
        double sfy = ay[i];
        double sfz = az[i];
        double spot = 0.0;
        if constexpr (ComputePotential)
            spot = pot[i];
        std::size_t j = i + 1;
        const std::size_t jAligned =
            std::min(count, (j + 3) & ~std::size_t(3));
        for(; j < jAligned; ++j) {
            if(!AccumulateP2PSelfPairScalar<ComputePotential>(
                   xi, yi, zi, mi, sfx, sfy, sfz, spot,
                   px, py, pz, pm, ax, ay, az, pot, j)) {
                coincidentTarget = ids[i];
                coincidentSource = ids[j];
                return false;
            }
        }
        for(std::size_t base = j; base < count; base += kChunk) {
            const std::size_t len = std::min(kChunk, count - base);
            const double* __restrict cpx = px + base;
            const double* __restrict cpy = py + base;
            const double* __restrict cpz = pz + base;
            const double* __restrict cpm = pm + base;
            double* __restrict cax = ax + base;
            double* __restrict cay = ay + base;
            double* __restrict caz = az + base;
            #pragma omp simd
            for(std::size_t k = 0; k < len; ++k) {
                const double dx = xi - cpx[k];
                const double dy = yi - cpy[k];
                const double dz = zi - cpz[k];
                dxBuf[k] = dx;
                dyBuf[k] = dy;
                dzBuf[k] = dz;
                r2Buf[k] = dx * dx + dy * dy + dz * dz;
            }
            for(std::size_t k = 0; k < len; ++k) {
                if(__builtin_expect(!(r2Buf[k] > 0.0), 0)) {
                    coincidentTarget = ids[i];
                    coincidentSource = ids[base + k];
                    return false;
                }
            }
            double* __restrict cpot = pot != nullptr ? pot + base : nullptr;
            #pragma omp simd reduction(+:sfx,sfy,sfz,spot)
            for(std::size_t k = 0; k < len; ++k) {
                const double invR = 1.0 / std::sqrt(r2Buf[k]);
                const double invR3 = invR * invR * invR;
                const double mj = cpm[k];
                const double sj = mj * invR3;
                const double si = mi * invR3;
                sfx -= dxBuf[k] * sj;
                sfy -= dyBuf[k] * sj;
                sfz -= dzBuf[k] * sj;
                cax[k] += dxBuf[k] * si;
                cay[k] += dyBuf[k] * si;
                caz[k] += dzBuf[k] * si;
                if constexpr (ComputePotential) {
                    spot += mj * invR;
                    cpot[k] += mi * invR;
                }
            }
        }
        ax[i] = sfx;
        ay[i] = sfy;
        az[i] = sfz;
        if constexpr (ComputePotential)
            pot[i] = spot;
    }
    return true;
#endif
}

constexpr int kStackOrder = 16;

inline void fillPowersRaw(double value, int order, double* powers)
{
    powers[0] = 1.0;
    for(int i = 1; i <= order; ++i)
        powers[static_cast<std::size_t>(i)] =
            powers[static_cast<std::size_t>(i - 1)] * value;
}

inline double monomialRaw(const FmmMultiIndex& index,
                          const double* x,
                          const double* y,
                          const double* z)
{
    return x[static_cast<std::size_t>(index.x)] *
           y[static_cast<std::size_t>(index.y)] *
           z[static_cast<std::size_t>(index.z)];
}

constexpr std::array<std::array<double, kStackOrder + 1>, kStackOrder + 1>
makeBinomialTable()
{
    std::array<std::array<double, kStackOrder + 1>, kStackOrder + 1> table{};
    for(int n = 0; n <= kStackOrder; ++n)
    {
        table[static_cast<std::size_t>(n)][0] = 1.0;
        for(int k = 1; k <= n; ++k)
        {
            table[static_cast<std::size_t>(n)][static_cast<std::size_t>(k)] =
                table[static_cast<std::size_t>(n - 1)][static_cast<std::size_t>(k - 1)] +
                table[static_cast<std::size_t>(n - 1)][static_cast<std::size_t>(k)];
        }
    }
    return table;
}

constexpr auto kBinomialTable = makeBinomialTable();

inline double binomial(int n, int k)
{
    if(k < 0 || k > n)
        return 0.0;
    if(n <= kStackOrder)
        return kBinomialTable[static_cast<std::size_t>(n)][static_cast<std::size_t>(k)];
    k = std::min(k, n - k);
    double result = 1.0;
    for(int i = 1; i <= k; ++i)
        result *= static_cast<double>(n - k + i) / static_cast<double>(i);
    return result;
}

void computeKernelDerivativesImpl(const Vector3D& displacement,
                                  const FmmTaylorExpansion& layout,
                                  std::vector<double>& derivatives)
{
    const double r2 = displacement.x * displacement.x +
                      displacement.y * displacement.y +
                      displacement.z * displacement.z;
    if(!(r2 > 0.0) || !std::isfinite(r2))
        throw UniversalError("FmmKernels::computeKernelDerivatives: invalid center separation");

    // First the Taylor coefficients a_n = D^n(1/r) / n!, lowest degree first, by their recurrence
    //   |n| r^2 a_n = -(2|n| - 1) sum_i x_i a_{n - e_i} - (|n| - 1) sum_i a_{n - 2 e_i}
    derivatives.assign(layout.coefficientCount(), 0.0);
    derivatives[layout.index(0, 0, 0)] = 1.0 / std::sqrt(r2);
    const double offset[3] = {displacement.x, displacement.y, displacement.z};
    for(std::size_t i = 1; i < layout.coefficientCount(); ++i)
    {
        const FmmMultiIndex alpha = layout.multiIndex(i);
        const int component[3] = {alpha.x, alpha.y, alpha.z};
        const int degree = alpha.x + alpha.y + alpha.z;
        double firstOrder = 0.0;
        double secondOrder = 0.0;
        for(int axis = 0; axis < 3; ++axis)
        {
            int lower[3] = {alpha.x, alpha.y, alpha.z};
            if(component[axis] >= 1)
            {
                --lower[axis];
                firstOrder += offset[axis] * derivatives[layout.index(lower[0], lower[1], lower[2])];
            }
            if(component[axis] >= 2)
            {
                --lower[axis];
                secondOrder += derivatives[layout.index(lower[0], lower[1], lower[2])];
            }
        }
        derivatives[i] = -((2 * degree - 1) * firstOrder + (degree - 1) * secondOrder) / (degree * r2);
    }

    // Then the derivatives themselves
    for(std::size_t i = 0; i < layout.coefficientCount(); ++i)
        derivatives[i] /= layout.inverseFactorial(i);
}
}

void FmmKernels::computeM2LOperator(const Vector3D& displacement,
                                    const FmmTaylorExpansion& layout,
                                    std::vector<double>& derivativeScratch,
                                    std::vector<double>& translationOperator)
{
    computeKernelDerivativesImpl(displacement, layout, derivativeScratch);
    const std::vector<FmmM2LTerm>& terms = layout.m2lTerms();
    translationOperator.resize(terms.size());
    for(std::size_t i = 0; i < terms.size(); ++i)
    {
        const FmmM2LTerm& term = terms[i];
        translationOperator[i] =
            term.scale * derivativeScratch[term.derivativeIndex];
    }
}

void FmmKernels::accumulateP2M(const FmmNode& leaf,
                               const std::vector<Vector3D>& positions,
                               const std::vector<double>& masses,
                               const std::vector<std::size_t>& particleOrder,
                               const FmmTaylorExpansion& layout,
                               std::vector<double>& multipoles)
{
    const int order = layout.order();
    const std::size_t coeffCount = layout.coefficientCount();
    double stackBuf[3 * (kStackOrder + 1)];
    std::vector<double> heapBuf;
    const std::size_t stride = static_cast<std::size_t>(order + 1);
    double* base = stackBuf;
    if(order > kStackOrder)
    {
        heapBuf.resize(3 * stride);
        base = heapBuf.data();
    }
    double* const x = base;
    double* const y = base + stride;
    double* const z = base + 2 * stride;
    double* const leafMultipoles = multipoles.data() + leaf.multipoleOffset;
    for(std::size_t k = leaf.particleBegin; k < leaf.particleEnd; ++k)
    {
        const std::size_t particle = particleOrder[k];
        const Vector3D displacement = positions[particle] - leaf.center;
        const double mass = masses[particle];
        fillPowersRaw(displacement.x, order, x);
        fillPowersRaw(displacement.y, order, y);
        fillPowersRaw(displacement.z, order, z);
        for(std::size_t i = 0; i < coeffCount; ++i)
            leafMultipoles[i] += mass *
                monomialRaw(layout.multiIndex(i), x, y, z) * layout.inverseFactorial(i);
    }
}

void FmmKernels::translateM2M(const FmmNode& child,
                              const FmmNode& parent,
                              const FmmTaylorExpansion& layout,
                              std::vector<double>& multipoles)
{
    const Vector3D displacement = child.center - parent.center;
    const int order = layout.order();
    const std::size_t coeffCount = layout.coefficientCount();
    double stackBuf[3 * (kStackOrder + 1)];
    std::vector<double> heapBuf;
    const std::size_t stride = static_cast<std::size_t>(order + 1);
    double* base = stackBuf;
    if(order > kStackOrder)
    {
        heapBuf.resize(3 * stride);
        base = heapBuf.data();
    }
    double* const x = base;
    double* const y = base + stride;
    double* const z = base + 2 * stride;
    fillPowersRaw(displacement.x, order, x);
    fillPowersRaw(displacement.y, order, y);
    fillPowersRaw(displacement.z, order, z);

    constexpr std::size_t kStackCoeff = 165; // fmmTaylorCoefficientCount(FMM_MAX_ORDER = 8)
    double monoStack[kStackCoeff];
    std::vector<double> monoHeap;
    double* shiftedMonomial = monoStack;
    if(coeffCount > kStackCoeff)
    {
        monoHeap.resize(coeffCount);
        shiftedMonomial = monoHeap.data();
    }
    for(std::size_t d = 0; d < coeffCount; ++d)
        shiftedMonomial[d] = monomialRaw(layout.multiIndex(d), x, y, z) *
            layout.inverseFactorial(d);

    const double* const childMultipoles = multipoles.data() + child.multipoleOffset;
    double* const parentMultipoles = multipoles.data() + parent.multipoleOffset;
    for(std::size_t ai = 0; ai < coeffCount; ++ai)
    {
        const FmmMultiIndex alpha = layout.multiIndex(ai);
        double translated = 0.0;
        for(std::size_t bi = 0; bi <= ai; ++bi)
        {
            const FmmMultiIndex beta = layout.multiIndex(bi);
            if(beta.x > alpha.x || beta.y > alpha.y || beta.z > alpha.z)
                continue;
            const std::size_t difference = layout.index(alpha.x - beta.x,
                                                        alpha.y - beta.y,
                                                        alpha.z - beta.z);
            translated += childMultipoles[bi] * shiftedMonomial[difference];
        }
        parentMultipoles[ai] += translated;
    }
}

void FmmKernels::translateM2L(const FmmNode& source,
                              const FmmNode& target,
                              const FmmTaylorExpansion& layout,
                              const std::vector<double>& multipoles,
                              std::vector<double>& locals,
                              const std::vector<double>& translationOperator,
                              double inverseDistanceScale)
{
    translateM2LRaw(source, target, layout,
                    multipoles.data() + source.multipoleOffset,
                    locals, translationOperator, inverseDistanceScale);
}

void FmmKernels::translateM2LRaw(
    const FmmNode& source,
    const FmmNode& target,
    const FmmTaylorExpansion& layout,
    const double* sourceCoefficients,
    std::vector<double>& locals,
    const std::vector<double>& translationOperator,
    double inverseDistanceScale)
{
    (void) source;
    const std::vector<std::size_t>& offsets = layout.m2lOffsets();
    const std::vector<FmmM2LTerm>& terms = layout.m2lTerms();
    if(translationOperator.size() != terms.size())
        throw UniversalError("FmmKernels::translateM2L: operator size mismatch");
    if(!(inverseDistanceScale > 0.0) || !std::isfinite(inverseDistanceScale))
        throw UniversalError("FmmKernels::translateM2L: invalid inverse distance scale");

    std::array<double, FMM_MAX_ORDER + 2> inversePowers{};
    inversePowers[0] = 1.0;
    for(int degree = 1; degree <= layout.order() + 1; ++degree)
        inversePowers[static_cast<std::size_t>(degree)] =
            inversePowers[static_cast<std::size_t>(degree - 1)] *
            inverseDistanceScale;

    if(layout.order() == 4)
    {
        // Order four has 35 coefficients grouped by total degree as
        // 1, 3, 6, 10, 15 (210 M2L terms). Factor the distance scale by source
        // and target degree and split by target degree for constant-trip-count
        // contiguous SIMD dot products with zero FmmM2LTerm indirect loads.
        const double s1 = inversePowers[1];
        const double s2 = inversePowers[2];
        const double s3 = inversePowers[3];
        const double s4 = inversePowers[4];
        const double s5 = inversePowers[5];

        alignas(64) double scaledSource[35];
        scaledSource[0] = sourceCoefficients[0];
        for(std::size_t i = 1; i <= 3; ++i)
            scaledSource[i] = sourceCoefficients[i] * s1;
        for(std::size_t i = 4; i <= 9; ++i)
            scaledSource[i] = sourceCoefficients[i] * s2;
        for(std::size_t i = 10; i <= 19; ++i)
            scaledSource[i] = sourceCoefficients[i] * s3;
        for(std::size_t i = 20; i <= 34; ++i)
            scaledSource[i] = sourceCoefficients[i] * s4;

        static constexpr double kInvFactOrder4[35] = {
            1.0,
            1.0, 1.0, 1.0,
            0.5, 1.0, 0.5, 1.0, 1.0, 0.5,
            1.0 / 6.0, 0.5, 0.5, 1.0 / 6.0, 0.5, 1.0, 0.5, 0.5, 0.5, 1.0 / 6.0,
            1.0 / 24.0, 1.0 / 6.0, 0.25, 1.0 / 6.0, 1.0 / 24.0,
            1.0 / 6.0, 0.5, 0.5, 1.0 / 6.0,
            0.25, 0.5, 0.25,
            1.0 / 6.0, 1.0 / 6.0,
            1.0 / 24.0
        };

        const double* __restrict op = translationOperator.data();
        double* __restrict targetLocals = locals.data() + target.localOffset;
        std::size_t termIndex = 0;

        // Target degree 0 (1 target x 35 sources)
        {
            double translated = 0.0;
            #pragma omp simd reduction(+:translated)
            for(std::size_t s = 0; s < 35; ++s)
                translated += op[s] * scaledSource[s];
            termIndex = 35;
            targetLocals[0] += s1 * translated;
        }
        // Target degree 1 (3 targets x 20 sources)
        for(std::size_t t = 1; t <= 3; ++t)
        {
            const double* __restrict row = op + termIndex;
            double translated = 0.0;
            #pragma omp simd reduction(+:translated)
            for(std::size_t s = 0; s < 20; ++s)
                translated += row[s] * scaledSource[s];
            termIndex += 20;
            targetLocals[t] += s2 * translated;
        }
        // Target degree 2 (6 targets x 10 sources)
        for(std::size_t t = 4; t <= 9; ++t)
        {
            const double* __restrict row = op + termIndex;
            double translated = 0.0;
            #pragma omp simd reduction(+:translated)
            for(std::size_t s = 0; s < 10; ++s)
                translated += row[s] * scaledSource[s];
            termIndex += 10;
            targetLocals[t] += (kInvFactOrder4[t] * s3) * translated;
        }
        // Target degree 3 (10 targets x 4 sources)
        for(std::size_t t = 10; t <= 19; ++t)
        {
            const double* __restrict row = op + termIndex;
            const double translated =
                (row[0] * scaledSource[0] + row[1] * scaledSource[1]) +
                (row[2] * scaledSource[2] + row[3] * scaledSource[3]);
            termIndex += 4;
            targetLocals[t] += (kInvFactOrder4[t] * s4) * translated;
        }
        // Target degree 4 (15 targets x 1 source; termIndex == 195)
        const double s5m0 = s5 * scaledSource[0];
        #pragma omp simd
        for(std::size_t t = 20; t <= 34; ++t)
            targetLocals[t] += (kInvFactOrder4[t] * s5m0) * op[175 + t];
        return;
    }

    if(layout.order() == 3)
    {
        // Order three has 20 coefficients grouped by total degree as
        // 1, 3, 6, 10 (84 M2L terms). Factor the distance scale by source
        // and target degree for contiguous SIMD dot products.
        const double s1 = inversePowers[1];
        const double s2 = inversePowers[2];
        const double s3 = inversePowers[3];
        const double s4 = inversePowers[4];

        alignas(64) double scaledSource[20];
        scaledSource[0] = sourceCoefficients[0];
        for(std::size_t i = 1; i <= 3; ++i)
            scaledSource[i] = sourceCoefficients[i] * s1;
        for(std::size_t i = 4; i <= 9; ++i)
            scaledSource[i] = sourceCoefficients[i] * s2;
        for(std::size_t i = 10; i <= 19; ++i)
            scaledSource[i] = sourceCoefficients[i] * s3;

        static constexpr double kInvFactOrder3[20] = {
            1.0,
            1.0, 1.0, 1.0,
            0.5, 1.0, 0.5, 1.0, 1.0, 0.5,
            1.0 / 6.0, 0.5, 0.5, 1.0 / 6.0, 0.5, 1.0, 0.5, 0.5, 0.5, 1.0 / 6.0
        };

        const double* __restrict op = translationOperator.data();
        double* __restrict targetLocals = locals.data() + target.localOffset;
        std::size_t termIndex = 0;

        {
            double translated = 0.0;
            #pragma omp simd reduction(+:translated)
            for(std::size_t s = 0; s < 20; ++s)
                translated += op[s] * scaledSource[s];
            termIndex = 20;
            targetLocals[0] += s1 * translated;
        }
        for(std::size_t t = 1; t <= 3; ++t)
        {
            const double* __restrict row = op + termIndex;
            double translated = 0.0;
            #pragma omp simd reduction(+:translated)
            for(std::size_t s = 0; s < 10; ++s)
                translated += row[s] * scaledSource[s];
            termIndex += 10;
            targetLocals[t] += s2 * translated;
        }
        for(std::size_t t = 4; t <= 9; ++t)
        {
            const double* __restrict row = op + termIndex;
            const double translated =
                (row[0] * scaledSource[0] + row[1] * scaledSource[1]) +
                (row[2] * scaledSource[2] + row[3] * scaledSource[3]);
            termIndex += 4;
            targetLocals[t] += (kInvFactOrder3[t] * s3) * translated;
        }
        // Target degree 3 (10 targets x 1 source; termIndex == 74)
        const double s4m0 = s4 * scaledSource[0];
        #pragma omp simd
        for(std::size_t t = 10; t <= 19; ++t)
            targetLocals[t] += (kInvFactOrder3[t] * s4m0) * op[64 + t];
        return;
    }

    for(std::size_t ai = 0; ai < layout.coefficientCount(); ++ai)
    {
        double translated = 0.0;
        for(std::size_t termIndex = offsets[ai];
            termIndex < offsets[ai + 1]; ++termIndex)
        {
            const FmmM2LTerm& term = terms[termIndex];
            translated += translationOperator[termIndex] *
                inversePowers[term.inverseScalePower] *
                sourceCoefficients[term.sourceIndex];
        }
        locals[target.localOffset + ai] += layout.inverseFactorial(ai) * translated;
    }
}

void FmmKernels::translateM2LOrder2Direct(
    const Vector3D& displacement,
    const double* sourceCoefficients,
    double* targetLocals)
{
    const double x = displacement.x;
    const double y = displacement.y;
    const double z = displacement.z;
    const double r2 = x * x + y * y + z * z;
    if(!(r2 > 0.0) || !std::isfinite(r2))
        throw UniversalError(
            "FmmKernels::translateM2LOrder2Direct: invalid center separation");

    const double invR = 1.0 / FastHardwareSqrt(r2);
    const double invR2 = invR * invR;
    const double invR3 = invR * invR2;

    const double nx = x * invR;
    const double ny = y * invR;
    const double nz = z * invR;
    const double threeNx = 3.0 * nx;
    const double threeNy = 3.0 * ny;
    const double threeNz = 3.0 * nz;

    const double dx = -nx * invR2;
    const double dy = -ny * invR2;
    const double dz = -nz * invR2;
    const double dxx = (threeNx * nx - 1.0) * invR3;
    const double dxy = (threeNx * ny) * invR3;
    const double dxz = (threeNx * nz) * invR3;
    const double dyy = (threeNy * ny - 1.0) * invR3;
    const double dyz = (threeNy * nz) * invR3;
    const double dzz = (threeNz * nz - 1.0) * invR3;

    // Canonical FmmTaylorExpansion(2) order: 0, z, y, x, zz, yz, yy, xz, xy, xx.
    const double m0 = sourceCoefficients[0];
    const double mz = sourceCoefficients[1];
    const double my = sourceCoefficients[2];
    const double mx = sourceCoefficients[3];
    const double mzz = sourceCoefficients[4];
    const double myz = sourceCoefficients[5];
    const double myy = sourceCoefficients[6];
    const double mxz = sourceCoefficients[7];
    const double mxy = sourceCoefficients[8];
    const double mxx = sourceCoefficients[9];

    targetLocals[0] +=
        m0 * invR - mx * dx - my * dy - mz * dz +
        mxx * dxx + mxy * dxy + mxz * dxz +
        myy * dyy + myz * dyz + mzz * dzz;
    targetLocals[1] += m0 * dz - mx * dxz - my * dyz - mz * dzz;
    targetLocals[2] += m0 * dy - mx * dxy - my * dyy - mz * dyz;
    targetLocals[3] += m0 * dx - mx * dxx - my * dxy - mz * dxz;
    const double halfM0 = 0.5 * m0;
    targetLocals[4] += halfM0 * dzz;
    targetLocals[5] += m0 * dyz;
    targetLocals[6] += halfM0 * dyy;
    targetLocals[7] += m0 * dxz;
    targetLocals[8] += m0 * dxy;
    targetLocals[9] += halfM0 * dxx;
}

void FmmKernels::translateL2L(const FmmNode& parent,
                              const FmmNode& child,
                              const FmmTaylorExpansion& layout,
                              std::vector<double>& locals)
{
    const Vector3D displacement = child.center - parent.center;
    const int order = layout.order();
    const std::size_t coeffCount = layout.coefficientCount();
    double stackBuf[3 * (kStackOrder + 1)];
    std::vector<double> heapBuf;
    const std::size_t stride = static_cast<std::size_t>(order + 1);
    double* base = stackBuf;
    if(order > kStackOrder)
    {
        heapBuf.resize(3 * stride);
        base = heapBuf.data();
    }
    double* const x = base;
    double* const y = base + stride;
    double* const z = base + 2 * stride;
    fillPowersRaw(displacement.x, order, x);
    fillPowersRaw(displacement.y, order, y);
    fillPowersRaw(displacement.z, order, z);

    const double* const parentLocals = locals.data() + parent.localOffset;
    double* const childLocals = locals.data() + child.localOffset;
    for(std::size_t bi = 0; bi < coeffCount; ++bi)
    {
        const FmmMultiIndex beta = layout.multiIndex(bi);
        double translated = 0.0;
        for(std::size_t ai = bi; ai < coeffCount; ++ai)
        {
            const FmmMultiIndex alpha = layout.multiIndex(ai);
            if(alpha.x < beta.x || alpha.y < beta.y || alpha.z < beta.z)
                continue;
            const FmmMultiIndex difference = {
                alpha.x - beta.x, alpha.y - beta.y, alpha.z - beta.z};
            translated += parentLocals[ai] *
                binomial(alpha.x, beta.x) * binomial(alpha.y, beta.y) *
                binomial(alpha.z, beta.z) *
                x[static_cast<std::size_t>(difference.x)] *
                y[static_cast<std::size_t>(difference.y)] *
                z[static_cast<std::size_t>(difference.z)];
        }
        childLocals[bi] += translated;
    }
}

void FmmKernels::evaluateL2P(const FmmNode& leaf,
                             const std::vector<Vector3D>& positions,
                             const std::vector<std::size_t>& particleOrder,
                             const FmmTaylorExpansion& layout,
                             const std::vector<double>& locals,
                             std::vector<Vector3D>& acceleration,
                             std::vector<double>* positiveKernelPotential,
                             const std::vector<unsigned char>* particleTargetMask)
{
    const int order = layout.order();
    const std::size_t coeffCount = layout.coefficientCount();
    double stackBuf[3 * (kStackOrder + 1)];
    std::vector<double> heapBuf;
    const std::size_t stride = static_cast<std::size_t>(order + 1);
    double* base = stackBuf;
    if(order > kStackOrder)
    {
        heapBuf.resize(3 * stride);
        base = heapBuf.data();
    }
    double* const x = base;
    double* const y = base + stride;
    double* const z = base + 2 * stride;
    const double* const leafLocals = locals.data() + leaf.localOffset;
    for(std::size_t k = leaf.particleBegin; k < leaf.particleEnd; ++k)
    {
        const std::size_t particle = particleOrder[k];
        if(particleTargetMask != nullptr && (*particleTargetMask)[particle] == 0)
            continue;
        const Vector3D displacement = positions[particle] - leaf.center;
        fillPowersRaw(displacement.x, order, x);
        fillPowersRaw(displacement.y, order, y);
        fillPowersRaw(displacement.z, order, z);
        double ax = acceleration[particle].x;
        double ay = acceleration[particle].y;
        double az = acceleration[particle].z;
        double pot = positiveKernelPotential != nullptr ? (*positiveKernelPotential)[particle] : 0.0;
        for(std::size_t i = 0; i < coeffCount; ++i)
        {
            const FmmMultiIndex alpha = layout.multiIndex(i);
            const double coefficient = leafLocals[i];
            const double xPow = x[static_cast<std::size_t>(alpha.x)];
            const double yPow = y[static_cast<std::size_t>(alpha.y)];
            const double zPow = z[static_cast<std::size_t>(alpha.z)];
            if(positiveKernelPotential != nullptr)
                pot += coefficient * xPow * yPow * zPow;
            if(alpha.x > 0)
                ax += static_cast<double>(alpha.x) * coefficient *
                    x[static_cast<std::size_t>(alpha.x - 1)] * yPow * zPow;
            if(alpha.y > 0)
                ay += static_cast<double>(alpha.y) * coefficient *
                    xPow * y[static_cast<std::size_t>(alpha.y - 1)] * zPow;
            if(alpha.z > 0)
                az += static_cast<double>(alpha.z) * coefficient *
                    xPow * yPow * z[static_cast<std::size_t>(alpha.z - 1)];
        }
        acceleration[particle].x = ax;
        acceleration[particle].y = ay;
        acceleration[particle].z = az;
        if(positiveKernelPotential != nullptr)
            (*positiveKernelPotential)[particle] = pot;
    }
}

void FmmKernels::accumulateM2POrder2(
    const Vector3D& displacement,
    const double* sourceCoefficients,
    Vector3D& acceleration,
    double* positiveKernelPotential)
{
    const double x = displacement.x;
    const double y = displacement.y;
    const double z = displacement.z;
    const double r2 = x * x + y * y + z * z;
    if(!(r2 > 0.0) || !std::isfinite(r2))
        throw UniversalError(
            "FmmKernels::accumulateM2POrder2: invalid center separation");

    const double inverseR = 1.0 / std::sqrt(r2);
    const double inverseR3 = inverseR / r2;
    const double inverseR5 = inverseR3 / r2;

    const double dx = -x * inverseR3;
    const double dy = -y * inverseR3;
    const double dz = -z * inverseR3;
    const double dxx = (3.0 * x * x - r2) * inverseR5;
    const double dxy = 3.0 * x * y * inverseR5;
    const double dxz = 3.0 * x * z * inverseR5;
    const double dyy = (3.0 * y * y - r2) * inverseR5;
    const double dyz = 3.0 * y * z * inverseR5;
    const double dzz = (3.0 * z * z - r2) * inverseR5;

    // FmmTaylorExpansion orders equal total degree first, then x and y.  P2M
    // stores each Cartesian moment divided by its multi-index factorial.
    const double m0 = sourceCoefficients[0];
    const double mz = sourceCoefficients[1];
    const double my = sourceCoefficients[2];
    const double mx = sourceCoefficients[3];

    acceleration.x += m0 * dx - mx * dxx - my * dxy - mz * dxz;
    acceleration.y += m0 * dy - mx * dxy - my * dyy - mz * dyz;
    acceleration.z += m0 * dz - mx * dxz - my * dyz - mz * dzz;

    if(positiveKernelPotential != nullptr)
    {
        const double mzz = sourceCoefficients[4];
        const double myz = sourceCoefficients[5];
        const double myy = sourceCoefficients[6];
        const double mxz = sourceCoefficients[7];
        const double mxy = sourceCoefficients[8];
        const double mxx = sourceCoefficients[9];
        *positiveKernelPotential +=
            m0 * inverseR - mx * dx - my * dy - mz * dz +
            mxx * dxx + mxy * dxy + mxz * dxz +
            myy * dyy + myz * dyz + mzz * dzz;
    }
}

void FmmKernels::accumulateM2POrder3(
    const Vector3D& displacement,
    const double* sourceCoefficients,
    Vector3D& acceleration,
    double* positiveKernelPotential)
{
    const double x = displacement.x;
    const double y = displacement.y;
    const double z = displacement.z;
    const double xx = x * x;
    const double yy = y * y;
    const double zz = z * z;
    const double r2 = xx + yy + zz;
    if(!(r2 > 0.0) || !std::isfinite(r2))
        throw UniversalError(
            "FmmKernels::accumulateM2POrder3: invalid center separation");

    const double inverseR = 1.0 / std::sqrt(r2);
    const double inverseR3 = inverseR / r2;
    const double inverseR5 = inverseR3 / r2;
    const double inverseR7 = inverseR5 / r2;

    const double dx = -x * inverseR3;
    const double dy = -y * inverseR3;
    const double dz = -z * inverseR3;
    const double dxx = (3.0 * xx - r2) * inverseR5;
    const double dxy = 3.0 * x * y * inverseR5;
    const double dxz = 3.0 * x * z * inverseR5;
    const double dyy = (3.0 * yy - r2) * inverseR5;
    const double dyz = 3.0 * y * z * inverseR5;
    const double dzz = (3.0 * zz - r2) * inverseR5;
    const double dxxx = x * (9.0 * r2 - 15.0 * xx) * inverseR7;
    const double dxxy = y * (3.0 * r2 - 15.0 * xx) * inverseR7;
    const double dxxz = z * (3.0 * r2 - 15.0 * xx) * inverseR7;
    const double dxyy = x * (3.0 * r2 - 15.0 * yy) * inverseR7;
    const double dxyz = -15.0 * x * y * z * inverseR7;
    const double dxzz = x * (3.0 * r2 - 15.0 * zz) * inverseR7;
    const double dyyy = y * (9.0 * r2 - 15.0 * yy) * inverseR7;
    const double dyyz = z * (3.0 * r2 - 15.0 * yy) * inverseR7;
    const double dyzz = y * (3.0 * r2 - 15.0 * zz) * inverseR7;
    const double dzzz = z * (9.0 * r2 - 15.0 * zz) * inverseR7;

    // Canonical coefficient order: 0, z, y, x, zz, yz, yy, xz, xy, xx.
    const double m0 = sourceCoefficients[0];
    const double mz = sourceCoefficients[1];
    const double my = sourceCoefficients[2];
    const double mx = sourceCoefficients[3];
    const double mzz = sourceCoefficients[4];
    const double myz = sourceCoefficients[5];
    const double myy = sourceCoefficients[6];
    const double mxz = sourceCoefficients[7];
    const double mxy = sourceCoefficients[8];
    const double mxx = sourceCoefficients[9];

    acceleration.x +=
        m0 * dx - mx * dxx - my * dxy - mz * dxz +
        mxx * dxxx + mxy * dxxy + mxz * dxxz +
        myy * dxyy + myz * dxyz + mzz * dxzz;
    acceleration.y +=
        m0 * dy - mx * dxy - my * dyy - mz * dyz +
        mxx * dxxy + mxy * dxyy + mxz * dxyz +
        myy * dyyy + myz * dyyz + mzz * dyzz;
    acceleration.z +=
        m0 * dz - mx * dxz - my * dyz - mz * dzz +
        mxx * dxxz + mxy * dxyz + mxz * dxzz +
        myy * dyyz + myz * dyzz + mzz * dzzz;

    if(positiveKernelPotential != nullptr)
    {
        const double mzzz = sourceCoefficients[10];
        const double myzz = sourceCoefficients[11];
        const double myyz = sourceCoefficients[12];
        const double myyy = sourceCoefficients[13];
        const double mxzz = sourceCoefficients[14];
        const double mxyz = sourceCoefficients[15];
        const double mxyy = sourceCoefficients[16];
        const double mxxz = sourceCoefficients[17];
        const double mxxy = sourceCoefficients[18];
        const double mxxx = sourceCoefficients[19];
        *positiveKernelPotential +=
            m0 * inverseR - mx * dx - my * dy - mz * dz +
            mxx * dxx + mxy * dxy + mxz * dxz +
            myy * dyy + myz * dyz + mzz * dzz -
            (mxxx * dxxx + mxxy * dxxy + mxxz * dxxz +
             mxyy * dxyy + mxyz * dxyz + mxzz * dxzz +
             myyy * dyyy + myyz * dyyz + myzz * dyzz +
             mzzz * dzzz);
    }
}

void FmmKernels::accumulateM2POrder4(
    const Vector3D& displacement,
    const double* sourceCoefficients,
    Vector3D& acceleration,
    double* positiveKernelPotential)
{
    const double x = displacement.x;
    const double y = displacement.y;
    const double z = displacement.z;
    const double r2 = x * x + y * y + z * z;
    if(!(r2 > 0.0) || !std::isfinite(r2))
        throw UniversalError(
            "FmmKernels::accumulateM2POrder4: invalid center separation");

    // Normalized unit-vector polynomials P_gamma(n) with D^gamma(1/r) = P_gamma(n) * r^{-(|gamma|+1)}
    // avoid underflow/overflow at astrophysical length scales and factor out invR^k per degree.
    const double invR = 1.0 / FastHardwareSqrt(r2);
    const double invR2 = invR * invR;
    const double invR3 = invR * invR2;
    const double invR4 = invR2 * invR2;
    const double invR5 = invR4 * invR;

    const double nx = x * invR;
    const double ny = y * invR;
    const double nz = z * invR;
    const double nx2 = nx * nx;
    const double ny2 = ny * ny;
    const double nz2 = nz * nz;
    const double nxy = nx * ny;
    const double nxz = nx * nz;
    const double nyz = ny * nz;

    const double px = -nx;
    const double py = -ny;
    const double pz = -nz;

    const double pxx = 3.0 * nx2 - 1.0;
    const double pyy = 3.0 * ny2 - 1.0;
    const double pzz = 3.0 * nz2 - 1.0;
    const double pxy = 3.0 * nxy;
    const double pxz = 3.0 * nxz;
    const double pyz = 3.0 * nyz;

    const double fifteenNx2 = 15.0 * nx2;
    const double fifteenNy2 = 15.0 * ny2;
    const double fifteenNz2 = 15.0 * nz2;
    const double pxxx = nx * (9.0 - fifteenNx2);
    const double pxxy = ny * (3.0 - fifteenNx2);
    const double pxxz = nz * (3.0 - fifteenNx2);
    const double pxyy = nx * (3.0 - fifteenNy2);
    const double pxyz = -15.0 * nxy * nz;
    const double pxzz = nx * (3.0 - fifteenNz2);
    const double pyyy = ny * (9.0 - fifteenNy2);
    const double pyyz = nz * (3.0 - fifteenNy2);
    const double pyzz = ny * (3.0 - fifteenNz2);
    const double pzzz = nz * (9.0 - fifteenNz2);

    const double aNx2 = 105.0 * nx2;
    const double aNy2 = 105.0 * ny2;
    const double aNz2 = 105.0 * nz2;
    const double pxxxx = nx2 * (aNx2 - 90.0) + 9.0;
    const double pyyyy = ny2 * (aNy2 - 90.0) + 9.0;
    const double pzzzz = nz2 * (aNz2 - 90.0) + 9.0;
    const double pxxxy = nxy * (aNx2 - 45.0);
    const double pxxxz = nxz * (aNx2 - 45.0);
    const double pxyyy = nxy * (aNy2 - 45.0);
    const double pyyyz = nyz * (aNy2 - 45.0);
    const double pxzzz = nxz * (aNz2 - 45.0);
    const double pyzzz = nyz * (aNz2 - 45.0);
    const double pxxyy = aNx2 * ny2 - 15.0 * (nx2 + ny2) + 3.0;
    const double pxxzz = aNx2 * nz2 - 15.0 * (nx2 + nz2) + 3.0;
    const double pyyzz = aNy2 * nz2 - 15.0 * (ny2 + nz2) + 3.0;
    const double pxxyz = nyz * (aNx2 - 15.0);
    const double pxyyz = nxz * (aNy2 - 15.0);
    const double pxyzz = nxy * (aNz2 - 15.0);

    // Canonical FmmTaylorExpansion(4) order (degrees 0..3):
    const double m0 = sourceCoefficients[0];
    const double mz = sourceCoefficients[1];
    const double my = sourceCoefficients[2];
    const double mx = sourceCoefficients[3];
    const double mzz = sourceCoefficients[4];
    const double myz = sourceCoefficients[5];
    const double myy = sourceCoefficients[6];
    const double mxz = sourceCoefficients[7];
    const double mxy = sourceCoefficients[8];
    const double mxx = sourceCoefficients[9];
    const double mzzz = sourceCoefficients[10];
    const double myzz = sourceCoefficients[11];
    const double myyz = sourceCoefficients[12];
    const double myyy = sourceCoefficients[13];
    const double mxzz = sourceCoefficients[14];
    const double mxyz = sourceCoefficients[15];
    const double mxyy = sourceCoefficients[16];
    const double mxxz = sourceCoefficients[17];
    const double mxxy = sourceCoefficients[18];
    const double mxxx = sourceCoefficients[19];

    acceleration.x +=
        (m0 * px) * invR2 -
        (mx * pxx + my * pxy + mz * pxz) * invR3 +
        (mxx * pxxx + mxy * pxxy + mxz * pxxz +
         myy * pxyy + myz * pxyz + mzz * pxzz) * invR4 -
        (mxxx * pxxxx + mxxy * pxxxy + mxxz * pxxxz +
         mxyy * pxxyy + mxyz * pxxyz + mxzz * pxxzz +
         myyy * pxyyy + myyz * pxyyz + myzz * pxyzz +
         mzzz * pxzzz) * invR5;

    acceleration.y +=
        (m0 * py) * invR2 -
        (mx * pxy + my * pyy + mz * pyz) * invR3 +
        (mxx * pxxy + mxy * pxyy + mxz * pxyz +
         myy * pyyy + myz * pyyz + mzz * pyzz) * invR4 -
        (mxxx * pxxxy + mxxy * pxxyy + mxxz * pxxyz +
         mxyy * pxyyy + mxyz * pxyyz + mxzz * pxyzz +
         myyy * pyyyy + myyz * pyyyz + myzz * pyyzz +
         mzzz * pyzzz) * invR5;

    acceleration.z +=
        (m0 * pz) * invR2 -
        (mx * pxz + my * pyz + mz * pzz) * invR3 +
        (mxx * pxxz + mxy * pxyz + mxz * pxzz +
         myy * pyyz + myz * pyzz + mzz * pzzz) * invR4 -
        (mxxx * pxxxz + mxxy * pxxyz + mxxz * pxxzz +
         mxyy * pxyyz + mxyz * pxyzz + mxzz * pxzzz +
         myyy * pyyyz + myyz * pyyzz + myzz * pyzzz +
         mzzz * pzzzz) * invR5;

    if(positiveKernelPotential != nullptr)
    {
        const double mzzzz = sourceCoefficients[20];
        const double myzzz = sourceCoefficients[21];
        const double myyzz = sourceCoefficients[22];
        const double myyyz = sourceCoefficients[23];
        const double myyyy = sourceCoefficients[24];
        const double mxzzz = sourceCoefficients[25];
        const double mxyzz = sourceCoefficients[26];
        const double mxyyz = sourceCoefficients[27];
        const double mxyyy = sourceCoefficients[28];
        const double mxxzz = sourceCoefficients[29];
        const double mxxyz = sourceCoefficients[30];
        const double mxxyy = sourceCoefficients[31];
        const double mxxxz = sourceCoefficients[32];
        const double mxxxy = sourceCoefficients[33];
        const double mxxxx = sourceCoefficients[34];

        *positiveKernelPotential +=
            m0 * invR -
            (mx * px + my * py + mz * pz) * invR2 +
            (mxx * pxx + mxy * pxy + mxz * pxz +
             myy * pyy + myz * pyz + mzz * pzz) * invR3 -
            (mxxx * pxxx + mxxy * pxxy + mxxz * pxxz +
             mxyy * pxyy + mxyz * pxyz + mxzz * pxzz +
             myyy * pyyy + myyz * pyyz + myzz * pyzz +
             mzzz * pzzz) * invR4 +
            (mxxxx * pxxxx + mxxxy * pxxxy + mxxxz * pxxxz +
             mxxyy * pxxyy + mxxyz * pxxyz + mxxzz * pxxzz +
             mxyyy * pxyyy + mxyyz * pxyyz + mxyzz * pxyzz +
             mxzzz * pxzzz + myyyy * pyyyy + myyyz * pyyyz +
             myyzz * pyyzz + myzzz * pyzzz + mzzzz * pzzzz) * invR5;
    }
}

void FmmKernels::accumulateM2P(
    const Vector3D& displacement,
    const FmmTaylorExpansion& layout,
    const double* sourceCoefficients,
    Vector3D& acceleration,
    double* positiveKernelPotential,
    std::vector<double>& derivativeScratch)
{
    if(layout.order() == 4)
    {
        accumulateM2POrder4(displacement, sourceCoefficients, acceleration,
                            positiveKernelPotential);
        return;
    }
    if(layout.order() == 3)
    {
        accumulateM2POrder3(displacement, sourceCoefficients, acceleration,
                            positiveKernelPotential);
        return;
    }
    if(layout.order() == 2)
    {
        accumulateM2POrder2(displacement, sourceCoefficients, acceleration,
                            positiveKernelPotential);
        return;
    }
    computeKernelDerivativesImpl(displacement, layout, derivativeScratch);
    const std::vector<std::size_t>& offsets = layout.m2lOffsets();
    const std::vector<FmmM2LTerm>& terms = layout.m2lTerms();
    const auto localCoefficient = [&](std::size_t targetIndex) {
        double translated = 0.0;
        for(std::size_t termIndex = offsets[targetIndex];
            termIndex < offsets[targetIndex + 1]; ++termIndex)
        {
            const FmmM2LTerm& term = terms[termIndex];
            translated += term.scale *
                derivativeScratch[term.derivativeIndex] *
                sourceCoefficients[term.sourceIndex];
        }
        return layout.inverseFactorial(targetIndex) * translated;
    };

    if(positiveKernelPotential != nullptr)
        *positiveKernelPotential += localCoefficient(layout.index(0, 0, 0));
    acceleration.x += localCoefficient(layout.index(1, 0, 0));
    acceleration.y += localCoefficient(layout.index(0, 1, 0));
    acceleration.z += localCoefficient(layout.index(0, 0, 1));
}

bool FmmKernels::accumulateP2PSimdSoA(
    const std::vector<Vector3D>& targetPositions,
    const std::size_t* activeTargets,
    std::size_t activeTargetCount,
    const Vector3D& targetOriginOffset,
    const double* sourceX,
    const double* sourceY,
    const double* sourceZ,
    const double* sourceMass,
    const std::size_t* sourceIds,
    std::size_t sourceCount,
    bool sameParticleSet,
    std::vector<Vector3D>& acceleration,
    std::vector<double>* positiveKernelPotential,
    std::uint64_t& evaluatedPairs,
    std::size_t& coincidentTarget,
    std::size_t& coincidentSource)
{
    if(activeTargetCount == 0 || sourceCount == 0)
        return true;
    if(sameParticleSet) {
        if(positiveKernelPotential != nullptr) {
            return AccumulateP2PSimdImpl<true, true>(
                targetPositions, activeTargets, activeTargetCount,
                targetOriginOffset, sourceX, sourceY, sourceZ, sourceMass,
                sourceIds, sourceCount, acceleration, positiveKernelPotential,
                evaluatedPairs, coincidentTarget, coincidentSource);
        }
        return AccumulateP2PSimdImpl<true, false>(
            targetPositions, activeTargets, activeTargetCount,
            targetOriginOffset, sourceX, sourceY, sourceZ, sourceMass,
            sourceIds, sourceCount, acceleration, positiveKernelPotential,
            evaluatedPairs, coincidentTarget, coincidentSource);
    }
    if(positiveKernelPotential != nullptr) {
        return AccumulateP2PSimdImpl<false, true>(
            targetPositions, activeTargets, activeTargetCount,
            targetOriginOffset, sourceX, sourceY, sourceZ, sourceMass,
            sourceIds, sourceCount, acceleration, positiveKernelPotential,
            evaluatedPairs, coincidentTarget, coincidentSource);
    }
    return AccumulateP2PSimdImpl<false, false>(
        targetPositions, activeTargets, activeTargetCount,
        targetOriginOffset, sourceX, sourceY, sourceZ, sourceMass,
        sourceIds, sourceCount, acceleration, positiveKernelPotential,
        evaluatedPairs, coincidentTarget, coincidentSource);
}

void FmmKernels::accumulateP2P(const std::vector<Vector3D>& targetPositions,
                               const std::vector<Vector3D>& sourcePositions,
                               const std::vector<double>& sourceMasses,
                               const std::vector<std::size_t>& targetOrder,
                               const std::vector<std::size_t>& sourceOrder,
                               std::size_t targetBegin,
                               std::size_t targetEnd,
                               std::size_t sourceBegin,
                               std::size_t sourceEnd,
                               bool sameParticleSet,
                               std::vector<Vector3D>& acceleration,
                               std::vector<double>* positiveKernelPotential,
                               std::uint64_t& evaluatedPairs,
                               const std::vector<unsigned char>* particleTargetMask)
{
    if(targetBegin >= targetEnd || sourceBegin >= sourceEnd)
        return;
    const std::size_t TargetCount = targetEnd - targetBegin;
    const std::size_t SourceCount = sourceEnd - sourceBegin;
    constexpr std::size_t StackCap = 128;
    std::size_t ActiveStack[StackCap];
    std::vector<std::size_t> ActiveHeap;
    std::size_t* ActivePtr = ActiveStack;
    if(TargetCount > StackCap) {
        ActiveHeap.resize(TargetCount);
        ActivePtr = ActiveHeap.data();
    }
    std::size_t ActiveCount = 0;
    for(std::size_t ti = targetBegin; ti < targetEnd; ++ti) {
        const std::size_t target = targetOrder[ti];
        if(particleTargetMask != nullptr && (*particleTargetMask)[target] == 0)
            continue;
        ActivePtr[ActiveCount++] = target;
    }
    if(ActiveCount == 0)
        return;

    const bool isSelfLeaf = sameParticleSet &&
        &targetPositions == &sourcePositions &&
        &targetOrder == &sourceOrder &&
        targetBegin == sourceBegin &&
        targetEnd == sourceEnd &&
        ActiveCount == TargetCount;

    if(isSelfLeaf) {
        if(TargetCount <= 1)
            return;
        const std::size_t numArrays = positiveKernelPotential != nullptr ? 8 : 7;
        alignas(64) double SelfStack[8 * StackCap];
        std::vector<double> SelfHeap;
        double* SelfBuf = SelfStack;
        if(TargetCount > StackCap) {
            SelfHeap.resize(numArrays * TargetCount);
            SelfBuf = SelfHeap.data();
        }
        double* const Px = SelfBuf;
        double* const Py = SelfBuf + TargetCount;
        double* const Pz = SelfBuf + 2 * TargetCount;
        double* const Pm = SelfBuf + 3 * TargetCount;
        double* const Ax = SelfBuf + 4 * TargetCount;
        double* const Ay = SelfBuf + 5 * TargetCount;
        double* const Az = SelfBuf + 6 * TargetCount;
        double* const Pot = positiveKernelPotential != nullptr
            ? (SelfBuf + 7 * TargetCount) : nullptr;
        for(std::size_t k = 0; k < TargetCount; ++k) {
            const std::size_t id = ActivePtr[k];
            Px[k] = targetPositions[id].x;
            Py[k] = targetPositions[id].y;
            Pz[k] = targetPositions[id].z;
            Pm[k] = sourceMasses[id];
            Ax[k] = 0.0;
            Ay[k] = 0.0;
            Az[k] = 0.0;
            if(Pot != nullptr)
                Pot[k] = 0.0;
        }
        std::size_t CoincidentTarget = 0;
        std::size_t CoincidentSource = 0;
        const bool ok = Pot != nullptr
            ? AccumulateP2PSelfLeafSymImpl<true>(
                  Px, Py, Pz, Pm, ActivePtr, TargetCount,
                  Ax, Ay, Az, Pot, CoincidentTarget, CoincidentSource)
            : AccumulateP2PSelfLeafSymImpl<false>(
                  Px, Py, Pz, Pm, ActivePtr, TargetCount,
                  Ax, Ay, Az, nullptr, CoincidentTarget, CoincidentSource);
        if(!ok) {
            UniversalError eo("FmmKernels::accumulateP2P: coincident source and target positions");
            eo.addEntry("target_index", CoincidentTarget);
            eo.addEntry("source_index", CoincidentSource);
            throw eo;
        }
        for(std::size_t k = 0; k < TargetCount; ++k) {
            const std::size_t id = ActivePtr[k];
            acceleration[id].x += Ax[k];
            acceleration[id].y += Ay[k];
            acceleration[id].z += Az[k];
            if(Pot != nullptr)
                (*positiveKernelPotential)[id] += Pot[k];
        }
        evaluatedPairs += static_cast<std::uint64_t>(TargetCount) *
                          static_cast<std::uint64_t>(TargetCount - 1);
        return;
    }

    double SrcXStack[StackCap];
    double SrcYStack[StackCap];
    double SrcZStack[StackCap];
    double SrcMStack[StackCap];
    std::size_t SrcIdStack[StackCap];
    std::vector<double> SrcXHeap;
    std::vector<double> SrcYHeap;
    std::vector<double> SrcZHeap;
    std::vector<double> SrcMHeap;
    std::vector<std::size_t> SrcIdHeap;
    double* SrcX = SrcXStack;
    double* SrcY = SrcYStack;
    double* SrcZ = SrcZStack;
    double* SrcM = SrcMStack;
    std::size_t* SrcId = SrcIdStack;
    if(SourceCount > StackCap) {
        SrcXHeap.resize(SourceCount);
        SrcYHeap.resize(SourceCount);
        SrcZHeap.resize(SourceCount);
        SrcMHeap.resize(SourceCount);
        SrcIdHeap.resize(SourceCount);
        SrcX = SrcXHeap.data();
        SrcY = SrcYHeap.data();
        SrcZ = SrcZHeap.data();
        SrcM = SrcMHeap.data();
        SrcId = SrcIdHeap.data();
    }
    for(std::size_t k = 0; k < SourceCount; ++k) {
        const std::size_t source = sourceOrder[sourceBegin + k];
        SrcX[k] = sourcePositions[source].x;
        SrcY[k] = sourcePositions[source].y;
        SrcZ[k] = sourcePositions[source].z;
        SrcM[k] = sourceMasses[source];
        SrcId[k] = source;
    }
    // Distinct leaves in the same tree have disjoint particle ranges, so they
    // cannot contain self-pairs; SrcId is still passed for exact coincident reporting.
    const bool disjointSameOrder = (&targetOrder == &sourceOrder) &&
        (targetEnd <= sourceBegin || sourceEnd <= targetBegin);
    const bool effectiveSameParticleSet = sameParticleSet && !disjointSameOrder;
    std::size_t CoincidentTarget = 0;
    std::size_t CoincidentSource = 0;
    if(!accumulateP2PSimdSoA(targetPositions, ActivePtr, ActiveCount,
                             Vector3D(0.0, 0.0, 0.0), SrcX, SrcY, SrcZ, SrcM,
                             SrcId, SourceCount, effectiveSameParticleSet,
                             acceleration, positiveKernelPotential,
                             evaluatedPairs, CoincidentTarget,
                             CoincidentSource)) {
        UniversalError eo("FmmKernels::accumulateP2P: coincident source and target positions");
        eo.addEntry("target_index", CoincidentTarget);
        eo.addEntry("source_index", CoincidentSource);
        throw eo;
    }
}
