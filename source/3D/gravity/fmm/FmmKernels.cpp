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
    if constexpr (!SameParticleSet)
        (void) SourceIds;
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
                            CoincidentSource = Sj;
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
                            CoincidentSource = Sj;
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
    for(std::size_t Ti = 0; Ti < ActiveTargetCount; ++Ti) {
        const std::size_t Target = ActiveTargets[Ti];
        const double Tx = TargetPositions[Target].x - TargetOriginOffset.x;
        const double Ty = TargetPositions[Target].y - TargetOriginOffset.y;
        const double Tz = TargetPositions[Target].z - TargetOriginOffset.z;
        double Ax = Acceleration[Target].x;
        double Ay = Acceleration[Target].y;
        double Az = Acceleration[Target].z;
        double Pot = 0.0;
        if constexpr (ComputePotential)
            Pot = (*PositiveKernelPotential)[Target];
        for(std::size_t Sj = 0; Sj < SourceCount; ++Sj) {
            if constexpr (SameParticleSet) {
                if(Target == SourceIds[Sj])
                    continue;
            }
            const double Dx = Tx - SourceX[Sj];
            const double Dy = Ty - SourceY[Sj];
            const double Dz = Tz - SourceZ[Sj];
            const double R2 = Dx * Dx + Dy * Dy + Dz * Dz;
            if(!(R2 > 0.0)) {
                CoincidentTarget = Target;
                if constexpr (SameParticleSet)
                    CoincidentSource = SourceIds[Sj];
                else
                    CoincidentSource = Sj;
                return false;
            }
            const double InvR = 1.0 / FastHardwareSqrt(R2);
            const double InvR3 = InvR * InvR * InvR;
            const double Scale = SourceMass[Sj] * InvR3;
            Ax -= Dx * Scale;
            Ay -= Dy * Scale;
            Az -= Dz * Scale;
            if constexpr (ComputePotential)
                Pot += SourceMass[Sj] * InvR;
            ++EvaluatedPairs;
        }
        Acceleration[Target].x = Ax;
        Acceleration[Target].y = Ay;
        Acceleration[Target].z = Az;
        if constexpr (ComputePotential)
            (*PositiveKernelPotential)[Target] = Pot;
    }
#endif
    return true;
}
void fillPowers(double value, int order, std::vector<double>& powers)
{
    powers.resize(static_cast<std::size_t>(order + 1));
    powers[0] = 1.0;
    for(int i = 1; i <= order; ++i)
        powers[static_cast<std::size_t>(i)] =
            powers[static_cast<std::size_t>(i - 1)] * value;
}

double monomial(const FmmMultiIndex& index,
                const std::vector<double>& x,
                const std::vector<double>& y,
                const std::vector<double>& z)
{
    return x[static_cast<std::size_t>(index.x)] *
           y[static_cast<std::size_t>(index.y)] *
           z[static_cast<std::size_t>(index.z)];
}

double binomial(int n, int k)
{
    if(k < 0 || k > n)
        return 0.0;
    k = std::min(k, n - k);
    double result = 1.0;
    for(int i = 1; i <= k; ++i)
        result *= static_cast<double>(n - k + i) / static_cast<double>(i);
    return result;
}

double convolution(const FmmMultiIndex& alpha,
                   const FmmTaylorExpansion& layout,
                   const std::vector<double>& coefficients)
{
    double result = 0.0;
    for(int x = 0; x <= alpha.x; ++x)
    {
        for(int y = 0; y <= alpha.y; ++y)
        {
            for(int z = 0; z <= alpha.z; ++z)
            {
                result += coefficients[layout.index(x, y, z)] *
                    coefficients[layout.index(alpha.x - x,
                                              alpha.y - y,
                                              alpha.z - z)];
            }
        }
    }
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

    derivatives.assign(layout.coefficientCount(), 0.0);
    derivatives[layout.index(0, 0, 0)] = 1.0 / std::sqrt(r2);
    for(std::size_t i = 1; i < layout.coefficientCount(); ++i)
    {
        const FmmMultiIndex alpha = layout.multiIndex(i);
        double knownSquare = 0.0;
        for(int x = 0; x <= alpha.x; ++x)
        {
            for(int y = 0; y <= alpha.y; ++y)
            {
                for(int z = 0; z <= alpha.z; ++z)
                {
                    if((x == 0 && y == 0 && z == 0) ||
                       (x == alpha.x && y == alpha.y && z == alpha.z))
                        continue;
                    knownSquare += derivatives[layout.index(x, y, z)] *
                        derivatives[layout.index(alpha.x - x,
                                                 alpha.y - y,
                                                 alpha.z - z)];
                }
            }
        }

        double rightHandSide = r2 * knownSquare;
        const double linear[3] = {
            2.0 * displacement.x, 2.0 * displacement.y, 2.0 * displacement.z};
        for(int axis = 0; axis < 3; ++axis)
        {
            const int component = axis == 0 ? alpha.x :
                                  (axis == 1 ? alpha.y : alpha.z);
            if(component >= 1)
            {
                FmmMultiIndex lower = alpha;
                if(axis == 0)
                    --lower.x;
                else if(axis == 1)
                    --lower.y;
                else
                    --lower.z;
                rightHandSide += linear[axis] * convolution(lower, layout, derivatives);
            }
            if(component >= 2)
            {
                FmmMultiIndex lower = alpha;
                if(axis == 0)
                    lower.x -= 2;
                else if(axis == 1)
                    lower.y -= 2;
                else
                    lower.z -= 2;
                rightHandSide += convolution(lower, layout, derivatives);
            }
        }
        derivatives[i] = -rightHandSide /
            (2.0 * r2 * derivatives[layout.index(0, 0, 0)]);
    }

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
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> z;
    for(std::size_t k = leaf.particleBegin; k < leaf.particleEnd; ++k)
    {
        const std::size_t particle = particleOrder[k];
        const Vector3D displacement = positions[particle] - leaf.center;
        fillPowers(displacement.x, layout.order(), x);
        fillPowers(displacement.y, layout.order(), y);
        fillPowers(displacement.z, layout.order(), z);
        for(std::size_t i = 0; i < layout.coefficientCount(); ++i)
            multipoles[leaf.multipoleOffset + i] += masses[particle] *
                monomial(layout.multiIndex(i), x, y, z) * layout.inverseFactorial(i);
    }
}

void FmmKernels::translateM2M(const FmmNode& child,
                              const FmmNode& parent,
                              const FmmTaylorExpansion& layout,
                              std::vector<double>& multipoles)
{
    const Vector3D displacement = child.center - parent.center;
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> z;
    fillPowers(displacement.x, layout.order(), x);
    fillPowers(displacement.y, layout.order(), y);
    fillPowers(displacement.z, layout.order(), z);

    for(std::size_t ai = 0; ai < layout.coefficientCount(); ++ai)
    {
        const FmmMultiIndex alpha = layout.multiIndex(ai);
        double translated = 0.0;
        for(std::size_t bi = 0; bi < layout.coefficientCount(); ++bi)
        {
            const FmmMultiIndex beta = layout.multiIndex(bi);
            if(beta.x > alpha.x || beta.y > alpha.y || beta.z > alpha.z)
                continue;
            const std::size_t difference = layout.index(alpha.x - beta.x,
                                                        alpha.y - beta.y,
                                                        alpha.z - beta.z);
            translated += multipoles[child.multipoleOffset + bi] *
                monomial(layout.multiIndex(difference), x, y, z) *
                layout.inverseFactorial(difference);
        }
        multipoles[parent.multipoleOffset + ai] += translated;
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

    if(layout.order() == 3)
    {
        // Order three has 20 coefficients grouped by total degree as
        // 1, 3, 6, 10. M2L terms retain source-index order within each
        // target coefficient, so factor the distance scale by source and
        // target degree instead of loading and multiplying it for all 84
        // terms independently.
        std::array<double, 20> scaledSource{};
        for(std::size_t sourceIndex = 0; sourceIndex < scaledSource.size();
            ++sourceIndex)
        {
            const int sourceDegree = sourceIndex == 0 ? 0 :
                (sourceIndex <= 3 ? 1 : (sourceIndex <= 9 ? 2 : 3));
            scaledSource[sourceIndex] = sourceCoefficients[sourceIndex] *
                inversePowers[static_cast<std::size_t>(sourceDegree)];
        }

        std::size_t termIndex = 0;
        for(std::size_t targetIndex = 0; targetIndex < scaledSource.size();
            ++targetIndex)
        {
            const int targetDegree = targetIndex == 0 ? 0 :
                (targetIndex <= 3 ? 1 : (targetIndex <= 9 ? 2 : 3));
            const std::size_t sourceCount = targetDegree == 0 ? 20 :
                (targetDegree == 1 ? 10 : (targetDegree == 2 ? 4 : 1));
            double translated = 0.0;
            for(std::size_t sourceIndex = 0; sourceIndex < sourceCount;
                ++sourceIndex, ++termIndex)
            {
                translated += translationOperator[termIndex] *
                    scaledSource[sourceIndex];
            }
            locals[target.localOffset + targetIndex] +=
                layout.inverseFactorial(targetIndex) *
                inversePowers[static_cast<std::size_t>(targetDegree + 1)] *
                translated;
        }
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
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> z;
    fillPowers(displacement.x, layout.order(), x);
    fillPowers(displacement.y, layout.order(), y);
    fillPowers(displacement.z, layout.order(), z);

    for(std::size_t bi = 0; bi < layout.coefficientCount(); ++bi)
    {
        const FmmMultiIndex beta = layout.multiIndex(bi);
        double translated = 0.0;
        for(std::size_t ai = 0; ai < layout.coefficientCount(); ++ai)
        {
            const FmmMultiIndex alpha = layout.multiIndex(ai);
            if(alpha.x < beta.x || alpha.y < beta.y || alpha.z < beta.z)
                continue;
            const FmmMultiIndex difference = {
                alpha.x - beta.x, alpha.y - beta.y, alpha.z - beta.z};
            translated += locals[parent.localOffset + ai] *
                binomial(alpha.x, beta.x) * binomial(alpha.y, beta.y) *
                binomial(alpha.z, beta.z) *
                x[static_cast<std::size_t>(difference.x)] *
                y[static_cast<std::size_t>(difference.y)] *
                z[static_cast<std::size_t>(difference.z)];
        }
        locals[child.localOffset + bi] += translated;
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
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> z;
    for(std::size_t k = leaf.particleBegin; k < leaf.particleEnd; ++k)
    {
        const std::size_t particle = particleOrder[k];
        if(particleTargetMask != nullptr && (*particleTargetMask)[particle] == 0)
            continue;
        const Vector3D displacement = positions[particle] - leaf.center;
        fillPowers(displacement.x, layout.order(), x);
        fillPowers(displacement.y, layout.order(), y);
        fillPowers(displacement.z, layout.order(), z);
        for(std::size_t i = 0; i < layout.coefficientCount(); ++i)
        {
            const FmmMultiIndex alpha = layout.multiIndex(i);
            const double coefficient = locals[leaf.localOffset + i];
            if(positiveKernelPotential != nullptr)
                (*positiveKernelPotential)[particle] += coefficient * monomial(alpha, x, y, z);
            if(alpha.x > 0)
                acceleration[particle].x += static_cast<double>(alpha.x) * coefficient *
                    x[static_cast<std::size_t>(alpha.x - 1)] *
                    y[static_cast<std::size_t>(alpha.y)] *
                    z[static_cast<std::size_t>(alpha.z)];
            if(alpha.y > 0)
                acceleration[particle].y += static_cast<double>(alpha.y) * coefficient *
                    x[static_cast<std::size_t>(alpha.x)] *
                    y[static_cast<std::size_t>(alpha.y - 1)] *
                    z[static_cast<std::size_t>(alpha.z)];
            if(alpha.z > 0)
                acceleration[particle].z += static_cast<double>(alpha.z) * coefficient *
                    x[static_cast<std::size_t>(alpha.x)] *
                    y[static_cast<std::size_t>(alpha.y)] *
                    z[static_cast<std::size_t>(alpha.z - 1)];
        }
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

void FmmKernels::accumulateM2P(
    const Vector3D& displacement,
    const FmmTaylorExpansion& layout,
    const double* sourceCoefficients,
    Vector3D& acceleration,
    double* positiveKernelPotential,
    std::vector<double>& derivativeScratch)
{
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
                               const std::vector<unsigned char>* particleTargetMask,
                               bool useSimd)
{
    if(useSimd) {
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
        std::size_t CoincidentTarget = 0;
        std::size_t CoincidentSource = 0;
        if(!accumulateP2PSimdSoA(targetPositions, ActivePtr, ActiveCount,
                                 Vector3D(0.0, 0.0, 0.0), SrcX, SrcY, SrcZ, SrcM,
                                 SrcId, SourceCount, sameParticleSet,
                                 acceleration, positiveKernelPotential,
                                 evaluatedPairs, CoincidentTarget,
                                 CoincidentSource)) {
            UniversalError eo("FmmKernels::accumulateP2P: coincident source and target positions");
            eo.addEntry("target_index", CoincidentTarget);
            eo.addEntry("source_index", CoincidentSource);
            throw eo;
        }
        return;
    }

    for(std::size_t ti = targetBegin; ti < targetEnd; ++ti)
    {
        const std::size_t target = targetOrder[ti];
        if(particleTargetMask != nullptr && (*particleTargetMask)[target] == 0)
            continue;
        const Vector3D targetPosition = targetPositions[target];
        Vector3D targetAcceleration = acceleration[target];
        double targetPotential = positiveKernelPotential == nullptr ? 0.0 :
            (*positiveKernelPotential)[target];
        for(std::size_t sj = sourceBegin; sj < sourceEnd; ++sj)
        {
            const std::size_t source = sourceOrder[sj];
            if(sameParticleSet && target == source)
                continue;

            const Vector3D delta = targetPosition - sourcePositions[source];
            const double r2 = delta.x * delta.x + delta.y * delta.y + delta.z * delta.z;
            if(r2 == 0.0)
            {
                UniversalError eo("FmmKernels::accumulateP2P: coincident source and target positions");
                eo.addEntry("target_index", target);
                eo.addEntry("source_index", source);
                throw eo;
            }

            const double invR = 1.0 / std::sqrt(r2);
            const double invR3 = invR * invR * invR;
            targetAcceleration -= sourceMasses[source] * delta * invR3;
            if(positiveKernelPotential != nullptr)
                targetPotential += sourceMasses[source] * invR;
            ++evaluatedPairs;
        }
        acceleration[target] = targetAcceleration;
        if(positiveKernelPotential != nullptr)
            (*positiveKernelPotential)[target] = targetPotential;
    }
}
