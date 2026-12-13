#include "conj_grad_solve.hpp"
#include "RadiationMpiFailure.hpp"
#include <array>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <utility>
#ifdef USE_VCL_VECTORIZATION
    #include <vectorclass.h>
#endif // USE_VCL_VECTORIZATION
#include "boost/math/special_functions/pow.hpp"
#include "misc/memory_profile.hpp"
#include "newtonian/three_dimensional/simulation/RuntimeLog.hpp"

using boost::math::pow;

namespace CG
{
    static constexpr bool use_crs_matvec = true;

#ifdef RICH_MPI
    void RequireCGMpiSuccess(
        int const MpiError, char const* const Operation) noexcept
    {
        RadiationMpi::RequireSuccess(
            MpiError, "MG_CG_MPI_FATAL", Operation);
    }
#endif

    namespace
    {

        double BoundedHistoricalRatio(
            long double const numerator,
            long double const denominator)
        {
            if(numerator == 0)
                return 0;
            if(!(denominator > 0))
                return std::numeric_limits<double>::max();
            long double const ratio = numerator / denominator;
            if(!std::isfinite(ratio) ||
               ratio > std::numeric_limits<double>::max())
                return std::numeric_limits<double>::max();
            return static_cast<double>(ratio);
        }

#ifdef RICH_MPI
        void RecordReductionBatch(
            unsigned long long* const collective_calls,
            unsigned long long* const causal_rounds,
            unsigned long long const calls,
            unsigned long long const rounds)
        {
            if(collective_calls != nullptr)
                *collective_calls += calls;
            if(causal_rounds != nullptr)
                *causal_rounds += rounds;
        }
#endif
    }

    char const* PreconditionerKindLabel(PreconditionerKind const kind)
    {
        switch(kind)
        {
        case PreconditionerKind::ScalarJacobi:
            return "scalar_jacobi";
        case PreconditionerKind::CellBlockJacobi:
            return "cell_block_jacobi";
        case PreconditionerKind::CellBlockGaussSeidel:
            return "cell_block_gauss_seidel";
        case PreconditionerKind::RankLocalILU0:
            return "rank_local_ilu0";
        case PreconditionerKind::CellBlockJacobiTwoSweep:
            return "cell_block_jacobi_two_sweep";
        case PreconditionerKind::CellBlockJacobiFourSweep:
            return "cell_block_jacobi_four_sweep";
        case PreconditionerKind::CellBlockJacobiEightSweep:
            return "cell_block_jacobi_eight_sweep";
        }
        return "unknown";
    }

    char const* CellBlockFallbackReasonLabel(
        CellBlockFallbackReason const reason)
    {
        switch(reason)
        {
        case CellBlockFallbackReason::None:
            return "none";
        case CellBlockFallbackReason::NonFiniteEntry:
            return "non_finite_entry";
        case CellBlockFallbackReason::ZeroRowScale:
            return "zero_row_scale";
        case CellBlockFallbackReason::UnsafePivot:
            return "unsafe_pivot";
        case CellBlockFallbackReason::NonFiniteFactor:
            return "non_finite_factor";
        }
        return "unknown";
    }

    char const* HistoricalMGBranchLabel(HistoricalMGBranch const branch)
    {
        switch(branch)
        {
        case HistoricalMGBranch::Continue:
            return "continue";
        case HistoricalMGBranch::LooseMaxima:
            return "historical_loose_maxima";
        case HistoricalMGBranch::NormalTolerance:
            return "historical_normal_tolerance";
        case HistoricalMGBranch::ExtremelySmallError:
            return "historical_extremely_small_error";
        case HistoricalMGBranch::TinyRho:
            return "historical_tiny_rho";
        case HistoricalMGBranch::TinyAlphaOmega:
            return "historical_tiny_alpha_omega";
        case HistoricalMGBranch::RejectNonFinite:
            return "historical_nonfinite";
        case HistoricalMGBranch::RejectEarlyBreakdown:
            return "historical_breakdown_before_iteration_10";
        case HistoricalMGBranch::RejectBreakdownMetrics:
            return "historical_breakdown_maxima";
        }
        return "unknown";
    }

    static HistoricalMGMetrics MeasureHistoricalMGImpl(
        std::vector<double> const& physical_solution,
        std::vector<double> const& previous_physical_solution,
        std::vector<double> const& physical_residual,
        std::vector<double> const& physical_rhs,
        std::vector<double> const& diagonal,
        std::size_t const runtime_group_count,
        double* const reduction_seconds,
        double* const concurrent_sum_values,
        std::size_t const concurrent_sum_count,
        unsigned long long* const collective_calls,
        unsigned long long* const causal_rounds,
        double const convergence_floor_factor = historical_mg_max0_factor)
    {
#ifndef RICH_MPI
        (void)concurrent_sum_values;
        (void)concurrent_sum_count;
        (void)collective_calls;
        (void)causal_rounds;
#endif
        HistoricalMGMetrics result;
        std::size_t const size = physical_solution.size();
        int rank = 0;
#ifdef RICH_MPI
        RequireCGMpiSuccess(MPI_Comm_rank(MPI_COMM_WORLD, &rank),
                            "MPI_Comm_rank(historical MG metrics)");
#endif
        int valid = runtime_group_count > 0 &&
            previous_physical_solution.size() == size &&
            physical_residual.size() == size && physical_rhs.size() == size &&
            diagonal.size() == size ? 1 : 0;
        double maximum_solution = 0;
        if(valid != 0)
            for(std::size_t row = 0; row < size; ++row)
            {
                double const x = physical_solution[row];
                double const old_x = previous_physical_solution[row];
                double const residual = physical_residual[row];
                double const rhs = physical_rhs[row];
                double const row_diagonal = diagonal[row];
                if(!std::isfinite(x) || !std::isfinite(old_x) ||
                   !std::isfinite(residual) || !std::isfinite(rhs) ||
                   !std::isfinite(row_diagonal) || row_diagonal <= 0)
                {
                    valid = 0;
                    continue;
                }
                maximum_solution = std::max(maximum_solution, std::abs(x));
                result.weighted_residual_squared +=
                    residual * residual / row_diagonal;
                result.weighted_rhs_squared += rhs * rhs / row_diagonal;
                if(!std::isfinite(result.weighted_residual_squared) ||
                   !std::isfinite(result.weighted_rhs_squared))
                    valid = 0;
            }

        auto const reduction_start = std::chrono::steady_clock::now();
#ifdef RICH_MPI
        double weighted[2] = {result.weighted_residual_squared,
                              result.weighted_rhs_squared};
        MPI_Request requests[4];
        int request_count = 0;
        RequireCGMpiSuccess(
            MPI_Iallreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN,
                           MPI_COMM_WORLD, &requests[request_count++]),
            "MPI_Iallreduce(historical MG initial validity)");
        RequireCGMpiSuccess(
            MPI_Iallreduce(MPI_IN_PLACE, &maximum_solution, 1,
                           MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD,
                           &requests[request_count++]),
            "MPI_Iallreduce(historical MG maximum solution)");
        RequireCGMpiSuccess(
            MPI_Iallreduce(MPI_IN_PLACE, weighted, 2, MPI_DOUBLE,
                           MPI_SUM, MPI_COMM_WORLD,
                           &requests[request_count++]),
            "MPI_Iallreduce(historical MG weighted norms)");
        if(concurrent_sum_count > 0)
        {
            RequireCGMpiSuccess(
                MPI_Iallreduce(MPI_IN_PLACE, concurrent_sum_values,
                               static_cast<int>(concurrent_sum_count),
                               MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD,
                               &requests[request_count++]),
                "MPI_Iallreduce(historical MG companion sums)");
        }
        RequireCGMpiSuccess(
            MPI_Waitall(request_count, requests, MPI_STATUSES_IGNORE),
            "MPI_Waitall(historical MG initial reductions)");
        RecordReductionBatch(collective_calls, causal_rounds,
                             static_cast<unsigned long long>(request_count),
                             1);
        result.weighted_residual_squared = weighted[0];
        result.weighted_rhs_squared = weighted[1];
#endif
        if(reduction_seconds != nullptr)
            *reduction_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - reduction_start).count();

        double const max0_factor = convergence_floor_factor *
            (runtime_group_count > 1 ? 3.0 : 1.0);
        double const tiny = std::numeric_limits<double>::min() * 100;
        struct DoubleRank
        {
            double value;
            int rank;
        } maxima[2] = {{size > 0 ? 0.0 : -1.0, rank},
                       {size > 0 ? 0.0 : -1.0, rank}};
        std::size_t local_max0 = max_size_t;
        std::size_t local_max1 = max_size_t;
        std::size_t local_negative = max_size_t;
        if(valid != 0)
            for(std::size_t row = 0; row < size; ++row)
            {
                double const max0_denominator =
                    std::abs(physical_solution[row]) + tiny +
                    maximum_solution * max0_factor;
                double const max1_denominator = std::abs(diagonal[row] *
                    (std::abs(physical_solution[row]) + tiny +
                     maximum_solution * max0_factor * 0.5));
                double max0 = std::abs(physical_solution[row] -
                    previous_physical_solution[row]) / max0_denominator;
                double max1 = std::abs(physical_residual[row]) /
                    max1_denominator;
                // Both maxima are auxiliary historical acceptance guards.  A
                // finite state can still form 0/0 here when the double
                // product in max1_denominator underflows.  Re-evaluate only
                // that exceptional path in the wider type and saturate a
                // genuinely huge ratio so it cannot cause acceptance.
                if(!std::isfinite(max0))
                    max0 = BoundedHistoricalRatio(
                        std::abs(static_cast<long double>(
                            physical_solution[row]) -
                            static_cast<long double>(
                                previous_physical_solution[row])),
                        static_cast<long double>(max0_denominator));
                if(!std::isfinite(max1))
                    max1 = BoundedHistoricalRatio(
                        std::abs(static_cast<long double>(
                            physical_residual[row])),
                        std::abs(static_cast<long double>(diagonal[row])) *
                            (std::abs(static_cast<long double>(
                                physical_solution[row])) +
                             static_cast<long double>(tiny) +
                             static_cast<long double>(maximum_solution) *
                                 static_cast<long double>(max0_factor) * 0.5L));
                if(max0 > maxima[0].value || local_max0 == max_size_t)
                {
                    maxima[0].value = max0;
                    local_max0 = row;
                }
                if(max1 > maxima[1].value || local_max1 == max_size_t)
                {
                    maxima[1].value = max1;
                    local_max1 = row;
                }
                if(local_negative == max_size_t &&
                   physical_solution[row] < -maximum_solution * 1e-10)
                    local_negative = row;
            }
        int negative_rank = local_negative == max_size_t ?
            std::numeric_limits<int>::max() : rank;

        auto const maxima_reduction_start = std::chrono::steady_clock::now();
#ifdef RICH_MPI
        MPI_Request maxima_requests[2];
        RequireCGMpiSuccess(
            MPI_Iallreduce(MPI_IN_PLACE, maxima, 2, MPI_DOUBLE_INT,
                           MPI_MAXLOC, MPI_COMM_WORLD, &maxima_requests[0]),
            "MPI_Iallreduce(historical MG maxima)");
        RequireCGMpiSuccess(
            MPI_Iallreduce(MPI_IN_PLACE, &negative_rank, 1, MPI_INT,
                           MPI_MIN, MPI_COMM_WORLD, &maxima_requests[1]),
            "MPI_Iallreduce(historical MG negative rank)");
        RequireCGMpiSuccess(
            MPI_Waitall(2, maxima_requests, MPI_STATUSES_IGNORE),
            "MPI_Waitall(historical MG final reductions)");
        RecordReductionBatch(collective_calls, causal_rounds, 2, 1);
#endif
        if(reduction_seconds != nullptr)
            *reduction_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() -
                maxima_reduction_start).count();

        result.max0 = std::max(0.0, maxima[0].value);
        result.max1 = std::max(0.0, maxima[1].value);
        result.max0_rank = maxima[0].rank;
        result.max1_rank = maxima[1].rank;
        result.negative = negative_rank == std::numeric_limits<int>::max() ?
            0 : 1;
        result.negative_rank = result.negative ? negative_rank : -1;
        if(rank == result.max0_rank)
            result.max0_unknown = local_max0;
        if(rank == result.max1_rank)
            result.max1_unknown = local_max1;
        if(result.negative && rank == negative_rank)
            result.negative_unknown = local_negative;
        result.finite = valid != 0 &&
            std::isfinite(result.weighted_residual_squared) &&
            std::isfinite(result.weighted_rhs_squared) &&
            result.weighted_rhs_squared > 0;
        if(result.finite)
        {
            result.historical_error = result.weighted_residual_squared /
                result.weighted_rhs_squared;
            result.finite = std::isfinite(result.historical_error) &&
                std::isfinite(result.max0) && std::isfinite(result.max1);
        }
        return result;
    }

    HistoricalMGMetrics MeasureHistoricalMG(
        std::vector<double> const& physical_solution,
        std::vector<double> const& previous_physical_solution,
        std::vector<double> const& physical_residual,
        std::vector<double> const& physical_rhs,
        std::vector<double> const& diagonal,
        std::size_t const runtime_group_count,
        double* const reduction_seconds,
        double const convergence_floor_factor)
    {
        return MeasureHistoricalMGImpl(
            physical_solution, previous_physical_solution,
            physical_residual, physical_rhs, diagonal, runtime_group_count,
            reduction_seconds, nullptr, 0, nullptr, nullptr,
            convergence_floor_factor);
    }

    HistoricalMGMetrics MeasureHistoricalMGCounted(std::vector<double> const& PhysicalSolution,
        std::vector<double> const& PreviousPhysicalSolution, std::vector<double> const& PhysicalResidual,
        std::vector<double> const& PhysicalRhs, std::vector<double> const& Diagonal,
        std::size_t const RuntimeGroupCount, double* const ReductionSeconds,
        unsigned long long* const CollectiveCalls, unsigned long long* const CausalRounds,
        double const ConvergenceFloorFactor)
    {
        return MeasureHistoricalMGImpl(PhysicalSolution, PreviousPhysicalSolution, PhysicalResidual, PhysicalRhs,
            Diagonal, RuntimeGroupCount, ReductionSeconds, nullptr, 0, CollectiveCalls,
            CausalRounds, ConvergenceFloorFactor);
    }

    namespace {

    template<bool UseScale, bool ComputeRhs>
    void MeasureHistoricalMGFastPhaseA(std::size_t const Size, double const* __restrict__ const SolPtr,
        double const* __restrict__ const PrevPtr, double const* __restrict__ const RawResPtr,
        double const* __restrict__ const RhsPtr, double const* __restrict__ const DiagPtr,
        double const* __restrict__ const ScalePtr, int& Valid, double& MaximumSolution,
        double& WeightedResidualSquared, double& WeightedRhsSquared)
    {
        for(std::size_t Row = 0; Row < Size; ++Row) {
            double const X = SolPtr[Row];
            double const OldX = PrevPtr[Row];
            double const Residual = UseScale ? ScalePtr[Row] * RawResPtr[Row] : RawResPtr[Row];
            double const RowDiagonal = DiagPtr[Row];
            if(ComputeRhs) {
                double const Rhs = RhsPtr[Row];
                if(!std::isfinite(X) || !std::isfinite(OldX) || !std::isfinite(Residual) ||
                   !std::isfinite(Rhs) || !std::isfinite(RowDiagonal) || RowDiagonal <= 0) {
                    Valid = 0;
                    continue;
                }
                MaximumSolution = std::max(MaximumSolution, std::abs(X));
                WeightedResidualSquared += Residual * Residual / RowDiagonal;
                WeightedRhsSquared += Rhs * Rhs / RowDiagonal;
                if(!std::isfinite(WeightedResidualSquared) || !std::isfinite(WeightedRhsSquared))
                    Valid = 0;
            }
            else {
                if(!std::isfinite(X) || !std::isfinite(OldX) || !std::isfinite(Residual) ||
                   !std::isfinite(RowDiagonal) || RowDiagonal <= 0) {
                    Valid = 0;
                    continue;
                }
                MaximumSolution = std::max(MaximumSolution, std::abs(X));
                WeightedResidualSquared += Residual * Residual / RowDiagonal;
                if(!std::isfinite(WeightedResidualSquared))
                    Valid = 0;
            }
        }
    }

    template<bool UseScale>
    void MeasureHistoricalMGFastPhaseB(std::size_t const Size, double const* __restrict__ const SolPtr,
        double const* __restrict__ const PrevPtr, double const* __restrict__ const RawResPtr,
        double const* __restrict__ const DiagPtr, double const* __restrict__ const ScalePtr,
        double const MaximumSolution, double const Max0Factor, double const Tiny,
        double& Max0Value, double& Max1Value, std::size_t& LocalMax0, std::size_t& LocalMax1,
        std::size_t& LocalNegative)
    {
        for(std::size_t Row = 0; Row < Size; ++Row) {
            double const X = SolPtr[Row];
            double const AbsX = std::abs(X);
            double const Residual = UseScale ? ScalePtr[Row] * RawResPtr[Row] : RawResPtr[Row];
            double const Max0Denominator = AbsX + Tiny + MaximumSolution * Max0Factor;
            double const Max1Denominator = std::abs(DiagPtr[Row] * (AbsX + Tiny + MaximumSolution * Max0Factor * 0.5));
            double Max0 = std::abs(X - PrevPtr[Row]) / Max0Denominator;
            double Max1 = std::abs(Residual) / Max1Denominator;
            if(!std::isfinite(Max0))
                Max0 = BoundedHistoricalRatio(
                    std::abs(static_cast<long double>(X) - static_cast<long double>(PrevPtr[Row])),
                    static_cast<long double>(Max0Denominator));
            if(!std::isfinite(Max1))
                Max1 = BoundedHistoricalRatio(
                    std::abs(static_cast<long double>(Residual)),
                    std::abs(static_cast<long double>(DiagPtr[Row])) *
                        (static_cast<long double>(AbsX) + static_cast<long double>(Tiny) +
                         static_cast<long double>(MaximumSolution) * static_cast<long double>(Max0Factor) * 0.5L));
            if(Max0 > Max0Value || LocalMax0 == max_size_t) {
                Max0Value = Max0;
                LocalMax0 = Row;
            }
            if(Max1 > Max1Value || LocalMax1 == max_size_t) {
                Max1Value = Max1;
                LocalMax1 = Row;
            }
            if(LocalNegative == max_size_t && X < -MaximumSolution * 1e-10)
                LocalNegative = Row;
        }
    }

    } // namespace

    HistoricalMGMetrics MeasureHistoricalMGFast(std::vector<double> const& PhysicalSolution,
        std::vector<double> const& PreviousPhysicalSolution, std::vector<double> const& RawResidual,
        std::vector<double> const& PhysicalRhs, std::vector<double> const& Diagonal,
        std::size_t const RuntimeGroupCount, double* const ReductionSeconds,
        unsigned long long* const CollectiveCalls, unsigned long long* const CausalRounds,
        HistoricalMGFastOptions& Options)
    {
#ifndef RICH_MPI
        (void)CollectiveCalls;
        (void)CausalRounds;
#endif
        Options.PhaseBSkipped = false;
        HistoricalMGMetrics Result;
        std::size_t const Size = PhysicalSolution.size();
        int Rank = 0;
#ifdef RICH_MPI
        RequireCGMpiSuccess(MPI_Comm_rank(MPI_COMM_WORLD, &Rank), "MPI_Comm_rank(historical MG fast metrics)");
#endif
        bool const UseScale = Options.ResidualScale != nullptr;
        int Valid = RuntimeGroupCount > 0 && PreviousPhysicalSolution.size() == Size && RawResidual.size() == Size &&
            PhysicalRhs.size() == Size && Diagonal.size() == Size &&
            (!UseScale || Options.ResidualScale->size() == Size) ? 1 : 0;
        bool const ComputeRhs = !Options.PrecomputedRhsValid;
        double MaximumSolution = 0;
        if(Valid != 0) {
            double const* __restrict__ const SolPtr = PhysicalSolution.data();
            double const* __restrict__ const PrevPtr = PreviousPhysicalSolution.data();
            double const* __restrict__ const RawResPtr = RawResidual.data();
            double const* __restrict__ const RhsPtr = PhysicalRhs.data();
            double const* __restrict__ const DiagPtr = Diagonal.data();
            double const* __restrict__ const ScalePtr = UseScale ? Options.ResidualScale->data() : nullptr;
            if(UseScale) {
                if(ComputeRhs)
                    MeasureHistoricalMGFastPhaseA<true, true>(Size, SolPtr, PrevPtr, RawResPtr, RhsPtr, DiagPtr,
                        ScalePtr, Valid, MaximumSolution, Result.weighted_residual_squared,
                        Result.weighted_rhs_squared);
                else
                    MeasureHistoricalMGFastPhaseA<true, false>(Size, SolPtr, PrevPtr, RawResPtr, RhsPtr, DiagPtr,
                        ScalePtr, Valid, MaximumSolution, Result.weighted_residual_squared,
                        Result.weighted_rhs_squared);
            }
            else {
                if(ComputeRhs)
                    MeasureHistoricalMGFastPhaseA<false, true>(Size, SolPtr, PrevPtr, RawResPtr, RhsPtr, DiagPtr,
                        ScalePtr, Valid, MaximumSolution, Result.weighted_residual_squared,
                        Result.weighted_rhs_squared);
                else
                    MeasureHistoricalMGFastPhaseA<false, false>(Size, SolPtr, PrevPtr, RawResPtr, RhsPtr, DiagPtr,
                        ScalePtr, Valid, MaximumSolution, Result.weighted_residual_squared,
                        Result.weighted_rhs_squared);
            }
        }
        if(!ComputeRhs)
            Result.weighted_rhs_squared = Options.PrecomputedWeightedRhsSquared;

        auto const ReductionStart = std::chrono::steady_clock::now();
#ifdef RICH_MPI
        double Sums[3] = {Result.weighted_residual_squared, 0, 0};
        int SumCount = 1;
        int RhsSlot = -1;
        int CompanionSlot = -1;
        if(ComputeRhs) {
            RhsSlot = SumCount;
            Sums[SumCount++] = Result.weighted_rhs_squared;
        }
        if(Options.CompanionSum != nullptr) {
            CompanionSlot = SumCount;
            Sums[SumCount++] = *Options.CompanionSum;
        }
        double PhaseAMaxima[2] = {MaximumSolution, Valid != 0 ? 0.0 : 1.0};
        MPI_Request PhaseARequests[2];
        RequireCGMpiSuccess(MPI_Iallreduce(MPI_IN_PLACE, PhaseAMaxima, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD,
            &PhaseARequests[0]), "MPI_Iallreduce(historical MG fast phase A maxima)");
        RequireCGMpiSuccess(MPI_Iallreduce(MPI_IN_PLACE, Sums, SumCount, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD,
            &PhaseARequests[1]), "MPI_Iallreduce(historical MG fast phase A sums)");
        RequireCGMpiSuccess(MPI_Waitall(2, PhaseARequests, MPI_STATUSES_IGNORE),
            "MPI_Waitall(historical MG fast phase A)");
        RecordReductionBatch(CollectiveCalls, CausalRounds, 2, 1);
        MaximumSolution = PhaseAMaxima[0];
        Valid = PhaseAMaxima[1] == 0.0 ? 1 : 0;
        Result.weighted_residual_squared = Sums[0];
        if(RhsSlot >= 0)
            Result.weighted_rhs_squared = Sums[RhsSlot];
        if(CompanionSlot >= 0)
            *Options.CompanionSum = Sums[CompanionSlot];
#endif
        if(ReductionSeconds != nullptr)
            *ReductionSeconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - ReductionStart).count();

        Result.finite = Valid != 0 && std::isfinite(Result.weighted_residual_squared) &&
            std::isfinite(Result.weighted_rhs_squared) && Result.weighted_rhs_squared > 0;
        if(Result.finite) {
            Result.historical_error = Result.weighted_residual_squared / Result.weighted_rhs_squared;
            Result.finite = std::isfinite(Result.historical_error);
        }
        bool const CanSkipPhaseB = Options.AllowSkipPhaseB && Result.finite &&
            std::isfinite(Options.SquaredTolerance) && Options.SquaredTolerance > 0 &&
            Result.historical_error >= Options.SquaredTolerance &&
            (Options.ZeroBasedIteration < historical_mg_minimum_breakdown_iteration ||
             Result.historical_error >= historical_mg_loose_error);
        if(CanSkipPhaseB) {
            Options.PhaseBSkipped = true;
            return Result;
        }

        double const Max0Factor = Options.ConvergenceFloorFactor * (RuntimeGroupCount > 1 ? 3.0 : 1.0);
        double const Tiny = std::numeric_limits<double>::min() * 100;
        struct DoubleRank
        {
            double Value;
            int Rank;
        } Maxima[2] = {{Size > 0 ? 0.0 : -1.0, Rank}, {Size > 0 ? 0.0 : -1.0, Rank}};
        std::size_t LocalMax0 = max_size_t;
        std::size_t LocalMax1 = max_size_t;
        std::size_t LocalNegative = max_size_t;
        if(Valid != 0) {
            double const* __restrict__ const SolPtr = PhysicalSolution.data();
            double const* __restrict__ const PrevPtr = PreviousPhysicalSolution.data();
            double const* __restrict__ const RawResPtr = RawResidual.data();
            double const* __restrict__ const DiagPtr = Diagonal.data();
            double const* __restrict__ const ScalePtr = UseScale ? Options.ResidualScale->data() : nullptr;
            if(UseScale)
                MeasureHistoricalMGFastPhaseB<true>(Size, SolPtr, PrevPtr, RawResPtr, DiagPtr, ScalePtr,
                    MaximumSolution, Max0Factor, Tiny, Maxima[0].Value, Maxima[1].Value, LocalMax0, LocalMax1,
                    LocalNegative);
            else
                MeasureHistoricalMGFastPhaseB<false>(Size, SolPtr, PrevPtr, RawResPtr, DiagPtr, ScalePtr,
                    MaximumSolution, Max0Factor, Tiny, Maxima[0].Value, Maxima[1].Value, LocalMax0, LocalMax1,
                    LocalNegative);
        }
        int NegativeRank = LocalNegative == max_size_t ? std::numeric_limits<int>::max() : Rank;

        auto const MaximaReductionStart = std::chrono::steady_clock::now();
#ifdef RICH_MPI
        MPI_Request Requests[2];
        RequireCGMpiSuccess(MPI_Iallreduce(MPI_IN_PLACE, Maxima, 2, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD,
            &Requests[0]), "MPI_Iallreduce(historical MG fast maxima)");
        RequireCGMpiSuccess(MPI_Iallreduce(MPI_IN_PLACE, &NegativeRank, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD,
            &Requests[1]), "MPI_Iallreduce(historical MG fast negative rank)");
        RequireCGMpiSuccess(MPI_Waitall(2, Requests, MPI_STATUSES_IGNORE),
            "MPI_Waitall(historical MG fast final reductions)");
        RecordReductionBatch(CollectiveCalls, CausalRounds, 2, 1);
#endif
        if(ReductionSeconds != nullptr)
            *ReductionSeconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - MaximaReductionStart).count();

        Result.max0 = std::max(0.0, Maxima[0].Value);
        Result.max1 = std::max(0.0, Maxima[1].Value);
        Result.max0_rank = Maxima[0].Rank;
        Result.max1_rank = Maxima[1].Rank;
        Result.negative = NegativeRank == std::numeric_limits<int>::max() ? 0 : 1;
        Result.negative_rank = Result.negative ? NegativeRank : -1;
        if(Rank == Result.max0_rank)
            Result.max0_unknown = LocalMax0;
        if(Rank == Result.max1_rank)
            Result.max1_unknown = LocalMax1;
        if(Result.negative && Rank == NegativeRank)
            Result.negative_unknown = LocalNegative;
        if(Result.finite)
            Result.finite = std::isfinite(Result.historical_error) && std::isfinite(Result.max0) &&
                std::isfinite(Result.max1);
        return Result;
    }

    HistoricalMGDecision ClassifyHistoricalMG(
        HistoricalMGMetrics const& metrics,
        std::size_t const zero_based_iteration,
        double const squared_tolerance,
        HistoricalMGBreakdown const breakdown,
        bool const coefficients_finite)
    {
        HistoricalMGDecision result;
        if(!metrics.finite || !coefficients_finite ||
           !std::isfinite(squared_tolerance) || squared_tolerance <= 0 ||
           breakdown == HistoricalMGBreakdown::NonFinite)
        {
            result.reject = true;
            result.branch = HistoricalMGBranch::RejectNonFinite;
            return result;
        }
        if(breakdown != HistoricalMGBreakdown::None)
        {
            std::size_t const completed_iterations = zero_based_iteration + 1;
            if(completed_iterations <
               historical_mg_minimum_breakdown_iteration)
            {
                result.reject = true;
                result.branch = HistoricalMGBranch::RejectEarlyBreakdown;
                return result;
            }
            if(metrics.max0 >= historical_mg_loose_max0 ||
               metrics.max1 >= historical_mg_loose_max1)
            {
                result.reject = true;
                result.branch = HistoricalMGBranch::RejectBreakdownMetrics;
                return result;
            }
            result.accept = true;
            result.branch = breakdown == HistoricalMGBreakdown::TinyRho ?
                HistoricalMGBranch::TinyRho :
                HistoricalMGBranch::TinyAlphaOmega;
            return result;
        }
        if(zero_based_iteration >=
               historical_mg_minimum_breakdown_iteration &&
           metrics.historical_error < historical_mg_loose_error &&
           metrics.max0 < historical_mg_loose_max0 &&
           metrics.max1 < historical_mg_loose_max1)
        {
            result.accept = true;
            result.branch = HistoricalMGBranch::LooseMaxima;
            return result;
        }
        if(metrics.historical_error < squared_tolerance)
        {
            if(metrics.historical_error < 1e-100)
            {
                result.accept = true;
                result.branch = HistoricalMGBranch::ExtremelySmallError;
                return result;
            }
            if(metrics.max1 < historical_mg_normal_max1 &&
               metrics.max0 < historical_mg_normal_max0 &&
               ((zero_based_iteration > 25 && metrics.max1 < 1e-10) ||
                metrics.negative < 0.5))
            {
                result.accept = true;
                result.branch = HistoricalMGBranch::NormalTolerance;
            }
        }
        return result;
    }

    HistoricalMGDecision ClassifyHistoricalMGCorrectionCandidate(
        HistoricalMGMetrics const& metrics,
        std::size_t const zero_based_iteration,
        double const squared_tolerance)
    {
        HistoricalMGDecision const direct = ClassifyHistoricalMG(
            metrics, zero_based_iteration, squared_tolerance);
        if(direct.accept || direct.reject || metrics.negative == 0)
            return direct;
        HistoricalMGMetrics corrected_candidate_metrics = metrics;
        corrected_candidate_metrics.negative = 0;
        return ClassifyHistoricalMG(
            corrected_candidate_metrics, zero_based_iteration,
            squared_tolerance);
    }

    void CellBlockJacobiPreconditioner::RecordFallback(
        size_t const block,
        size_t const group,
        CellBlockFallbackReason const reason)
    {
        ++fallback_block_count_;
        if(first_fallback_block_ == max_size_t)
        {
            first_fallback_block_ = block;
            first_fallback_group_ = group;
            first_fallback_reason_ = reason;
        }
    }

    bool CellBlockJacobiPreconditioner::Setup(
        mat const& matrix,
        size_t_mat const& columns,
        size_t const block_size,
        PreconditionerKind const kind,
        std::vector<double> const& scalar_inverse_diagonal)
    {
        return SetupImpl(
            &matrix, &columns, nullptr, nullptr, nullptr, nullptr,
            matrix.size(),
            block_size, kind, scalar_inverse_diagonal);
    }

    bool CellBlockJacobiPreconditioner::SetupCSR(
        std::vector<size_t> const& row_offsets,
        std::vector<matrix_index_t> const& columns,
        std::vector<double> const& values,
        size_t const block_size,
        PreconditionerKind const kind,
        std::vector<double> const& scalar_inverse_diagonal)
    {
        size_t const row_count = row_offsets.empty() ? 0 :
            row_offsets.size() - 1;
        return SetupImpl(
            nullptr, nullptr, &row_offsets, &columns, nullptr, &values,
            row_count,
            block_size, kind, scalar_inverse_diagonal);
    }

    bool CellBlockJacobiPreconditioner::SetupCSR(
        std::vector<size_t> const& row_offsets,
        std::vector<std::uint32_t> const& columns,
        std::vector<double> const& values,
        size_t const block_size,
        PreconditionerKind const kind,
        std::vector<double> const& scalar_inverse_diagonal)
    {
        size_t const row_count = row_offsets.empty() ? 0 :
            row_offsets.size() - 1;
        return SetupImpl(
            nullptr, nullptr, &row_offsets, nullptr, &columns, &values,
            row_count,
            block_size, kind, scalar_inverse_diagonal);
    }

    bool CellBlockJacobiPreconditioner::SetupRankLocalILU0(
        std::vector<size_t> const& row_offsets,
        std::vector<matrix_index_t> const& columns,
        std::vector<double> const& values)
    {
        auto const reject = [&]()
        {
            std::vector<double>().swap(ilu0_factors_);
            std::vector<size_t>().swap(ilu0_diagonal_positions_);
            minimum_normalized_pivot_ =
                std::numeric_limits<double>::quiet_NaN();
            return false;
        };
        if(row_offsets.size() != unknown_count_ + 1 || row_offsets.empty() ||
           row_offsets.front() != 0 || row_offsets.back() != columns.size() ||
           columns.size() != values.size())
            return reject();

        ilu0_factors_ = values;
        ilu0_diagonal_positions_.assign(unknown_count_, max_size_t);
        std::vector<size_t> positions(unknown_count_, max_size_t);
        std::vector<size_t> lower_entries;
        double minimum_pivot = std::numeric_limits<double>::infinity();
        double constexpr relative_pivot_threshold =
            64 * std::numeric_limits<double>::epsilon();

        for(size_t row = 0; row < unknown_count_; ++row)
        {
            lower_entries.clear();
            double row_scale = 0;
            for(size_t entry = row_offsets[row];
                entry < row_offsets[row + 1]; ++entry)
            {
                size_t const column = columns[entry];
                if(column >= unknown_count_)
                {
                    ++ignored_remote_coupling_count_;
                    continue;
                }
                if(positions[column] != max_size_t)
                    return reject();
                positions[column] = entry;
                row_scale = std::max(row_scale, std::abs(values[entry]));
                if(column == row)
                    ilu0_diagonal_positions_[row] = entry;
                else if(column < row)
                {
                    lower_entries.push_back(entry);
                    ++local_lower_coupling_count_;
                }
                else
                    ++ignored_local_upper_coupling_count_;
            }
            if(ilu0_diagonal_positions_[row] == max_size_t ||
               !std::isfinite(row_scale) || row_scale == 0)
                return reject();

            std::sort(lower_entries.begin(), lower_entries.end(),
                [&](size_t const left, size_t const right)
                {
                    return columns[left] < columns[right];
                });
            for(size_t const lower_entry : lower_entries)
            {
                size_t const lower_column = columns[lower_entry];
                size_t const lower_diagonal =
                    ilu0_diagonal_positions_[lower_column];
                if(lower_diagonal == max_size_t)
                    return reject();
                double const diagonal = ilu0_factors_[lower_diagonal];
                if(!std::isfinite(diagonal) || diagonal == 0)
                    return reject();
                double const multiplier =
                    ilu0_factors_[lower_entry] / diagonal;
                if(!std::isfinite(multiplier))
                    return reject();
                ilu0_factors_[lower_entry] = multiplier;

                for(size_t upper_entry = row_offsets[lower_column];
                    upper_entry < row_offsets[lower_column + 1];
                    ++upper_entry)
                {
                    size_t const upper_column = columns[upper_entry];
                    if(upper_column <= lower_column ||
                       upper_column >= unknown_count_)
                        continue;
                    size_t const target = positions[upper_column];
                    if(target == max_size_t)
                        continue;
                    double const updated = ilu0_factors_[target] -
                        multiplier * ilu0_factors_[upper_entry];
                    if(!std::isfinite(updated))
                        return reject();
                    ilu0_factors_[target] = updated;
                }
            }

            double const pivot =
                ilu0_factors_[ilu0_diagonal_positions_[row]];
            double const normalized_pivot = std::abs(pivot) / row_scale;
            if(!std::isfinite(normalized_pivot) ||
               normalized_pivot <= relative_pivot_threshold)
                return reject();
            minimum_pivot = std::min(minimum_pivot, normalized_pivot);

            for(size_t entry = row_offsets[row];
                entry < row_offsets[row + 1]; ++entry)
                if(columns[entry] < unknown_count_)
                    positions[columns[entry]] = max_size_t;
        }

        minimum_normalized_pivot_ = unknown_count_ == 0 ?
            std::numeric_limits<double>::quiet_NaN() : minimum_pivot;
        return true;
    }

    bool CellBlockJacobiPreconditioner::SetupImpl(
        mat const* const matrix,
        size_t_mat const* const columns,
        std::vector<size_t> const* const row_offsets,
        std::vector<matrix_index_t> const* const csr_columns,
        std::vector<std::uint32_t> const* const csr_columns32,
        std::vector<double> const* const csr_values,
        size_t const row_count,
        size_t const block_size,
        PreconditionerKind const kind,
        std::vector<double> const& scalar_inverse_diagonal)
    {
        auto const setup_start = std::chrono::steady_clock::now();
        Release();
        kind_ = kind;
        requested_kind_ = kind;
        requested_kind_supported_ = true;
        unknown_count_ = row_count;
        block_size_ = block_size;
        block_count_ = 0;
        factorized_block_count_ = 0;
        fallback_block_count_ = 0;
        first_fallback_block_ = max_size_t;
        first_fallback_group_ = max_size_t;
        first_fallback_reason_ = CellBlockFallbackReason::None;
        minimum_normalized_pivot_ =
            std::numeric_limits<double>::quiet_NaN();
        setup_seconds_ = 0;
        apply_calls_ = 0;
        apply_seconds_ = 0;
        local_lower_coupling_count_ = 0;
        ignored_local_upper_coupling_count_ = 0;
        ignored_remote_coupling_count_ = 0;

        auto const finish = [&](bool const result)
        {
            setup_seconds_ = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - setup_start).count();
            return result;
        };

        bool const row_storage = matrix != nullptr && columns != nullptr &&
            row_offsets == nullptr && csr_columns == nullptr &&
            csr_columns32 == nullptr && csr_values == nullptr;
        bool const csr_storage = matrix == nullptr && columns == nullptr &&
            row_offsets != nullptr &&
            ((csr_columns != nullptr) != (csr_columns32 != nullptr)) &&
            csr_values != nullptr;
        bool storage_valid = row_storage || csr_storage;
        if(row_storage)
            storage_valid = matrix->size() == row_count &&
                columns->size() == row_count;
        if(csr_storage) {
            storage_valid = row_offsets->size() == row_count + 1 &&
                !row_offsets->empty() && row_offsets->front() == 0 &&
                row_offsets->back() == csr_values->size() &&
                (csr_columns != nullptr ? csr_columns->size() :
                 csr_columns32->size()) == csr_values->size();
            for(size_t row = 0; storage_valid && row < row_count; ++row)
                storage_valid = (*row_offsets)[row] <=
                    (*row_offsets)[row + 1];
        }

        if((kind != PreconditionerKind::ScalarJacobi &&
            kind != PreconditionerKind::CellBlockJacobi &&
            kind != PreconditionerKind::CellBlockGaussSeidel &&
            kind != PreconditionerKind::RankLocalILU0 &&
            kind != PreconditionerKind::CellBlockJacobiTwoSweep &&
            kind != PreconditionerKind::CellBlockJacobiFourSweep &&
            kind != PreconditionerKind::CellBlockJacobiEightSweep) ||
           !storage_valid || block_size_ == 0 ||
           row_count != scalar_inverse_diagonal.size() ||
           row_count % block_size_ != 0)
            return finish(false);

        auto const rowEntryCount = [&](size_t const row)
        {
            return row_storage ? (*matrix)[row].size() :
                (*row_offsets)[row + 1] - (*row_offsets)[row];
        };
        auto const columnAt = [&](size_t const row, size_t const entry)
        {
            return row_storage ? (*columns)[row][entry] :
                (csr_columns != nullptr ?
                 (*csr_columns)[(*row_offsets)[row] + entry] :
                 static_cast<size_t>(
                     (*csr_columns32)[(*row_offsets)[row] + entry]));
        };
        auto const valueAt = [&](size_t const row, size_t const entry)
        {
            return row_storage ? (*matrix)[row][entry] :
                (*csr_values)[(*row_offsets)[row] + entry];
        };

        scalar_inverse_diagonal_ = scalar_inverse_diagonal;
        for(double const inverse_diagonal : scalar_inverse_diagonal_)
            if(!std::isfinite(inverse_diagonal) || inverse_diagonal <= 0)
                return finish(false);
        for(size_t row = 0; row < row_count; ++row)
        {
            if(row_storage &&
               (*matrix)[row].size() != (*columns)[row].size())
                return finish(false);
            for(size_t entry = 0; entry < rowEntryCount(row); ++entry)
            {
                double const value = valueAt(row, entry);
                if(!std::isfinite(value))
                    return finish(false);
            }
        }

        block_count_ = unknown_count_ / block_size_;
        apply_scratch_.assign(block_size_, 0);

        if(kind_ == PreconditionerKind::CellBlockGaussSeidel)
        {
            requested_kind_supported_ = !row_storage &&
                csr_columns != nullptr;
            for(size_t row = 0;
                requested_kind_supported_ && row < row_count; ++row)
            {
                size_t const row_block = row / block_size_;
                size_t const row_group = row % block_size_;
                for(size_t entry = 0; entry < rowEntryCount(row); ++entry)
                {
                    size_t const column = columnAt(row, entry);
                    if(column == max_size_t)
                    {
                        requested_kind_supported_ = false;
                        break;
                    }
                    size_t const column_block = column / block_size_;
                    if(column_block == row_block)
                        continue;
                    if(column % block_size_ != row_group)
                    {
                        requested_kind_supported_ = false;
                        break;
                    }
                    if(column >= unknown_count_)
                        ++ignored_remote_coupling_count_;
                    else if(column_block < row_block)
                        ++local_lower_coupling_count_;
                    else
                        ++ignored_local_upper_coupling_count_;
                }
            }
            if(!requested_kind_supported_)
                kind_ = PreconditionerKind::CellBlockJacobi;
        }
        if(kind_ == PreconditionerKind::RankLocalILU0)
        {
            requested_kind_supported_ = !row_storage &&
                csr_columns != nullptr &&
                SetupRankLocalILU0(
                    *row_offsets, *csr_columns, *csr_values);
            if(requested_kind_supported_)
                return finish(true);
            kind_ = PreconditionerKind::CellBlockJacobi;
            local_lower_coupling_count_ = 0;
            ignored_local_upper_coupling_count_ = 0;
            ignored_remote_coupling_count_ = 0;
        }
        if(kind_ == PreconditionerKind::ScalarJacobi)
            return finish(true);

        if(block_count_ > max_size_t / block_size_ ||
           block_count_ * block_size_ > max_size_t / block_size_)
            return finish(false);

        size_t const factor_count =
            block_count_ * block_size_ * block_size_;
        lu_factors_.assign(factor_count, 0);
        inverse_row_scales_.assign(unknown_count_, 0);
        pivots_.assign(unknown_count_, 0);
        factorized_blocks_.assign(block_count_, 0);

        double minimum_pivot = std::numeric_limits<double>::infinity();
        double constexpr relative_pivot_threshold =
            64 * std::numeric_limits<double>::epsilon();

        for(size_t block = 0; block < block_count_; ++block)
        {
            size_t const row_begin = block * block_size_;
            size_t const factor_begin =
                block * block_size_ * block_size_;
            bool valid_block = true;
            CellBlockFallbackReason fallback_reason =
                CellBlockFallbackReason::None;
            size_t fallback_group = max_size_t;

            // Accumulate every same-cell sparse entry.  This intentionally
            // handles duplicate columns rather than relying on slot order.
            for(size_t block_row = 0;
                block_row < block_size_ && valid_block; ++block_row)
            {
                size_t const row = row_begin + block_row;
                for(size_t entry = 0; entry < rowEntryCount(row); ++entry)
                {
                    size_t const column = columnAt(row, entry);
                    if(column == max_size_t || column < row_begin ||
                       column >= row_begin + block_size_)
                        continue;
                    double const value = valueAt(row, entry);
                    size_t const offset = factor_begin +
                        block_row * block_size_ + (column - row_begin);
                    if(!std::isfinite(value) ||
                       !std::isfinite(lu_factors_[offset] + value))
                    {
                        valid_block = false;
                        fallback_reason =
                            CellBlockFallbackReason::NonFiniteEntry;
                        fallback_group = block_row;
                        break;
                    }
                    lu_factors_[offset] += value;
                }
            }

            // Row equilibration is part of the preconditioner only.  Solving
            // (D B) x = D r is algebraically identical to B x = r.
            for(size_t block_row = 0;
                block_row < block_size_ && valid_block; ++block_row)
            {
                double row_scale = 0;
                for(size_t block_column = 0;
                    block_column < block_size_; ++block_column)
                    row_scale = std::max(row_scale, std::abs(
                        lu_factors_[factor_begin +
                            block_row * block_size_ + block_column]));
                if(!std::isfinite(row_scale) || row_scale <= 0)
                {
                    valid_block = false;
                    fallback_reason =
                        CellBlockFallbackReason::ZeroRowScale;
                    fallback_group = block_row;
                    break;
                }
                double const inverse_scale = 1.0 / row_scale;
                inverse_row_scales_[row_begin + block_row] = inverse_scale;
                for(size_t block_column = 0;
                    block_column < block_size_; ++block_column)
                    lu_factors_[factor_begin +
                        block_row * block_size_ + block_column] *=
                            inverse_scale;
            }

            double block_minimum_pivot =
                std::numeric_limits<double>::infinity();
            for(size_t k = 0; k < block_size_ && valid_block; ++k)
            {
                size_t pivot = k;
                double pivot_abs = 0;
                double active_scale = 0;
                for(size_t row = k; row < block_size_; ++row)
                {
                    double const candidate = std::abs(
                        lu_factors_[factor_begin + row * block_size_ + k]);
                    if(candidate > pivot_abs)
                    {
                        pivot = row;
                        pivot_abs = candidate;
                    }
                    for(size_t column = k;
                        column < block_size_; ++column)
                        active_scale = std::max(active_scale, std::abs(
                            lu_factors_[factor_begin +
                                row * block_size_ + column]));
                }
                double const normalized_pivot =
                    active_scale > 0 ? pivot_abs / active_scale : 0;
                if(!std::isfinite(normalized_pivot) ||
                   normalized_pivot <= relative_pivot_threshold)
                {
                    valid_block = false;
                    fallback_reason = CellBlockFallbackReason::UnsafePivot;
                    fallback_group = k;
                    break;
                }
                block_minimum_pivot =
                    std::min(block_minimum_pivot, normalized_pivot);
                pivots_[row_begin + k] = pivot;
                if(pivot != k)
                    for(size_t column = 0;
                        column < block_size_; ++column)
                        std::swap(
                            lu_factors_[factor_begin +
                                k * block_size_ + column],
                            lu_factors_[factor_begin +
                                pivot * block_size_ + column]);

                double const diagonal =
                    lu_factors_[factor_begin + k * block_size_ + k];
                if(!std::isfinite(diagonal))
                {
                    valid_block = false;
                    fallback_reason =
                        CellBlockFallbackReason::NonFiniteFactor;
                    fallback_group = k;
                    break;
                }
                for(size_t row = k + 1;
                    row < block_size_ && valid_block; ++row)
                {
                    size_t const lower_offset =
                        factor_begin + row * block_size_ + k;
                    double const factor =
                        lu_factors_[lower_offset] / diagonal;
                    if(!std::isfinite(factor))
                    {
                        valid_block = false;
                        fallback_reason =
                            CellBlockFallbackReason::NonFiniteFactor;
                        fallback_group = k;
                        break;
                    }
                    lu_factors_[lower_offset] = factor;
                    for(size_t column = k + 1;
                        column < block_size_; ++column)
                    {
                        size_t const offset =
                            factor_begin + row * block_size_ + column;
                        lu_factors_[offset] -= factor *
                            lu_factors_[factor_begin +
                                k * block_size_ + column];
                        if(!std::isfinite(lu_factors_[offset]))
                        {
                            valid_block = false;
                            fallback_reason =
                                CellBlockFallbackReason::NonFiniteFactor;
                            fallback_group = k;
                            break;
                        }
                    }
                }
            }

            if(valid_block)
            {
                factorized_blocks_[block] = 1;
                ++factorized_block_count_;
                minimum_pivot =
                    std::min(minimum_pivot, block_minimum_pivot);
            }
            else
                RecordFallback(block, fallback_group, fallback_reason);
        }

        if(std::isfinite(minimum_pivot))
            minimum_normalized_pivot_ = minimum_pivot;
        return finish(true);
    }

    void CellBlockJacobiPreconditioner::SolveBlock(
        size_t const block,
        std::vector<double>& work) const
    {
        size_t const row_begin = block * block_size_;
        bool const use_factor =
            kind_ != PreconditionerKind::ScalarJacobi &&
            factorized_blocks_[block] != 0;
        if(!use_factor)
        {
            for(size_t row = 0; row < block_size_; ++row)
                work[row] *= scalar_inverse_diagonal_[row_begin + row];
            return;
        }

        size_t const factor_begin = block * block_size_ * block_size_;
        for(size_t row = 0; row < block_size_; ++row)
            work[row] *= inverse_row_scales_[row_begin + row];
        for(size_t k = 0; k < block_size_; ++k)
            if(pivots_[row_begin + k] != k)
                std::swap(work[k], work[pivots_[row_begin + k]]);
        for(size_t row = 0; row < block_size_; ++row)
            for(size_t column = 0; column < row; ++column)
                work[row] -= lu_factors_[factor_begin +
                    row * block_size_ + column] * work[column];
        for(size_t row = block_size_; row-- > 0;)
        {
            for(size_t column = row + 1; column < block_size_; ++column)
                work[row] -= lu_factors_[factor_begin +
                    row * block_size_ + column] * work[column];
            work[row] /= lu_factors_[factor_begin +
                row * block_size_ + row];
        }
    }

    void CellBlockJacobiPreconditioner::Apply(
        std::vector<double> const& input,
        std::vector<double>& output)
    {
        auto const apply_start = std::chrono::steady_clock::now();
        if(input.size() != unknown_count_ ||
           scalar_inverse_diagonal_.size() != unknown_count_ ||
           block_size_ == 0)
            throw UniversalError("Invalid cell-block preconditioner application");

        bool const aliases = &input == &output;
        if(!aliases)
            output.resize(unknown_count_);
        if(apply_scratch_.size() != block_size_)
            throw UniversalError("Missing cell-block preconditioner scratch storage");
        std::vector<double>& work = apply_scratch_;

        for(size_t block = 0; block < block_count_; ++block)
        {
            size_t const row_begin = block * block_size_;
            for(size_t row = 0; row < block_size_; ++row)
                work[row] = input[row_begin + row];
            SolveBlock(block, work);
            for(size_t row = 0; row < block_size_; ++row)
                output[row_begin + row] = work[row];
        }

        ++apply_calls_;
        apply_seconds_ += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - apply_start).count();
    }

    void CellBlockJacobiPreconditioner::ApplyCSRForwardGaussSeidel(
        std::vector<double> const& input,
        std::vector<double>& output,
        std::vector<size_t> const& row_offsets,
        std::vector<matrix_index_t> const& columns,
        std::vector<double> const& values)
    {
        auto const apply_start = std::chrono::steady_clock::now();
        if(kind_ != PreconditionerKind::CellBlockGaussSeidel ||
           !requested_kind_supported_ || input.size() != unknown_count_ ||
           scalar_inverse_diagonal_.size() != unknown_count_ ||
           block_size_ == 0 || row_offsets.size() != unknown_count_ + 1 ||
           row_offsets.empty() || row_offsets.front() != 0 ||
           row_offsets.back() != columns.size() ||
           columns.size() != values.size())
            throw UniversalError(
                "Invalid forward block-Gauss-Seidel application");

        bool const aliases = &input == &output;
        if(!aliases)
            output.resize(unknown_count_);
        if(apply_scratch_.size() != block_size_)
            throw UniversalError(
                "Missing block-Gauss-Seidel scratch storage");
        std::vector<double>& work = apply_scratch_;

        for(size_t block = 0; block < block_count_; ++block)
        {
            size_t const row_begin = block * block_size_;
            for(size_t block_row = 0; block_row < block_size_; ++block_row)
            {
                size_t const row = row_begin + block_row;
                work[block_row] = input[row];
                for(size_t entry = row_offsets[row];
                    entry < row_offsets[row + 1]; ++entry)
                {
                    size_t const column = columns[entry];
                    if(column >= unknown_count_ ||
                       column / block_size_ >= block)
                        continue;
                    work[block_row] -= values[entry] * output[column];
                }
            }
            SolveBlock(block, work);
            for(size_t block_row = 0; block_row < block_size_; ++block_row)
                output[row_begin + block_row] = work[block_row];
        }

        ++apply_calls_;
        apply_seconds_ += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - apply_start).count();
    }

    void CellBlockJacobiPreconditioner::ApplyCSRRankLocalILU0(
        std::vector<double> const& input,
        std::vector<double>& output,
        std::vector<size_t> const& row_offsets,
        std::vector<matrix_index_t> const& columns)
    {
        auto const apply_start = std::chrono::steady_clock::now();
        if(kind_ != PreconditionerKind::RankLocalILU0 ||
           !requested_kind_supported_ || input.size() != unknown_count_ ||
           row_offsets.size() != unknown_count_ + 1 || row_offsets.empty() ||
           row_offsets.front() != 0 || row_offsets.back() != columns.size() ||
           ilu0_factors_.size() != columns.size() ||
           ilu0_diagonal_positions_.size() != unknown_count_)
            throw UniversalError("Invalid rank-local ILU(0) application");

        bool const aliases = &input == &output;
        if(!aliases)
            output.resize(unknown_count_);
        for(size_t row = 0; row < unknown_count_; ++row)
        {
            double value = input[row];
            for(size_t entry = row_offsets[row];
                entry < row_offsets[row + 1]; ++entry)
            {
                size_t const column = columns[entry];
                if(column < row)
                    value -= ilu0_factors_[entry] * output[column];
            }
            output[row] = value;
        }
        for(size_t row = unknown_count_; row-- > 0;)
        {
            double value = output[row];
            for(size_t entry = row_offsets[row];
                entry < row_offsets[row + 1]; ++entry)
            {
                size_t const column = columns[entry];
                if(column > row && column < unknown_count_)
                    value -= ilu0_factors_[entry] * output[column];
            }
            output[row] = value /
                ilu0_factors_[ilu0_diagonal_positions_[row]];
        }

        ++apply_calls_;
        apply_seconds_ += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - apply_start).count();
    }

    void CellBlockJacobiPreconditioner::DowngradeToCellBlockJacobi()
    {
        if(requested_kind_ == PreconditionerKind::CellBlockGaussSeidel)
            kind_ = PreconditionerKind::CellBlockJacobi;
    }

    void ApplyCellBlockJacobiCorrectionSweep(
        CellBlockJacobiPreconditioner& preconditioner,
        std::vector<double> const& input,
        std::vector<double> const& matrix_product,
        std::vector<double>& preconditioned,
        std::vector<double>& residual_work)
    {
        if(!UsesCellBlockNeighborCorrection(preconditioner.Kind()) ||
           input.size() != matrix_product.size() ||
           input.size() != preconditioned.size())
            throw UniversalError(
                "Invalid neighbor-corrected cell-block preconditioner application");

        residual_work.resize(input.size());
        for(size_t i = 0; i < input.size(); ++i)
            residual_work[i] = input[i] - matrix_product[i];
        preconditioner.Apply(residual_work, residual_work);
        for(size_t i = 0; i < input.size(); ++i)
            preconditioned[i] +=
                cell_block_neighbor_correction_damping * residual_work[i];
    }

    void ApplyCellBlockJacobiSecondSweep(
        CellBlockJacobiPreconditioner& preconditioner,
        std::vector<double> const& input,
        std::vector<double> const& first_matrix_product,
        std::vector<double>& first_preconditioned,
        std::vector<double>& residual_work)
    {
        ApplyCellBlockJacobiCorrectionSweep(
            preconditioner, input, first_matrix_product,
            first_preconditioned, residual_work);
    }

    size_t CellBlockJacobiPreconditioner::StorageBytes() const
    {
        return scalar_inverse_diagonal_.capacity() * sizeof(double) +
            lu_factors_.capacity() * sizeof(double) +
            inverse_row_scales_.capacity() * sizeof(double) +
            pivots_.capacity() * sizeof(size_t) +
            factorized_blocks_.capacity() * sizeof(std::uint8_t) +
            apply_scratch_.capacity() * sizeof(double) +
            ilu0_factors_.capacity() * sizeof(double) +
            ilu0_diagonal_positions_.capacity() * sizeof(size_t);
    }

    void CellBlockJacobiPreconditioner::Release()
    {
        std::vector<double>().swap(scalar_inverse_diagonal_);
        std::vector<double>().swap(lu_factors_);
        std::vector<double>().swap(inverse_row_scales_);
        std::vector<size_t>().swap(pivots_);
        std::vector<std::uint8_t>().swap(factorized_blocks_);
        std::vector<double>().swap(apply_scratch_);
        std::vector<double>().swap(ilu0_factors_);
        std::vector<size_t>().swap(ilu0_diagonal_positions_);
        kind_ = PreconditionerKind::ScalarJacobi;
        requested_kind_ = PreconditionerKind::ScalarJacobi;
        requested_kind_supported_ = true;
        local_lower_coupling_count_ = 0;
        ignored_local_upper_coupling_count_ = 0;
        ignored_remote_coupling_count_ = 0;
    }

    static unsigned long long bicgstab_diagnostic_cell_id(
        size_t const unknown_location,
        size_t const slice,
        int const owner_rank,
        int const rank,
        std::vector<ComputationalCell3D> const& cells)
    {
        unsigned long long cell_id = std::numeric_limits<unsigned long long>::max();
        size_t const cell_index = slice > 0 ? unknown_location / slice : max_size_t;
        if(rank == owner_rank && cell_index < cells.size())
            cell_id = static_cast<unsigned long long>(cells[cell_index].ID);
#ifdef RICH_MPI
        RequireCGMpiSuccess(
            MPI_Bcast(&cell_id, 1, MPI_UNSIGNED_LONG_LONG, owner_rank,
                      MPI_COMM_WORLD),
            "MPI_Bcast(BiCGSTAB diagnostic cell)");
#endif
        return cell_id;
    }

    struct GlobalTrueResidualAssessment
    {
        double eta_inf = std::numeric_limits<double>::quiet_NaN();
        size_t representative_unknown = max_size_t;
        int representative_rank = -1;
        double representative_residual =
            std::numeric_limits<double>::quiet_NaN();
        double representative_scale =
            std::numeric_limits<double>::quiet_NaN();
        double maximum_scale = 0;
        double safe_minimum_scale = std::numeric_limits<double>::min();
        size_t maximum_row_nonzeros = 0;
        bool finite = false;
    };

    class LongDoubleAccumulator
    {
    public:
        void Add(long double const value)
        {
            long double const next = sum_ + value;
            if(std::abs(sum_) >= std::abs(value))
                correction_ += (sum_ - next) + value;
            else
                correction_ += (value - next) + sum_;
            sum_ = next;
        }

        long double Value() const { return sum_ + correction_; }

    private:
        long double sum_ = 0;
        long double correction_ = 0;
    };

    static bool compute_global_true_residual(
        std::vector<size_t> const& row_ptr,
        std::vector<size_t> const& column_indices,
        std::vector<double> const& matrix_values,
        std::vector<double> const& solution,
        std::vector<double> const& rhs,
        size_t const local_rows,
        size_t const runtime_group_count,
        std::vector<double>& residual,
        GlobalTrueResidualAssessment& assessment,
        double* const reduction_seconds,
        unsigned long long* const collective_calls,
        unsigned long long* const causal_rounds)
    {
#ifndef RICH_MPI
        (void)collective_calls;
        (void)causal_rounds;
#endif
        bool valid = runtime_group_count > 0 && rhs.size() >= local_rows &&
            row_ptr.size() == local_rows + 1 &&
            column_indices.size() == matrix_values.size();
        residual.assign(local_rows, 0);
        std::vector<double> row_scales(local_rows, 0);
        std::vector<double> maximum_group_scales(runtime_group_count, 0);
        assessment = GlobalTrueResidualAssessment();
        assessment.finite = true;

        for(size_t row = 0; row < local_rows; ++row)
        {
            if(row + 1 >= row_ptr.size() ||
               row_ptr[row] > row_ptr[row + 1] ||
               row_ptr[row + 1] > matrix_values.size())
            {
                valid = false;
                assessment.finite = false;
                continue;
            }
            LongDoubleAccumulator row_residual;
            LongDoubleAccumulator row_scale;
            row_residual.Add(static_cast<long double>(rhs[row]));
            row_scale.Add(std::abs(static_cast<long double>(rhs[row])));
            size_t row_nonzeros = 0;
            auto const accumulate_entry = [&](double const value,
                                               size_t const column)
            {
                if(column >= solution.size())
                {
                    valid = false;
                    assessment.finite = false;
                    return;
                }
                double const x = solution[column];
                if(!std::isfinite(value) || !std::isfinite(x))
                    assessment.finite = false;
                row_residual.Add(-static_cast<long double>(value) *
                                 static_cast<long double>(x));
                row_scale.Add(std::abs(static_cast<long double>(value)) *
                              std::abs(static_cast<long double>(x)));
                ++row_nonzeros;
            };
            for(size_t entry = row_ptr[row];
                entry < row_ptr[row + 1]; ++entry)
                accumulate_entry(
                    matrix_values[entry], column_indices[entry]);
            long double const residual_value = row_residual.Value();
            long double const scale_value = row_scale.Value();
            residual[row] = static_cast<double>(residual_value);
            row_scales[row] = static_cast<double>(scale_value);
            bool const row_finite = std::isfinite(residual[row]) &&
                std::isfinite(row_scales[row]) && row_scales[row] >= 0;
            assessment.finite = assessment.finite && row_finite;
            if(row_finite)
                maximum_group_scales[row % runtime_group_count] = std::max(
                    maximum_group_scales[row % runtime_group_count],
                    row_scales[row]);
            assessment.maximum_row_nonzeros = std::max(
                assessment.maximum_row_nonzeros, row_nonzeros);
        }

        int globally_valid = valid ? 1 : 0;
        int globally_finite = assessment.finite ? 1 : 0;
        unsigned long long maximum_row_nonzeros =
            static_cast<unsigned long long>(assessment.maximum_row_nonzeros);
        unsigned long long global_rows =
            static_cast<unsigned long long>(local_rows);
        auto const reduction_start = std::chrono::steady_clock::now();
#ifdef RICH_MPI
        int validity[2] = {globally_valid, globally_finite};
        MPI_Request requests[4];
        RequireCGMpiSuccess(
            MPI_Iallreduce(MPI_IN_PLACE, validity, 2, MPI_INT, MPI_MIN,
                           MPI_COMM_WORLD, &requests[0]),
            "MPI_Iallreduce(true residual validity)");
        RequireCGMpiSuccess(
            MPI_Iallreduce(MPI_IN_PLACE, &maximum_row_nonzeros, 1,
                           MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                           MPI_COMM_WORLD, &requests[1]),
            "MPI_Iallreduce(true residual row nonzeros)");
        RequireCGMpiSuccess(
            MPI_Iallreduce(MPI_IN_PLACE, &global_rows, 1,
                           MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                           MPI_COMM_WORLD, &requests[2]),
            "MPI_Iallreduce(true residual rows)");
        RequireCGMpiSuccess(
            MPI_Iallreduce(MPI_IN_PLACE, maximum_group_scales.data(),
                           static_cast<int>(
                               maximum_group_scales.size()),
                           MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD,
                           &requests[3]),
            "MPI_Iallreduce(true residual group scales)");
        RequireCGMpiSuccess(
            MPI_Waitall(4, requests, MPI_STATUSES_IGNORE),
            "MPI_Waitall(true residual initial reductions)");
        globally_valid = validity[0];
        globally_finite = validity[1];
        RecordReductionBatch(
            collective_calls, causal_rounds, 4, 1);
#endif
        assessment.maximum_row_nonzeros =
            static_cast<size_t>(maximum_row_nonzeros);

        int rank = 0;
#ifdef RICH_MPI
        RequireCGMpiSuccess(
            MPI_Comm_rank(MPI_COMM_WORLD, &rank),
            "MPI_Comm_rank(true residual assessment)");
#endif
        struct DoubleRank
        {
            double value;
            int rank;
        } maximum_eta = {local_rows > 0 ? 0.0 : -1.0, rank};
        assessment.representative_unknown = max_size_t;
        for(size_t row = 0; row < local_rows; ++row)
        {
            if(!std::isfinite(residual[row]) ||
               !std::isfinite(row_scales[row]))
                continue;
            double const maximum_scale =
                maximum_group_scales[row % runtime_group_count];
            double const safe_minimum_scale = std::max(
                std::numeric_limits<double>::min(),
                32 * std::numeric_limits<double>::epsilon() *
                    maximum_scale);
            double const row_eta = std::abs(residual[row]) /
                std::max(row_scales[row], safe_minimum_scale);
            if(row_eta > maximum_eta.value ||
               assessment.representative_unknown == max_size_t)
            {
                maximum_eta.value = row_eta;
                assessment.representative_unknown = row;
                assessment.representative_residual = residual[row];
                assessment.representative_scale = row_scales[row];
                assessment.maximum_scale = maximum_scale;
                assessment.safe_minimum_scale = safe_minimum_scale;
            }
        }
#ifdef RICH_MPI
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, &maximum_eta, 1, MPI_DOUBLE_INT,
                          MPI_MAXLOC, MPI_COMM_WORLD),
            "MPI_Allreduce(true residual representative)");
        RecordReductionBatch(collective_calls, causal_rounds, 1, 1);
#endif
        assessment.eta_inf = global_rows == 0 ? 0.0 :
            std::max(0.0, maximum_eta.value);
        assessment.representative_rank = global_rows == 0 ? -1 :
            maximum_eta.rank;
        if(global_rows > 0)
        {
            unsigned long long representative_unknown =
                rank == maximum_eta.rank ?
                static_cast<unsigned long long>(
                    assessment.representative_unknown) :
                static_cast<unsigned long long>(max_size_t);
            double representative_values[4] = {
                assessment.representative_residual,
                assessment.representative_scale,
                assessment.maximum_scale,
                assessment.safe_minimum_scale};
#ifdef RICH_MPI
            MPI_Request requests[2];
            RequireCGMpiSuccess(
                MPI_Ibcast(&representative_unknown, 1,
                           MPI_UNSIGNED_LONG_LONG, maximum_eta.rank,
                           MPI_COMM_WORLD, &requests[0]),
                "MPI_Ibcast(true residual representative unknown)");
            RequireCGMpiSuccess(
                MPI_Ibcast(representative_values, 4, MPI_DOUBLE,
                           maximum_eta.rank, MPI_COMM_WORLD,
                           &requests[1]),
                "MPI_Ibcast(true residual representative values)");
            RequireCGMpiSuccess(
                MPI_Waitall(2, requests, MPI_STATUSES_IGNORE),
                "MPI_Waitall(true residual representative)");
            RecordReductionBatch(
                collective_calls, causal_rounds, 2, 1);
#endif
            assessment.representative_unknown =
                static_cast<size_t>(representative_unknown);
            assessment.representative_residual = representative_values[0];
            assessment.representative_scale = representative_values[1];
            assessment.maximum_scale = representative_values[2];
            assessment.safe_minimum_scale = representative_values[3];
        }
        assessment.finite = globally_finite != 0 &&
            std::isfinite(assessment.eta_inf);
        if(reduction_seconds != nullptr)
            *reduction_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - reduction_start).count();
        return globally_valid != 0;
    }

    static void print_bicgstab_convergence(
        char const* const outcome,
        size_t const slice,
        size_t const max_loc0,
        size_t const max_loc1,
        int const rank,
        size_t const iterations,
        double const error,
        double const max0,
        double const max1,
        double const negative_value,
        int const max0_rank,
        int const max1_rank,
        std::vector<ComputationalCell3D> const& cells)
    {
        unsigned long long const missing_id =
            std::numeric_limits<unsigned long long>::max();
        unsigned long long const max0_cell_id = bicgstab_diagnostic_cell_id(
            max_loc0, slice, max0_rank, rank, cells);
        unsigned long long const max1_cell_id = bicgstab_diagnostic_cell_id(
            max_loc1, slice, max1_rank, rank, cells);
        if(rank != 0)
            return;

        std::clog << "MG_BICGSTAB_CONVERGENCE outcome=" << outcome
                  << " iterations=" << iterations
                  << " error=" << error
                  << " max0=" << max0
                  << " max1=" << max1
                  << " negative=" << negative_value
                  << " max0_rank=" << max0_rank
                  << " max1_rank=" << max1_rank
                  << " max0_cell_id=";
        if(max0_cell_id == missing_id)
            std::clog << "none";
        else
            std::clog << max0_cell_id;
        std::clog << " max1_cell_id=";
        if(max1_cell_id == missing_id)
            std::clog << "none";
        else
            std::clog << max1_cell_id;
        std::clog << std::endl;
    }

    static unsigned long long bicgstab_diagnostic_group(
        size_t const unknown_location,
        size_t const slice,
        int const owner_rank,
        int const rank)
    {
        unsigned long long group = std::numeric_limits<unsigned long long>::max();
        if(owner_rank < 0)
            return group;
        if(rank == owner_rank && unknown_location != max_size_t && slice > 0)
            group = static_cast<unsigned long long>(unknown_location % slice);
#ifdef RICH_MPI
        RequireCGMpiSuccess(
            MPI_Bcast(&group, 1, MPI_UNSIGNED_LONG_LONG, owner_rank,
                      MPI_COMM_WORLD),
            "MPI_Bcast(BiCGSTAB diagnostic group)");
#endif
        return group;
    }

    static void print_historical_bicgstab_convergence(
        char const* const outcome,
        char const* const reason,
        size_t const slice,
        int const rank,
        size_t const iterations,
        HistoricalMGMetrics const& metrics,
        GlobalTrueResidualAssessment const& diagnostic,
        size_t const last_true_eta_iteration,
        double const pre_correction_eta_inf,
        std::vector<ComputationalCell3D> const& cells)
    {
        unsigned long long const missing =
            std::numeric_limits<unsigned long long>::max();
        unsigned long long const max0_cell_id = bicgstab_diagnostic_cell_id(
            metrics.max0_unknown, slice, metrics.max0_rank, rank, cells);
        unsigned long long const max1_cell_id = bicgstab_diagnostic_cell_id(
            metrics.max1_unknown, slice, metrics.max1_rank, rank, cells);
        unsigned long long const negative_cell_id = metrics.negative ?
            bicgstab_diagnostic_cell_id(metrics.negative_unknown, slice,
                metrics.negative_rank, rank, cells) : missing;
        unsigned long long const eta_cell_id =
            diagnostic.representative_rank >= 0 ?
            bicgstab_diagnostic_cell_id(diagnostic.representative_unknown,
                slice, diagnostic.representative_rank, rank, cells) :
            missing;
        unsigned long long const max0_group = bicgstab_diagnostic_group(
            metrics.max0_unknown, slice, metrics.max0_rank, rank);
        unsigned long long const max1_group = bicgstab_diagnostic_group(
            metrics.max1_unknown, slice, metrics.max1_rank, rank);
        unsigned long long const negative_group = metrics.negative ?
            bicgstab_diagnostic_group(metrics.negative_unknown, slice,
                metrics.negative_rank, rank) : missing;
        unsigned long long const eta_group =
            diagnostic.representative_rank >= 0 ?
            bicgstab_diagnostic_group(diagnostic.representative_unknown,
                slice, diagnostic.representative_rank, rank) : missing;
        if(rank != 0)
            return;
        size_t const eta_age = iterations >= last_true_eta_iteration ?
            iterations - last_true_eta_iteration : 0;
        std::clog << "MG_BICGSTAB_CONVERGENCE scope=global"
                  << " outcome=" << outcome
                  << " reason=" << reason
                  << " iterations=" << iterations
                  << " error=" << metrics.historical_error
                  << " weighted_residual_squared="
                  << metrics.weighted_residual_squared
                  << " weighted_rhs_squared="
                  << metrics.weighted_rhs_squared
                  << " max0=" << metrics.max0
                  << " max1=" << metrics.max1
                  << " negative=" << metrics.negative
                  << " max0_rank=" << metrics.max0_rank
                  << " max1_rank=" << metrics.max1_rank
                  << " negative_rank=" << metrics.negative_rank
                  << " max0_cell_id=";
        if(max0_cell_id == missing)
            std::clog << "none";
        else
            std::clog << max0_cell_id;
        std::clog << " max0_group=";
        if(max0_group == missing)
            std::clog << "none";
        else
            std::clog << max0_group;
        std::clog << " max1_cell_id=";
        if(max1_cell_id == missing)
            std::clog << "none";
        else
            std::clog << max1_cell_id;
        std::clog << " max1_group=";
        if(max1_group == missing)
            std::clog << "none";
        else
            std::clog << max1_group;
        std::clog << " negative_cell_id=";
        if(negative_cell_id == missing)
            std::clog << "none";
        else
            std::clog << negative_cell_id;
        std::clog << " negative_group=";
        if(negative_group == missing)
            std::clog << "none";
        else
            std::clog << negative_group;
        std::clog << " last_true_eta_inf=" << diagnostic.eta_inf
                  << " last_true_eta_iteration=" << last_true_eta_iteration
                  << " last_true_eta_age=" << eta_age
                  << " true_residual_rank="
                  << diagnostic.representative_rank
                  << " true_residual_cell_id=";
        if(eta_cell_id == missing)
            std::clog << "none";
        else
            std::clog << eta_cell_id;
        std::clog << " true_residual_group=";
        if(eta_group == missing)
            std::clog << "none";
        else
            std::clog << eta_group;
        std::clog << " true_residual="
                  << diagnostic.representative_residual
                  << " true_scale=" << diagnostic.representative_scale
                  << " maximum_scale=" << diagnostic.maximum_scale
                  << " safe_minimum_scale="
                  << diagnostic.safe_minimum_scale
                  << " max_global_row_nnz="
                  << diagnostic.maximum_row_nonzeros
                  << " pre_correction_eta_inf="
                  << pre_correction_eta_inf
                  << " final_eta_inf=not_evaluated"
                  << " eta_inf_role=diagnostic_only" << std::endl;
    }

    struct GlobalHistoricalCorrectionCandidate
    {
        HistoricalMGCorrectionAssessment assessment;
        std::vector<double> corrected_solution;
        std::vector<double> capped_corrected_solution;
        double pre_negative_extent = 0;
        double pre_positive_extent = 0;
        double post_positive_extent = 0;
        double absolute_residual_extent = 0;
        std::uint64_t pre_correction_negative_group_count = 0;
        std::uint64_t introduced_negative_group_count = 0;
        double introduced_negative_extent = 0;
        std::uint64_t amplified_negative_group_count = 0;
        double amplified_negative_extent = 0;
        HistoricalMGResidualCorrectionDiagnostics correction_diagnostics;
        HistoricalMGCorrectedNegativity corrected_negativity;
        HistoricalMGPositiveFloorAssessment positive_floor;
        HistoricalMGCorrectionSpectralFailure spectral_failure;
    };

    enum class HistoricalMGBreakdownResolution
    {
        Converged,
        Restart,
        Rejected
    };

    static bool build_historical_final_correction(
        size_t const slice,
        size_t const iterations,
        GlobalTrueResidualAssessment const& diagnostic,
        size_t const last_true_eta_iteration,
        std::vector<double> const& true_residual,
        std::vector<double> const& sub_x,
        Tessellation3D const& tess,
        size_t const local_rows,
        double const lengthscale,
        std::vector<ComputationalCell3D> const& cells,
        GlobalHistoricalCorrectionCandidate& candidate)
    {
        bool locally_valid = diagnostic.finite &&
            last_true_eta_iteration == iterations &&
            slice > 0 && local_rows % slice == 0 &&
            cells.size() >= local_rows / slice &&
            true_residual.size() == local_rows && sub_x.size() == local_rows;
        for(size_t row = 0; locally_valid && row < local_rows; ++row)
        {
            double const volume = tess.GetVolume(row / slice) *
                pow<3>(lengthscale);
            locally_valid = std::isfinite(volume) && volume > 0 &&
                std::isfinite(sub_x[row]) &&
                std::isfinite(true_residual[row]) &&
                std::isfinite(sub_x[row] + true_residual[row] / volume);
        }
        int globally_valid = locally_valid ? 1 : 0;
#ifdef RICH_MPI
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, &globally_valid, 1, MPI_INT,
                          MPI_MIN, MPI_COMM_WORLD),
            "MPI_Allreduce(final correction validity)");
#endif
        if(globally_valid == 0)
            return false;

        candidate = GlobalHistoricalCorrectionCandidate{};
        ResetHistoricalMGResidualCorrectionDiagnostics(
            candidate.correction_diagnostics, slice, local_rows);
        candidate.corrected_solution.resize(local_rows);
        std::vector<double> correction_volume(local_rows, 0);
        for(size_t cell = 0; cell < local_rows / slice; ++cell) {
            double const volume = tess.GetVolume(cell) * pow<3>(lengthscale);
            for(size_t group = 0; group < slice; ++group) {
                size_t const row = cell * slice + group;
                correction_volume[row] = volume;
                double const before_extent = sub_x[row] * volume;
                double const unscaled_after_extent =
                    before_extent + true_residual[row];
                HistoricalMGResidualCorrectionLimit const limit =
                    DetermineHistoricalMGResidualCorrectionLimit(
                        before_extent, unscaled_after_extent,
                        cells[cell].ID, group);
                RecordHistoricalMGResidualCorrectionLimit(
                    limit, candidate.correction_diagnostics);
                candidate.correction_diagnostics.correction_scale[row] =
                    limit.Scale;
                candidate.correction_diagnostics.pre_correction_solution[row] =
                    sub_x[row];
                candidate.corrected_solution[row] = sub_x[row] +
                    limit.Scale * true_residual[row] / volume;
            }
        }
#ifdef RICH_MPI
        CollectHistoricalMGResidualCorrectionLimitingDiagnostic(
            candidate.correction_diagnostics);
#endif
        std::vector<std::size_t> cell_ids(local_rows / slice, max_size_t);
        for(size_t cell = 0; cell < cell_ids.size(); ++cell)
            cell_ids[cell] = cells[cell].ID;
        candidate.corrected_negativity =
            AssessHistoricalMGCorrectedNegativity(
                sub_x, candidate.corrected_solution,
                candidate.correction_diagnostics.correction_scale, slice,
                cell_ids, 0, true);
        if(!candidate.corrected_negativity.Finite)
            return false;
        if(!candidate.correction_diagnostics.finite)
            return false;

        double correction_diagnostics[7] = {0, 0, 0, 0, 0, 0, 0};
        std::uint64_t correction_counts[4] = {0, 0, 0, 0};
        for(size_t row = 0; row < local_rows; ++row)
        {
            double const volume = tess.GetVolume(row / slice) *
                pow<3>(lengthscale);
            if(sub_x[row] < 0) {
                ++correction_counts[1];
                correction_diagnostics[0] -= volume * sub_x[row];
            }
            else
                correction_diagnostics[1] += volume * sub_x[row];
            if(candidate.corrected_solution[row] < 0) {
                ++correction_counts[0];
                correction_diagnostics[2] -=
                    volume * candidate.corrected_solution[row];
                if(sub_x[row] >= 0) {
                    ++correction_counts[2];
                    correction_diagnostics[5] -=
                        volume * candidate.corrected_solution[row];
                }
                else if(candidate.corrected_solution[row] < sub_x[row]) {
                    ++correction_counts[3];
                    correction_diagnostics[6] += volume *
                        (sub_x[row] - candidate.corrected_solution[row]);
                }
            }
            else
                correction_diagnostics[3] +=
                    volume * candidate.corrected_solution[row];
            correction_diagnostics[4] += std::abs(true_residual[row]);
        }
#ifdef RICH_MPI
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, correction_diagnostics, 7,
                          MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD),
            "MPI_Allreduce(final correction diagnostics)");
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, correction_counts, 4, MPI_UINT64_T,
                          MPI_SUM, MPI_COMM_WORLD),
            "MPI_Allreduce(final correction counts)");
#endif
        if(!CollectHistoricalMGCorrectedNegativityGlobalExtents(
               candidate.corrected_negativity, correction_diagnostics[2],
               correction_diagnostics[3], false))
            return false;
        candidate.capped_corrected_solution = candidate.corrected_solution;
        candidate.positive_floor = AssessAndApplyHistoricalMGPositiveFloor(
            sub_x, candidate.corrected_solution,
            candidate.correction_diagnostics.correction_scale,
            correction_volume, slice, cell_ids, 0, 0, true);
        RecordHistoricalMGPositiveFloor(
            candidate.positive_floor, candidate.correction_diagnostics);
        candidate.spectral_failure = HistoricalMGPositiveFloorFailure(
            candidate.positive_floor, candidate.corrected_negativity);
        candidate.assessment.finite = true;
        candidate.assessment.negative_group_count = correction_counts[0];
        candidate.assessment.negative_extent = correction_diagnostics[2];
        candidate.pre_negative_extent = correction_diagnostics[0];
        candidate.pre_positive_extent = correction_diagnostics[1];
        candidate.post_positive_extent = correction_diagnostics[3];
        candidate.absolute_residual_extent = correction_diagnostics[4];
        candidate.pre_correction_negative_group_count = correction_counts[1];
        candidate.introduced_negative_group_count = correction_counts[2];
        candidate.introduced_negative_extent = correction_diagnostics[5];
        candidate.amplified_negative_group_count = correction_counts[3];
        candidate.amplified_negative_extent = correction_diagnostics[6];
        return true;
    }
    static void commit_historical_final_correction(
        size_t const slice,
        int const rank,
        size_t const iterations,
        HistoricalMGBranch const branch,
        HistoricalMGMetrics const& metrics,
        GlobalTrueResidualAssessment const& diagnostic,
        size_t const last_true_eta_iteration,
        GlobalHistoricalCorrectionCandidate&& candidate,
        std::vector<double>& sub_x_solution,
        std::vector<ComputationalCell3D> const& cells,
        int& total_iters)
    {
        sub_x_solution = std::move(candidate.corrected_solution);
        total_iters = static_cast<int>(std::min<size_t>(
            iterations, static_cast<size_t>(std::numeric_limits<int>::max())));
        print_historical_bicgstab_convergence(
            "converged", HistoricalMGBranchLabel(branch), slice, rank,
            iterations, metrics, diagnostic, last_true_eta_iteration,
            diagnostic.eta_inf, cells);
        if(rank == 0 && candidate.assessment.negative_extent > 0 &&
           !candidate.positive_floor.Applied) {
            std::clog << "MG_HISTORICAL_FINAL_CORRECTION"
                      << " pre_negative_extent="
                      << candidate.pre_negative_extent
                      << " pre_positive_extent="
                      << candidate.pre_positive_extent
                      << " post_negative_extent="
                      << candidate.assessment.negative_extent
                      << " post_positive_extent="
                      << candidate.post_positive_extent
                      << " absolute_residual_extent="
                      << candidate.absolute_residual_extent
                      << " pre_correction_negative_groups="
                      << candidate.pre_correction_negative_group_count
                      << " residual_correction_introduced_negative="
                      << (candidate.introduced_negative_group_count > 0 ? 1 : 0)
                      << " introduced_negative_groups="
                      << candidate.introduced_negative_group_count
                      << " introduced_negative_extent="
                      << candidate.introduced_negative_extent
                      << " residual_correction_amplified_negative="
                      << (candidate.amplified_negative_group_count > 0 ? 1 : 0)
                      << " amplified_negative_groups="
                      << candidate.amplified_negative_group_count
                      << " amplified_negative_extent="
                      << candidate.amplified_negative_extent << std::endl;
            std::clog << "Negative raw radiation candidate energy "
                      << candidate.assessment.negative_extent << std::endl;
        }
    }

    // Matrix times vector
    void mat_times_vec(const mat &sub_A_values, const size_t_mat &sub_A_indices, const std::vector<double> &v, 
        std::vector<double> &result)
    {

        // NOTE: when using MPI with > 1 proc, A will be only a sub-matrix (a subset of rows) of the full matrix
        // since we are 1D decomposing the matrix by rows

        size_t const sub_num_rows = sub_A_values.size();
        if(sub_num_rows == 0) return;

        size_t const sub_num_cols = sub_A_values[0].size();
        result.resize(sub_num_rows, 0);
        double dot_prod;
        for (size_t i = 0; i < sub_num_rows; i++) {
            dot_prod = 0;  // rezero the dot_prod buffer. we need this buffer so we can make it private to the thread to avoid race conditions.
            for (size_t j = 0; j < sub_num_cols; j++) {
                if(sub_A_indices[i][j] == max_size_t)
                    break;
                dot_prod += sub_A_values[i][j] * v[sub_A_indices[i][j]]; 
            }
            result[i] = dot_prod;
        }
    }

    void build_crs(const mat &sub_A_values, const size_t_mat &sub_A_indices,
        std::vector<size_t> &row_ptr, std::vector<size_t> &col_idx, std::vector<double> &values)
    {
        size_t const sub_num_rows = sub_A_values.size();
        row_ptr.assign(sub_num_rows + 1, 0);
        col_idx.clear();
        values.clear();
        col_idx.reserve(sub_num_rows);
        values.reserve(sub_num_rows);
        for (size_t i = 0; i < sub_num_rows; ++i) {
            for (size_t j = 0; j < sub_A_values[i].size(); ++j) {
                if (sub_A_indices[i][j] == max_size_t)
                    break;
                col_idx.push_back(sub_A_indices[i][j]);
                values.push_back(sub_A_values[i][j]);
            }
            row_ptr[i + 1] = col_idx.size();
        }
    }

    void mat_times_vec_crs(const std::vector<size_t> &row_ptr, const std::vector<size_t> &col_idx,
        const std::vector<double> &values, const std::vector<double> &v, std::vector<double> &result)
    {
        size_t const sub_num_rows = row_ptr.size() > 0 ? row_ptr.size() - 1 : 0;
        if(sub_num_rows == 0) return;
        result.resize(sub_num_rows, 0);
        const double* __restrict__ val_ptr = values.data();
        const size_t* __restrict__ col_ptr = col_idx.data();
        const double* __restrict__ v_ptr = v.data();
        double* __restrict__ res_ptr = result.data();
        const size_t* __restrict__ rp = row_ptr.data();
        for (size_t i = 0; i < sub_num_rows; ++i) {
            double dot_prod = 0.0;
            for (size_t k = rp[i]; k < rp[i + 1]; ++k)
                dot_prod += val_ptr[k] * v_ptr[col_ptr[k]];
            res_ptr[i] = dot_prod;
        }
    }

    std::vector<double> vector_rescale(std::vector<double> const& a, std::vector<double> const& b)
    {
        size_t const N = a.size(); 
        if(a.size() != b.size())
            throw UniversalError("Sizes do not match in vector_rescale");
        std::vector<double> res(N);
        for(size_t i = 0; i < N; ++i)
            res[i] = a[i] * b[i];
        return res;
    }

    void vector_rescale(std::vector<double> const& a, std::vector<double> const& b,
        std::vector<double> &result)
    {
        size_t const N = a.size(); 
        if(a.size() != b.size())
            throw UniversalError("Sizes do not match in vector_rescale");
        result.resize(N);
        const double* a_ptr = a.data();
        const double* __restrict__ b_ptr = b.data();
        double* res_ptr = result.data();
        for(size_t i = 0; i < N; ++i)
            res_ptr[i] = a_ptr[i] * b_ptr[i];
    }

    // Linear combination of vectors; safe when result aliases u or v
    void vec_lin_combo(double a, const std::vector<double> &u, double b, const std::vector<double> &v, 
        std::vector<double> &result)
    {
        if(u.size() != v.size())
            throw UniversalError("Unequal vector sizes in vec_lin_combo");
        size_t n = u.size();
        result.resize(n);
        for (size_t j = 0; j < n; j++)
            result[j] = a * u[j] + b * v[j];
    }

    static double local_dot_product(
        const std::vector<double> &sub_u,
        const std::vector<double> &sub_v)
    {
        if(sub_u.size() != sub_v.size())
            throw UniversalError("Unequal vector sizes in vec_lin_combo");
        size_t length = sub_u.size();

        double sub_prod = 0;
        size_t length4 = length / 4;
        size_t loop_number = length4 * 4;
        for(size_t i = 0; i < loop_number; i += 4)
        {
#ifdef USE_VCL_VECTORIZATION
            Vec4d _u(sub_u[i], sub_u[i+1], sub_u[i+2], sub_u[i+3]);
            Vec4d _v(sub_v[i], sub_v[i+1], sub_v[i+2], sub_v[i+3]);
            Vec4d _uv = _u * _v;
            sub_prod += ((_uv[0] + _uv[1]) + (_uv[2] + _uv[3]));
#else // USE_VCL_VECTORIZATION
            sub_prod += ((sub_u[i] * sub_v[i] + sub_u[i+1] * sub_v[i+1]) + (sub_u[i+2] * sub_v[i+2] + sub_u[i+3] * sub_v[i+3]));
#endif // USE_VCL_VECTORIZATION
        }
        for(size_t i = loop_number; i < length; i++)
            sub_prod += sub_u[i] * sub_v[i];
        return sub_prod;
    }

    double mpi_dot_product(const std::vector<double> &sub_u, const std::vector<double> &sub_v) // need to pass it the buffer where to keep the result
    {
        double sub_prod = local_dot_product(sub_u, sub_v);
#ifdef RICH_MPI
        // do a reduction over sub_prod to get the total dot product
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, &sub_prod, 1, MPI_DOUBLE, MPI_SUM,
                          MPI_COMM_WORLD),
            "MPI_Allreduce(CG dot product)");
#endif
        return sub_prod;
    }


    // performs a reduction over the sub-vectors which are passed to it... All_Reduce broadcasts the value to all procs
    double mpi_dot_product2(const std::vector<double> &sub_u, const std::vector<double> &sub_v) // need to pass it the buffer where to keep the result
    {
        if(sub_u.size() != sub_v.size())
            throw UniversalError("Unequal vector sizes in vec_lin_combo");
        size_t length = sub_u.size();
        const double* __restrict__ u_ptr = sub_u.data();
        const double* __restrict__ v_ptr = sub_v.data();

        double sub_prod = 0.0;
#if defined(__INTEL_COMPILER) || defined(__INTEL_LLVM_COMPILER) || defined(__GNUC__)
#pragma omp simd reduction(+:sub_prod)
#endif
        for (size_t i = 0; i < length; i++) {
            sub_prod += u_ptr[i] * v_ptr[i];
        }
#ifdef RICH_MPI
        // do a reduction over sub_prod to get the total dot product
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, &sub_prod, 1, MPI_DOUBLE, MPI_SUM,
                          MPI_COMM_WORLD),
            "MPI_Allreduce(CG dot product2)");
#endif
        return sub_prod;
    }
    
    void finalize_conjugate_gradient(size_t slice, size_t max_loc0, size_t max_loc1, int rank, size_t i,
        double error, double max_data_0_val, double max_data_1_val, double max_data_2_val,
        int max_data_0_id, int max_data_1_id, std::vector<double>& sub_x, std::vector<double>& sub_x_solution,
        std::vector<ComputationalCell3D> const& cells, Tessellation3D const& tess, int &total_iters,
        const std::vector<size_t>& A_row_ptr, const std::vector<size_t>& A_col_idx, const std::vector<double>& A_values,
        std::vector<double> const& b, size_t Nlocal, double lengthscale,
        std::vector<double>& sub_a_times_p, std::vector<double>& sub_r)
    {
        print_bicgstab_convergence(
            "finalized", slice, max_loc0, max_loc1, rank, i, error,
            max_data_0_val, max_data_1_val, max_data_2_val,
            max_data_0_id, max_data_1_id, cells);
        max_loc0 /= slice;
        max_loc1 /= slice;
        if (cells.size() > max_loc0 and cells.size() > max_loc1){
            if(rank == 0)
                std::clog << "Converged at iter = " << i <<" error "<<error<<" negative value "<<max_data_2_val<<std::endl;
        }
        total_iters = i;
#ifdef RICH_MPI
        MPI_exchange_data(tess, sub_x, true, slice);
#endif
        mat_times_vec_crs(A_row_ptr, A_col_idx, A_values, sub_x, sub_a_times_p);
        sub_x.resize(Nlocal);
        vec_lin_combo(1.0, b, -1.0, sub_a_times_p, sub_r);
        sub_x_solution.resize(Nlocal);
        double negative_x = 0;
        for(size_t k = 0; k < Nlocal; ++k)
        {
            // std::cout<<"subx["<<k<<"] "<<sub_x[k]<<std::endl;
            // sub_x_solution[k] = sub_x[k];
            double const cell_volume = tess.GetVolume(k / slice) * pow<3>(lengthscale);
            sub_x_solution[k] = sub_x[k] + sub_r[k] / cell_volume;
            if(sub_x_solution[k] < 0)
            {
                negative_x -= cell_volume * sub_x_solution[k];
            }
        }
        if (rank == 0 && negative_x > 0.0)
            std::clog << "Negative raw radiation candidate energy " << negative_x << std::endl;
    }
    
    void build_M(const mat &sub_A_values, const size_t_mat &sub_A_indices, std::vector<double> &M)
    {
        size_t const sub_num_rows = sub_A_values.size();
        if(sub_num_rows == 0) return;
        int rank = 0;

        size_t const sub_num_cols = sub_A_values[0].size();
        M.resize(sub_num_rows);
        for (size_t i = 0; i < sub_num_rows; i++) {
            for (size_t j = 0; j < sub_num_cols; j++) {
                if(sub_A_indices[i][j] == max_size_t)
                    break;
                if(sub_A_indices[i][j] == i)
                {
                    M[i] = 1.0 / sub_A_values[i][j];
                    // M[i] = 1.0;
                    break;
                }
            }
        }
    }

    void build_M_crs(const std::vector<size_t> &row_ptr, const std::vector<size_t> &col_idx,
        const std::vector<double> &values, std::vector<double> &M)
    {
        size_t const sub_num_rows = row_ptr.size() > 0 ? row_ptr.size() - 1 : 0;
        if(sub_num_rows == 0) return;
        M.resize(sub_num_rows);
        for (size_t i = 0; i < sub_num_rows; ++i) {
            for (size_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
                if (col_idx[k] == i) {
                    M[i] = 1.0 / values[k];
                    break;
                }
            }
        }
    }

    static bool abs_compare(double a, double b)
    {
        return (std::abs(a) < std::abs(b));
    }

std::vector<double> conj_grad_solver(const double tolerance, int &total_iters,
        Tessellation3D const& tess, std::vector<ComputationalCell3D> const& cells,
        double const dt, MatrixBuilder const& matrix_builder, double const time, std::vector<double> &sub_x_solution)  //total_iters is to store # of iters in it
    {
        size_t Nlocal = tess.GetPointNo();
        
        // NOTE: when using MPI with > 1 proc, A will be only a sub-matrix (a subset of rows) of the full matrix
        // since we are 1D decomposing the matrix by rows
        // b will be the full vector

        int nprocs = 1, rank = 0;
    #ifdef RICH_MPI
        RequireCGMpiSuccess(
            MPI_Comm_size(MPI_COMM_WORLD, &nprocs),
            "MPI_Comm_size(CG)");
        RequireCGMpiSuccess(
            MPI_Comm_rank(MPI_COMM_WORLD, &rank),
            "MPI_Comm_rank(CG)");
    #endif
        int constexpr max_iter = static_cast<int>(
            historical_mg_maximum_iterations);

        mat A;
        size_t_mat A_indeces;
        std::vector<double> b;
        std::vector<double> sub_x; // this is for the initial guess
        matrix_builder.BuildMatrix(tess, A, A_indeces, cells, dt, b, sub_x, time);
        std::vector<size_t> A_row_ptr, A_col_idx;
        std::vector<double> A_values;
        build_crs(A, A_indeces, A_row_ptr, A_col_idx, A_values);
        std::vector<double> M; // The preconditioner
        if(use_crs_matvec)
            build_M_crs(A_row_ptr, A_col_idx, A_values, M);
        else
            build_M(A, A_indeces, M);
        std::vector<double> r_old, sub_a_times_p;
        std::vector<double> sub_r;
#ifdef RICH_MPI
        MPI_exchange_data(tess, sub_x, true);
#endif
        if(use_crs_matvec)
            mat_times_vec_crs(A_row_ptr, A_col_idx, A_values, sub_x, sub_a_times_p);
        else
            mat_times_vec(A, A_indeces, sub_x, sub_a_times_p);
        // Find maximum value of A, this is used for normalization of the error
        double maxA[2] = {0, 0};
        size_t const Na = A.size();
        for(size_t i = 0; i < Na ; ++i)
        {
            maxA[0] = std::max(maxA[0], std::abs(sub_x[i]));
            maxA[1] = std::max(maxA[1], std::abs(b[i]));
        }       
#ifdef RICH_MPI
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, &maxA, 2, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD),
            "MPI_Allreduce(CG normalization)");
#endif
        vec_lin_combo(1.0, b, -1.0, sub_a_times_p, sub_r);    
        std::vector<double> sub_p(sub_r);
        sub_p.resize(Nlocal);
        sub_x.resize(Nlocal);
        vector_rescale(sub_p, M, sub_p);
        std::vector<double> result2(Nlocal, 0), result3, p(sub_p), old_result2(Nlocal, 0);
        std::vector<double> old_x = sub_x;
        size_t Ntotal = Nlocal;
#ifdef RICH_MPI
        MPI_exchange_data(tess, p, true);
        RequireCGMpiSuccess(
            MPI_Allreduce(&Nlocal, &Ntotal, 1, MPI_UNSIGNED_LONG, MPI_SUM,
                          MPI_COMM_WORLD),
            "MPI_Allreduce(CG row count)");
#endif
        double sub_r_sqrd = mpi_dot_product(sub_r, sub_p);
        double const delta_init = sub_r_sqrd;
        // double sub_r_sqrd_convergence = mpi_dot_product(sub_r, sub_r);
        // if(rank == 0)
        //     std::cout<<"CG init delta "<<delta_init<<std::endl;
        double sub_r_sqrd_old = 0, sub_p_by_ap = 0, alpha = 0, beta = 0;
        bool good_end = false;
        struct
        {
            double val;
            int mpi_id;
        }max_data[3];
        max_data[0].mpi_id = rank;
        max_data[1].mpi_id = rank;
        max_data[2].mpi_id = rank;
        max_data[0].val = 0;
        max_data[1].val = 0;
        max_data[2].val = 0;
        
        size_t max_loc0 = 0, max_loc1 = 0, max_loc2 = 0;
        // Main Conjugate Gradient loop
        // this loop must be serial b/c CG is an iterative method
        for (int i = 0; i < max_iter; i++) {
            // note: make sure matrix is big enough for the number of processors you are using!
            max_data[2].mpi_id = rank;
            max_data[0].mpi_id = rank;
            r_old = sub_r;                 // Store previous residual
            sub_r_sqrd_old = sub_r_sqrd;  // save a recalculation of r_old^2 later

            if(use_crs_matvec)
                mat_times_vec_crs(A_row_ptr, A_col_idx, A_values, p, sub_a_times_p);  //split up with MPI and then finer parallelize with openmp
            else
                mat_times_vec(A, A_indeces, p, sub_a_times_p);

            sub_p_by_ap = mpi_dot_product(sub_p, sub_a_times_p);

            alpha = sub_r_sqrd / (sub_p_by_ap + std::numeric_limits<double>::min() * 100);         

            // Next estimate of solution
            vec_lin_combo(1.0, sub_x, alpha, sub_p, sub_x);
            if(i > 1 && i % 50 == 0)
            {
#ifdef RICH_MPI
                MPI_exchange_data(tess, sub_x, true);
#endif
                if(use_crs_matvec)
                    mat_times_vec_crs(A_row_ptr, A_col_idx, A_values, sub_x, sub_a_times_p);
                else
                    mat_times_vec(A, A_indeces, sub_x, sub_a_times_p);
                sub_x.resize(Nlocal);
                vec_lin_combo(1.0, b, -1.0, sub_a_times_p, sub_r);    
            }
            else
                vec_lin_combo(1.0, sub_r, -alpha, sub_a_times_p, sub_r);

            max_data[0].val = 0;
            max_data[1].val = 0;
            max_data[2].val = 0;
            for(size_t j = 0; j < Nlocal; ++j)
            {
                double const local_scale = std::abs(b[j]);
                if(std::abs(sub_r[j]) > max_data[1].val * (std::abs(A[j][0] * (std::abs(sub_x[j]) + std::numeric_limits<double>::min() * 100 + maxA[0] * 1e-9))))
                {
                    max_data[1].val = std::abs(sub_r[j]) / (std::abs(A[j][0] * (std::abs(sub_x[j]) + std::numeric_limits<double>::min() * 100 + maxA[0] * 1e-9)));
                    max_loc1 = j;
                }
                if(std::abs(sub_x[j] - old_x[j]) > max_data[0].val * (std::abs(sub_x[j]) + std::numeric_limits<double>::min() * 100 + maxA[0] * 1e-9))
                {
                     max_data[0].val = std::abs(sub_x[j] - old_x[j]) / (std::abs(sub_x[j]) + std::numeric_limits<double>::min() * 100 + maxA[0] * 1e-9);
                     max_loc0 = j;
                }
                if(sub_x[j] < 0)
                {
                    max_loc2 = j;
                    max_data[2].val = 1;
                }
            }

#ifdef RICH_MPI
            RequireCGMpiSuccess(
                MPI_Allreduce(MPI_IN_PLACE, max_data, 3, MPI_DOUBLE_INT,
                              MPI_MAXLOC, MPI_COMM_WORLD),
                "MPI_Allreduce(CG convergence maxima)");
#endif
            old_result2 = result2;
            vector_rescale(sub_r, M, result2);
            sub_r_sqrd = mpi_dot_product(sub_r, result2);
            // recall that we can't have a 'break' within an openmp parallel region, so end it here then all threads are merged, and the convergence is checked
            // Convergence test
            if (sub_r_sqrd < delta_init * tolerance//std::sqrt(sub_r_sqrd_convergence / Ntotal) < tolerance * maxA [1]
                && max_data[1].val < 1e-5 && max_data[0].val < 1e-5 && (i > 250 || max_data[2].val < 0.5)) { // norm is just sqrt(dot product so don't need to use a separate norm fnc) // vector norm needs to use a all reduce!
                if(rank == 0)
                    std::clog << "Converged at iter = " << i <<" delta "<<sub_r_sqrd<<" negative value "<<max_data[2].val<<std::endl;
                total_iters = i;
                good_end = true;
#ifdef RICH_MPI
                MPI_exchange_data(tess, sub_x, true);
#endif
                sub_x_solution = sub_x;
                if(use_crs_matvec)
                    mat_times_vec_crs(A_row_ptr, A_col_idx, A_values, sub_x, sub_a_times_p);
                else
                    mat_times_vec(A, A_indeces, sub_x, sub_a_times_p);
                sub_x.resize(Nlocal);
                vec_lin_combo(1.0, b, -1.0, sub_a_times_p, sub_r);
                break;
            }
            old_x = sub_x;
            vec_lin_combo(1.0, result2, -1.0, old_result2, result3);   
            double const  Polak_Ribiere = mpi_dot_product(sub_r, result3);
            beta = std::max(0.0, Polak_Ribiere / sub_r_sqrd_old);       
            
            vec_lin_combo(1.0, result2, beta, sub_p, sub_p);
            p = sub_p;
    #ifdef RICH_MPI
            MPI_exchange_data(tess, p, true);
    #endif
        }
        if(not good_end)
        {
            total_iters = max_iter;
            std::vector<double> volumes = tess.GetAllVolumes();
#ifdef RICH_MPI
			MPI_exchange_data(tess, volumes, true);
#endif
            if(rank == 0)
	      std::clog <<"not good end, delta "<<sub_r_sqrd<<" maxdata2 "<<max_data[2].val<<std::endl;
            if(rank == max_data[0].mpi_id)
            {
                std::vector<size_t> neigh = tess.GetNeighbors(max_loc0);
                double min_volume = std::numeric_limits<double>::max(), max_volume = 0;
                for(size_t k = 0; k < neigh.size(); ++k)
                {
                    if(not tess.IsPointOutsideBox(neigh[k]))
                    {
                        min_volume = std::min(min_volume, volumes[neigh[k]]);
                        max_volume = std::max(max_volume, volumes[neigh[k]]);
                    }
                }
            }
            if(rank == max_data[1].mpi_id)
            {
                std::vector<size_t> neigh = tess.GetNeighbors(max_loc1);
                double min_volume = std::numeric_limits<double>::max(), max_volume = 0;
                for(size_t k = 0; k < neigh.size(); ++k)
                {
                    if(not tess.IsPointOutsideBox(neigh[k]))
                    {
                        min_volume = std::min(min_volume, volumes[neigh[k]]);
                        max_volume = std::max(max_volume, volumes[neigh[k]]);
                    }
                }
            }
	    if(rank == max_data[2].mpi_id)
        std::fill_n(sub_x.begin(), sub_x.size(), -1.0);
	    // throw UniversalError("CG did not converge");
        }
#ifdef RICH_MPI
        MPI_exchange_data(tess, sub_x, true);
#endif
        return sub_x;
    }
    
    std::vector<double> BiCGSTAB(const double tolerance, int &total_iters,
        Tessellation3D const& tess, std::vector<ComputationalCell3D> const& cells,
        double const dt, MatrixBuilder const& matrix_builder, double const time, std::vector<double> &sub_x_solution, bool &good_end)  //total_iters is to store # of iters in it
    {
        BiCGSTABWorkspace workspace;
        return BiCGSTAB(tolerance, total_iters, tess, cells, dt, matrix_builder, time, sub_x_solution, good_end, workspace);
    }

    std::vector<double> &BiCGSTAB(const double tolerance, int &total_iters,
        Tessellation3D const& tess, std::vector<ComputationalCell3D> const& cells,
        double const dt, MatrixBuilder const& matrix_builder, double const time, std::vector<double> &sub_x_solution, bool &good_end, BiCGSTABWorkspace &workspace)  //total_iters is to store # of iters in it
    {
        MEMORY_PROFILE_SCOPE("diffusion BiCGSTAB");
        good_end = false;
        workspace.historical_correction =
            HistoricalMGResidualCorrectionDiagnostics{};
        size_t const slice = matrix_builder.GetUnknownsPerCell();
        if(slice == 0)
            throw UniversalError("Diffusion matrix builder returned zero unknowns per cell");
        size_t const Nlocal = tess.GetPointNo() * slice;
        
        // NOTE: when using MPI with > 1 proc, A will be only a sub-matrix (a subset of rows) of the full matrix
        // since we are 1D decomposing the matrix by rows
        // b will be the full vector

        int nprocs = 1, rank = 0;
    #ifdef RICH_MPI
        RequireCGMpiSuccess(
            MPI_Comm_size(MPI_COMM_WORLD, &nprocs),
            "MPI_Comm_size(global BiCGSTAB)");
        RequireCGMpiSuccess(
            MPI_Comm_rank(MPI_COMM_WORLD, &rank),
            "MPI_Comm_rank(global BiCGSTAB)");
    #endif
        int const max_iter = 10000;

        mat &A = workspace.A;
        size_t_mat &A_indeces = workspace.A_indeces;
        std::vector<double> &b = workspace.b;
        std::vector<double> &sub_x = workspace.sub_x; // this is for the initial guess
        std::vector<size_t> &A_row_ptr = workspace.A_row_ptr;
        std::vector<size_t> &A_col_idx = workspace.A_col_idx;
        std::vector<double> &A_values = workspace.A_values;
        PreconditionerKind const requested_preconditioner_kind =
            matrix_builder.GetPreconditionerKind();
        A.clear();
        A_indeces.clear();
        b.clear();
        sub_x.clear();
        char const* const trace_value =
            std::getenv("RICH_INDIVIDUAL_PERF_TRACE");
        bool const trace_matrix_build = RuntimeLogDetailed() ||
            (trace_value != nullptr &&
            trace_value[0] != '\0' &&
            std::strcmp(trace_value, "0") != 0 &&
            std::strcmp(trace_value, "false") != 0 &&
            std::strcmp(trace_value, "off") != 0 &&
            std::strcmp(trace_value, "no") != 0);
        auto const matrix_build_start = std::chrono::steady_clock::now();
        {
            MEMORY_PROFILE_SCOPE("diffusion matrix build");
            matrix_builder.BuildMatrix(
                tess, A, A_indeces, cells, dt, b, sub_x, time);
        }
        // Collective: an uncertified matrix is rejected before any
        // preconditioner divides by its diagonal.
        if(matrix_builder.MatrixBuildRejected())
        {
            good_end = false;
            total_iters = 0;
            sub_x.resize(Nlocal);
            sub_x_solution = sub_x;
#ifdef RICH_MPI
            MPI_exchange_data(tess, sub_x, true, slice);
            MPI_exchange_data(tess, sub_x_solution, true, slice);
#endif
            return sub_x;
        }
        double matrix_build_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - matrix_build_start).count();
        if(trace_matrix_build) {
            unsigned long long local_rows = static_cast<unsigned long long>(
                A.size());
            unsigned long long local_nonzeros = 0;
            for(auto const& row : A)
                local_nonzeros +=
                    static_cast<unsigned long long>(row.size());
            unsigned long long total_rows = local_rows;
            unsigned long long maximum_rows = local_rows;
            unsigned long long total_nonzeros = local_nonzeros;
            unsigned long long maximum_nonzeros = local_nonzeros;
#ifdef RICH_MPI
            RequireCGMpiSuccess(
                MPI_Allreduce(MPI_IN_PLACE, &matrix_build_seconds, 1,
                              MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD),
                "MPI_Allreduce(global matrix build time)");
            RequireCGMpiSuccess(
                MPI_Allreduce(MPI_IN_PLACE, &total_rows, 1,
                              MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                              MPI_COMM_WORLD),
                "MPI_Allreduce(global matrix row total)");
            RequireCGMpiSuccess(
                MPI_Allreduce(MPI_IN_PLACE, &maximum_rows, 1,
                              MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                              MPI_COMM_WORLD),
                "MPI_Allreduce(global matrix row maximum)");
            RequireCGMpiSuccess(
                MPI_Allreduce(MPI_IN_PLACE, &total_nonzeros, 1,
                              MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                              MPI_COMM_WORLD),
                "MPI_Allreduce(global matrix nonzero total)");
            RequireCGMpiSuccess(
                MPI_Allreduce(MPI_IN_PLACE, &maximum_nonzeros, 1,
                              MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                              MPI_COMM_WORLD),
                "MPI_Allreduce(global matrix nonzero maximum)");
#endif
            if(rank == 0)
                RuntimeTraceStream() << std::setprecision(17)
                          << "MG_MATRIX_BUILD_TIMING scope=global"
                          << " seconds_max=" << matrix_build_seconds
                          << " rows_total=" << total_rows
                          << " rows_max=" << maximum_rows
                          << " nonzeros_total=" << total_nonzeros
                          << " nonzeros_max=" << maximum_nonzeros
                          << std::endl;
        }
        bool const common_dimensions_valid =
            b.size() >= Nlocal && sub_x.size() >= Nlocal;
        bool const matrix_dimensions_valid =
            A.size() == Nlocal && A_indeces.size() == Nlocal;
        if(!common_dimensions_valid || !matrix_dimensions_valid) {
            UniversalError eo("Diffusion matrix dimensions do not match the declared unknown count");
            eo.addEntry("Mesh cells", static_cast<double>(tess.GetPointNo()));
            eo.addEntry("Unknowns per cell", static_cast<double>(slice));
            eo.addEntry("Expected local rows", static_cast<double>(Nlocal));
            eo.addEntry("Matrix rows", static_cast<double>(A.size()));
            eo.addEntry("Index rows", static_cast<double>(A_indeces.size()));
            eo.addEntry("RHS size", static_cast<double>(b.size()));
            eo.addEntry("Initial guess size", static_cast<double>(sub_x.size()));
            throw eo;
        }
        for(size_t row = 0; row < Nlocal; ++row) {
            if(A[row].empty() ||
               A[row].size() != A_indeces[row].size()) {
                UniversalError eo("Invalid diffusion matrix row");
                eo.addEntry("Row", static_cast<double>(row));
                eo.addEntry("Value count", static_cast<double>(
                    A[row].size()));
                eo.addEntry("Index count", static_cast<double>(
                    A_indeces[row].size()));
                throw eo;
            }
        }
        auto const csr_setup_start = std::chrono::steady_clock::now();
        A_row_ptr.clear();
        A_col_idx.clear();
        A_values.clear();
        build_crs(A, A_indeces, A_row_ptr, A_col_idx, A_values);
        std::vector<double> &M = workspace.M; // The preconditioner
        M.clear();
        if(use_crs_matvec)
            build_M_crs(A_row_ptr, A_col_idx, A_values, M);
        else
            build_M(A, A_indeces, M);
        double csr_setup_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - csr_setup_start).count();


        // Keep M as the scalar convergence/error scaling used historically.
        // The selected preconditioner changes only the two BiCGSTAB direction
        // solves below, so stopping criteria and max0/max1 retain their exact
        // scalar-diagonal semantics.
        auto const bicgstab_total_start = std::chrono::steady_clock::now();
        double matvec_seconds = 0;
        double exchange_seconds = 0;
        double reduction_seconds = 0;
        unsigned long long reduction_collective_calls = 0;
        unsigned long long reduction_causal_rounds = 0;
        auto timed_exchange = [&](std::vector<double>& values)
        {
#ifdef RICH_MPI
            auto const start = std::chrono::steady_clock::now();
            MPI_exchange_data(tess, values, true, slice);
            exchange_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start).count();
#else
            (void)values;
#endif
        };
        auto timed_dot_product = [&](std::vector<double> const& left,
                                     std::vector<double> const& right)
        {
            auto const start = std::chrono::steady_clock::now();
            double const result = mpi_dot_product(left, right);
#ifdef RICH_MPI
            RecordReductionBatch(&reduction_collective_calls,
                                 &reduction_causal_rounds, 1, 1);
#endif
            reduction_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start).count();
            return result;
        };
        auto timed_dot_product_pair = [&](
                std::vector<double> const& left0,
                std::vector<double> const& right0,
                std::vector<double> const& left1,
                std::vector<double> const& right1)
        {
            auto const start = std::chrono::steady_clock::now();
            std::array<double, 2> result = {{
                local_dot_product(left0, right0),
                local_dot_product(left1, right1)}};
#ifdef RICH_MPI
            RequireCGMpiSuccess(
                MPI_Allreduce(MPI_IN_PLACE, result.data(), 2, MPI_DOUBLE,
                              MPI_SUM, MPI_COMM_WORLD),
                "MPI_Allreduce(CG paired dot products)");
            RecordReductionBatch(&reduction_collective_calls,
                                 &reduction_causal_rounds, 1, 1);
#endif
            reduction_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start).count();
            return result;
        };
        auto timed_dot_product_triple = [&](
                std::vector<double> const& left0,
                std::vector<double> const& right0,
                std::vector<double> const& left1,
                std::vector<double> const& right1,
                std::vector<double> const& left2,
                std::vector<double> const& right2)
        {
            auto const start = std::chrono::steady_clock::now();
            std::array<double, 3> result = {{
                local_dot_product(left0, right0),
                local_dot_product(left1, right1),
                local_dot_product(left2, right2)}};
#ifdef RICH_MPI
            RequireCGMpiSuccess(
                MPI_Allreduce(MPI_IN_PLACE, result.data(), 3, MPI_DOUBLE,
                              MPI_SUM, MPI_COMM_WORLD),
                "MPI_Allreduce(CG initialization dot products)");
            RecordReductionBatch(&reduction_collective_calls,
                                 &reduction_causal_rounds, 1, 1);
#endif
            reduction_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start).count();
            return result;
        };
        auto timed_local_dot_product_pair = [&reduction_seconds](
                std::vector<double> const& left0,
                std::vector<double> const& right0,
                std::vector<double> const& left1,
                std::vector<double> const& right1)
        {
            auto const start = std::chrono::steady_clock::now();
            std::array<double, 2> result = {{
                local_dot_product(left0, right0),
                local_dot_product(left1, right1)}};
            reduction_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start).count();
            return result;
        };
        CellBlockJacobiPreconditioner direction_preconditioner;
        bool const local_preconditioner_setup_valid =
            direction_preconditioner.Setup(
                A, A_indeces, slice, requested_preconditioner_kind, M);
        double const requested_preconditioner_setup_seconds =
            direction_preconditioner.SetupSeconds();
        int preconditioner_setup_state =
            (local_preconditioner_setup_valid ? 0 : 1) |
            (local_preconditioner_setup_valid &&
             direction_preconditioner.FallbackBlockCount() > 0 ? 2 : 0) |
            (local_preconditioner_setup_valid &&
             !direction_preconditioner.RequestedKindSupported() ? 4 : 0);
#ifdef RICH_MPI
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, &preconditioner_setup_state, 1,
                          MPI_INT, MPI_BOR, MPI_COMM_WORLD),
            "MPI_Allreduce(global preconditioner setup state)");
#endif
        if((preconditioner_setup_state & 1) != 0)
            throw UniversalError(
                "Failed to construct the diffusion preconditioner");
        if((preconditioner_setup_state & 4) != 0)
        {
            if(requested_preconditioner_kind ==
               PreconditionerKind::RankLocalILU0)
            {
                bool const fallback_setup_valid =
                    direction_preconditioner.Setup(
                        A, A_indeces, slice,
                        PreconditionerKind::CellBlockJacobi, M);
                if(!fallback_setup_valid)
                    throw UniversalError(
                        "Failed to construct the ILU(0) fallback preconditioner");
            }
            else
                direction_preconditioner.DowngradeToCellBlockJacobi();
        }
        double preconditioner_setup_max =
            requested_preconditioner_setup_seconds +
            ((preconditioner_setup_state & 4) != 0 &&
             requested_preconditioner_kind ==
                 PreconditionerKind::RankLocalILU0 ?
             direction_preconditioner.SetupSeconds() : 0);
        if((preconditioner_setup_state & 2) != 0)
        {
        unsigned long long preconditioner_counts[7] = {
            static_cast<unsigned long long>(
                direction_preconditioner.BlockCount()),
            static_cast<unsigned long long>(
                direction_preconditioner.FactorizedBlockCount()),
            static_cast<unsigned long long>(
                direction_preconditioner.FallbackBlockCount()),
            static_cast<unsigned long long>(
                direction_preconditioner.StorageBytes()),
            static_cast<unsigned long long>(
                direction_preconditioner.LocalLowerCouplingCount()),
            static_cast<unsigned long long>(
                direction_preconditioner.IgnoredLocalUpperCouplingCount()),
            static_cast<unsigned long long>(
                direction_preconditioner.IgnoredRemoteCouplingCount())};
        unsigned long long preconditioner_storage_max =
            preconditioner_counts[3];
        double preconditioner_minimum_pivot =
            direction_preconditioner.MinimumNormalizedPivot();
        if(!std::isfinite(preconditioner_minimum_pivot))
            preconditioner_minimum_pivot =
                std::numeric_limits<double>::infinity();
        int representative_rank =
            direction_preconditioner.FallbackBlockCount() > 0 ? rank :
            std::numeric_limits<int>::max();
#ifdef RICH_MPI
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, preconditioner_counts, 7,
                          MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD),
            "MPI_Allreduce(global preconditioner counts)");
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, &preconditioner_storage_max, 1,
                          MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD),
            "MPI_Allreduce(global preconditioner storage)");
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, &preconditioner_setup_max, 1,
                          MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD),
            "MPI_Allreduce(global preconditioner setup time)");
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, &preconditioner_minimum_pivot, 1,
                          MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD),
            "MPI_Allreduce(global preconditioner pivot)");
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, &representative_rank, 1,
                          MPI_INT, MPI_MIN, MPI_COMM_WORLD),
            "MPI_Allreduce(global preconditioner representative rank)");
#endif
        if(!std::isfinite(preconditioner_minimum_pivot))
            preconditioner_minimum_pivot =
                std::numeric_limits<double>::quiet_NaN();
        if(rank == 0)
            std::clog << "MG_PRECONDITIONER_SETUP kind="
                      << PreconditionerKindLabel(
                             direction_preconditioner.Kind())
                      << " requested_kind="
                      << PreconditionerKindLabel(
                             requested_preconditioner_kind)
                      << " requested_kind_supported="
                      << ((preconditioner_setup_state & 4) == 0 ? 1 : 0)
                      << " scope=global"
                      << " block_size="
                      << direction_preconditioner.BlockSize()
                      << " blocks=" << preconditioner_counts[0]
                      << " factorized_blocks=" << preconditioner_counts[1]
                      << " fallback_blocks=" << preconditioner_counts[2]
                      << " local_lower_couplings="
                      << preconditioner_counts[4]
                      << " ignored_local_upper_couplings="
                      << preconditioner_counts[5]
                      << " ignored_remote_couplings="
                      << preconditioner_counts[6]
                      << " min_normalized_pivot="
                      << preconditioner_minimum_pivot
                      << " row_equilibrated="
                      << (direction_preconditioner.Kind() !=
                              PreconditionerKind::ScalarJacobi ? 1 : 0)
                      << " block_sweeps="
                      << CellBlockJacobiSweepCount(
                             direction_preconditioner.Kind())
                      << " neighbor_correction_damping="
                      << (UsesCellBlockNeighborCorrection(
                              direction_preconditioner.Kind()) ?
                          cell_block_neighbor_correction_damping : 0)
                      << " relative_pivot_threshold="
                      << 64 * std::numeric_limits<double>::epsilon()
                      << " scalar_fallback_enabled=1 regularization=0"
                      << " setup_seconds_max=" << preconditioner_setup_max
                      << " storage_bytes_total=" << preconditioner_counts[3]
                      << " storage_bytes_max="
                      << preconditioner_storage_max << std::endl;
        if(representative_rank != std::numeric_limits<int>::max())
        {
            unsigned long long representative[3] = {
                std::numeric_limits<unsigned long long>::max(),
                std::numeric_limits<unsigned long long>::max(),
                std::numeric_limits<unsigned long long>::max()};
            int representative_reason =
                static_cast<int>(CellBlockFallbackReason::None);
            if(rank == representative_rank)
            {
                size_t const block =
                    direction_preconditioner.FirstFallbackBlock();
                representative[0] = static_cast<unsigned long long>(block);
                representative[1] = static_cast<unsigned long long>(
                    direction_preconditioner.FirstFallbackGroup());
                if(block < cells.size())
                    representative[2] = static_cast<unsigned long long>(
                        cells[block].ID);
                representative_reason = static_cast<int>(
                    direction_preconditioner.FirstFallbackReason());
            }
#ifdef RICH_MPI
            RequireCGMpiSuccess(
                MPI_Bcast(representative, 3, MPI_UNSIGNED_LONG_LONG,
                          representative_rank, MPI_COMM_WORLD),
                "MPI_Bcast(global preconditioner representative)");
            RequireCGMpiSuccess(
                MPI_Bcast(&representative_reason, 1, MPI_INT,
                          representative_rank, MPI_COMM_WORLD),
                "MPI_Bcast(global preconditioner fallback reason)");
#endif
            if(rank == 0)
                std::clog << "MG_PRECONDITIONER_FALLBACK count="
                          << preconditioner_counts[2]
                          << " representative_rank=" << representative_rank
                          << " representative_block=" << representative[0]
                          << " representative_cell_id=" << representative[2]
                          << " representative_group=" << representative[1]
                          << " reason=" << CellBlockFallbackReasonLabel(
                              static_cast<CellBlockFallbackReason>(
                                  representative_reason))
                          << std::endl;
        }
        }

        std::vector<double> &A_diag = workspace.A_diag;
        A_diag.resize(Nlocal);
        for(size_t j = 0; j < Nlocal; ++j)
            A_diag[j] = A[j][0];
        release_container_memory(A);
        release_container_memory(A_indeces);

        auto matvec = [&](const std::vector<double> &in, std::vector<double> &out)
        {
            auto const start = std::chrono::steady_clock::now();
            mat_times_vec_crs(A_row_ptr, A_col_idx, A_values, in, out);
            matvec_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start).count();
        };
        std::vector<double> &r_old = workspace.r_old;
        std::vector<double> &sub_a_times_p = workspace.sub_a_times_p;
        std::vector<double> &sub_r = workspace.sub_r;
        r_old.clear();
        sub_a_times_p.clear();
        sub_r.clear();
        timed_exchange(sub_x);
        matvec(sub_x, sub_a_times_p);
        double maxA[2] = {0, 0};
        for(size_t i = 0; i < Nlocal; ++i)
        {
            maxA[0] = std::max(maxA[0], std::abs(sub_x[i]));
            maxA[1] = std::max(maxA[1], std::abs(b[i]));
        }       
#ifdef RICH_MPI
        auto const max_a_reduction_start = std::chrono::steady_clock::now();
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, &maxA, 2, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD),
            "MPI_Allreduce(global BiCGSTAB normalization)");
        RecordReductionBatch(&reduction_collective_calls,
                             &reduction_causal_rounds, 1, 1);
        reduction_seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - max_a_reduction_start).count();
#endif
        vec_lin_combo(1.0, b, -1.0, sub_a_times_p, sub_r);  
        std::vector<double> &sub_p = workspace.sub_p;
        std::vector<double> &sub_r0 = workspace.sub_r0;
        sub_p = sub_r;
        sub_r0 = sub_r;
        sub_p.resize(Nlocal);
        sub_x.resize(Nlocal);
        sub_r0.resize(Nlocal);
        vector_rescale(sub_p, M, sub_p);
        std::vector<double> &y = workspace.y;
        std::vector<double> &z = workspace.z;
        std::vector<double> &v = workspace.v;
        std::vector<double> &h = workspace.h;
        std::vector<double> &s = workspace.s;
        std::vector<double> &t = workspace.t;
        std::vector<double> &scratch_rescale1 = workspace.scratch_rescale1;
        std::vector<double> &scratch_rescale2 = workspace.scratch_rescale2;
        std::vector<double> &old_x = workspace.old_x;
        y.assign(Nlocal, 0);
        z.assign(Nlocal, 0);
        v.assign(Nlocal, 0);
        h.assign(Nlocal, 0);
        s.assign(Nlocal, 0);
        t.assign(Nlocal, 0);
        scratch_rescale1.assign(Nlocal, 0);
        scratch_rescale2.assign(Nlocal, 0);
        old_x = sub_x; 
        size_t Ntotal = Nlocal;
        vector_rescale(b, M, scratch_rescale1);
        std::array<double, 3> const initial_dots =
            timed_dot_product_triple(
                sub_r0, sub_r, sub_r, sub_p, scratch_rescale1, b);
        double rho0 = initial_dots[0];
        double sub_r_sqrd = initial_dots[1];
        double const scale_b = initial_dots[2];
        double const delta_init = sub_r_sqrd;
        unsigned long long preconditioner_applications = 0;
        unsigned long long neighbor_correction_matvec_calls = 0;
        auto apply_direction_preconditioner =
            [&](std::vector<double> const& input,
                std::vector<double>& output,
                std::vector<double>& matrix_output)
        {
            if(direction_preconditioner.Kind() ==
               PreconditionerKind::CellBlockGaussSeidel)
                direction_preconditioner.ApplyCSRForwardGaussSeidel(
                    input, output, A_row_ptr, A_col_idx, A_values);
            else if(direction_preconditioner.Kind() ==
                    PreconditionerKind::RankLocalILU0)
                direction_preconditioner.ApplyCSRRankLocalILU0(
                    input, output, A_row_ptr, A_col_idx);
            else
                direction_preconditioner.Apply(input, output);
            ++preconditioner_applications;
            std::size_t const block_sweeps = CellBlockJacobiSweepCount(
                direction_preconditioner.Kind());
            for(std::size_t sweep = 1; sweep < block_sweeps; ++sweep) {
                timed_exchange(output);
                matvec(output, matrix_output);
                output.resize(Nlocal);
                ApplyCellBlockJacobiCorrectionSweep(
                    direction_preconditioner, input, matrix_output, output,
                    scratch_rescale1);
                ++neighbor_correction_matvec_calls;
            }
        };
        double sub_r_sqrd_old = 0, sub_p_by_ap = 0, alpha = 0, beta = 0;
        struct
        {
            double val;
            int mpi_id;
        } max_data[3];
        max_data[0].mpi_id = rank;
        max_data[1].mpi_id = rank;
        max_data[2].mpi_id = rank;
        
        size_t max_loc0 = 0, max_loc1 = 0, max_loc2 = 0;
        // Main Conjugate Gradient loop
        // this loop must be serial b/c CG is an iterative method

        sub_p = sub_r;
        double const convergence_floor_factor = matrix_builder.GetConvergenceFloorFactor();
        double error = std::numeric_limits<double>::quiet_NaN();
        bool print = false;//rank == 0 && time >  136.97915 && time <  136.98;
        std::vector<double> sampled_true_residual;
        GlobalTrueResidualAssessment true_residual_assessment;
        size_t last_true_eta_iteration = 0;
        auto const sample_true_residual = [&](size_t const iterations)
        {
            timed_exchange(sub_x);
            double const reduction_before = reduction_seconds;
            auto const start = std::chrono::steady_clock::now();
            bool const valid = compute_global_true_residual(
                A_row_ptr, A_col_idx, A_values,
                sub_x, b, Nlocal, slice,
                sampled_true_residual, true_residual_assessment,
                &reduction_seconds,
                &reduction_collective_calls, &reduction_causal_rounds);
            double const elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start).count();
            matvec_seconds += std::max(
                0.0, elapsed - (reduction_seconds - reduction_before));
            sub_x.resize(Nlocal);
            last_true_eta_iteration = iterations;
            return valid && true_residual_assessment.finite;
        };
        HistoricalMGMetrics last_metrics;
        auto const update_legacy_metrics = [&]()
        {
            error = last_metrics.historical_error;
            max_data[0].val = last_metrics.max0;
            max_data[1].val = last_metrics.max1;
            max_data[2].val = last_metrics.negative;
            max_data[0].mpi_id = last_metrics.max0_rank;
            max_data[1].mpi_id = last_metrics.max1_rank;
            max_data[2].mpi_id = last_metrics.negative_rank;
            if(rank == last_metrics.max0_rank &&
               last_metrics.max0_unknown != max_size_t)
                max_loc0 = last_metrics.max0_unknown;
            if(rank == last_metrics.max1_rank &&
               last_metrics.max1_unknown != max_size_t)
                max_loc1 = last_metrics.max1_unknown;
            if(rank == last_metrics.negative_rank &&
               last_metrics.negative_unknown != max_size_t)
                max_loc2 = last_metrics.negative_unknown;
        };
        bool initial_diagnostic_valid = sample_true_residual(0);
        if(initial_diagnostic_valid)
        {
            sub_r = sampled_true_residual;
            sub_r0 = sub_r;
            sub_p = sub_r;
            vector_rescale(sub_r, M, scratch_rescale1);
            std::array<double, 2> const restart_dots =
                timed_dot_product_pair(
                    sub_r0, sub_r, scratch_rescale1, sub_r);
            rho0 = restart_dots[0];
            sub_r_sqrd = restart_dots[1];
            last_metrics = MeasureHistoricalMGImpl(
                sub_x, old_x, sub_r, b, A_diag, slice,
                &reduction_seconds, nullptr, 0,
                &reduction_collective_calls, &reduction_causal_rounds,
                convergence_floor_factor);
            update_legacy_metrics();
            initial_diagnostic_valid = last_metrics.finite;
        }
        char const* failure_reason = initial_diagnostic_valid ?
            "maximum_iterations" : "diagnostic_eta_nonfinite";
        size_t completed_iterations = 0;
        HistoricalMGPositivityContinuation positivity_continuation;
        HistoricalMGBranch AcceptedConvergenceBranch =
            HistoricalMGBranch::Continue;
        auto const attempt_finalize_success =
            [&](HistoricalMGDecision const& decision,
                size_t const iterations)
        {
            if(decision.accept && !positivity_continuation.Active)
                AcceptedConvergenceBranch = decision.branch;
            GlobalHistoricalCorrectionCandidate candidate;
            if(!build_historical_final_correction(
                   slice, iterations, true_residual_assessment,
                   last_true_eta_iteration, sampled_true_residual, sub_x,
                   tess, Nlocal, matrix_builder.GetLengthScale(),
                   cells, candidate)) {
                workspace.historical_correction =
                    HistoricalMGResidualCorrectionDiagnostics{};
                failure_reason = "historical_final_correction_nonfinite";
                return HistoricalMGCorrectionDisposition::RejectNonFinite;
            }
            workspace.historical_correction =
                candidate.correction_diagnostics;
            HistoricalMGPositivityContinuationDecision const
                continuation_decision =
                    EvaluateHistoricalMGPositivityContinuation(
                        candidate.corrected_negativity,
                        candidate.positive_floor, iterations,
                        positivity_continuation);
            if(continuation_decision ==
               HistoricalMGPositivityContinuationDecision::Restart)
                ReportHistoricalMGPositivityContinuationOpen(
                    "global", positivity_continuation, rank == 0);
            else if(continuation_decision ==
                    HistoricalMGPositivityContinuationDecision::Cleared)
                ReportHistoricalMGPositivityContinuationClose(
                    "global", positivity_continuation,
                    candidate.corrected_negativity, "cleared", rank == 0);
            else if(continuation_decision ==
                    HistoricalMGPositivityContinuationDecision::Exhausted)
                ReportHistoricalMGPositivityContinuationClose(
                    "global", positivity_continuation,
                    candidate.corrected_negativity, "budget_exhausted",
                    rank == 0);
            RecordHistoricalMGPositivityContinuation(
                positivity_continuation, workspace.historical_correction);
            if(continuation_decision ==
               HistoricalMGPositivityContinuationDecision::Restart)
                return HistoricalMGCorrectionDisposition::DeferPositivity;
            if(continuation_decision ==
               HistoricalMGPositivityContinuationDecision::Continue)
                return HistoricalMGCorrectionDisposition::ContinuePositivity;
            if(ShouldCommitHistoricalMGComptonFallback(
                   candidate.corrected_negativity, continuation_decision,
                   matrix_builder.HistoricalMGComptonFallbackAvailable(
                       candidate.corrected_negativity.CellId))) {
                workspace.historical_correction.compton_fallback_candidate =
                    true;
                RecordHistoricalMGPositiveFloor(
                    HistoricalMGPositiveFloorAssessment{},
                    workspace.historical_correction);
                candidate.corrected_solution =
                    std::move(candidate.capped_corrected_solution);
                candidate.positive_floor =
                    HistoricalMGPositiveFloorAssessment{};
                candidate.spectral_failure =
                    HistoricalMGCorrectionSpectralFailure{};
            }
            if(candidate.spectral_failure.CausedRejection) {
                RecordHistoricalMGResidualCorrectionFailure(
                    candidate.spectral_failure,
                    workspace.historical_correction, iterations,
                    &positivity_continuation);
                failure_reason =
                    "historical_residual_correction_post_cap_nonphysical";
                return HistoricalMGCorrectionDisposition::
                    RejectPostCapNonphysical;
            }
            HistoricalMGCorrectionDisposition const disposition =
                ClassifyHistoricalMGCorrection(candidate.assessment);
            if(disposition != HistoricalMGCorrectionDisposition::Commit) {
                failure_reason = "historical_final_correction_nonfinite";
                return disposition;
            }
            if(candidate.positive_floor.Applied) {
                sub_x = candidate.corrected_solution;
                workspace.historical_correction.
                    post_floor_true_residual_evaluated = true;
                if(!sample_true_residual(iterations)) {
                    workspace.historical_correction.
                        post_floor_true_residual_finite = false;
                    workspace.historical_correction.failure_reason =
                        "post_floor_true_residual_nonfinite";
                    workspace.historical_correction.failure_class =
                        RadiationPositivity::SpectralRepairFailure::
                            NonfiniteRepairedExtent;
                    failure_reason = "post_floor_true_residual_nonfinite";
                    return HistoricalMGCorrectionDisposition::RejectNonFinite;
                }
                HistoricalMGMetrics const post_floor_metrics =
                    MeasureHistoricalMGImpl(
                        sub_x, old_x, sampled_true_residual, b, A_diag, slice,
                        &reduction_seconds, nullptr, 0,
                        &reduction_collective_calls,
                        &reduction_causal_rounds, convergence_floor_factor);
                workspace.historical_correction.
                    post_floor_true_residual_finite = post_floor_metrics.finite;
                workspace.historical_correction.
                    post_floor_true_residual_error =
                        post_floor_metrics.historical_error;
                if(!post_floor_metrics.finite) {
                    workspace.historical_correction.failure_reason =
                        "post_floor_true_residual_nonfinite";
                    workspace.historical_correction.failure_class =
                        RadiationPositivity::SpectralRepairFailure::
                            NonfiniteRepairedExtent;
                    failure_reason = "post_floor_true_residual_nonfinite";
                    return HistoricalMGCorrectionDisposition::RejectNonFinite;
                }
            }
            if(positivity_continuation.Active) {
                ReportHistoricalMGPositivityContinuationClose(
                    "global", positivity_continuation,
                    candidate.corrected_negativity, "accepted", rank == 0);
                RecordHistoricalMGPositivityContinuation(
                    positivity_continuation,
                    workspace.historical_correction);
            }
            HistoricalMGCorrectionAssessment const final_assessment =
                candidate.assessment;
            HistoricalMGPositiveFloorAssessment const final_positive_floor =
                candidate.positive_floor;
            HistoricalMGBranch const CompletionBranch = decision.accept ?
                decision.branch : AcceptedConvergenceBranch;
            commit_historical_final_correction(
                slice, rank, iterations, CompletionBranch, last_metrics,
                true_residual_assessment, last_true_eta_iteration,
                std::move(candidate), sub_x_solution, cells, total_iters);
            if(rank == 0)
                std::clog << std::setprecision(17)
                          << "MG_BICGSTAB_FINAL_CORRECTION"
                          << " scope=global phase=final"
                          << " final_correction_iteration=" << iterations
                          << " pre_floor_negative_groups="
                          << final_assessment.negative_group_count
                          << " pre_floor_negative_extent="
                          << final_assessment.negative_extent
                          << " positive_floor_applied="
                          << (final_positive_floor.Applied ? 1 : 0)
                          << " positive_floor_collected_globally="
                          << (final_positive_floor.CollectedGlobally ? 1 : 0)
                          << " positive_floor_global_cells="
                          << final_positive_floor.FlooredCells
                          << " positive_floor_global_groups="
                          << final_positive_floor.FlooredGroups
                          << " positive_floor_global_injected_energy="
                          << final_positive_floor.GlobalInjectedEnergy
                          << " positive_floor_global_positive_energy="
                          << final_positive_floor.GlobalPositiveEnergy
                          << " positive_floor_global_injection_ratio="
                          << final_positive_floor.GlobalInjectionRatio
                          << " positive_floor_maximum_cell_injection_ratio="
                          << final_positive_floor.MaximumCellInjectionRatio
                          << " positive_floor_energy_discrepancy_ratio="
                          << final_positive_floor.EnergyDiscrepancyRatio
                          << std::endl;
            return disposition;
        };
        auto const restart_from_true_residual = [&]()
        {
            sub_r = sampled_true_residual;
            sub_r0 = sub_r;
            sub_p = sub_r;
            vector_rescale(sub_r, M, scratch_rescale1);
            std::array<double, 2> const restart_dots =
                timed_dot_product_pair(
                    sub_r0, sub_r, scratch_rescale1, sub_r);
            rho0 = restart_dots[0];
            sub_r_sqrd = restart_dots[1];
        };
        auto const finish_breakdown = [&](HistoricalMGBreakdown const breakdown,
                                          size_t const zero_based_iteration)
        {
            size_t const iterations = zero_based_iteration + 1;
            completed_iterations = iterations;
            if(!sample_true_residual(iterations))
            {
                failure_reason = "diagnostic_eta_nonfinite";
                return HistoricalMGBreakdownResolution::Rejected;
            }
            last_metrics = MeasureHistoricalMGImpl(
                sub_x, old_x, sampled_true_residual, b, A_diag, slice,
                &reduction_seconds, nullptr, 0,
                &reduction_collective_calls, &reduction_causal_rounds,
                convergence_floor_factor);
            update_legacy_metrics();
            if(ShouldRestartHistoricalMGFiniteBreakdown(
                   breakdown, last_metrics, iterations)) {
                restart_from_true_residual();
                return HistoricalMGBreakdownResolution::Restart;
            }
            HistoricalMGDecision const decision = ClassifyHistoricalMG(
                last_metrics, zero_based_iteration, tolerance, breakdown,
                breakdown != HistoricalMGBreakdown::NonFinite);
            if(decision.accept) {
                HistoricalMGCorrectionDisposition const disposition =
                    attempt_finalize_success(decision, iterations);
                if(disposition ==
                       HistoricalMGCorrectionDisposition::DeferPositivity ||
                   disposition == HistoricalMGCorrectionDisposition::
                       ContinuePositivity) {
                    restart_from_true_residual();
                    return HistoricalMGBreakdownResolution::Restart;
                }
                if(disposition == HistoricalMGCorrectionDisposition::Commit)
                    return HistoricalMGBreakdownResolution::Converged;
                return HistoricalMGBreakdownResolution::Rejected;
            }
            failure_reason = HistoricalMGBranchLabel(decision.branch);
            print_historical_bicgstab_convergence(
                "rejected", failure_reason, slice, rank, iterations,
                last_metrics, true_residual_assessment,
                last_true_eta_iteration,
                std::numeric_limits<double>::quiet_NaN(), cells);
            return HistoricalMGBreakdownResolution::Rejected;
        };

        for (int i = 0; initial_diagnostic_valid &&
             (i < max_iter ||
              (positivity_continuation.Active &&
               static_cast<size_t>(i) <
                   positivity_continuation.InitialIteration +
                       historical_mg_positivity_continuation_iteration_budget));
             i++) {
            // note: make sure matrix is big enough for the number of processors you are using!
            if(i > 1 && i % 50 == 0)
            {
                if(!sample_true_residual(static_cast<size_t>(i)))
                {
                    failure_reason = "diagnostic_eta_nonfinite";
                    break;
                }
                last_metrics = MeasureHistoricalMGImpl(
                    sub_x, old_x, sampled_true_residual, b, A_diag, slice,
                    &reduction_seconds, nullptr, 0,
                    &reduction_collective_calls, &reduction_causal_rounds,
                    convergence_floor_factor);
                update_legacy_metrics();
                HistoricalMGDecision const sampled_decision =
                    ClassifyHistoricalMGCorrectionCandidate(last_metrics,
                        static_cast<size_t>(i - 1), tolerance);
                if(sampled_decision.reject)
                {
                    failure_reason = HistoricalMGBranchLabel(
                        sampled_decision.branch);
                    break;
                }
                if(sampled_decision.accept)
                {
                    HistoricalMGCorrectionDisposition const disposition =
                        attempt_finalize_success(
                            sampled_decision, static_cast<size_t>(i));
                    if(disposition ==
                       HistoricalMGCorrectionDisposition::DeferPositivity) {
                        restart_from_true_residual();
                        continue;
                    }
                    if(disposition != HistoricalMGCorrectionDisposition::
                           ContinuePositivity) {
                        good_end = disposition ==
                            HistoricalMGCorrectionDisposition::Commit;
                        break;
                    }
                }
                restart_from_true_residual();
            }
            if(!std::isfinite(rho0)) {
                HistoricalMGBreakdownResolution const resolution =
                    finish_breakdown(
                    HistoricalMGBreakdown::NonFinite,
                    static_cast<size_t>(i));
                if(resolution == HistoricalMGBreakdownResolution::Restart)
                    continue;
                good_end = resolution ==
                    HistoricalMGBreakdownResolution::Converged;
                break;
            }
            if(std::abs(rho0) < std::numeric_limits<double>::min()*1e100){
                HistoricalMGBreakdownResolution const resolution =
                    finish_breakdown(
                    HistoricalMGBreakdown::TinyRho,
                    static_cast<size_t>(i));
                if(resolution == HistoricalMGBreakdownResolution::Restart)
                    continue;
                good_end = resolution ==
                    HistoricalMGBreakdownResolution::Converged;
                break;
            }
            if(print)
                std::clog<<"iter "<<i<<" rho0 "<<rho0<<" sub_r_sqrd "<<sub_r_sqrd<<std::endl;
            // r_old = sub_r;                 // Store previous residual
            sub_r_sqrd_old = sub_r_sqrd;  // save a recalculation of r_old^2 later
            if(!std::isfinite(sub_r_sqrd_old)) {
                HistoricalMGBreakdownResolution const resolution =
                    finish_breakdown(
                    HistoricalMGBreakdown::NonFinite,
                    static_cast<size_t>(i));
                if(resolution == HistoricalMGBreakdownResolution::Restart)
                    continue;
                good_end = resolution ==
                    HistoricalMGBreakdownResolution::Converged;
                break;
            }
            if(std::min(sub_r_sqrd_old, std::abs(rho0)) <
               std::numeric_limits<double>::min()*1e100){
                HistoricalMGBreakdownResolution const resolution =
                    finish_breakdown(
                    HistoricalMGBreakdown::TinyRho,
                    static_cast<size_t>(i));
                if(resolution == HistoricalMGBreakdownResolution::Restart)
                    continue;
                good_end = resolution ==
                    HistoricalMGBreakdownResolution::Converged;
                break;
            }
            max_data[2].mpi_id = rank;
            max_data[0].mpi_id = rank;
            apply_direction_preconditioner(sub_p, y, v);
            timed_exchange(y);
            matvec(y, v);
            y.resize(Nlocal);
            double const sub_r0_v = timed_dot_product(sub_r0, v);
            if(!std::isfinite(sub_r0_v))
            {
                HistoricalMGBreakdownResolution const resolution =
                    finish_breakdown(
                    HistoricalMGBreakdown::NonFinite,
                    static_cast<size_t>(i));
                if(resolution == HistoricalMGBreakdownResolution::Restart)
                    continue;
                good_end = resolution ==
                    HistoricalMGBreakdownResolution::Converged;
                break;
            }
            double const alpha = std::abs(sub_r0_v) < std::numeric_limits<double>::min()*1e100 ? 0.0 : rho0 / sub_r0_v;
            if(!std::isfinite(alpha))
            {
                HistoricalMGBreakdownResolution const resolution =
                    finish_breakdown(
                    HistoricalMGBreakdown::NonFinite,
                    static_cast<size_t>(i));
                if(resolution == HistoricalMGBreakdownResolution::Restart)
                    continue;
                good_end = resolution ==
                    HistoricalMGBreakdownResolution::Converged;
                break;
            }
            if(print)
                std::clog<<"alpha "<<alpha<<" sub_r0_v "<<sub_r0_v<<std::endl;
            vec_lin_combo(1.0, sub_x, alpha, y, h);
            vec_lin_combo(1.0, sub_r, -alpha, v, s);
            old_x = sub_x;
            sub_x = h;
            completed_iterations = static_cast<size_t>(i + 1);
            last_metrics = MeasureHistoricalMGImpl(
                sub_x, old_x, s, b, A_diag, slice, &reduction_seconds,
                nullptr, 0, &reduction_collective_calls,
                &reduction_causal_rounds, convergence_floor_factor);
            update_legacy_metrics();
            HistoricalMGDecision intermediate_decision =
                ClassifyHistoricalMGCorrectionCandidate(
                    last_metrics, static_cast<size_t>(i), tolerance);
            if(intermediate_decision.reject)
            {
                failure_reason = HistoricalMGBranchLabel(
                    intermediate_decision.branch);
                break;
            }
            if(intermediate_decision.accept)
            {
                size_t const iterations = static_cast<size_t>(i + 1);
                if(!sample_true_residual(iterations))
                {
                    failure_reason = "diagnostic_eta_nonfinite";
                    break;
                }
                last_metrics = MeasureHistoricalMGImpl(
                    sub_x, old_x, sampled_true_residual, b, A_diag, slice,
                    &reduction_seconds, nullptr, 0,
                    &reduction_collective_calls, &reduction_causal_rounds,
                    convergence_floor_factor);
                update_legacy_metrics();
                intermediate_decision =
                    ClassifyHistoricalMGCorrectionCandidate(
                    last_metrics, static_cast<size_t>(i), tolerance);
                if(intermediate_decision.reject)
                {
                    failure_reason = HistoricalMGBranchLabel(
                        intermediate_decision.branch);
                    break;
                }
                if(intermediate_decision.accept)
                {
                    HistoricalMGCorrectionDisposition const disposition =
                        attempt_finalize_success(
                            intermediate_decision, iterations);
                    if(disposition ==
                       HistoricalMGCorrectionDisposition::DeferPositivity) {
                        restart_from_true_residual();
                        continue;
                    }
                    if(disposition != HistoricalMGCorrectionDisposition::
                           ContinuePositivity) {
                        good_end = disposition ==
                            HistoricalMGCorrectionDisposition::Commit;
                        break;
                    }
                }
            }
            apply_direction_preconditioner(s, z, t);
            timed_exchange(z);
            matvec(z, t);
            z.resize(Nlocal);
            vector_rescale(t, M, scratch_rescale1);
            vector_rescale(s, M, scratch_rescale2);
            std::array<double, 2> const omega_dots =
                timed_dot_product_pair(
                    scratch_rescale1, scratch_rescale2,
                    scratch_rescale1, scratch_rescale1);
            double const up = omega_dots[0];
            double const down = omega_dots[1];
            if(!std::isfinite(up) || !std::isfinite(down))
            {
                HistoricalMGBreakdownResolution const resolution =
                    finish_breakdown(
                    HistoricalMGBreakdown::NonFinite,
                    static_cast<size_t>(i));
                if(resolution == HistoricalMGBreakdownResolution::Restart)
                    continue;
                good_end = resolution ==
                    HistoricalMGBreakdownResolution::Converged;
                break;
            }
            double w = std::abs(down) < std::numeric_limits<double>::min()*1e100 ? 0.0 : up / down;
            if(!std::isfinite(w))
            {
                HistoricalMGBreakdownResolution const resolution =
                    finish_breakdown(
                    HistoricalMGBreakdown::NonFinite,
                    static_cast<size_t>(i));
                if(resolution == HistoricalMGBreakdownResolution::Restart)
                    continue;
                good_end = resolution ==
                    HistoricalMGBreakdownResolution::Converged;
                break;
            }
            if(print)
                std::clog<<"w "<<w<<" up "<<up<<" down "<<down<<std::endl;
            if(std::abs(alpha) < std::numeric_limits<double>::min()*1e100 && std::abs(w) < std::numeric_limits<double>::min()*1e100)
            {
                HistoricalMGBreakdownResolution const resolution =
                    finish_breakdown(
                    HistoricalMGBreakdown::TinyAlphaOmega,
                    static_cast<size_t>(i));
                if(resolution == HistoricalMGBreakdownResolution::Restart)
                    continue;
                good_end = resolution ==
                    HistoricalMGBreakdownResolution::Converged;
                break;
            }
            if(std::abs(w) <= std::numeric_limits<double>::min())
            {
                HistoricalMGBreakdownResolution const resolution =
                    finish_breakdown(
                    HistoricalMGBreakdown::TinyAlphaOmega,
                    static_cast<size_t>(i));
                if(resolution == HistoricalMGBreakdownResolution::Restart)
                    continue;
                good_end = resolution ==
                    HistoricalMGBreakdownResolution::Converged;
                break;
            }
            vec_lin_combo(1.0, h, w, z, sub_x);
            vec_lin_combo(1.0, s, -w, t, sub_r);
            completed_iterations = static_cast<size_t>(i + 1);
            vector_rescale(sub_r, M, scratch_rescale1);
            std::array<double, 2> residual_dots = timed_local_dot_product_pair(
                scratch_rescale1, sub_r, sub_r0, sub_r);
            last_metrics = MeasureHistoricalMGImpl(
                sub_x, old_x, sub_r, b, A_diag, slice,
                &reduction_seconds,
                // Keep the two solver sums as an independent MPI_SUM request
                // in the first diagnostic phase; no recurrence is changed.
                residual_dots.data(), residual_dots.size(),
                &reduction_collective_calls, &reduction_causal_rounds,
                convergence_floor_factor);
            sub_r_sqrd = residual_dots[0];
            double const rho0_new = residual_dots[1];
            update_legacy_metrics();
            if(print)
                std::clog<<"iter "<<i<<" error "<<error<<std::endl;
            HistoricalMGDecision decision =
                ClassifyHistoricalMGCorrectionCandidate(
                    last_metrics, static_cast<size_t>(i), tolerance);
            if(decision.reject)
            {
                failure_reason = HistoricalMGBranchLabel(decision.branch);
                break;
            }
            bool const positivity_block_boundary =
                HistoricalMGPositivityContinuationBlockBoundaryReached(
                    positivity_continuation,
                    static_cast<size_t>(i + 1));
            bool const positivity_budget_reached =
                HistoricalMGPositivityContinuationBudgetReached(
                    positivity_continuation,
                    static_cast<size_t>(i + 1));
            if(decision.accept || positivity_block_boundary)
            {
                size_t const iterations = static_cast<size_t>(i + 1);
                if(!sample_true_residual(iterations))
                {
                    failure_reason = "diagnostic_eta_nonfinite";
                    break;
                }
                last_metrics = MeasureHistoricalMGImpl(
                    sub_x, old_x, sampled_true_residual, b, A_diag, slice,
                    &reduction_seconds, nullptr, 0,
                    &reduction_collective_calls, &reduction_causal_rounds,
                    convergence_floor_factor);
                update_legacy_metrics();
                decision = ClassifyHistoricalMGCorrectionCandidate(
                    last_metrics, static_cast<size_t>(i), tolerance);
                if(decision.reject)
                {
                    failure_reason = HistoricalMGBranchLabel(
                        decision.branch);
                    break;
                }
                if(ShouldRestartHistoricalMGPositivityContinuation(
                       decision.accept, positivity_block_boundary,
                       positivity_budget_reached)) {
                    positivity_continuation.AdditionalIterationsUsed =
                        iterations - positivity_continuation.InitialIteration;
                    positivity_continuation.BlocksCompleted = std::min(
                        historical_mg_positivity_continuation_maximum_blocks,
                        positivity_continuation.AdditionalIterationsUsed /
                            historical_mg_positivity_continuation_block_iterations);
                    positivity_continuation.BlocksStarted = std::min(
                        historical_mg_positivity_continuation_maximum_blocks,
                        positivity_continuation.BlocksCompleted + 1);
                    restart_from_true_residual();
                    continue;
                }
                if(ShouldAttemptHistoricalMGPositivityFinalization(
                       decision.accept, positivity_block_boundary,
                       positivity_budget_reached))
                {
                    HistoricalMGCorrectionDisposition const disposition =
                        attempt_finalize_success(decision, iterations);
                    if(disposition ==
                       HistoricalMGCorrectionDisposition::DeferPositivity) {
                        restart_from_true_residual();
                        continue;
                    }
                    if(disposition != HistoricalMGCorrectionDisposition::
                           ContinuePositivity) {
                        good_end = disposition ==
                            HistoricalMGCorrectionDisposition::Commit;
                        break;
                    }
                }
            }
            double const beta = rho0_new * alpha / (w * rho0);
            if(!std::isfinite(rho0_new) || !std::isfinite(beta))
            {
                HistoricalMGBreakdownResolution const resolution =
                    finish_breakdown(
                    HistoricalMGBreakdown::NonFinite,
                    static_cast<size_t>(i));
                if(resolution == HistoricalMGBreakdownResolution::Restart)
                    continue;
                good_end = resolution ==
                    HistoricalMGBreakdownResolution::Converged;
                break;
            }
            if(print)
                std::clog<<"beta "<<beta<<" rho0_new "<<rho0_new<<" rho0 "<<rho0<<" w "<<w<<" alpha "<<alpha<<std::endl;
            vec_lin_combo(1.0, sub_p, -w, v, t);
            vec_lin_combo(1.0, sub_r, beta, t, sub_p); 
            rho0 = rho0_new;
        }
        if(!good_end && positivity_continuation.Active &&
           workspace.historical_correction.failure_reason.empty()) {
            std::string const rescue_reason =
                std::string("positivity_rescue_solver_") + failure_reason;
            RecordHistoricalMGPositivityRescueFailure(
                positivity_continuation, workspace.historical_correction,
                completed_iterations, rescue_reason.c_str(),
                RadiationPositivity::SpectralRepairFailure::
                    PositivityRescueSolverFailure);
        }
        if(positivity_continuation.Active &&
           !positivity_continuation.Closed) {
            positivity_continuation.AdditionalIterationsUsed =
                completed_iterations >=
                    positivity_continuation.InitialIteration ?
                completed_iterations -
                    positivity_continuation.InitialIteration : 0;
            positivity_continuation.BlocksCompleted = std::min(
                historical_mg_positivity_continuation_maximum_blocks,
                (positivity_continuation.AdditionalIterationsUsed +
                 historical_mg_positivity_continuation_block_iterations - 1) /
                    historical_mg_positivity_continuation_block_iterations);
            ReportHistoricalMGPositivityContinuationClose(
                "global", positivity_continuation,
                positivity_continuation.LastNegativity, "solver_failure",
                rank == 0);
            RecordHistoricalMGPositivityContinuation(
                positivity_continuation, workspace.historical_correction);
        }
        if(not good_end)
        {
            total_iters = static_cast<int>(std::min<size_t>(
                completed_iterations,
                static_cast<size_t>(std::numeric_limits<int>::max())));
            print_historical_bicgstab_convergence(
                "rejected", failure_reason, slice, rank,
                completed_iterations, last_metrics,
                true_residual_assessment, last_true_eta_iteration,
                std::numeric_limits<double>::quiet_NaN(), cells);
            if(rank == 0)
                std::clog << "not good end, delta " << sub_r_sqrd
                          << " maxdata2 " << max_data[2].val
                          << " iterations " << total_iters
                          << " scale_b " << scale_b
                          << " reason " << failure_reason << std::endl;
            std::fill_n(sub_x.begin(), sub_x.size(), -1.0);
            // throw UniversalError("CG did not converge");
        }
        if(!good_end)
        {
        if(rank == 0)
            std::clog << "MG_BICGSTAB_HISTORICAL_POLICY scope=global"
                      << " squared_scaled_tolerance=" << tolerance
                      << " effective_norm_tolerance="
                      << std::sqrt(tolerance)
                      << " last_true_eta_inf="
                      << true_residual_assessment.eta_inf
                      << " last_true_eta_iteration="
                      << last_true_eta_iteration
                      << " last_true_eta_age="
                      << (completed_iterations >= last_true_eta_iteration ?
                          completed_iterations - last_true_eta_iteration : 0)
                      << " pre_correction_eta_inf="
                      << (good_end ? true_residual_assessment.eta_inf :
                          std::numeric_limits<double>::quiet_NaN())
                      << " final_eta_inf=not_evaluated"
                      << " eta_inf_role=diagnostic_only" << std::endl;
        }
        if(trace_matrix_build)
        {
        if(rank == 0)
            RuntimeTraceStream() << "MG_BICGSTAB_REDUCTIONS scope=global"
                      << " tracked_scope=krylov_and_historical_diagnostics"
                      << " tracked_collective_calls="
                      << reduction_collective_calls
                      << " tracked_causal_rounds="
                      << reduction_causal_rounds
                      << " normal_full_iteration_collective_calls=13"
                      << " normal_full_iteration_causal_rounds=6"
                      << std::endl;
        unsigned long long preconditioner_apply_calls =
            static_cast<unsigned long long>(
                direction_preconditioner.ApplyCalls());
        double preconditioner_apply_seconds =
            direction_preconditioner.ApplySeconds();
#ifdef RICH_MPI
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, &preconditioner_apply_calls, 1,
                          MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD),
            "MPI_Allreduce(global preconditioner apply calls)");
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, &preconditioner_apply_seconds, 1,
                          MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD),
            "MPI_Allreduce(global preconditioner apply time)");
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, &preconditioner_applications, 1,
                          MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD),
            "MPI_Allreduce(global preconditioner applications)");
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, &neighbor_correction_matvec_calls, 1,
                          MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD),
            "MPI_Allreduce(global neighbor correction matvec calls)");
#endif
        if(rank == 0)
            RuntimeTraceStream() << "MG_PRECONDITIONER_APPLY kind="
                      << PreconditionerKindLabel(
                             direction_preconditioner.Kind())
                      << " requested_kind="
                      << PreconditionerKindLabel(
                             requested_preconditioner_kind)
                      << " scope=global"
                      << " calls_max=" << preconditioner_apply_calls
                      << " applications_max=" << preconditioner_applications
                      << " neighbor_correction_matvec_calls_max="
                      << neighbor_correction_matvec_calls
                      << " seconds_max=" << preconditioner_apply_seconds
                      << std::endl;
        double bicgstab_timing[6] = {
            matvec_seconds,
            exchange_seconds,
            reduction_seconds,
            std::chrono::duration<double>(
                std::chrono::steady_clock::now() -
                bicgstab_total_start).count(),
            csr_setup_seconds,
            preconditioner_setup_max};
#ifdef RICH_MPI
        RequireCGMpiSuccess(
            MPI_Allreduce(MPI_IN_PLACE, bicgstab_timing, 6, MPI_DOUBLE,
                          MPI_MAX, MPI_COMM_WORLD),
            "MPI_Allreduce(global BiCGSTAB timing)");
#endif
        if(rank == 0)
            RuntimeTraceStream() << "MG_BICGSTAB_TIMING scope=global"
                      << " outcome=" << (good_end ? "converged" : "failed")
                      << " iterations=" << total_iters
                      << " matvec_seconds_max=" << bicgstab_timing[0]
                      << " exchange_seconds_max=" << bicgstab_timing[1]
                      << " reduction_seconds_max=" << bicgstab_timing[2]
                      << " csr_setup_seconds_max=" << bicgstab_timing[4]
                      << " preconditioner_setup_seconds_max="
                      << bicgstab_timing[5]
                      << " preconditioner_apply_seconds_max="
                      << preconditioner_apply_seconds
                      << " total_seconds_max=" << bicgstab_timing[3]
                      << std::endl;
        }
        direction_preconditioner.Release();
#ifdef RICH_MPI
        MPI_exchange_data(tess, sub_x, true, slice);
        MPI_exchange_data(tess, sub_x_solution, true, slice);
#endif
        return sub_x;
    }
}
