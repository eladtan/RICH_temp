// Wave 1a offline MPI replay & physics verification of symmetric diagonal equilibration (D^{-1/2} A D^{-1/2}) on the
// 256-rank captured distributed-active radiation systems written by RICH_MG_CAPTURE_SYSTEMS.
//
// Extends p1_replay.cpp with:
//   - Variant::SymJacobi ("sym_jacobi") matching solveDistributedActiveBiCGSTAB(..., SymmetricScaling=true) in
//     source/Radiation/RadiationDriver.cpp (D^{-1/2} A D^{-1/2} Krylov space, physical solution & preconditioned
//     vectors, physical stopping metrics reconstructed via sqrt(D), dead initial zero-vector matvec skipped).
//   - Full BuildActiveFinalCorrectionCandidate + AssessActiveFinalCorrectionSpectralFailure +
//     AssessAndApplyHistoricalMGPositiveFloor + EvaluateHistoricalMGPositivityContinuation + post-floor true residual,
//     actually committing the corrected delta and measuring energy conservation, positivity opens, floor triggers,
//     true residual error, and solution differences across all summation orders.
//   - --sym mode (defaults to --variants=jacobi,sym_jacobi --perturbations=8 for 9 summation orders, with per-order
//     P1_SYM_ORDER diagnostics and a grand P1_SYM_SUMMARY) and --all-13 convenience sweep over all 13 production dense
//     systems (capture_s49_ZT, capture_s51_A, capture_s51_B2, capture_s51_C2).
//
// Compile command (matching production RadiationDriver.cpp floating-point flags from build/intelReleaseMPI):
//   cd /home/elads/RICH-ablation-integration/docs/fixes/individual-timesteps-phase0-2026-11-18
//   unset CPATH
//   export PATH=/software/x86_64/5.14.0/openmpi/4.1.6/Intel/OneApi/2024.2.1/bin:/software/x86_64/5.14.0/intel/OneApi/2024.2.1/compiler/2024.2/bin:$PATH
//   export OMPI_CXX=icpx
//   mpicxx -std=c++17 -O2 -march=core-avx2 -fp-model precise -fimf-arch-consistency=true -Wall -Wextra -Wshadow \
//       -o p1_replay_sym p1_replay_sym.cpp
//
// Run examples (256 MPI ranks):
//   mpirun -mca btl ^openib ./p1_replay_sym --sym --all-13 --repeats=1 --perturbations=8
//   mpirun -mca btl ^openib ./p1_replay_sym /data/users/elads/capture_s49_ZT --sym --systems=dense_0,dense_1,dense_2
#include <mpi.h>

#ifdef __linux__
#include <fenv.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using std::size_t;

// Historical stopping & positivity constants, matching source/Radiation/conj_grad_solve.hpp & SpectralPositivity.hpp.
constexpr double LooseError = 1e-2;
constexpr double LooseMax0 = 1e-6;
constexpr double LooseMax1 = 1e-6;
constexpr double NormalMax0 = 1e-5;
constexpr double NormalMax1 = 1e-5;
constexpr double Max0Factor = 4e-5;
constexpr size_t MinimumBreakdownIteration = 10;
constexpr double PositivityTriggerFraction = 1e-10;
constexpr double PositiveFloorSingleCellFraction = 1e-7;
constexpr double PositiveFloorGlobalFraction = 1e-8;
constexpr double PositiveFloorEnergyDiscrepancyFraction = 1e-6;
constexpr double SpectralRepairFloorFraction = 1e-11;
constexpr size_t PositivityBlockIterations = 10;
constexpr size_t PositivityMaximumBlocks = 3;
constexpr size_t PositivityBudget = PositivityBlockIterations * PositivityMaximumBlocks;
constexpr double RetainedFraction = 0.5;
constexpr std::uint64_t Unmapped = std::numeric_limits<std::uint64_t>::max();
constexpr std::uint32_t NoColumn = std::numeric_limits<std::uint32_t>::max();
constexpr size_t NoPosition = std::numeric_limits<size_t>::max();
constexpr int ExchangeTag = 21060;
double const TinyCoefficient = std::numeric_limits<double>::min() * 1e100;
double const Nan = std::numeric_limits<double>::quiet_NaN();

int WorldRank = 0;
int WorldSize = 1;

struct PeerTransfer {
    int Peer = 0;
    size_t Offset = 0;
    int Count = 0;
};

// One rank's share of a captured system (layout: impl_rad_s49.md section 2.5). columns_global is skipped on load.
struct CaptureSystem {
    std::string Name;
    std::uint32_t Kind = 0;
    std::uint64_t Index = 0;
    size_t Size = 0;
    std::uint64_t GlobalRows = 0;
    std::uint64_t RowOffset = 0;
    size_t UnknownsPerCell = 0;
    size_t Nonzeros = 0;
    size_t RemoteSize = 0;
    double Tolerance = 0;
    size_t MaximumIterations = 0;
    size_t PositivityIterationBudget = 0;
    int Preconditioner = 0;
    int Norm = 0;
    bool PairOmega = true;
    bool OverlapLocalRows = false;
    double FixedCellMaximumAbsoluteEg = 0;
    double FixedMaximumPositiveCellEnergy = 0;
    double FixedPositiveEnergy = 0;
    double Time = 0;
    double IntervalFraction = 0;
    std::uint64_t EventTick = 0;
    std::vector<size_t> RowOffsets;
    std::vector<std::uint32_t> Columns;
    std::vector<double> Values;
    std::vector<double> Rhs;
    std::vector<double> VerificationRhs;
    std::vector<double> VerificationScale;
    std::vector<double> BaseSolution;
    std::vector<double> FinalCorrectionVolume;
    std::vector<std::uint64_t> BlockCellIds;
    std::vector<size_t> LocalRows;
    std::vector<size_t> RemoteRows;
    std::vector<size_t> SendLocalIndices;
    std::vector<size_t> ReceiveRemoteSlots;
    std::vector<PeerTransfer> SendTransfers;
    std::vector<PeerTransfer> ReceiveTransfers;
    size_t UnmappedColumns = 0;
};

class RankFileReader {
public:
    explicit RankFileReader(std::string const& Path) : File(std::fopen(Path.c_str(), "rb")) {
        if(File == nullptr)
            Failed = true;
        else
            std::setvbuf(File, nullptr, _IOFBF, static_cast<size_t>(1) << 23);
    }
    RankFileReader(RankFileReader const&) = delete;
    RankFileReader& operator=(RankFileReader const&) = delete;
    ~RankFileReader() {
        if(File != nullptr)
            std::fclose(File);
    }

    void ReadBytes(void* Target, size_t Bytes) {
        if(!Failed && Bytes > 0 && std::fread(Target, 1, Bytes, File) != Bytes)
            Failed = true;
    }

    template<class T> T Get() {
        T Value{};
        ReadBytes(&Value, sizeof(T));
        return Value;
    }

    void Skip(std::uint64_t Bytes) {
        if(!Failed && fseeko(File, static_cast<off_t>(Bytes), SEEK_CUR) != 0)
            Failed = true;
    }

    template<class T>
    void GetU64Array(std::vector<T>& Out, size_t Expected, std::uint64_t Limit, bool AllowMarker = false,
                     T Marker = T(), size_t* MarkerCount = nullptr) {
        std::uint64_t const Count = Get<std::uint64_t>();
        if(Failed || (Expected != NoPosition && Count != Expected) || Count > (static_cast<std::uint64_t>(1) << 40)) {
            Failed = true;
            return;
        }
        Out.resize(static_cast<size_t>(Count));
        std::vector<std::uint64_t> Chunk(std::min<std::uint64_t>(Count, 1 << 16));
        for(size_t Done = 0; Done < Out.size() && !Failed;) {
            size_t const Take = std::min(Chunk.size(), Out.size() - Done);
            ReadBytes(Chunk.data(), Take * sizeof(std::uint64_t));
            for(size_t Index = 0; Index < Take && !Failed; ++Index) {
                std::uint64_t const Value = Chunk[Index];
                if(AllowMarker && Value == Unmapped) {
                    Out[Done + Index] = Marker;
                    if(MarkerCount != nullptr)
                        ++*MarkerCount;
                }
                else if(Value >= Limit)
                    Failed = true;
                else
                    Out[Done + Index] = static_cast<T>(Value);
            }
            Done += Take;
        }
    }

    void GetDoubleArray(std::vector<double>& Out, size_t Expected) {
        std::uint64_t const Count = Get<std::uint64_t>();
        if(Failed || (Expected != NoPosition && Count != Expected)) {
            Failed = true;
            return;
        }
        Out.resize(static_cast<size_t>(Count));
        ReadBytes(Out.data(), Out.size() * sizeof(double));
    }

    bool Ok() const { return !Failed; }

private:
    std::FILE* File;
    bool Failed = false;
};

std::string LoadRankFile(std::string const& Path, CaptureSystem& System) {
    RankFileReader Reader(Path);
    char Magic[8] = {};
    Reader.ReadBytes(Magic, 8);
    if(!Reader.Ok() || std::memcmp(Magic, "RICHMGS1", 8) != 0)
        return "cannot open or bad magic";
    std::uint32_t const Version = Reader.Get<std::uint32_t>();
    std::int32_t const Rank = Reader.Get<std::int32_t>();
    std::int32_t const RankCount = Reader.Get<std::int32_t>();
    System.Kind = Reader.Get<std::uint32_t>();
    System.Index = Reader.Get<std::uint64_t>();
    System.Size = static_cast<size_t>(Reader.Get<std::uint64_t>());
    System.GlobalRows = Reader.Get<std::uint64_t>();
    System.RowOffset = Reader.Get<std::uint64_t>();
    System.UnknownsPerCell = static_cast<size_t>(Reader.Get<std::uint64_t>());
    System.Nonzeros = static_cast<size_t>(Reader.Get<std::uint64_t>());
    System.RemoteSize = static_cast<size_t>(Reader.Get<std::uint64_t>());
    System.Tolerance = Reader.Get<double>();
    System.MaximumIterations = static_cast<size_t>(Reader.Get<std::uint64_t>());
    System.PositivityIterationBudget = static_cast<size_t>(Reader.Get<std::uint64_t>());
    System.Preconditioner = Reader.Get<std::int32_t>();
    System.Norm = Reader.Get<std::int32_t>();
    System.PairOmega = Reader.Get<std::int32_t>() != 0;
    System.OverlapLocalRows = Reader.Get<std::int32_t>() != 0;
    System.FixedCellMaximumAbsoluteEg = Reader.Get<double>();
    System.FixedMaximumPositiveCellEnergy = Reader.Get<double>();
    System.FixedPositiveEnergy = Reader.Get<double>();
    System.Time = Reader.Get<double>();
    System.IntervalFraction = Reader.Get<double>();
    System.EventTick = Reader.Get<std::uint64_t>();
    if(!Reader.Ok())
        return "truncated header";
    if(Version != 1 || Rank != WorldRank || RankCount != WorldSize)
        return "version, rank or rank count differs from this run";
    if(System.UnknownsPerCell == 0 || System.Size % System.UnknownsPerCell != 0 || System.Norm != 1)
        return "unsupported unknowns per cell or norm";
    std::uint64_t const ColumnLimit = static_cast<std::uint64_t>(System.Size) + System.RemoteSize;
    if(ColumnLimit >= NoColumn)
        return "rank too large for 32-bit solver columns";
    size_t const N = System.Size;
    Reader.GetU64Array(System.RowOffsets, N + 1, static_cast<std::uint64_t>(System.Nonzeros) + 1);
    std::uint64_t const GlobalCount = Reader.Get<std::uint64_t>();
    if(GlobalCount != System.Nonzeros)
        return "columns_global count differs from nnz";
    Reader.Skip(GlobalCount * sizeof(std::uint64_t));
    Reader.GetU64Array(System.Columns, System.Nonzeros, ColumnLimit, true, NoColumn, &System.UnmappedColumns);
    Reader.GetDoubleArray(System.Values, System.Nonzeros);
    Reader.GetDoubleArray(System.Rhs, N);
    Reader.GetDoubleArray(System.VerificationRhs, N);
    Reader.GetDoubleArray(System.VerificationScale, N);
    Reader.GetDoubleArray(System.BaseSolution, N);
    Reader.GetDoubleArray(System.FinalCorrectionVolume, N);
    Reader.GetU64Array(System.BlockCellIds, N / System.UnknownsPerCell, Unmapped, true, Unmapped);
    Reader.GetU64Array(System.LocalRows, NoPosition, N);
    Reader.GetU64Array(System.RemoteRows, NoPosition, N);
    std::uint64_t const HaloCount = Reader.Get<std::uint64_t>();
    if(HaloCount != System.RemoteSize)
        return "halo_global count differs from remote_size";
    Reader.Skip(HaloCount * sizeof(std::uint64_t));
    std::uint64_t const KeyCount = Reader.Get<std::uint64_t>();
    Reader.Skip(KeyCount * (sizeof(std::int32_t) + 2 * sizeof(std::uint64_t)));
    std::vector<size_t> SendOffsets;
    std::vector<size_t> ReceiveOffsets;
    size_t const RankLimit = static_cast<size_t>(WorldSize) + 1;
    Reader.GetU64Array(SendOffsets, RankLimit, Unmapped);
    Reader.GetU64Array(System.SendLocalIndices, NoPosition, N);
    Reader.GetU64Array(ReceiveOffsets, RankLimit, Unmapped);
    Reader.GetU64Array(System.ReceiveRemoteSlots, NoPosition, System.RemoteSize);
    char End[8] = {};
    Reader.ReadBytes(End, 8);
    if(!Reader.Ok() || std::memcmp(End, "RICHEND1", 8) != 0)
        return "truncated body or missing end marker";
    if(System.RowOffsets.front() != 0 || System.RowOffsets.back() != System.Nonzeros)
        return "row offsets inconsistent";
    for(size_t Row = 0; Row < N; ++Row)
        if(System.RowOffsets[Row] > System.RowOffsets[Row + 1])
            return "row offsets not monotone";
    if(System.LocalRows.size() + System.RemoteRows.size() != N)
        return "local and remote row lists do not cover the rows";
    if(SendOffsets.back() != System.SendLocalIndices.size() ||
       ReceiveOffsets.back() != System.ReceiveRemoteSlots.size())
        return "exchange offsets inconsistent";
    for(int Peer = 0; Peer < WorldSize; ++Peer) {
        size_t const P = static_cast<size_t>(Peer);
        if(SendOffsets[P] > SendOffsets[P + 1] || ReceiveOffsets[P] > ReceiveOffsets[P + 1])
            return "exchange offsets not monotone";
        size_t const SendCount = SendOffsets[P + 1] - SendOffsets[P];
        size_t const ReceiveCount = ReceiveOffsets[P + 1] - ReceiveOffsets[P];
        if(SendCount > static_cast<size_t>(std::numeric_limits<int>::max()) ||
           ReceiveCount > static_cast<size_t>(std::numeric_limits<int>::max()))
            return "peer transfer too large";
        if(SendCount > 0)
            System.SendTransfers.push_back({Peer, SendOffsets[P], static_cast<int>(SendCount)});
        if(ReceiveCount > 0)
            System.ReceiveTransfers.push_back({Peer, ReceiveOffsets[P], static_cast<int>(ReceiveCount)});
    }
    return "";
}

// Compensated sum used by the production true residual (RadiationDriver.cpp, AccurateResidualAccumulator).
class AccurateAccumulator {
public:
    void Add(double const Value) {
        double const Sum = High + Value;
        double const ValueInSum = Sum - High;
        double const AdditionError = (High - (Sum - ValueInSum)) + (Value - ValueInSum);
        double const CorrectedLow = Low + AdditionError;
        High = Sum + CorrectedLow;
        Low = CorrectedLow - (High - Sum);
    }

    void AddProduct(double const Left, double const Right) {
        double const Product = Left * Right;
        double const ProductError = std::fma(Left, Right, -Product);
        Add(Product);
        Add(ProductError);
    }

    double Value() const { return High + Low; }

private:
    double High = 0;
    double Low = 0;
};

double BoundedHistoricalRatio(long double const Numerator, long double const Denominator) {
    if(Numerator == 0)
        return 0;
    if(!(Denominator > 0))
        return std::numeric_limits<double>::max();
    long double const Ratio = Numerator / Denominator;
    if(!std::isfinite(Ratio) || Ratio > std::numeric_limits<double>::max())
        return std::numeric_limits<double>::max();
    return static_cast<double>(Ratio);
}

enum class Variant { Jacobi, SymJacobi, ForwardGaussSeidel, SymmetricGaussSeidel, Ilu0 };

char const* VariantLabel(Variant const Kind) {
    switch(Kind) {
    case Variant::Jacobi:
        return "jacobi";
    case Variant::SymJacobi:
        return "sym_jacobi";
    case Variant::ForwardGaussSeidel:
        return "gs";
    case Variant::SymmetricGaussSeidel:
        return "sgs";
    case Variant::Ilu0:
        return "ilu0";
    }
    return "unknown";
}

bool ParseVariant(std::string const& Text, Variant& Kind) {
    for(Variant const Candidate : {Variant::Jacobi, Variant::SymJacobi, Variant::ForwardGaussSeidel,
                                   Variant::SymmetricGaussSeidel, Variant::Ilu0})
        if(Text == VariantLabel(Candidate)) {
            Kind = Candidate;
            return true;
        }
    return false;
}

char const* PreconditionerCodeLabel(int const Code) {
    static char const* const Labels[] = {"scalar_jacobi", "cell_block_jacobi", "cell_block_gauss_seidel",
                                         "rank_local_ilu0", "cell_block_jacobi_two_sweep",
                                         "cell_block_jacobi_four_sweep", "cell_block_jacobi_eight_sweep"};
    return Code >= 0 && Code < 7 ? Labels[Code] : "unknown";
}

struct PhaseTimes {
    double Setup = 0;
    double Matvec = 0;
    double Exchange = 0;
    double Reduction = 0;
    double Precond = 0;
    double Loop = 0;
    double Total = 0;
    unsigned long long Reductions = 0;
    unsigned long long Matvecs = 0;
    unsigned long long Applications = 0;
};

class LocalPreconditioner {
public:
    bool Setup(Variant const Kind, CaptureSystem const& System, std::vector<double> const& InverseDiagonal) {
        Which = Kind;
        Inverse = &InverseDiagonal;
        Size = System.Size;
        if(Kind == Variant::Jacobi || Kind == Variant::SymJacobi)
            return true;
        if(!BuildOwnedRows(System))
            return false;
        if(Kind == Variant::Ilu0)
            return FactorIlu0();
        return true;
    }

    void Apply(std::vector<double> const& Input, std::vector<double>& Output) const {
        Output.resize(Size);
        std::vector<double> const& Inv = *Inverse;
        if(Which == Variant::Jacobi || Which == Variant::SymJacobi) {
            for(size_t Row = 0; Row < Size; ++Row)
                Output[Row] = Input[Row] * Inv[Row];
            return;
        }
        std::vector<double> const& Coefficients = Which == Variant::Ilu0 ? Factors : Values;
        for(size_t Row = 0; Row < Size; ++Row) {
            double Value = Input[Row];
            for(size_t Entry = Offsets[Row]; Entry < Diagonal[Row]; ++Entry)
                Value -= Coefficients[Entry] * Output[Columns[Entry]];
            Output[Row] = Which == Variant::Ilu0 ? Value : Value * Inv[Row];
        }
        if(Which == Variant::ForwardGaussSeidel)
            return;
        for(size_t Row = Size; Row-- > 0;) {
            double Sum = 0;
            for(size_t Entry = Diagonal[Row] + 1; Entry < Offsets[Row + 1]; ++Entry)
                Sum += Coefficients[Entry] * Output[Columns[Entry]];
            if(Which == Variant::Ilu0)
                Output[Row] = (Output[Row] - Sum) * InverseUpperDiagonal[Row];
            else
                Output[Row] -= Sum * Inv[Row];
        }
    }

    size_t OwnedEntries = 0;
    size_t DroppedEntries = 0;
    double MinimumPivot = Nan;

private:
    bool BuildOwnedRows(CaptureSystem const& System) {
        Offsets.assign(Size + 1, 0);
        Diagonal.assign(Size, NoPosition);
        Columns.reserve(System.Nonzeros);
        Values.reserve(System.Nonzeros);
        std::vector<std::pair<std::uint32_t, double>> Row;
        for(size_t R = 0; R < Size; ++R) {
            Row.clear();
            for(size_t Entry = System.RowOffsets[R]; Entry < System.RowOffsets[R + 1]; ++Entry) {
                std::uint32_t const Column = System.Columns[Entry];
                if(Column < Size)
                    Row.emplace_back(Column, System.Values[Entry]);
                else
                    ++DroppedEntries;
            }
            std::sort(Row.begin(), Row.end(), [](auto const& L, auto const& Rt) { return L.first < Rt.first; });
            for(size_t Index = 0; Index < Row.size(); ++Index) {
                if(!Columns.empty() && Columns.size() > Offsets[R] && Columns.back() == Row[Index].first) {
                    Values.back() += Row[Index].second;
                    continue;
                }
                Columns.push_back(Row[Index].first);
                Values.push_back(Row[Index].second);
                if(Row[Index].first == R)
                    Diagonal[R] = Columns.size() - 1;
            }
            Offsets[R + 1] = Columns.size();
            if(Diagonal[R] == NoPosition)
                return false;
        }
        OwnedEntries = Columns.size() - Size;
        return true;
    }

    bool FactorIlu0() {
        Factors = Values;
        InverseUpperDiagonal.assign(Size, 0);
        std::vector<size_t> Positions(Size, NoPosition);
        double const PivotThreshold = 64 * std::numeric_limits<double>::epsilon();
        double Minimum = std::numeric_limits<double>::infinity();
        for(size_t Row = 0; Row < Size; ++Row) {
            double RowScale = 0;
            for(size_t Entry = Offsets[Row]; Entry < Offsets[Row + 1]; ++Entry) {
                Positions[Columns[Entry]] = Entry;
                RowScale = std::max(RowScale, std::abs(Values[Entry]));
            }
            if(!std::isfinite(RowScale) || RowScale == 0)
                return false;
            for(size_t Entry = Offsets[Row]; Entry < Diagonal[Row]; ++Entry) {
                size_t const Lower = Columns[Entry];
                double const Pivot = Factors[Diagonal[Lower]];
                if(!std::isfinite(Pivot) || Pivot == 0)
                    return false;
                double const Multiplier = Factors[Entry] / Pivot;
                if(!std::isfinite(Multiplier))
                    return false;
                Factors[Entry] = Multiplier;
                for(size_t Upper = Diagonal[Lower] + 1; Upper < Offsets[Lower + 1]; ++Upper) {
                    size_t const Target = Positions[Columns[Upper]];
                    if(Target == NoPosition)
                        continue;
                    double const Updated = Factors[Target] - Multiplier * Factors[Upper];
                    if(!std::isfinite(Updated))
                        return false;
                    Factors[Target] = Updated;
                }
            }
            double const Pivot = Factors[Diagonal[Row]];
            double const Normalized = std::abs(Pivot) / RowScale;
            if(!std::isfinite(Normalized) || Normalized <= PivotThreshold)
                return false;
            Minimum = std::min(Minimum, Normalized);
            InverseUpperDiagonal[Row] = 1.0 / Pivot;
            for(size_t Entry = Offsets[Row]; Entry < Offsets[Row + 1]; ++Entry)
                Positions[Columns[Entry]] = NoPosition;
        }
        MinimumPivot = Size == 0 ? Nan : Minimum;
        return true;
    }

    Variant Which = Variant::Jacobi;
    std::vector<double> const* Inverse = nullptr;
    size_t Size = 0;
    std::vector<size_t> Offsets;
    std::vector<size_t> Diagonal;
    std::vector<std::uint32_t> Columns;
    std::vector<double> Values;
    std::vector<double> Factors;
    std::vector<double> InverseUpperDiagonal;
};

enum class Branch {
    Continue, LooseMaxima, NormalTolerance, ExtremelySmallError, TinyRho, TinyAlphaOmega, RejectNonFinite,
    RejectEarlyBreakdown, RejectBreakdownMetrics
};

char const* BranchLabel(Branch const Which) {
    switch(Which) {
    case Branch::Continue:
        return "continue";
    case Branch::LooseMaxima:
        return "historical_loose_maxima";
    case Branch::NormalTolerance:
        return "historical_normal_tolerance";
    case Branch::ExtremelySmallError:
        return "historical_extremely_small_error";
    case Branch::TinyRho:
        return "historical_tiny_rho";
    case Branch::TinyAlphaOmega:
        return "historical_tiny_alpha_omega";
    case Branch::RejectNonFinite:
        return "historical_nonfinite";
    case Branch::RejectEarlyBreakdown:
        return "historical_breakdown_before_iteration_10";
    case Branch::RejectBreakdownMetrics:
        return "historical_breakdown_maxima";
    }
    return "unknown";
}

enum class Breakdown { None, TinyRho, TinyAlphaOmega, NonFinite };

struct Metrics {
    double WeightedResidualSquared = 0;
    double WeightedRhsSquared = 0;
    double HistoricalError = Nan;
    double Max0 = 0;
    double Max1 = 0;
    int Negative = 0;
    bool Finite = false;
};

struct Decision {
    bool Accept = false;
    bool Reject = false;
    Branch Which = Branch::Continue;
};

Decision ClassifyHistorical(Metrics const& M, size_t const ZeroBasedIteration, double const SquaredTolerance,
                            Breakdown const Kind = Breakdown::None, bool const CoefficientsFinite = true) {
    Decision Result;
    if(!M.Finite || !CoefficientsFinite || !std::isfinite(SquaredTolerance) || SquaredTolerance <= 0 ||
       Kind == Breakdown::NonFinite) {
        Result.Reject = true;
        Result.Which = Branch::RejectNonFinite;
        return Result;
    }
    if(Kind != Breakdown::None) {
        if(ZeroBasedIteration + 1 < MinimumBreakdownIteration) {
            Result.Reject = true;
            Result.Which = Branch::RejectEarlyBreakdown;
            return Result;
        }
        if(M.Max0 >= LooseMax0 || M.Max1 >= LooseMax1) {
            Result.Reject = true;
            Result.Which = Branch::RejectBreakdownMetrics;
            return Result;
        }
        Result.Accept = true;
        Result.Which = Kind == Breakdown::TinyRho ? Branch::TinyRho : Branch::TinyAlphaOmega;
        return Result;
    }
    if(ZeroBasedIteration >= MinimumBreakdownIteration && M.HistoricalError < LooseError && M.Max0 < LooseMax0 &&
       M.Max1 < LooseMax1) {
        Result.Accept = true;
        Result.Which = Branch::LooseMaxima;
        return Result;
    }
    if(M.HistoricalError < SquaredTolerance) {
        if(M.HistoricalError < 1e-100) {
            Result.Accept = true;
            Result.Which = Branch::ExtremelySmallError;
            return Result;
        }
        if(M.Max1 < NormalMax1 && M.Max0 < NormalMax0 &&
           ((ZeroBasedIteration > 25 && M.Max1 < 1e-10) || M.Negative < 0.5)) {
            Result.Accept = true;
            Result.Which = Branch::NormalTolerance;
        }
    }
    return Result;
}

Decision ClassifyCandidate(Metrics const& M, size_t const ZeroBasedIteration, double const SquaredTolerance) {
    Decision const Direct = ClassifyHistorical(M, ZeroBasedIteration, SquaredTolerance);
    if(Direct.Accept || Direct.Reject || M.Negative == 0)
        return Direct;
    Metrics Corrected = M;
    Corrected.Negative = 0;
    return ClassifyHistorical(Corrected, ZeroBasedIteration, SquaredTolerance);
}

// CG::DetermineHistoricalMGResidualCorrectionLimit, scale only; negative when non-finite.
double CorrectionLimitScale(double const BeforeExtent, double const UnscaledAfterExtent) {
    if(!std::isfinite(BeforeExtent) || !std::isfinite(UnscaledAfterExtent))
        return -1;
    if(BeforeExtent <= 0 || UnscaledAfterExtent >= BeforeExtent)
        return 1;
    double const MinimumAllowedExtent = RetainedFraction * BeforeExtent;
    if(UnscaledAfterExtent >= MinimumAllowedExtent)
        return 1;
    double const FullReduction = BeforeExtent - UnscaledAfterExtent;
    if(!std::isfinite(FullReduction) || FullReduction <= 0)
        return -1;
    double Scale = (BeforeExtent - MinimumAllowedExtent) / FullReduction;
    Scale = std::max(0.0, std::min(1.0, Scale));
    if(Scale > 0 && Scale < 1)
        Scale = std::nextafter(Scale, 0.0);
    return Scale;
}

// Full BuildActiveFinalCorrectionCandidate output, matching source/Radiation/RadiationDriver.cpp:484-571.
struct ActiveFinalCorrectionCandidate {
    bool Finite = false;
    std::vector<double> CorrectedDelta;
    std::vector<double> CorrectionScale;
    unsigned long long LimitedRows = 0;
    double MinimumCorrectionScale = 1.0;
    unsigned long long PreCorrectionNegativeCount = 0;
    double PreCorrectionNegativeExtent = 0;
    unsigned long long PostCorrectionNegativeCount = 0;
    double PostCorrectionNegativeExtent = 0;
    unsigned long long IntroducedNegativeCount = 0;
    unsigned long long AmplifiedNegativeCount = 0;
    // Energy diagnostics
    double PreCorrectionEnergy = 0;
    double PostCorrectionEnergy = 0;
    double ResidualEnergySum = 0;
    double AppliedCorrectionEnergy = 0;
    // Positive-floor assessment (AssessAndApplyHistoricalMGPositiveFloor)
    bool PositiveFloorApplied = false;
    bool PositiveFloorRejected = false;
    std::string PositiveFloorFailureReason;
    unsigned long long FlooredCells = 0;
    double FloorInjectedEnergy = 0;
};

ActiveFinalCorrectionCandidate BuildActiveFinalCorrectionCandidate(
    std::vector<double> const& BaseSolution,
    std::vector<double> const& Solution,
    std::vector<double> const& TrueResidual,
    std::vector<double> const& CorrectionVolume,
    size_t const UnknownsPerCell)
{
    ActiveFinalCorrectionCandidate Candidate;
    size_t const Size = Solution.size();
    if(BaseSolution.size() != Size || TrueResidual.size() != Size || CorrectionVolume.size() != Size ||
       UnknownsPerCell == 0 || Size % UnknownsPerCell != 0)
        return Candidate;
    Candidate.CorrectedDelta.resize(Size);
    Candidate.CorrectionScale.resize(Size, 1.0);
    Candidate.Finite = true;
    for(size_t Row = 0; Row < Size; ++Row) {
        double const Volume = CorrectionVolume[Row];
        double const Base = BaseSolution[Row];
        if(!std::isfinite(Volume) || Volume <= 0 || !std::isfinite(Base) || !std::isfinite(Solution[Row]) ||
           !std::isfinite(TrueResidual[Row])) {
            Candidate.Finite = false;
            break;
        }
        double const PrePhysical = Base + Solution[Row];
        double const UnscaledDelta = Solution[Row] + TrueResidual[Row] / Volume;
        double const UnscaledPhysical = Base + UnscaledDelta;
        double const Scale = CorrectionLimitScale(PrePhysical * Volume, UnscaledPhysical * Volume);
        if(Scale < 0) {
            Candidate.Finite = false;
            break;
        }
        Candidate.CorrectionScale[Row] = Scale;
        if(Scale < 1.0) {
            ++Candidate.LimitedRows;
            Candidate.MinimumCorrectionScale = std::min(Candidate.MinimumCorrectionScale, Scale);
        }
        double const DeltaStep = Scale * TrueResidual[Row] / Volume;
        Candidate.CorrectedDelta[Row] = Solution[Row] + DeltaStep;
        double const PostPhysical = Base + Candidate.CorrectedDelta[Row];
        if(!std::isfinite(Candidate.CorrectedDelta[Row]) || !std::isfinite(PrePhysical) ||
           !std::isfinite(PostPhysical)) {
            Candidate.Finite = false;
            break;
        }
        Candidate.PreCorrectionEnergy += PrePhysical * Volume;
        Candidate.PostCorrectionEnergy += PostPhysical * Volume;
        Candidate.ResidualEnergySum += TrueResidual[Row];
        Candidate.AppliedCorrectionEnergy += DeltaStep * Volume;
        if(PrePhysical < 0) {
            ++Candidate.PreCorrectionNegativeCount;
            Candidate.PreCorrectionNegativeExtent -= PrePhysical * Volume;
        }
        if(PostPhysical < 0) {
            ++Candidate.PostCorrectionNegativeCount;
            Candidate.PostCorrectionNegativeExtent -= PostPhysical * Volume;
            if(PrePhysical >= 0)
                ++Candidate.IntroducedNegativeCount;
            else if(PostPhysical < PrePhysical)
                ++Candidate.AmplifiedNegativeCount;
        }
    }
    if(!std::isfinite(Candidate.PreCorrectionNegativeExtent) ||
       !std::isfinite(Candidate.PostCorrectionNegativeExtent) ||
       !std::isfinite(Candidate.PreCorrectionEnergy) ||
       !std::isfinite(Candidate.PostCorrectionEnergy))
        Candidate.Finite = false;
    if(!Candidate.Finite)
        Candidate.CorrectedDelta.clear();
    return Candidate;
}

enum class Disposition { Commit, ContinuePositivity, DeferPositivity, RejectNonFinite, RejectPostCapNonphysical };
enum class Resolution { Converged, Restart, Rejected };
enum class Positivity { None, Cleared, Exhausted };

char const* PositivityLabel(Positivity const State) {
    return State == Positivity::None ? "none" : (State == Positivity::Cleared ? "cleared" : "exhausted");
}

struct SolveOutcome {
    bool SetupValid = true;
    bool Converged = false;
    std::string Outcome;
    std::string Reason;
    size_t Iterations = 0;
    Metrics FinalTrue;
    double EtaInf = Nan;
    unsigned long long NegativeCount = 0;
    double NegativeRatio = 0;
    Positivity PositivityState = Positivity::None;
    bool PositivityOpened = false;
    bool PositiveFloorApplied = false;
    bool PositiveFloorRejected = false;
    unsigned long long LimitedRows = 0;
    double MinimumCorrectionScale = 1.0;
    double PreCorrectionEnergy = Nan;
    double PostCorrectionEnergy = Nan;
    double EnergyBalanceRelError = Nan;
    double PostFloorTrueError = Nan;
    PhaseTimes Times;
    std::vector<double> Solution;
};

struct TraceRow {
    size_t Iteration = 0;
    int Half = 0;
    double RecError = Nan;
    double RecMax0 = Nan;
    double RecMax1 = Nan;
    int RecNegative = 0;
    double TrueError = Nan;
    double TrueMax1 = Nan;
    int TrueNegative = 0;
    double ErrorMax = Nan;
    double ErrorMaxCorrected = Nan;
    double ErrorL1Corrected = Nan;
    double EnergyErrorCorrected = Nan;
    double NegativeRatioCorrected = Nan;
    double Max0Brightness = Nan;
    double ErrorBrightness = Nan;
};

struct TraceSettings {
    bool Active = false;
    size_t Iterations = 0;
    double TightMax = 0;
    size_t RestartEvery = 0;
    size_t RecordEvery = 1;
    std::vector<double> const* Reference = nullptr;
    double ReferenceMaximum = 0;
    std::vector<TraceRow>* Rows = nullptr;
};

struct SolutionComparison {
    double RelMaxDiff = 0;
    double Max0ScaleDiff = 0;
    double VolL1Diff = 0;
    double EnergyRelDiff = 0;
};

SolutionComparison CompareSolutions(CaptureSystem const& System, std::vector<double> const& Candidate,
                                    std::vector<double> const& Reference) {
    SolutionComparison Out;
    if(Candidate.size() != Reference.size())
        return Out;
    double Scale = 0;
    for(double const Value : Reference)
        Scale = std::max(Scale, std::abs(Value));
    MPI_Allreduce(MPI_IN_PLACE, &Scale, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    double const Factor = Max0Factor * (System.UnknownsPerCell > 1 ? 3.0 : 1.0);
    double const Tiny = std::numeric_limits<double>::min() * 100;
    double Maxima[2] = {0, 0};
    double Sums[3] = {0, 0, 0};  // vol*|cand-ref|, vol*(cand-ref), vol*|ref|
    for(size_t Row = 0; Row < Reference.size(); ++Row) {
        double const Ref = Reference[Row];
        double const Diff = Candidate[Row] - Ref;
        double const AbsDiff = std::abs(Diff);
        Maxima[0] = std::max(Maxima[0], AbsDiff);
        Maxima[1] = std::max(Maxima[1], AbsDiff / (std::abs(Ref) + Tiny + Scale * Factor));
        double const Vol = System.FinalCorrectionVolume[Row];
        Sums[0] += Vol * AbsDiff;
        Sums[1] += Vol * Diff;
        Sums[2] += Vol * std::abs(Ref);
    }
    MPI_Allreduce(MPI_IN_PLACE, Maxima, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, Sums, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    Out.RelMaxDiff = Scale > 0 ? Maxima[0] / Scale : Maxima[0];
    Out.Max0ScaleDiff = Maxima[1];
    Out.VolL1Diff = Sums[2] > 0 ? Sums[0] / Sums[2] : Nan;
    Out.EnergyRelDiff = Sums[2] > 0 ? Sums[1] / Sums[2] : Nan;
    return Out;
}

// One distributed solve of one captured system, mirroring solveDistributedActiveBiCGSTAB (RadiationDriver.cpp) with
// TwoStage = false and full BuildActiveFinalCorrectionCandidate.
class DistributedReplay {
public:
    DistributedReplay(CaptureSystem const& Captured, Variant const Kind, size_t const Perturbation = 0,
                      size_t const Perturbations = 0) : System(Captured), Which(Kind), Size(Captured.Size),
        DotStart(Perturbation == 0 ? 0 : Captured.Size * Perturbation / (Perturbations + 1)),
        UseSymmetricScaling(Kind == Variant::SymJacobi && Captured.UnknownsPerCell == 1) {}

    SolveOutcome Solve() {
        SolveOutcome Result;
        double const SetupStart = MPI_Wtime();
        Diagonal.assign(Size, 0);
        InverseDiagonal.assign(Size, 0);
        bool Valid = true;
        unsigned long long MaximumRowNonzeros = 0;
        for(size_t Row = 0; Row < Size; ++Row) {
            double RowDiagonal = 0;
            unsigned long long RowNonzeros = 0;
            for(size_t Entry = System.RowOffsets[Row]; Entry < System.RowOffsets[Row + 1]; ++Entry)
                if(System.Columns[Entry] != NoColumn) {
                    ++RowNonzeros;
                    if(System.Columns[Entry] == Row)
                        RowDiagonal += System.Values[Entry];
                }
            MaximumRowNonzeros = std::max(MaximumRowNonzeros, RowNonzeros);
            if(!std::isfinite(RowDiagonal) || RowDiagonal <= 0)
                Valid = false;
            else {
                Diagonal[Row] = RowDiagonal;
                InverseDiagonal[Row] = 1.0 / RowDiagonal;
            }
        }
        Valid = AllTrue(Valid);
        TimedAllreduce(MPI_IN_PLACE, &MaximumRowNonzeros, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX);
        if(Valid && UseSymmetricScaling) {
            // FPE-safe: every Diagonal[Row] is verified finite and strictly > 0 above.
            SqrtDiagonal.resize(Size);
            InvSqrtDiagonal.resize(Size);
            for(size_t Row = 0; Row < Size; ++Row) {
                double const Root = std::sqrt(Diagonal[Row]);
                SqrtDiagonal[Row] = Root;
                InvSqrtDiagonal[Row] = 1.0 / Root;
            }
        }
        bool SetupValid = Valid && Preconditioner.Setup(Which, System, UseSymmetricScaling ? InvSqrtDiagonal : InverseDiagonal);
        SetupValid = AllTrue(SetupValid);
        Times.Setup = MPI_Wtime() - SetupStart;
        if(!SetupValid) {
            Result.SetupValid = false;
            Result.Outcome = "breakdown";
            Result.Reason = Valid ? "preconditioner_setup" : "invalid_diagonal";
            Times.Total = Times.Setup;
            Result.Times = Times;
            return Result;
        }
        double const LoopStart = MPI_Wtime();
        Run(Result);
        Times.Loop = MPI_Wtime() - LoopStart;
        Times.Total = Times.Setup + Times.Loop;
        Result.Times = Times;
        Result.FinalTrue = LastTrueMetrics;
        Result.EtaInf = LastEtaInf;
        Result.Iterations = FinalIterations;
        Result.PositivityState = PositivityState;
        Result.PositivityOpened = PositivityOpened;
        Result.PositiveFloorApplied = PositiveFloorApplied;
        Result.PositiveFloorRejected = PositiveFloorRejected;
        Result.LimitedRows = LastLimitedRows;
        Result.MinimumCorrectionScale = LastMinimumCorrectionScale;
        Result.PreCorrectionEnergy = LastPreCorrectionEnergy;
        Result.PostCorrectionEnergy = LastPostCorrectionEnergy;
        Result.EnergyBalanceRelError = LastEnergyBalanceRelError;
        Result.PostFloorTrueError = LastPostFloorTrueError;
        Result.NegativeCount = LastNegativeCount;
        Result.NegativeRatio = LastNegativeRatio;
        Result.Solution.resize(Size);
        for(size_t Row = 0; Row < Size; ++Row)
            Result.Solution[Row] = System.BaseSolution[Row] + Solution[Row];
        return Result;
    }

    void SetTrace(TraceSettings const& Settings) { Trace = Settings; }

    size_t OwnedEntries() const { return Preconditioner.OwnedEntries; }
    size_t DroppedEntries() const { return Preconditioner.DroppedEntries; }
    double MinimumPivot() const { return Preconditioner.MinimumPivot; }

private:
    void TimedAllreduce(void const* Send, void* Receive, int Count, MPI_Datatype Type, MPI_Op Op) {
        double const Start = MPI_Wtime();
        MPI_Allreduce(Send, Receive, Count, Type, Op, MPI_COMM_WORLD);
        Times.Reduction += MPI_Wtime() - Start;
        ++Times.Reductions;
    }

    bool AllTrue(bool const Value) {
        int Flag = Value ? 1 : 0;
        TimedAllreduce(MPI_IN_PLACE, &Flag, 1, MPI_INT, MPI_MIN);
        return Flag != 0;
    }

    double LocalDot(std::vector<double> const& Left, std::vector<double> const& Right) const {
        double Result = 0;
        if(DotStart == 0) {
            for(size_t Index = 0; Index < Left.size(); ++Index)
                Result += Left[Index] * Right[Index];
            return Result;
        }
        for(size_t Index = DotStart; Index < Left.size(); ++Index)
            Result += Left[Index] * Right[Index];
        for(size_t Index = 0; Index < DotStart && Index < Left.size(); ++Index)
            Result += Left[Index] * Right[Index];
        return Result;
    }

    double Dot(std::vector<double> const& Left, std::vector<double> const& Right) {
        double Local = LocalDot(Left, Right);
        double Global = 0;
        TimedAllreduce(&Local, &Global, 1, MPI_DOUBLE, MPI_SUM);
        return Global;
    }

    std::pair<double, double> DotPair(std::vector<double> const& Shared, std::vector<double> const& First,
                                      std::vector<double> const& Second) {
        if(!System.PairOmega)
            return std::make_pair(Dot(Shared, First), Dot(Shared, Second));
        double Local[2] = {LocalDot(Shared, First), LocalDot(Shared, Second)};
        double Global[2] = {0, 0};
        TimedAllreduce(Local, Global, 2, MPI_DOUBLE, MPI_SUM);
        return std::make_pair(Global[0], Global[1]);
    }

    bool StartExchange(std::vector<double> const& Input) {
        double const PackStart = MPI_Wtime();
        SendValues.resize(System.SendLocalIndices.size());
        ReceiveValues.resize(System.ReceiveRemoteSlots.size());
        for(size_t Index = 0; Index < System.SendLocalIndices.size(); ++Index)
            SendValues[Index] = Input[System.SendLocalIndices[Index]];
        Requests.assign(System.SendTransfers.size() + System.ReceiveTransfers.size(), MPI_REQUEST_NULL);
        size_t Request = 0;
        for(PeerTransfer const& Transfer : System.ReceiveTransfers)
            MPI_Irecv(ReceiveValues.data() + Transfer.Offset, Transfer.Count, MPI_DOUBLE, Transfer.Peer, ExchangeTag,
                      MPI_COMM_WORLD, &Requests[Request++]);
        for(PeerTransfer const& Transfer : System.SendTransfers)
            MPI_Isend(SendValues.data() + Transfer.Offset, Transfer.Count, MPI_DOUBLE, Transfer.Peer, ExchangeTag,
                      MPI_COMM_WORLD, &Requests[Request++]);
        Times.Exchange += MPI_Wtime() - PackStart;
        return true;
    }

    bool FinishExchange() {
        double const WaitStart = MPI_Wtime();
        if(!Requests.empty())
            MPI_Waitall(static_cast<int>(Requests.size()), Requests.data(), MPI_STATUSES_IGNORE);
        RemoteValues.assign(System.RemoteSize, 0);
        for(size_t Index = 0; Index < System.ReceiveRemoteSlots.size(); ++Index)
            RemoteValues[System.ReceiveRemoteSlots[Index]] = ReceiveValues[Index];
        Times.Exchange += MPI_Wtime() - WaitStart;
        return true;
    }

    bool MultiplyRows(std::vector<size_t> const& Rows, std::vector<double> const& Input, std::vector<double>& Output) {
        double const Start = MPI_Wtime();
        bool Valid = true;
        for(size_t const Row : Rows) {
            for(size_t Entry = System.RowOffsets[Row]; Entry < System.RowOffsets[Row + 1]; ++Entry) {
                size_t const Column = System.Columns[Entry];
                double Value = 0;
                if(Column < Size)
                    Value = Input[Column];
                else {
                    size_t const Remote = Column - Size;
                    if(Remote >= RemoteValues.size()) {
                        Valid = false;
                        continue;
                    }
                    Value = RemoteValues[Remote];
                }
                Output[Row] += System.Values[Entry] * Value;
            }
            if(!std::isfinite(Output[Row]))
                Valid = false;
        }
        Times.Matvec += MPI_Wtime() - Start;
        return Valid;
    }

    bool Multiply(std::vector<double> const& Input, std::vector<double>& Output) {
        Output.assign(Input.size(), 0);
        bool Valid = StartExchange(Input);
        if(System.OverlapLocalRows)
            Valid = MultiplyRows(System.LocalRows, Input, Output) && Valid;
        Valid = FinishExchange() && Valid;
        if(!System.OverlapLocalRows)
            Valid = MultiplyRows(System.LocalRows, Input, Output) && Valid;
        Valid = MultiplyRows(System.RemoteRows, Input, Output) && Valid;
        ++Times.Matvecs;
        return AllTrue(Valid);
    }

    bool RecomputeTrueResidual() {
        RefreshPhysical();
        bool Valid = StartExchange(PhysicalSolution);
        Valid = FinishExchange() && Valid;
        if(!AllTrue(Valid))
            return false;
        double const Start = MPI_Wtime();
        size_t const Groups = System.UnknownsPerCell;
        SampledTrueResidual.assign(Size, 0);
        RowScales.assign(Size, 0);
        std::vector<double> MaximumGroupScales(Groups, 0);
        bool Finite = true;
        auto const AccumulateRows = [&](std::vector<size_t> const& Rows) {
            for(size_t const Row : Rows) {
                AccurateAccumulator RowResidual;
                AccurateAccumulator RowScale;
                RowResidual.Add(System.VerificationRhs[Row]);
                RowScale.Add(System.VerificationScale[Row]);
                for(size_t Entry = System.RowOffsets[Row]; Entry < System.RowOffsets[Row + 1]; ++Entry) {
                    size_t const Column = System.Columns[Entry];
                    double Value = 0;
                    double const BaseValue = 0;
                    if(Column < Size)
                        Value = PhysicalSolution[Column];
                    else {
                        size_t const Remote = Column - Size;
                        if(Remote >= RemoteValues.size()) {
                            Valid = false;
                            continue;
                        }
                        Value = RemoteValues[Remote];
                    }
                    RowResidual.AddProduct(-System.Values[Entry], Value);
                    RowScale.AddProduct(std::abs(System.Values[Entry]), std::abs(BaseValue + Value));
                }
                SampledTrueResidual[Row] = RowResidual.Value();
                double const Scale = RowScale.Value();
                RowScales[Row] = Scale;
                bool const RowFinite = std::isfinite(SampledTrueResidual[Row]) && std::isfinite(Scale) && Scale >= 0;
                Finite = Finite && RowFinite;
                if(RowFinite)
                    MaximumGroupScales[Row % Groups] = std::max(MaximumGroupScales[Row % Groups], Scale);
            }
        };
        AccumulateRows(System.LocalRows);
        AccumulateRows(System.RemoteRows);
        Times.Matvec += MPI_Wtime() - Start;
        ++Times.Matvecs;
        unsigned long long Summary[3] = {Valid ? 0ULL : 1ULL, Finite ? 0ULL : 1ULL, 0ULL};
        TimedAllreduce(MPI_IN_PLACE, Summary, 3, MPI_UNSIGNED_LONG_LONG, MPI_MAX);
        TimedAllreduce(MPI_IN_PLACE, MaximumGroupScales.data(), static_cast<int>(Groups), MPI_DOUBLE, MPI_MAX);
        double BackwardError = 0;
        for(size_t Row = 0; Row < Size; ++Row) {
            if(!std::isfinite(SampledTrueResidual[Row]) || !std::isfinite(RowScales[Row]))
                continue;
            double const SafeMinimumScale = std::max(std::numeric_limits<double>::min(),
                32 * std::numeric_limits<double>::epsilon() * MaximumGroupScales[Row % Groups]);
            BackwardError = std::max(BackwardError, std::abs(SampledTrueResidual[Row]) /
                                     std::max(RowScales[Row], SafeMinimumScale));
        }
        struct DoubleRank {
            double Value;
            int Rank;
        } MaximumBackward = {Size == 0 ? -1.0 : BackwardError, WorldRank};
        TimedAllreduce(MPI_IN_PLACE, &MaximumBackward, 1, MPI_DOUBLE_INT, MPI_MAXLOC);
        unsigned char Payload[40] = {};
        double const BcastStart = MPI_Wtime();
        MPI_Bcast(Payload, 40, MPI_BYTE, MaximumBackward.Rank, MPI_COMM_WORLD);
        Times.Reduction += MPI_Wtime() - BcastStart;
        ++Times.Reductions;
        LastEtaInf = std::max(0.0, MaximumBackward.Value);
        LastTrueFinite = Summary[1] == 0;
        if(Summary[0] != 0)
            return false;
        LastTrueIteration = RequestedTrueIteration;
        for(size_t Row = 0; Row < Size; ++Row)
            ScaledValues[Row] = InverseDiagonal[Row] * SampledTrueResidual[Row];
        return LastTrueFinite && std::isfinite(std::sqrt(Dot(ScaledValues, ScaledValues)));
    }

    void RefreshPhysical() {
        for(size_t Row = 0; Row < Size; ++Row)
            PhysicalSolution[Row] = System.BaseSolution[Row] + Solution[Row];
    }

    Metrics Measure(std::vector<double> const& PhysicalResidual) {
        Metrics Result;
        std::vector<double> const& Rhs = System.VerificationRhs;
        int Valid = System.UnknownsPerCell > 0 ? 1 : 0;
        double MaximumSolution = 0;
        if(Valid != 0)
            for(size_t Row = 0; Row < Size; ++Row) {
                double const X = PhysicalSolution[Row];
                double const OldX = PreviousPhysicalSolution[Row];
                double const R = PhysicalResidual[Row];
                double const B = Rhs[Row];
                double const D = Diagonal[Row];
                if(!std::isfinite(X) || !std::isfinite(OldX) || !std::isfinite(R) || !std::isfinite(B) ||
                   !std::isfinite(D) || D <= 0) {
                    Valid = 0;
                    continue;
                }
                MaximumSolution = std::max(MaximumSolution, std::abs(X));
                Result.WeightedResidualSquared += R * R / D;
                Result.WeightedRhsSquared += B * B / D;
                if(!std::isfinite(Result.WeightedResidualSquared) || !std::isfinite(Result.WeightedRhsSquared))
                    Valid = 0;
            }
        double Weighted[2] = {Result.WeightedResidualSquared, Result.WeightedRhsSquared};
        TimedAllreduce(MPI_IN_PLACE, &Valid, 1, MPI_INT, MPI_MIN);
        TimedAllreduce(MPI_IN_PLACE, &MaximumSolution, 1, MPI_DOUBLE, MPI_MAX);
        TimedAllreduce(MPI_IN_PLACE, Weighted, 2, MPI_DOUBLE, MPI_SUM);
        Result.WeightedResidualSquared = Weighted[0];
        Result.WeightedRhsSquared = Weighted[1];
        double const Factor = Max0Factor * (System.UnknownsPerCell > 1 ? 3.0 : 1.0);
        double const Tiny = std::numeric_limits<double>::min() * 100;
        struct DoubleRank {
            double Value;
            int Rank;
        } Maxima[2] = {{Size > 0 ? 0.0 : -1.0, WorldRank}, {Size > 0 ? 0.0 : -1.0, WorldRank}};
        bool HaveMax0 = false;
        bool HaveMax1 = false;
        bool HaveNegative = false;
        if(Valid != 0)
            for(size_t Row = 0; Row < Size; ++Row) {
                double const X = PhysicalSolution[Row];
                double const Max0Denominator = std::abs(X) + Tiny + MaximumSolution * Factor;
                double const Max1Denominator = std::abs(Diagonal[Row] * (std::abs(X) + Tiny +
                                                                        MaximumSolution * Factor * 0.5));
                double Max0 = std::abs(X - PreviousPhysicalSolution[Row]) / Max0Denominator;
                double Max1 = std::abs(PhysicalResidual[Row]) / Max1Denominator;
                if(!std::isfinite(Max0))
                    Max0 = BoundedHistoricalRatio(std::abs(static_cast<long double>(X) -
                        static_cast<long double>(PreviousPhysicalSolution[Row])),
                        static_cast<long double>(Max0Denominator));
                if(!std::isfinite(Max1))
                    Max1 = BoundedHistoricalRatio(std::abs(static_cast<long double>(PhysicalResidual[Row])),
                        std::abs(static_cast<long double>(Diagonal[Row])) * (std::abs(static_cast<long double>(X)) +
                        static_cast<long double>(Tiny) + static_cast<long double>(MaximumSolution) *
                        static_cast<long double>(Factor) * 0.5L));
                if(Max0 > Maxima[0].Value || !HaveMax0) {
                    Maxima[0].Value = Max0;
                    HaveMax0 = true;
                }
                if(Max1 > Maxima[1].Value || !HaveMax1) {
                    Maxima[1].Value = Max1;
                    HaveMax1 = true;
                }
                if(!HaveNegative && X < -MaximumSolution * 1e-10)
                    HaveNegative = true;
            }
        int NegativeRank = HaveNegative ? WorldRank : std::numeric_limits<int>::max();
        TimedAllreduce(MPI_IN_PLACE, &Valid, 1, MPI_INT, MPI_MIN);
        TimedAllreduce(MPI_IN_PLACE, Maxima, 2, MPI_DOUBLE_INT, MPI_MAXLOC);
        TimedAllreduce(MPI_IN_PLACE, &NegativeRank, 1, MPI_INT, MPI_MIN);
        Result.Max0 = std::max(0.0, Maxima[0].Value);
        Result.Max1 = std::max(0.0, Maxima[1].Value);
        Result.Negative = NegativeRank == std::numeric_limits<int>::max() ? 0 : 1;
        Result.Finite = Valid != 0 && std::isfinite(Result.WeightedResidualSquared) &&
            std::isfinite(Result.WeightedRhsSquared) && Result.WeightedRhsSquared > 0;
        if(Result.Finite) {
            Result.HistoricalError = Result.WeightedResidualSquared / Result.WeightedRhsSquared;
            Result.Finite = std::isfinite(Result.HistoricalError) && std::isfinite(Result.Max0) &&
                std::isfinite(Result.Max1);
        }
        return Result;
    }

    Metrics MeasureCurrent(std::vector<double> const& PhysicalResidual) {
        RefreshPhysical();
        return Measure(PhysicalResidual);
    }

    Metrics MeasureUpdate(std::vector<double> const& Values, std::vector<double> const& FirstUpdate,
                          double const FirstScale, std::vector<double> const& SecondUpdate, double const SecondScale) {
        RefreshPhysical();
        PreviousPhysicalSolution = PhysicalSolution;
        for(size_t Row = 0; Row < PreviousPhysicalSolution.size(); ++Row) {
            if(Row < FirstUpdate.size())
                PreviousPhysicalSolution[Row] -= FirstScale * FirstUpdate[Row];
            if(Row < SecondUpdate.size())
                PreviousPhysicalSolution[Row] -= SecondScale * SecondUpdate[Row];
        }
        if(UseSymmetricScaling) {
            for(size_t Row = 0; Row < Size; ++Row)
                ScaledValues[Row] = SqrtDiagonal[Row] * Values[Row];
            return Measure(ScaledValues);
        }
        return Measure(Values);
    }

    Metrics MeasureTrue() {
        Metrics const Result = MeasureCurrent(SampledTrueResidual);
        LastTrueMetrics = Result;
        return Result;
    }

    // Full production attempt_historical_final_correction (RadiationDriver.cpp:4914-5020):
    //   1. BuildActiveFinalCorrectionCandidate (limited residual correction, retained fraction 0.5)
    //   2. Global corrected-negativity assessment & positivity continuation (3 x 10 iters)
    //   3. AssessAndApplyHistoricalMGPositiveFloor (1e-11 floor, eligibility 1e-7 cell / 1e-8 global / 1e-6 energy)
    //   4. Commit Candidate.CorrectedDelta into Solution (+ post-floor true residual if floored)
    Disposition AttemptFinalCorrection(size_t const Iterations) {
        bool LocalValid = LastTrueIteration == Iterations && LastTrueFinite &&
            SampledTrueResidual.size() == Size && System.FinalCorrectionVolume.size() == Size;
        ActiveFinalCorrectionCandidate Candidate;
        if(LocalValid) {
            Candidate = BuildActiveFinalCorrectionCandidate(
                System.BaseSolution, Solution, SampledTrueResidual, System.FinalCorrectionVolume,
                System.UnknownsPerCell);
            LocalValid = Candidate.Finite;
        }
        if(!AllTrue(LocalValid))
            return Disposition::RejectNonFinite;

        // Global extents and negativity assessment (matching AssessActiveFinalCorrectionSpectralFailure).
        size_t const Groups = System.UnknownsPerCell;
        size_t const CellCount = Size / Groups;
        double LocalMaxAbsEg = System.FixedCellMaximumAbsoluteEg;
        double LocalWorstNegEg = -1.0;
        double LocalMaxPosCellEnergy = System.FixedMaximumPositiveCellEnergy;
        double LocalPositiveEnergy = System.FixedPositiveEnergy;
        double LocalNegativeEnergy = 0;
        unsigned long long LocalNegatives = 0;
        std::vector<double> PostEg(Size, 0);
        for(size_t Cell = 0; Cell < CellCount; ++Cell) {
            double const CellVol = System.FinalCorrectionVolume[Cell * Groups];
            long double PosCellE = 0;
            for(size_t Group = 0; Group < Groups; ++Group) {
                size_t const Row = Cell * Groups + Group;
                double const Post = System.BaseSolution[Row] + Candidate.CorrectedDelta[Row];
                PostEg[Row] = Post;
                LocalMaxAbsEg = std::max(LocalMaxAbsEg, std::abs(Post));
                if(Post < 0) {
                    ++LocalNegatives;
                    LocalWorstNegEg = std::max(LocalWorstNegEg, std::abs(Post));
                    LocalNegativeEnergy -= Post * CellVol;
                }
                else
                    PosCellE += static_cast<long double>(Post) * static_cast<long double>(CellVol);
            }
            double const PosCellEDouble = static_cast<double>(PosCellE);
            LocalMaxPosCellEnergy = std::max(LocalMaxPosCellEnergy, PosCellEDouble);
            LocalPositiveEnergy += PosCellEDouble;
        }

        double MaxReduce[3] = {LocalMaxAbsEg, LocalWorstNegEg, LocalMaxPosCellEnergy};
        TimedAllreduce(MPI_IN_PLACE, MaxReduce, 3, MPI_DOUBLE, MPI_MAX);
        double EnergySums[6] = {
            Candidate.PreCorrectionEnergy, Candidate.PostCorrectionEnergy, Candidate.ResidualEnergySum,
            Candidate.AppliedCorrectionEnergy, LocalPositiveEnergy, LocalNegativeEnergy
        };
        TimedAllreduce(MPI_IN_PLACE, EnergySums, 6, MPI_DOUBLE, MPI_SUM);
        unsigned long long Counts[2] = {LocalNegatives, Candidate.LimitedRows};
        TimedAllreduce(MPI_IN_PLACE, Counts, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM);
        double MinScale = Candidate.MinimumCorrectionScale;
        TimedAllreduce(MPI_IN_PLACE, &MinScale, 1, MPI_DOUBLE, MPI_MIN);

        LastNegativeCount = Counts[0];
        LastLimitedRows = Counts[1];
        LastMinimumCorrectionScale = MinScale;
        LastNegativeRatio = MaxReduce[1] >= 0 && MaxReduce[0] > 0 ? MaxReduce[1] / MaxReduce[0] : 0;
        LastPreCorrectionEnergy = EnergySums[0];
        LastPostCorrectionEnergy = EnergySums[1];
        double const EnergyDenom = std::max(std::abs(EnergySums[1]), std::numeric_limits<double>::min() * 1e100);
        LastEnergyBalanceRelError = std::abs(EnergySums[3] - EnergySums[2]) / EnergyDenom;

        bool const RequiresRescue = MaxReduce[1] >= 0 && std::isfinite(LastNegativeRatio) &&
            LastNegativeRatio > PositivityTriggerFraction;

        // EvaluateHistoricalMGPositivityContinuation.
        bool const Opening = !ContinuationActive && RequiresRescue;
        if(!ContinuationActive) {
            if(RequiresRescue) {
                ContinuationActive = true;
                PositivityOpened = true;
                ContinuationInitialIteration = Iterations;
                return Disposition::DeferPositivity;
            }
        }
        else {
            size_t const Additional = Iterations >= ContinuationInitialIteration ?
                Iterations - ContinuationInitialIteration : 0;
            if(!RequiresRescue)
                PositivityState = Positivity::Cleared;
            else if(Additional >= PositivityBudget)
                PositivityState = Positivity::Exhausted;
            else if(Opening || (Additional > 0 && Additional % PositivityBlockIterations == 0))
                return Disposition::DeferPositivity;
            else
                return Disposition::ContinuePositivity;
        }

        // AssessAndApplyHistoricalMGPositiveFloor when committing with any negative post-correction cell.
        if(Counts[0] > 0) {
            double const GlobalMaxCellEnergy = MaxReduce[2];
            double const GlobalPosEnergy = EnergySums[4];
            if(!std::isfinite(GlobalMaxCellEnergy) || GlobalMaxCellEnergy <= 0 ||
               !std::isfinite(GlobalPosEnergy) || GlobalPosEnergy <= 0) {
                PositiveFloorRejected = true;
                return Disposition::RejectPostCapNonphysical;
            }
            double LocalMaxCellInjected = -1.0;
            double LocalInjectedSum = 0.0;
            bool FloorValid = true;
            for(size_t Cell = 0; Cell < CellCount; ++Cell) {
                double const CellVol = System.FinalCorrectionVolume[Cell * Groups];
                bool CellHasNeg = false;
                long double CellPosE = 0;
                for(size_t Group = 0; Group < Groups; ++Group) {
                    double const Extent = PostEg[Cell * Groups + Group] * CellVol;
                    if(Extent < 0)
                        CellHasNeg = true;
                    else
                        CellPosE += static_cast<long double>(Extent);
                }
                if(!CellHasNeg)
                    continue;
                double const FloorExtent = SpectralRepairFloorFraction *
                    (CellPosE > 0 ? static_cast<double>(CellPosE) :
                     GlobalMaxCellEnergy / static_cast<double>(Groups));
                if(!std::isfinite(FloorExtent) || FloorExtent <= 0) {
                    FloorValid = false;
                    break;
                }
                long double CellInj = 0;
                for(size_t Group = 0; Group < Groups; ++Group) {
                    double const Extent = PostEg[Cell * Groups + Group] * CellVol;
                    if(Extent < 0)
                        CellInj += static_cast<long double>(FloorExtent) - static_cast<long double>(Extent);
                }
                double const CellInjDouble = static_cast<double>(CellInj);
                if(!std::isfinite(CellInjDouble) || CellInjDouble <= 0) {
                    FloorValid = false;
                    break;
                }
                LocalInjectedSum += CellInjDouble;
                LocalMaxCellInjected = std::max(LocalMaxCellInjected, CellInjDouble);
            }
            if(!AllTrue(FloorValid)) {
                PositiveFloorRejected = true;
                return Disposition::RejectPostCapNonphysical;
            }
            double GlobalMaxCellInjected = LocalMaxCellInjected;
            double GlobalInjectedSum = LocalInjectedSum;
            TimedAllreduce(MPI_IN_PLACE, &GlobalMaxCellInjected, 1, MPI_DOUBLE, MPI_MAX);
            TimedAllreduce(MPI_IN_PLACE, &GlobalInjectedSum, 1, MPI_DOUBLE, MPI_SUM);
            double const CellRatio = GlobalMaxCellInjected / GlobalMaxCellEnergy;
            double const GlobalRatio = GlobalInjectedSum / GlobalPosEnergy;
            bool const Eligible = std::isfinite(CellRatio) && std::isfinite(GlobalRatio) &&
                CellRatio <= PositiveFloorSingleCellFraction &&
                GlobalRatio <= PositiveFloorGlobalFraction &&
                GlobalRatio <= PositiveFloorEnergyDiscrepancyFraction;
            if(!Eligible) {
                PositiveFloorRejected = true;
                return Disposition::RejectPostCapNonphysical;
            }
            // Apply positive floor to Candidate.CorrectedDelta.
            for(size_t Cell = 0; Cell < CellCount; ++Cell) {
                double const CellVol = System.FinalCorrectionVolume[Cell * Groups];
                bool CellHasNeg = false;
                long double CellPosE = 0;
                for(size_t Group = 0; Group < Groups; ++Group) {
                    double const Extent = PostEg[Cell * Groups + Group] * CellVol;
                    if(Extent < 0)
                        CellHasNeg = true;
                    else
                        CellPosE += static_cast<long double>(Extent);
                }
                if(!CellHasNeg)
                    continue;
                double const FloorExtent = SpectralRepairFloorFraction *
                    (CellPosE > 0 ? static_cast<double>(CellPosE) :
                     GlobalMaxCellEnergy / static_cast<double>(Groups));
                for(size_t Group = 0; Group < Groups; ++Group) {
                    size_t const Row = Cell * Groups + Group;
                    if(PostEg[Row] < 0) {
                        PostEg[Row] = FloorExtent / CellVol;
                        Candidate.CorrectedDelta[Row] = PostEg[Row] - System.BaseSolution[Row];
                    }
                }
            }
            PositiveFloorApplied = true;
            LastPostCorrectionEnergy += GlobalInjectedSum;
        }

        // Commit the final corrected delta (RadiationDriver.cpp:4991).
        Solution = std::move(Candidate.CorrectedDelta);
        if(PositiveFloorApplied) {
            RequestedTrueIteration = Iterations;
            if(!RecomputeTrueResidual())
                return Disposition::RejectNonFinite;
            Metrics const PostFloor = MeasureCurrent(SampledTrueResidual);
            LastPostFloorTrueError = PostFloor.HistoricalError;
            if(!PostFloor.Finite)
                return Disposition::RejectNonFinite;
        }
        return Disposition::Commit;
    }

    bool BlockBoundaryReached(size_t const Iterations) const {
        if(!ContinuationActive || Iterations <= ContinuationInitialIteration)
            return false;
        size_t const Additional = Iterations - ContinuationInitialIteration;
        return Additional <= PositivityBudget && Additional % PositivityBlockIterations == 0;
    }

    bool BudgetReached(size_t const Iterations) const {
        return ContinuationActive && Iterations >= ContinuationInitialIteration &&
            Iterations - ContinuationInitialIteration >= PositivityBudget;
    }

    void RestartFromTrueResidual() {
        if(UseSymmetricScaling) {
            for(size_t Row = 0; Row < Size; ++Row)
                Residual[Row] = InvSqrtDiagonal[Row] * SampledTrueResidual[Row];
        }
        else
            Residual = SampledTrueResidual;
        Shadow = Residual;
        std::fill(Direction.begin(), Direction.end(), 0);
        std::fill(MatrixDirection.begin(), MatrixDirection.end(), 0);
        RhoPrevious = 1;
        Alpha = 1;
        Omega = 1;
        ++Restarts;
    }

    void Finish(SolveOutcome& Result, bool const Converged, char const* Outcome, std::string const& Reason,
                size_t const Iterations) {
        Result.Converged = Converged;
        Result.Outcome = Outcome;
        Result.Reason = Reason;
        FinalIterations = Iterations;
    }

    Resolution FinishBreakdown(SolveOutcome& Result, Breakdown const Kind, size_t const ZeroBasedIteration) {
        size_t const Iterations = ZeroBasedIteration + 1;
        RequestedTrueIteration = Iterations;
        if(!RecomputeTrueResidual()) {
            Finish(Result, false, "rejected", "diagnostic_eta_nonfinite", Iterations);
            return Resolution::Rejected;
        }
        Metrics const Current = MeasureTrue();
        if(Current.Finite && Kind != Breakdown::None && Kind != Breakdown::NonFinite &&
           Iterations < MinimumBreakdownIteration) {
            RestartFromTrueResidual();
            return Resolution::Restart;
        }
        Decision const Verdict = ClassifyHistorical(Current, ZeroBasedIteration, System.Tolerance, Kind,
                                                    Kind != Breakdown::NonFinite);
        if(Verdict.Accept) {
            Disposition const Disp = AttemptFinalCorrection(Iterations);
            if(Disp == Disposition::DeferPositivity || Disp == Disposition::ContinuePositivity) {
                RestartFromTrueResidual();
                return Resolution::Restart;
            }
            if(Disp == Disposition::Commit) {
                Finish(Result, true, "converged", BranchLabel(Verdict.Which), Iterations);
                return Resolution::Converged;
            }
            Finish(Result, false, "rejected", Disp == Disposition::RejectPostCapNonphysical ?
                   "historical_residual_correction_post_cap_nonphysical" : "final_correction_nonfinite", Iterations);
            return Resolution::Rejected;
        }
        Finish(Result, false, "rejected", BranchLabel(Verdict.Which), Iterations);
        return Resolution::Rejected;
    }

    void ApplyPreconditioner(std::vector<double> const& Input, std::vector<double>& Output) {
        double const Start = MPI_Wtime();
        Preconditioner.Apply(Input, Output);
        Times.Precond += MPI_Wtime() - Start;
        ++Times.Applications;
    }

    bool TraceHalfStep(size_t const Iteration, int const Half, Metrics const& Recurrence) {
        TraceRow Row;
        Row.Iteration = Iteration + 1;
        Row.Half = Half;
        Row.RecError = Recurrence.HistoricalError;
        Row.RecMax0 = Recurrence.Max0;
        Row.RecMax1 = Recurrence.Max1;
        Row.RecNegative = Recurrence.Negative;
        RequestedTrueIteration = Iteration + 1;
        LastTraceTrueValid = RecomputeTrueResidual();
        Metrics True;
        if(LastTraceTrueValid)
            True = Measure(SampledTrueResidual);
        LastTraceTrueValid = LastTraceTrueValid && True.Finite;
        Row.TrueError = True.HistoricalError;
        Row.TrueMax1 = True.Max1;
        Row.TrueNegative = True.Negative;
        double const Factor = Max0Factor * (System.UnknownsPerCell > 1 ? 3.0 : 1.0);
        double const Tiny = std::numeric_limits<double>::min() * 100;
        double MaximumX = 0;
        for(size_t Index = 0; Index < Size; ++Index)
            MaximumX = std::max(MaximumX, std::abs(PhysicalSolution[Index]));
        MPI_Allreduce(MPI_IN_PLACE, &MaximumX, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        struct DoubleRank {
            double Value;
            int Rank;
        } Maxima[3] = {{-1.0, WorldRank}, {-1.0, WorldRank}, {-1.0, WorldRank}};
        double Max0Brightness = 0;
        double ErrorBrightness = 0;
        double Sums[3] = {0, 0, 0};
        double Extents[2] = {System.FixedCellMaximumAbsoluteEg, -1};
        bool const HaveReference = Trace.Reference != nullptr && Trace.Reference->size() == Size;
        for(size_t Index = 0; Index < Size; ++Index) {
            double const X = PhysicalSolution[Index];
            double const Step = std::abs(X - PreviousPhysicalSolution[Index]) / (std::abs(X) + Tiny + MaximumX * Factor);
            if(Step > Maxima[2].Value) {
                Maxima[2].Value = Step;
                Max0Brightness = MaximumX > 0 ? std::abs(X) / MaximumX : 0;
            }
            double Post = X;
            double const Volume = System.FinalCorrectionVolume[Index];
            if(LastTraceTrueValid) {
                double const Base = System.BaseSolution[Index];
                double const UnscaledDelta = Solution[Index] + SampledTrueResidual[Index] / Volume;
                double const UnscaledPhysical = Base + UnscaledDelta;
                double const Scale = CorrectionLimitScale(X * Volume, UnscaledPhysical * Volume);
                double const CorrectedDelta = Solution[Index] + std::max(Scale, 0.0) * SampledTrueResidual[Index] / Volume;
                Post = Base + CorrectedDelta;
            }
            Extents[0] = std::max(Extents[0], std::abs(Post));
            if(Post < 0)
                Extents[1] = std::max(Extents[1], std::abs(Post));
            if(HaveReference) {
                double const Reference = (*Trace.Reference)[Index];
                double const Denominator = std::abs(Reference) + Tiny + Trace.ReferenceMaximum * Factor;
                double const Raw = std::abs(X - Reference) / Denominator;
                double const Corrected = std::abs(Post - Reference) / Denominator;
                if(Raw > Maxima[0].Value)
                    Maxima[0].Value = Raw;
                if(Corrected > Maxima[1].Value) {
                    Maxima[1].Value = Corrected;
                    ErrorBrightness = Trace.ReferenceMaximum > 0 ? std::abs(Reference) / Trace.ReferenceMaximum : 0;
                }
                Sums[0] += Volume * std::abs(Post - Reference);
                Sums[1] += Volume * (Post - Reference);
                Sums[2] += Volume * std::abs(Reference);
            }
        }
        MPI_Allreduce(MPI_IN_PLACE, Maxima, 3, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, Sums, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, Extents, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        MPI_Bcast(&Max0Brightness, 1, MPI_DOUBLE, Maxima[2].Rank, MPI_COMM_WORLD);
        MPI_Bcast(&ErrorBrightness, 1, MPI_DOUBLE, Maxima[1].Rank, MPI_COMM_WORLD);
        if(HaveReference) {
            Row.ErrorMax = Maxima[0].Value;
            Row.ErrorMaxCorrected = Maxima[1].Value;
            Row.ErrorL1Corrected = Sums[2] > 0 ? Sums[0] / Sums[2] : Nan;
            Row.EnergyErrorCorrected = Sums[2] > 0 ? Sums[1] / Sums[2] : Nan;
            Row.ErrorBrightness = ErrorBrightness;
        }
        Row.NegativeRatioCorrected = Extents[1] >= 0 && Extents[0] > 0 ? Extents[1] / Extents[0] : 0;
        Row.Max0Brightness = Max0Brightness;
        if(WorldRank == 0 && Trace.Rows != nullptr)
            Trace.Rows->push_back(Row);
        return Trace.TightMax > 0 && LastTraceTrueValid && True.Max1 < Trace.TightMax &&
            Recurrence.Max0 < Trace.TightMax && True.HistoricalError < System.Tolerance;
    }

    enum class TraceStep { Continue, Restart, Stop };

    TraceStep TraceAfterFullStep(size_t const Iteration, Metrics const& Current, SolveOutcome& Result) {
        size_t const Done = Iteration + 1;
        bool const RestartDue = Trace.RestartEvery > 0 && Done % Trace.RestartEvery == 0;
        bool const Record = Done % Trace.RecordEvery == 0 || RestartDue || Done >= Trace.Iterations;
        if(Record) {
            bool const Tight = TraceHalfStep(Iteration, 1, Current);
            if(!LastTraceTrueValid || Tight) {
                Finish(Result, Tight, "traced", Tight ? "tight" : "true_residual_invalid", Done);
                return TraceStep::Stop;
            }
        }
        if(Done >= Trace.Iterations) {
            Finish(Result, true, "traced", "cap", Done);
            return TraceStep::Stop;
        }
        if(RestartDue) {
            RestartFromTrueResidual();
            return TraceStep::Restart;
        }
        return TraceStep::Continue;
    }

    void Run(SolveOutcome& Result) {
        Solution.assign(Size, 0);
        PhysicalSolution.assign(Size, 0);
        PreviousPhysicalSolution = System.BaseSolution;
        ScaledValues.assign(Size, 0);
        std::vector<double> Product;
        if(!UseSymmetricScaling) {
            if(!Multiply(Solution, Product)) {
                Finish(Result, false, "breakdown", "initial_matvec", 0);
                return;
            }
        }
        Residual.assign(Size, 0);
        Direction.assign(Size, 0);
        MatrixDirection.assign(Size, 0);
        std::vector<double> Preconditioned(Size), Intermediate(Size), PreconditionedIntermediate(Size),
            MatrixIntermediate(Size);
        std::vector<double> const NoUpdate;
        if(!UseSymmetricScaling) {
            for(size_t Row = 0; Row < Size; ++Row)
                Residual[Row] = System.Rhs[Row] - Product[Row];
            Shadow = Residual;
        }
        RequestedTrueIteration = 0;
        if(!RecomputeTrueResidual()) {
            Finish(Result, false, "breakdown", "true_initial_residual_matvec", 0);
            return;
        }
        if(UseSymmetricScaling) {
            for(size_t Row = 0; Row < Size; ++Row)
                Residual[Row] = InvSqrtDiagonal[Row] * SampledTrueResidual[Row];
        }
        else
            Residual = SampledTrueResidual;
        Shadow = Residual;
        LastTrueMetrics = MeasureCurrent(SampledTrueResidual);
        size_t const MaximumIterations = System.MaximumIterations;
        for(size_t Iteration = 0; Iteration < MaximumIterations + PositivityBudget; ++Iteration) {
            if(Iteration >= MaximumIterations && !ContinuationActive)
                break;
            double const Rho = Dot(Shadow, Residual);
            Breakdown Broken = Breakdown::None;
            if(!std::isfinite(Rho))
                Broken = Breakdown::NonFinite;
            else if(std::abs(Rho) <= TinyCoefficient)
                Broken = Breakdown::TinyRho;
            double const Beta = (Rho / RhoPrevious) * (Alpha / Omega);
            if(Broken == Breakdown::None && !std::isfinite(Beta))
                Broken = Breakdown::NonFinite;
            if(Broken != Breakdown::None) {
                Resolution const How = FinishBreakdown(Result, Broken, Iteration);
                if(How == Resolution::Restart)
                    continue;
                return;
            }
            for(size_t Row = 0; Row < Size; ++Row)
                Direction[Row] = Residual[Row] + Beta * (Direction[Row] - Omega * MatrixDirection[Row]);
            ApplyPreconditioner(Direction, Preconditioned);
            if(!Multiply(Preconditioned, MatrixDirection)) {
                Finish(Result, false, "breakdown", "direction_matvec", Iteration + 1);
                return;
            }
            if(UseSymmetricScaling)
                for(size_t Row = 0; Row < Size; ++Row)
                    MatrixDirection[Row] *= InvSqrtDiagonal[Row];
            double const Denominator = Dot(Shadow, MatrixDirection);
            if(!std::isfinite(Denominator)) {
                if(FinishBreakdown(Result, Breakdown::NonFinite, Iteration) == Resolution::Restart)
                    continue;
                return;
            }
            Alpha = std::abs(Denominator) <= TinyCoefficient ? 0.0 : Rho / Denominator;
            for(size_t Row = 0; Row < Size; ++Row) {
                Intermediate[Row] = Residual[Row] - Alpha * MatrixDirection[Row];
                Solution[Row] += Alpha * Preconditioned[Row];
            }
            Metrics Current = MeasureUpdate(Intermediate, Preconditioned, Alpha, NoUpdate, 0);
            if(!Current.Finite) {
                Finish(Result, false, "rejected", BranchLabel(Branch::RejectNonFinite), Iteration + 1);
                return;
            }
            if(Trace.Active && Trace.RecordEvery == 1) {
                bool const Tight = TraceHalfStep(Iteration, 0, Current);
                if(!LastTraceTrueValid || Tight) {
                    Finish(Result, Tight, "traced", Tight ? "tight" : "true_residual_invalid", Iteration + 1);
                    return;
                }
            }
            Decision Verdict = Trace.Active ? Decision() : ClassifyCandidate(Current, Iteration, System.Tolerance);
            if(Verdict.Reject) {
                Finish(Result, false, "rejected", BranchLabel(Verdict.Which), Iteration + 1);
                return;
            }
            if(Verdict.Accept) {
                RequestedTrueIteration = Iteration + 1;
                if(!RecomputeTrueResidual()) {
                    Finish(Result, false, "rejected", "diagnostic_eta_nonfinite", Iteration + 1);
                    return;
                }
                Current = MeasureTrue();
                Verdict = ClassifyCandidate(Current, Iteration, System.Tolerance);
                if(Verdict.Reject) {
                    Finish(Result, false, "rejected", BranchLabel(Verdict.Which), Iteration + 1);
                    return;
                }
                if(Verdict.Accept) {
                    Disposition const Disp = AttemptFinalCorrection(Iteration + 1);
                    if(Disp == Disposition::DeferPositivity) {
                        RestartFromTrueResidual();
                        continue;
                    }
                    if(Disp == Disposition::RejectNonFinite || Disp == Disposition::RejectPostCapNonphysical) {
                        Finish(Result, false, "rejected", Disp == Disposition::RejectPostCapNonphysical ?
                               "historical_residual_correction_post_cap_nonphysical" : "final_correction_nonfinite",
                               Iteration + 1);
                        return;
                    }
                    if(Disp == Disposition::Commit) {
                        Finish(Result, true, "converged", std::string("intermediate_") + BranchLabel(Verdict.Which),
                               Iteration + 1);
                        return;
                    }
                }
            }
            ApplyPreconditioner(Intermediate, PreconditionedIntermediate);
            if(!Multiply(PreconditionedIntermediate, MatrixIntermediate)) {
                Finish(Result, false, "breakdown", "intermediate_matvec", Iteration + 1);
                return;
            }
            if(UseSymmetricScaling)
                for(size_t Row = 0; Row < Size; ++Row)
                    MatrixIntermediate[Row] *= InvSqrtDiagonal[Row];
            std::pair<double, double> const OmegaProducts = DotPair(MatrixIntermediate, MatrixIntermediate,
                                                                    Intermediate);
            double const OmegaDenominator = OmegaProducts.first;
            if(!std::isfinite(OmegaDenominator)) {
                if(FinishBreakdown(Result, Breakdown::NonFinite, Iteration) == Resolution::Restart)
                    continue;
                return;
            }
            Omega = OmegaDenominator <= TinyCoefficient ? 0.0 : OmegaProducts.second / OmegaDenominator;
            Breakdown Late = Breakdown::None;
            if(!std::isfinite(Omega))
                Late = Breakdown::NonFinite;
            else if(std::abs(Alpha) < TinyCoefficient && std::abs(Omega) < TinyCoefficient)
                Late = Breakdown::TinyAlphaOmega;
            else if(std::abs(Omega) <= std::numeric_limits<double>::min())
                Late = Breakdown::TinyAlphaOmega;
            if(Late != Breakdown::None) {
                if(FinishBreakdown(Result, Late, Iteration) == Resolution::Restart)
                    continue;
                return;
            }
            for(size_t Row = 0; Row < Size; ++Row) {
                Solution[Row] += Omega * PreconditionedIntermediate[Row];
                Residual[Row] = Intermediate[Row] - Omega * MatrixIntermediate[Row];
            }
            Current = MeasureUpdate(Residual, Preconditioned, Alpha, PreconditionedIntermediate, Omega);
            if(!Current.Finite) {
                Finish(Result, false, "rejected", BranchLabel(Branch::RejectNonFinite), Iteration + 1);
                return;
            }
            if(Trace.Active) {
                TraceStep const Step = TraceAfterFullStep(Iteration, Current, Result);
                if(Step == TraceStep::Stop)
                    return;
                if(Step == TraceStep::Continue)
                    RhoPrevious = Rho;
                continue;
            }
            Verdict = ClassifyCandidate(Current, Iteration, System.Tolerance);
            if(Verdict.Reject) {
                Finish(Result, false, "rejected", BranchLabel(Verdict.Which), Iteration + 1);
                return;
            }
            bool const BlockBoundary = BlockBoundaryReached(Iteration + 1);
            bool const Budget = BudgetReached(Iteration + 1);
            if((Iteration + 1) % 50 == 0 || Verdict.Accept || BlockBoundary) {
                RequestedTrueIteration = Iteration + 1;
                if(!RecomputeTrueResidual()) {
                    Finish(Result, false, "rejected", "diagnostic_eta_nonfinite", Iteration + 1);
                    return;
                }
                Current = MeasureTrue();
                Verdict = ClassifyCandidate(Current, Iteration, System.Tolerance);
                if(Verdict.Reject) {
                    Finish(Result, false, "rejected", BranchLabel(Verdict.Which), Iteration + 1);
                    return;
                }
            }
            if(BlockBoundary && !Verdict.Accept && !Budget) {
                RestartFromTrueResidual();
                continue;
            }
            if(Verdict.Accept && !ContinuationActive)
                AcceptedBranch = Verdict.Which;
            if(Verdict.Accept || (BlockBoundary && Budget)) {
                Disposition const Disp = AttemptFinalCorrection(Iteration + 1);
                if(Disp == Disposition::DeferPositivity) {
                    RestartFromTrueResidual();
                    continue;
                }
                if(Disp == Disposition::RejectNonFinite || Disp == Disposition::RejectPostCapNonphysical) {
                    Finish(Result, false, "rejected", Disp == Disposition::RejectPostCapNonphysical ?
                           "historical_residual_correction_post_cap_nonphysical" : "final_correction_nonfinite",
                           Iteration + 1);
                    return;
                }
                if(Disp == Disposition::Commit) {
                    Finish(Result, true, "converged", BranchLabel(Verdict.Accept ? Verdict.Which : AcceptedBranch),
                           Iteration + 1);
                    return;
                }
            }
            RhoPrevious = Rho;
        }
        Finish(Result, false, "not_converged", "maximum_iterations", MaximumIterations);
    }

    CaptureSystem const& System;
    Variant Which;
    size_t Size;
    size_t DotStart;
    bool UseSymmetricScaling;
    LocalPreconditioner Preconditioner;
    PhaseTimes Times;
    std::vector<double> Diagonal;
    std::vector<double> InverseDiagonal;
    std::vector<double> SqrtDiagonal;
    std::vector<double> InvSqrtDiagonal;
    std::vector<double> Solution;
    std::vector<double> PhysicalSolution;
    std::vector<double> PreviousPhysicalSolution;
    std::vector<double> SampledTrueResidual;
    std::vector<double> RowScales;
    std::vector<double> ScaledValues;
    std::vector<double> Residual;
    std::vector<double> Shadow;
    std::vector<double> Direction;
    std::vector<double> MatrixDirection;
    std::vector<double> SendValues;
    std::vector<double> ReceiveValues;
    std::vector<double> RemoteValues;
    std::vector<MPI_Request> Requests;
    double RhoPrevious = 1;
    double Alpha = 1;
    double Omega = 1;
    size_t RequestedTrueIteration = 0;
    size_t LastTrueIteration = NoPosition;
    bool LastTrueFinite = false;
    double LastEtaInf = Nan;
    Metrics LastTrueMetrics;
    bool ContinuationActive = false;
    bool PositivityOpened = false;
    bool PositiveFloorApplied = false;
    bool PositiveFloorRejected = false;
    size_t ContinuationInitialIteration = 0;
    Positivity PositivityState = Positivity::None;
    Branch AcceptedBranch = Branch::Continue;
    unsigned long long LastNegativeCount = 0;
    unsigned long long LastLimitedRows = 0;
    double LastMinimumCorrectionScale = 1.0;
    double LastPreCorrectionEnergy = Nan;
    double LastPostCorrectionEnergy = Nan;
    double LastEnergyBalanceRelError = Nan;
    double LastPostFloorTrueError = Nan;
    double LastNegativeRatio = 0;
    size_t FinalIterations = 0;
    size_t Restarts = 0;
    TraceSettings Trace;
    bool LastTraceTrueValid = true;
};

struct VariantRecord {
    Variant Kind = Variant::Jacobi;
    bool SetupValid = true;
    std::vector<size_t> Iterations;
    std::vector<std::vector<double>> Maxima;
    SolveOutcome First;
    double MinimumPivot = Nan;
    unsigned long long OwnedEntries = 0;
    unsigned long long DroppedEntries = 0;
    double MaximumSolutionDifference = 0;
    double Max0ScaleDiffWorst = 0;
    double VolL1DiffWorst = 0;
    double EnergyRelDiffWorst = 0;
    double EnergyBalanceRelWorst = 0;
    double TrueErrorWorst = 0;
    size_t PositivityOpens = 0;
    size_t FloorAppliedCount = 0;
    size_t FloorRejectedCount = 0;
    std::vector<size_t> PerturbedIterations;
    size_t PerturbedFailures = 0;
};

struct GrandSummary {
    size_t SystemsRun = 0;
    size_t JacobiMedianSum = 0;
    size_t SymMedianSum = 0;
    size_t JacobiFailures = 0;
    size_t SymFailures = 0;
    size_t JacobiPositivityOpens = 0;
    size_t SymPositivityOpens = 0;
    size_t SymFloorApplied = 0;
    size_t SymFloorRejected = 0;
    double SymWorstEnergyRelDiff = 0;
    double SymWorstEnergyBalanceRel = 0;
    double SymWorstVolL1Diff = 0;
    double SymWorstMax0ScaleDiff = 0;
    double SymWorstTrueError = 0;
};

size_t MedianCount(size_t const ProductionOrder, std::vector<size_t> Counts) {
    Counts.push_back(ProductionOrder);
    std::sort(Counts.begin(), Counts.end());
    return Counts[Counts.size() / 2];
}

enum TimerIndex { TimerTotal, TimerSetup, TimerLoop, TimerMatvec, TimerExchange, TimerReduction, TimerPrecond,
                  TimerCount };

std::vector<double> ReduceMaxima(PhaseTimes const& Times) {
    double Local[TimerCount] = {Times.Total, Times.Setup, Times.Loop, Times.Matvec, Times.Exchange, Times.Reduction,
                                Times.Precond};
    std::vector<double> Global(TimerCount, 0);
    MPI_Reduce(Local, Global.data(), TimerCount, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    return Global;
}

size_t MedianRepeat(std::vector<std::vector<double>> const& Maxima) {
    std::vector<size_t> Order(Maxima.size());
    for(size_t Index = 0; Index < Order.size(); ++Index)
        Order[Index] = Index;
    std::sort(Order.begin(), Order.end(), [&](size_t L, size_t R) { return Maxima[L][TimerTotal] <
                                                                         Maxima[R][TimerTotal]; });
    return Order[Order.size() / 2];
}

std::vector<std::string> SplitList(std::string const& Text) {
    std::vector<std::string> Parts;
    std::stringstream Stream(Text);
    std::string Part;
    while(std::getline(Stream, Part, ','))
        if(!Part.empty())
            Parts.push_back(Part);
    return Parts;
}

int ReadHeaderAllRanksWritten(std::string const& Directory) {
    std::FILE* File = std::fopen((Directory + "/header.txt").c_str(), "r");
    if(File == nullptr)
        return -1;
    char Line[512];
    int Result = -1;
    while(std::fgets(Line, sizeof(Line), File) != nullptr)
        if(std::strncmp(Line, "all_ranks_written=", 18) == 0)
            Result = std::atoi(Line + 18);
    std::fclose(File);
    return Result;
}

void Usage() {
    if(WorldRank == 0)
        std::fprintf(stderr,
                     "usage: p1_replay_sym [<capture_root>] [--sym] [--all-13] [--data-root=/data/users/elads]\n"
                     "                     [--systems=a,b] [--variants=jacobi,sym_jacobi,gs,sgs,ilu0]\n"
                     "                     [--repeats=N] [--perturbations=N] [--expect=name:iterations,...] [--fpe]\n"
                     "                     [--stop-study=<dir> ...]\n");
}

void PrintOrderLine(std::string const& SystemLabel, Variant const Kind, int const Order, SolveOutcome const& Out,
                    SolutionComparison const& Comp) {
    if(WorldRank != 0)
        return;
    std::printf("P1_SYM_ORDER system=%s variant=%s order=%d iterations=%zu converged=%d outcome=%s reason=%s "
                "positivity_opened=%d positivity=%s floor_applied=%d floor_rejected=%d final_error=%.6g "
                "final_max0=%.6g final_max1=%.6g eta_inf=%.6g energy_post=%.12g energy_balance_rel=%.6g "
                "energy_rel_diff=%.6g vol_l1_diff=%.6g max0_scale_diff=%.6g solution_rel_diff=%.6g "
                "limited_rows=%llu min_scale=%.6g negatives=%llu negative_ratio=%.6g\n",
                SystemLabel.c_str(), VariantLabel(Kind), Order, Out.Iterations, Out.Converged ? 1 : 0,
                Out.Outcome.c_str(), Out.Reason.c_str(), Out.PositivityOpened ? 1 : 0,
                PositivityLabel(Out.PositivityState), Out.PositiveFloorApplied ? 1 : 0,
                Out.PositiveFloorRejected ? 1 : 0, Out.FinalTrue.HistoricalError, Out.FinalTrue.Max0,
                Out.FinalTrue.Max1, Out.EtaInf, Out.PostCorrectionEnergy, Out.EnergyBalanceRelError,
                Comp.EnergyRelDiff, Comp.VolL1Diff, Comp.Max0ScaleDiff, Comp.RelMaxDiff, Out.LimitedRows,
                Out.MinimumCorrectionScale, Out.NegativeCount, Out.NegativeRatio);
}

void ReplaySystem(std::string const& Root, std::string const& Name, std::string const& DisplayName,
                  std::vector<Variant> const& Variants, int const Repeats, int const Perturbations,
                  std::map<std::string, long> const& Expected, bool const SymReport, GrandSummary& Grand) {
    std::string const Directory = Root + "/" + Name;
    MPI_Barrier(MPI_COMM_WORLD);
    double const LoadStart = MPI_Wtime();
    CaptureSystem System;
    System.Name = DisplayName;
    std::string const Error = LoadRankFile(Directory + "/rank_" + std::to_string(WorldRank) + ".bin", System);
    bool const Loaded = Error.empty() && System.UnmappedColumns == 0;
    double LoadSeconds = MPI_Wtime() - LoadStart;
    MPI_Allreduce(MPI_IN_PLACE, &LoadSeconds, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    struct IntRank {
        int Value;
        int Rank;
    } Failure = {Loaded ? 0 : 1, WorldRank};
    MPI_Allreduce(MPI_IN_PLACE, &Failure, 1, MPI_2INT, MPI_MAXLOC, MPI_COMM_WORLD);
    if(Failure.Value != 0) {
        if(WorldRank == Failure.Rank)
            std::printf("P1_REPLAY_SKIP system=%s rank=%d reason=\"%s\" unmapped_columns=%zu\n", DisplayName.c_str(),
                        WorldRank, Error.empty() ? "unmapped solver columns" : Error.c_str(), System.UnmappedColumns);
        std::fflush(stdout);
        return;
    }
    unsigned long long Counts[3] = {System.Size, System.Nonzeros, System.Size == 0 ? 1ULL : 0ULL};
    MPI_Allreduce(MPI_IN_PLACE, Counts, 3, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    unsigned long long MaximumRows = System.Size;
    MPI_Allreduce(MPI_IN_PLACE, &MaximumRows, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    int const AllRanksWritten = WorldRank == 0 ? ReadHeaderAllRanksWritten(Directory) : 0;

    std::vector<VariantRecord> Records(Variants.size());
    for(size_t Index = 0; Index < Variants.size(); ++Index)
        Records[Index].Kind = Variants[Index];
    std::vector<double> ReferenceSolution;
    for(int Repeat = 0; Repeat < Repeats; ++Repeat)
        for(size_t Step = 0; Step < Variants.size(); ++Step) {
            size_t const Index = (Step + static_cast<size_t>(Repeat)) % Variants.size();
            VariantRecord& Record = Records[Index];
            if(!Record.SetupValid)
                continue;
            MPI_Barrier(MPI_COMM_WORLD);
            DistributedReplay Replay(System, Record.Kind);
            SolveOutcome Outcome = Replay.Solve();
            std::vector<double> const Maxima = ReduceMaxima(Outcome.Times);
            if(!Outcome.SetupValid) {
                Record.SetupValid = false;
                Record.First = Outcome;
                continue;
            }
            Record.Iterations.push_back(Outcome.Iterations);
            Record.Maxima.push_back(Maxima);
            if(Record.Iterations.size() == 1) {
                unsigned long long Entries[2] = {Replay.OwnedEntries(), Replay.DroppedEntries()};
                MPI_Allreduce(MPI_IN_PLACE, Entries, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
                Record.OwnedEntries = Entries[0];
                Record.DroppedEntries = Entries[1];
                double Pivot = std::isfinite(Replay.MinimumPivot()) ? Replay.MinimumPivot() :
                    std::numeric_limits<double>::infinity();
                MPI_Allreduce(MPI_IN_PLACE, &Pivot, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
                Record.MinimumPivot = Pivot;
                if(Record.Kind == Variant::Jacobi)
                    ReferenceSolution = Outcome.Solution;
                SolutionComparison const Comp = CompareSolutions(System, Outcome.Solution, ReferenceSolution);
                Record.MaximumSolutionDifference = Comp.RelMaxDiff;
                Record.Max0ScaleDiffWorst = std::max(Record.Max0ScaleDiffWorst, Comp.Max0ScaleDiff);
                if(std::isfinite(Comp.VolL1Diff))
                    Record.VolL1DiffWorst = std::max(Record.VolL1DiffWorst, Comp.VolL1Diff);
                if(std::isfinite(Comp.EnergyRelDiff))
                    Record.EnergyRelDiffWorst = std::max(Record.EnergyRelDiffWorst, std::abs(Comp.EnergyRelDiff));
                if(std::isfinite(Outcome.EnergyBalanceRelError))
                    Record.EnergyBalanceRelWorst = std::max(Record.EnergyBalanceRelWorst, Outcome.EnergyBalanceRelError);
                if(std::isfinite(Outcome.FinalTrue.HistoricalError))
                    Record.TrueErrorWorst = std::max(Record.TrueErrorWorst, Outcome.FinalTrue.HistoricalError);
                if(Outcome.PositivityOpened)
                    ++Record.PositivityOpens;
                if(Outcome.PositiveFloorApplied)
                    ++Record.FloorAppliedCount;
                if(Outcome.PositiveFloorRejected)
                    ++Record.FloorRejectedCount;
                if(SymReport)
                    PrintOrderLine(DisplayName, Record.Kind, 0, Outcome, Comp);
                Outcome.Solution.clear();
                Record.First = Outcome;
            }
        }
    // Round-off band across rotated dot-product orders (k = 1..Perturbations; with order 0 that is Perturbations+1 orders).
    for(int Perturbation = 1; Perturbation <= Perturbations; ++Perturbation)
        for(size_t Step = 0; Step < Variants.size(); ++Step) {
            size_t const Index = (Step + static_cast<size_t>(Perturbation)) % Variants.size();
            VariantRecord& Record = Records[Index];
            if(!Record.SetupValid)
                continue;
            MPI_Barrier(MPI_COMM_WORLD);
            DistributedReplay Replay(System, Record.Kind, static_cast<size_t>(Perturbation),
                                     static_cast<size_t>(Perturbations));
            SolveOutcome const Outcome = Replay.Solve();
            Record.PerturbedIterations.push_back(Outcome.Iterations);
            if(!Outcome.Converged || Outcome.PositivityState == Positivity::Exhausted || Outcome.PositiveFloorRejected)
                ++Record.PerturbedFailures;
            if(Outcome.PositivityOpened)
                ++Record.PositivityOpens;
            if(Outcome.PositiveFloorApplied)
                ++Record.FloorAppliedCount;
            if(Outcome.PositiveFloorRejected)
                ++Record.FloorRejectedCount;
            SolutionComparison const Comp = CompareSolutions(System, Outcome.Solution, ReferenceSolution);
            Record.Max0ScaleDiffWorst = std::max(Record.Max0ScaleDiffWorst, Comp.Max0ScaleDiff);
            if(std::isfinite(Comp.VolL1Diff))
                Record.VolL1DiffWorst = std::max(Record.VolL1DiffWorst, Comp.VolL1Diff);
            if(std::isfinite(Comp.EnergyRelDiff))
                Record.EnergyRelDiffWorst = std::max(Record.EnergyRelDiffWorst, std::abs(Comp.EnergyRelDiff));
            if(std::isfinite(Outcome.EnergyBalanceRelError))
                Record.EnergyBalanceRelWorst = std::max(Record.EnergyBalanceRelWorst, Outcome.EnergyBalanceRelError);
            if(std::isfinite(Outcome.FinalTrue.HistoricalError))
                Record.TrueErrorWorst = std::max(Record.TrueErrorWorst, Outcome.FinalTrue.HistoricalError);
            if(SymReport)
                PrintOrderLine(DisplayName, Record.Kind, Perturbation, Outcome, Comp);
        }
    if(WorldRank != 0)
        return;

    VariantRecord const* Reference = nullptr;
    for(VariantRecord const& Record : Records)
        if(Record.Kind == Variant::Jacobi && Record.SetupValid && !Record.Iterations.empty())
            Reference = &Record;
    double ReferencePerIteration = 0;
    double ReferenceTotal = 0;
    double ReferenceSetup = 0;
    size_t ReferenceIterations = 0;
    size_t ReferenceMedianIterations = 0;
    if(Reference != nullptr) {
        size_t const Median = MedianRepeat(Reference->Maxima);
        ReferenceIterations = Reference->Iterations[Median];
        ReferenceTotal = Reference->Maxima[Median][TimerTotal];
        ReferenceSetup = Reference->Maxima[Median][TimerSetup];
        ReferencePerIteration = ReferenceIterations > 0 ? Reference->Maxima[Median][TimerLoop] /
            static_cast<double>(ReferenceIterations) : 0;
        ReferenceMedianIterations = MedianCount(ReferenceIterations, Reference->PerturbedIterations);
    }
    long const Expect = Expected.count(Name) != 0 ? Expected.at(Name) :
                        (Expected.count(DisplayName) != 0 ? Expected.at(DisplayName) : -1);
    std::string BestVariant = "none";
    double BestRatio = std::numeric_limits<double>::infinity();
    ++Grand.SystemsRun;
    for(VariantRecord const& Record : Records) {
        if(!Record.SetupValid || Record.Iterations.empty()) {
            std::printf("P1_REPLAY system=%s variant=%s setup_failed=1 reason=%s\n", DisplayName.c_str(),
                        VariantLabel(Record.Kind), Record.First.Reason.c_str());
            continue;
        }
        size_t const Median = MedianRepeat(Record.Maxima);
        std::vector<double> const& M = Record.Maxima[Median];
        size_t const Iterations = Record.Iterations[Median];
        bool Deterministic = true;
        double MinimumTotal = M[TimerTotal];
        double MaximumTotal = M[TimerTotal];
        for(size_t Repeat = 0; Repeat < Record.Iterations.size(); ++Repeat) {
            Deterministic = Deterministic && Record.Iterations[Repeat] == Record.Iterations.front();
            MinimumTotal = std::min(MinimumTotal, Record.Maxima[Repeat][TimerTotal]);
            MaximumTotal = std::max(MaximumTotal, Record.Maxima[Repeat][TimerTotal]);
        }
        double const PerIterationDivisor = Iterations > 0 ? static_cast<double>(Iterations) : 1.0;
        double const PerIteration = M[TimerLoop] / PerIterationDivisor;
        double const MatvecPerIteration = M[TimerMatvec] / PerIterationDivisor;
        double const ExchangePerIteration = M[TimerExchange] / PerIterationDivisor;
        double const ReductionPerIteration = M[TimerReduction] / PerIterationDivisor;
        double const PrecondPerIteration = M[TimerPrecond] / PerIterationDivisor;
        double const Overhead = ReferencePerIteration > 0 ? PerIteration / ReferencePerIteration - 1 : Nan;
        double const BreakEvenCut = std::isfinite(Overhead) ? Overhead / (1 + Overhead) : Nan;
        double const IterationCut = ReferenceIterations > 0 ?
            1 - static_cast<double>(Iterations) / static_cast<double>(ReferenceIterations) : Nan;
        double const TimeRatio = ReferenceTotal > 0 ? M[TimerTotal] / ReferenceTotal : Nan;
        size_t const MedianIterations = MedianCount(Iterations, Record.PerturbedIterations);
        size_t MinimumIterations = Iterations;
        size_t MaximumIterations = Iterations;
        for(size_t const Count : Record.PerturbedIterations) {
            MinimumIterations = std::min(MinimumIterations, Count);
            MaximumIterations = std::max(MaximumIterations, Count);
        }
        double const MedianCut = ReferenceMedianIterations > 0 ?
            1 - static_cast<double>(MedianIterations) / static_cast<double>(ReferenceMedianIterations) : Nan;
        double const ReferenceMedianTotal = ReferenceSetup + ReferencePerIteration *
            static_cast<double>(ReferenceMedianIterations);
        double const MedianNetSaving = ReferenceMedianTotal > 0 ? 1 - (M[TimerSetup] + PerIteration *
            static_cast<double>(MedianIterations)) / ReferenceMedianTotal : Nan;
        SolveOutcome const& First = Record.First;
        std::string Match = "n/a";
        if(Record.Kind == Variant::Jacobi && Expect >= 0) {
            long const Difference = static_cast<long>(Iterations) - Expect;
            long const Absolute = Difference < 0 ? -Difference : Difference;
            Match = Absolute == 0 ? "exact" : (Absolute <= std::max(3L, Expect / 20) ? "close" : "off");
        }
        if(First.Converged && First.PositivityState != Positivity::Exhausted && !First.PositiveFloorRejected &&
           TimeRatio < BestRatio) {
            BestRatio = TimeRatio;
            BestVariant = VariantLabel(Record.Kind);
        }
        double const OwnedFraction = Counts[1] > 0 ? static_cast<double>(Record.OwnedEntries) /
            static_cast<double>(Counts[1]) : 0;
        double const DroppedFraction = Counts[1] > 0 ? static_cast<double>(Record.DroppedEntries) /
            static_cast<double>(Counts[1]) : 0;

        if(Record.Kind == Variant::Jacobi) {
            Grand.JacobiMedianSum += MedianIterations;
            Grand.JacobiFailures += Record.PerturbedFailures + (First.Converged ? 0 : 1);
            Grand.JacobiPositivityOpens += Record.PositivityOpens;
        }
        else if(Record.Kind == Variant::SymJacobi) {
            Grand.SymMedianSum += MedianIterations;
            Grand.SymFailures += Record.PerturbedFailures + (First.Converged ? 0 : 1);
            Grand.SymPositivityOpens += Record.PositivityOpens;
            Grand.SymFloorApplied += Record.FloorAppliedCount;
            Grand.SymFloorRejected += Record.FloorRejectedCount;
            Grand.SymWorstEnergyRelDiff = std::max(Grand.SymWorstEnergyRelDiff, Record.EnergyRelDiffWorst);
            Grand.SymWorstEnergyBalanceRel = std::max(Grand.SymWorstEnergyBalanceRel, Record.EnergyBalanceRelWorst);
            Grand.SymWorstVolL1Diff = std::max(Grand.SymWorstVolL1Diff, Record.VolL1DiffWorst);
            Grand.SymWorstMax0ScaleDiff = std::max(Grand.SymWorstMax0ScaleDiff, Record.Max0ScaleDiffWorst);
            Grand.SymWorstTrueError = std::max(Grand.SymWorstTrueError, Record.TrueErrorWorst);
        }

        std::printf("P1_REPLAY system=%s variant=%s production=%d iterations=%zu expected=%ld match=%s converged=%d "
                    "outcome=%s reason=%s positivity=%s positivity_opens=%zu floor_applied=%zu floor_rejected=%zu "
                    "deterministic=%d setup_s=%.6g loop_s=%.6g total_s=%.6g per_iter_ms=%.6g matvec_ms=%.6g "
                    "precond_ms=%.6g reduction_ms=%.6g exchange_ms=%.6g other_ms=%.6g final_error=%.6g "
                    "true_error_worst=%.6g tolerance=%.6g final_max0=%.6g final_max1=%.6g eta_inf=%.6g "
                    "negatives=%llu negative_ratio=%.6g solution_rel_diff=%.6g max0_scale_diff_worst=%.6g "
                    "vol_l1_diff_worst=%.6g energy_rel_diff_worst=%.6g energy_balance_rel_worst=%.6g "
                    "overhead_c=%.6g breakeven_cut=%.6g iteration_cut=%.6g time_ratio=%.6g net_saving=%.6g "
                    "repeats=%zu spread=%.6g owned_offdiag_fraction=%.6g dropped_offrank_fraction=%.6g min_pivot=%.6g "
                    "perturbations=%zu iter_min=%zu iter_median=%zu iter_max=%zu perturbed_failures=%zu "
                    "median_cut=%.6g median_net_saving=%.6g\n",
                    DisplayName.c_str(), VariantLabel(Record.Kind), Record.Kind == Variant::Jacobi ? 1 : 0, Iterations,
                    Record.Kind == Variant::Jacobi ? Expect : -1L, Match.c_str(), First.Converged ? 1 : 0,
                    First.Outcome.c_str(), First.Reason.c_str(), PositivityLabel(First.PositivityState),
                    Record.PositivityOpens, Record.FloorAppliedCount, Record.FloorRejectedCount,
                    Deterministic ? 1 : 0, M[TimerSetup], M[TimerLoop], M[TimerTotal], 1e3 * PerIteration,
                    1e3 * MatvecPerIteration, 1e3 * PrecondPerIteration, 1e3 * ReductionPerIteration,
                    1e3 * ExchangePerIteration, 1e3 * (PerIteration - MatvecPerIteration - PrecondPerIteration -
                    ReductionPerIteration - ExchangePerIteration), First.FinalTrue.HistoricalError,
                    Record.TrueErrorWorst, System.Tolerance, First.FinalTrue.Max0, First.FinalTrue.Max1, First.EtaInf,
                    First.NegativeCount, First.NegativeRatio, Record.MaximumSolutionDifference,
                    Record.Max0ScaleDiffWorst, Record.VolL1DiffWorst, Record.EnergyRelDiffWorst,
                    Record.EnergyBalanceRelWorst, Overhead, BreakEvenCut, IterationCut, TimeRatio,
                    std::isfinite(TimeRatio) ? 1 - TimeRatio : Nan, Record.Iterations.size(),
                    MinimumTotal > 0 ? (MaximumTotal - MinimumTotal) / MinimumTotal : 0.0, OwnedFraction,
                    DroppedFraction, Record.MinimumPivot, Record.PerturbedIterations.size(), MinimumIterations,
                    MedianIterations, MaximumIterations, Record.PerturbedFailures, MedianCut, MedianNetSaving);
    }
    std::printf("P1_REPLAY_SYSTEM system=%s kind=%s index=%llu ranks=%d rows=%llu nonzeros=%llu empty_ranks=%llu "
                "rows_max=%llu captured_preconditioner=%s unknowns_per_cell=%zu pair_omega=%d overlap=%d time=%.17g "
                "event_tick=%llu all_ranks_written=%d load_s=%.4g production_iterations=%zu expected=%ld "
                "best_variant=%s best_time_ratio=%.6g\n",
                DisplayName.c_str(), System.Kind == 0 ? "dense" : "sparse", static_cast<unsigned long long>(System.Index),
                WorldSize, Counts[0], Counts[1], Counts[2], MaximumRows, PreconditionerCodeLabel(System.Preconditioner),
                System.UnknownsPerCell, System.PairOmega ? 1 : 0, System.OverlapLocalRows ? 1 : 0, System.Time,
                static_cast<unsigned long long>(System.EventTick), AllRanksWritten, LoadSeconds, ReferenceIterations,
                Expect, BestVariant.c_str(), BestRatio);
    if(System.Preconditioner != 0 || System.UnknownsPerCell != 1)
        std::printf("P1_REPLAY_WARNING system=%s captured preconditioner %s with unknowns_per_cell=%zu is not scalar "
                    "Jacobi; the jacobi/sym_jacobi variant is then not the production preconditioner\n",
                    DisplayName.c_str(), PreconditionerCodeLabel(System.Preconditioner), System.UnknownsPerCell);
    std::fflush(stdout);
}

struct StudyOptions {
    std::string OutputDirectory;
    Variant StudyVariant = Variant::Jacobi;
    int Perturbations = 8;
    size_t TraceIterations = 600;
    size_t ReferenceIterations = 2500;
    double TraceTight = 1e-9;
    double ReferenceTight = 1e-10;
    size_t RestartEvery = 200;
};

void WriteTraceRows(std::FILE* File, std::string const& Name, std::string const& Label,
                    std::vector<TraceRow> const& Rows) {
    for(TraceRow const& Row : Rows)
        std::fprintf(File, "%s,%s,%zu,%d,%.17g,%.17g,%.17g,%d,%.17g,%.17g,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                     Name.c_str(), Label.c_str(), Row.Iteration, Row.Half, Row.RecError, Row.RecMax0, Row.RecMax1,
                     Row.RecNegative, Row.TrueError, Row.TrueMax1, Row.TrueNegative, Row.ErrorMax,
                     Row.ErrorMaxCorrected, Row.ErrorL1Corrected, Row.EnergyErrorCorrected,
                     Row.NegativeRatioCorrected, Row.Max0Brightness, Row.ErrorBrightness);
}

void StudySystem(std::string const& Root, std::string const& Name, std::string const& DisplayName,
                 StudyOptions const& Options) {
    std::string const Directory = Root + "/" + Name;
    MPI_Barrier(MPI_COMM_WORLD);
    CaptureSystem System;
    System.Name = DisplayName;
    std::string const Error = LoadRankFile(Directory + "/rank_" + std::to_string(WorldRank) + ".bin", System);
    int Failure = Error.empty() && System.UnmappedColumns == 0 ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, &Failure, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(Failure != 0) {
        if(!Error.empty() || System.UnmappedColumns != 0)
            std::printf("P1_STOP_SKIP system=%s rank=%d reason=\"%s\"\n", DisplayName.c_str(), WorldRank, Error.c_str());
        std::fflush(stdout);
        return;
    }
    std::FILE* File = nullptr;
    if(WorldRank == 0) {
        std::string SafeName = DisplayName;
        std::replace(SafeName.begin(), SafeName.end(), '/', '_');
        File = std::fopen((Options.OutputDirectory + "/stop_trace_" + SafeName + "_" +
                           VariantLabel(Options.StudyVariant) + ".csv").c_str(), "w");
        if(File != nullptr)
            std::fprintf(File, "system,order,iteration,half,rec_error,rec_max0,rec_max1,rec_negative,true_error,"
                               "true_max1,true_negative,error_max,error_max_corrected,error_l1_corrected,"
                               "energy_error_corrected,negative_ratio_corrected,max0_brightness,error_brightness\n");
    }
    double const Factor = Max0Factor * (System.UnknownsPerCell > 1 ? 3.0 : 1.0);
    double const Tiny = std::numeric_limits<double>::min() * 100;
    std::vector<double> References[2];
    for(int Which = 0; Which < 2; ++Which) {
        std::vector<TraceRow> Rows;
        TraceSettings Settings;
        Settings.Active = true;
        Settings.Iterations = Options.ReferenceIterations;
        Settings.TightMax = Options.ReferenceTight;
        Settings.RestartEvery = Options.RestartEvery;
        Settings.RecordEvery = 10;
        Settings.Rows = &Rows;
        MPI_Barrier(MPI_COMM_WORLD);
        double const Start = MPI_Wtime();
        DistributedReplay Replay(System, Variant::Jacobi, Which == 0 ? 0 : 1, Which == 0 ? 0 : 2);
        Replay.SetTrace(Settings);
        SolveOutcome Outcome = Replay.Solve();
        References[Which] = Outcome.Solution;
        double const Seconds = MPI_Wtime() - Start;
        if(WorldRank == 0) {
            TraceRow const Last = Rows.empty() ? TraceRow() : Rows.back();
            std::printf("P1_STOP_REFERENCE system=%s order=%s iterations=%zu outcome=%s reason=%s true_error=%.6g "
                        "true_max1=%.6g max0=%.6g seconds=%.4g\n", DisplayName.c_str(), Which == 0 ? "refA" : "refB",
                        Outcome.Iterations, Outcome.Outcome.c_str(), Outcome.Reason.c_str(), Last.TrueError,
                        Last.TrueMax1, Last.RecMax0, Seconds);
            if(File != nullptr)
                WriteTraceRows(File, DisplayName, Which == 0 ? "refA" : "refB", Rows);
        }
    }
    double ReferenceMaximum = 0;
    for(double const Value : References[0])
        ReferenceMaximum = std::max(ReferenceMaximum, std::abs(Value));
    MPI_Allreduce(MPI_IN_PLACE, &ReferenceMaximum, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    double Mutual = 0;
    if(References[0].size() == References[1].size())
        for(size_t Index = 0; Index < References[0].size(); ++Index)
            Mutual = std::max(Mutual, std::abs(References[0][Index] - References[1][Index]) /
                                      (std::abs(References[0][Index]) + Tiny + ReferenceMaximum * Factor));
    MPI_Allreduce(MPI_IN_PLACE, &Mutual, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    if(WorldRank == 0) {
        std::printf("P1_STOP_REFERENCE_DIFF system=%s reference_maximum=%.6g mutual_error_max=%.6g\n",
                    DisplayName.c_str(), ReferenceMaximum, Mutual);
        std::fflush(stdout);
    }
    for(int Order = 0; Order <= Options.Perturbations; ++Order) {
        std::vector<TraceRow> Rows;
        TraceSettings Settings;
        Settings.Active = true;
        Settings.Iterations = Options.TraceIterations;
        Settings.TightMax = Options.TraceTight;
        Settings.Reference = &References[0];
        Settings.ReferenceMaximum = ReferenceMaximum;
        Settings.Rows = &Rows;
        MPI_Barrier(MPI_COMM_WORLD);
        double const Start = MPI_Wtime();
        DistributedReplay Replay(System, Options.StudyVariant, static_cast<size_t>(Order),
                                 static_cast<size_t>(Options.Perturbations));
        Replay.SetTrace(Settings);
        SolveOutcome const Outcome = Replay.Solve();
        double const Seconds = MPI_Wtime() - Start;
        if(WorldRank == 0) {
            std::printf("P1_STOP_TRACE system=%s variant=%s order=%d iterations=%zu outcome=%s reason=%s rows=%zu "
                        "seconds=%.4g\n", DisplayName.c_str(), VariantLabel(Options.StudyVariant), Order,
                        Outcome.Iterations, Outcome.Outcome.c_str(), Outcome.Reason.c_str(), Rows.size(), Seconds);
            std::fflush(stdout);
            if(File != nullptr)
                WriteTraceRows(File, DisplayName, std::to_string(Order), Rows);
        }
    }
    if(File != nullptr)
        std::fclose(File);
}

struct TargetSystem {
    std::string Root;
    std::string Name;
    std::string DisplayName;
};

}  // namespace

int main(int ArgumentCount, char** Arguments) {
    MPI_Init(&ArgumentCount, &Arguments);
    MPI_Comm_rank(MPI_COMM_WORLD, &WorldRank);
    MPI_Comm_size(MPI_COMM_WORLD, &WorldSize);
    std::string Root;
    std::string DataRoot = "/data/users/elads";
    std::vector<std::string> Systems = {"sparse_0", "sparse_1", "sparse_2", "dense_0", "dense_1", "dense_2"};
    std::vector<Variant> Variants = {Variant::Jacobi, Variant::SymJacobi};
    bool VariantsExplicit = false;
    bool PerturbationsExplicit = false;
    bool RepeatsExplicit = false;
    bool SymMode = false;
    bool All13 = false;
    bool ArmFpe = false;
    int Repeats = 3;
    int Perturbations = 4;
    std::map<std::string, long> Expected;
    StudyOptions Study;
    bool Valid = true;
    for(int Index = 1; Index < ArgumentCount; ++Index) {
        std::string const Argument = Arguments[Index];
        if(Argument == "--sym")
            SymMode = true;
        else if(Argument == "--all-13")
            All13 = true;
        else if(Argument == "--fpe")
            ArmFpe = true;
        else if(Argument.rfind("--data-root=", 0) == 0)
            DataRoot = Argument.substr(12);
        else if(Argument.rfind("--stop-study=", 0) == 0)
            Study.OutputDirectory = Argument.substr(13);
        else if(Argument.rfind("--trace-iterations=", 0) == 0)
            Study.TraceIterations = static_cast<size_t>(std::atol(Argument.c_str() + 19));
        else if(Argument.rfind("--reference-iterations=", 0) == 0)
            Study.ReferenceIterations = static_cast<size_t>(std::atol(Argument.c_str() + 23));
        else if(Argument.rfind("--reference-tight=", 0) == 0)
            Study.ReferenceTight = std::atof(Argument.c_str() + 18);
        else if(Argument.rfind("--trace-tight=", 0) == 0)
            Study.TraceTight = std::atof(Argument.c_str() + 14);
        else if(Argument.rfind("--restart-every=", 0) == 0)
            Study.RestartEvery = static_cast<size_t>(std::atol(Argument.c_str() + 16));
        else if(Argument.rfind("--systems=", 0) == 0)
            Systems = SplitList(Argument.substr(10));
        else if(Argument.rfind("--variants=", 0) == 0) {
            VariantsExplicit = true;
            Variants.clear();
            for(std::string const& Text : SplitList(Argument.substr(11))) {
                Variant Kind = Variant::Jacobi;
                if(!ParseVariant(Text, Kind))
                    Valid = false;
                else if(std::find(Variants.begin(), Variants.end(), Kind) == Variants.end())
                    Variants.push_back(Kind);
            }
        }
        else if(Argument.rfind("--repeats=", 0) == 0) {
            RepeatsExplicit = true;
            Repeats = std::atoi(Argument.c_str() + 10);
        }
        else if(Argument.rfind("--perturbations=", 0) == 0) {
            PerturbationsExplicit = true;
            Perturbations = std::atoi(Argument.c_str() + 16);
        }
        else if(Argument.rfind("--expect=", 0) == 0)
            for(std::string const& Pair : SplitList(Argument.substr(9))) {
                size_t const Colon = Pair.find(':');
                if(Colon == std::string::npos)
                    Valid = false;
                else
                    Expected[Pair.substr(0, Colon)] = std::atol(Pair.c_str() + Colon + 1);
            }
        else if(Argument.rfind("--", 0) == 0 || !Root.empty())
            Valid = false;
        else
            Root = Argument;
    }
    if(SymMode) {
        if(!VariantsExplicit)
            Variants = {Variant::Jacobi, Variant::SymJacobi};
        if(!PerturbationsExplicit)
            Perturbations = 8;  // 9 total summation orders (0..8)
        if(!RepeatsExplicit)
            Repeats = 1;
        Study.StudyVariant = Variant::SymJacobi;
    }
    if(!Valid || (!All13 && Root.empty()) || Repeats < 1 || Perturbations < 0 || Systems.empty() || Variants.empty()) {
        Usage();
        MPI_Finalize();
        return 2;
    }
#ifdef __linux__
    if(ArmFpe)
        feenableexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW);
#else
    (void)ArmFpe;
#endif

    std::vector<TargetSystem> Targets;
    if(All13) {
        auto AddSet = [&](std::string const& Dir, std::string const& Tag, std::vector<std::string> const& Names) {
            for(std::string const& N : Names)
                Targets.push_back({DataRoot + "/" + Dir, N, Tag + "/" + N});
        };
        AddSet("capture_s49_ZT", "ZT", {"dense_0", "dense_1", "dense_2"});
        AddSet("capture_s51_A", "A", {"dense_0", "dense_1"});
        AddSet("capture_s51_B2", "B2", {"dense_0", "dense_1", "dense_2", "dense_3"});
        AddSet("capture_s51_C2", "C2", {"dense_0", "dense_1", "dense_2", "dense_3"});
    }
    else {
        for(std::string const& N : Systems)
            Targets.push_back({Root, N, N});
    }

    if(!Study.OutputDirectory.empty()) {
        Study.Perturbations = Perturbations;
        if(WorldRank == 0) {
            std::printf("P1_STOP_BEGIN ranks=%d variant=%s targets=%zu out=%s perturbations=%d trace_iterations=%zu "
                        "reference_iterations=%zu trace_tight=%.3g reference_tight=%.3g restart_every=%zu\n",
                        WorldSize, VariantLabel(Study.StudyVariant), Targets.size(), Study.OutputDirectory.c_str(),
                        Study.Perturbations, Study.TraceIterations, Study.ReferenceIterations, Study.TraceTight,
                        Study.ReferenceTight, Study.RestartEvery);
            std::fflush(stdout);
        }
        double const StudyStart = MPI_Wtime();
        for(TargetSystem const& Target : Targets)
            StudySystem(Target.Root, Target.Name, Target.DisplayName, Study);
        if(WorldRank == 0)
            std::printf("P1_STOP_END wall_s=%.4g\n", MPI_Wtime() - StudyStart);
        MPI_Finalize();
        return 0;
    }

    // Jacobi is always the reference; run it first.
    Variants.erase(std::remove(Variants.begin(), Variants.end(), Variant::Jacobi), Variants.end());
    Variants.insert(Variants.begin(), Variant::Jacobi);
    if(WorldRank == 0) {
        std::printf("P1_REPLAY_BEGIN ranks=%d sym=%d all13=%d fpe=%d repeats=%d perturbations=%d variants=",
                    WorldSize, SymMode ? 1 : 0, All13 ? 1 : 0, ArmFpe ? 1 : 0, Repeats, Perturbations);
        for(size_t Index = 0; Index < Variants.size(); ++Index)
            std::printf("%s%s", Index == 0 ? "" : ",", VariantLabel(Variants[Index]));
        std::printf(" systems=");
        for(size_t Index = 0; Index < Targets.size(); ++Index)
            std::printf("%s%s", Index == 0 ? "" : ",", Targets[Index].DisplayName.c_str());
        std::printf("\n");
        std::fflush(stdout);
    }
    double const Start = MPI_Wtime();
    GrandSummary Grand;
    for(TargetSystem const& Target : Targets)
        ReplaySystem(Target.Root, Target.Name, Target.DisplayName, Variants, Repeats, Perturbations, Expected, SymMode,
                     Grand);
    int ExitCode = 0;
    if(WorldRank == 0) {
        double const OverallCut = Grand.JacobiMedianSum > 0 ?
            1.0 - static_cast<double>(Grand.SymMedianSum) / static_cast<double>(Grand.JacobiMedianSum) : Nan;
        bool const SymPass = Grand.SymFailures == 0 && Grand.SymFloorRejected == 0 &&
            Grand.SymPositivityOpens <= Grand.JacobiPositivityOpens &&
            Grand.SymWorstEnergyRelDiff <= 1e-5;
        std::printf("P1_SYM_SUMMARY systems=%zu orders_per_system=%d jacobi_median_sum=%zu sym_median_sum=%zu "
                    "overall_median_cut=%.6g jacobi_failures=%zu sym_failures=%zu jacobi_positivity_opens=%zu "
                    "sym_positivity_opens=%zu sym_floor_applied=%zu sym_floor_rejected=%zu "
                    "sym_worst_energy_rel_diff=%.6g sym_worst_energy_balance_rel=%.6g sym_worst_vol_l1_diff=%.6g "
                    "sym_worst_max0_scale_diff=%.6g sym_worst_true_error=%.6g verdict=%s\n",
                    Grand.SystemsRun, Perturbations + 1, Grand.JacobiMedianSum, Grand.SymMedianSum, OverallCut,
                    Grand.JacobiFailures, Grand.SymFailures, Grand.JacobiPositivityOpens, Grand.SymPositivityOpens,
                    Grand.SymFloorApplied, Grand.SymFloorRejected, Grand.SymWorstEnergyRelDiff,
                    Grand.SymWorstEnergyBalanceRel, Grand.SymWorstVolL1Diff, Grand.SymWorstMax0ScaleDiff,
                    Grand.SymWorstTrueError, SymPass ? "PASS" : "CHECK");
        std::printf("P1_REPLAY_END wall_s=%.4g\n", MPI_Wtime() - Start);
        std::fflush(stdout);
        if(SymMode && (Grand.SymFailures > 0 || Grand.SymFloorRejected > 0))
            ExitCode = 1;
    }
    MPI_Bcast(&ExitCode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    return ExitCode;
}
