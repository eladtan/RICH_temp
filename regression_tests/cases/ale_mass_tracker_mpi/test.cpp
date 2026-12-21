#include "source/3D/tessellation/Voronoi3D.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "source/newtonian/three_dimensional/ConservativeForce3D.hpp"
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "source/newtonian/three_dimensional/Hllc3D.hpp"
#include "source/newtonian/three_dimensional/LinearGauss3D.hpp"
#include "source/newtonian/three_dimensional/MassTransferTracker.hpp"
#include "source/newtonian/three_dimensional/PassiveFateTracers.hpp"
#include "source/newtonian/three_dimensional/RoundCells3D.hpp"
#include "source/newtonian/three_dimensional/default_cell_updater.hpp"
#include "source/newtonian/three_dimensional/default_extensive_updater.hpp"
#include "source/newtonian/three_dimensional/hdsim_3d.hpp"
#include "source/newtonian/three_dimensional/simulation/Simulation.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/HydroStep.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/RadiationStep.hpp"
#include "source/Radiation/MultigroupDiffusion.hpp"
#include "source/Radiation/MultigroupDiffusionBoundaryCalculator.hpp"
#include "source/Radiation/OpacityCalculator.hpp"
#include "source/misc/utils.hpp"
#include "source/monte/deps/CMMC/src/planck_integral/planck_integral.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef RICH_MPI
#include <mpi.h>
#include "source/mpi/mpi_commands.hpp"
#endif

namespace
{

static_assert(MAX_TRACERS >= 8, "ale_mass_tracker_mpi requires MAX_TRACERS >= 8");
static_assert(ENERGY_GROUPS_NUM >= 4, "ale_mass_tracker_mpi requires ENERGY_GROUPS_NUM >= 4");

constexpr double kPi = 3.14159265358979323846;
constexpr double kEvToErg = 1.602176634e-12;
constexpr double kRadiationConstant = 7.565732690980505e-15;
constexpr double kSpeedOfLight = 2.99792458e10;

void AssertTrue(bool cond, std::string const& msg)
{
    if (!cond)
        throw std::runtime_error("ALE_MASS_TRACKER_MPI ASSERTION FAILED: " + msg);
}

bool SameDoubleBits(double a, double b)
{
    std::uint64_t ua = 0;
    std::uint64_t ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

bool SameVecBits(Vector3D const& a, Vector3D const& b)
{
    return SameDoubleBits(a.x, b.x) && SameDoubleBits(a.y, b.y) && SameDoubleBits(a.z, b.z);
}

std::uint64_t GlobalSumU64(std::uint64_t local_val)
{
    unsigned long long v = static_cast<unsigned long long>(local_val);
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
    return static_cast<std::uint64_t>(v);
}

double GlobalSumDouble(double local_val)
{
    double v = local_val;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    return v;
}

double GlobalMaxDouble(double local_val)
{
    double v = local_val;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &v, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
    return v;
}

std::uint64_t HashTracersGlobal(std::vector<MassTracer> const& local_tracers)
{
    struct PackedKey
    {
        std::uint64_t tracer_id = 0;
        std::uint64_t host_cell_id = 0;
        std::uint32_t hop_count = 0;
        std::uint32_t fate_and_status = 0;
    };
    std::vector<PackedKey> local_keys;
    local_keys.reserve(local_tracers.size());
    for (MassTracer const& tr : local_tracers)
    {
        PackedKey pk;
        pk.tracer_id = tr.tracer_id;
        pk.host_cell_id = tr.host_cell_id;
        pk.hop_count = tr.hop_count;
        pk.fate_and_status =
            (static_cast<std::uint32_t>(tr.fate_class) << 8) | static_cast<std::uint32_t>(tr.status);
        local_keys.push_back(pk);
    }

    std::vector<PackedKey> all_keys;
#ifdef RICH_MPI
    int nprocs = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    int local_bytes = static_cast<int>(local_keys.size() * sizeof(PackedKey));
    std::vector<int> recv_bytes(static_cast<std::size_t>(nprocs), 0);
    MPI_Allgather(&local_bytes, 1, MPI_INT, recv_bytes.data(), 1, MPI_INT, MPI_COMM_WORLD);
    std::vector<int> displs(static_cast<std::size_t>(nprocs), 0);
    int total_bytes = 0;
    for (int r = 0; r < nprocs; ++r)
    {
        displs[static_cast<std::size_t>(r)] = total_bytes;
        total_bytes += recv_bytes[static_cast<std::size_t>(r)];
    }
    all_keys.resize(static_cast<std::size_t>(total_bytes) / sizeof(PackedKey));
    char dummy = 0;
    char const* send_ptr = (local_bytes > 0) ? reinterpret_cast<char const*>(local_keys.data()) : &dummy;
    MPI_Allgatherv(send_ptr, local_bytes, MPI_BYTE,
                   reinterpret_cast<char*>(all_keys.data()),
                   recv_bytes.data(), displs.data(), MPI_BYTE, MPI_COMM_WORLD);
#else
    all_keys = std::move(local_keys);
#endif

    std::sort(all_keys.begin(), all_keys.end(), [](PackedKey const& a, PackedKey const& b) {
        return a.tracer_id < b.tracer_id;
    });

    std::uint64_t h = 14695981039346656037ULL;
    auto mix = [&](std::uint64_t val) {
        for (int b = 0; b < 8; ++b)
        {
            h ^= ((val >> (8 * b)) & 0xFFULL);
            h *= 1099511628211ULL;
        }
    };
    for (PackedKey const& k : all_keys)
    {
        mix(k.tracer_id);
        mix(k.host_cell_id);
        mix((static_cast<std::uint64_t>(k.hop_count) << 32) | k.fate_and_status);
    }
    return h;
}

class ZeroAccel3D final : public Acceleration3D
{
public:
    void operator()(const Tessellation3D& tess,
                    const vector<ComputationalCell3D>& /*cells*/,
                    const vector<Conserved3D>& /*fluxes*/,
                    const double /*time*/,
                    vector<Vector3D>& acc) const override
    {
        acc.assign(tess.GetPointNo(), Vector3D(0.0, 0.0, 0.0));
    }
};

class SimpleMultigroupOpacity final : public OpacityCalculator
{
public:
    SimpleMultigroupOpacity(double kappa_a,
                            double kappa_s,
                            std::vector<double> const& centers,
                            std::vector<double> const& boundaries)
        : kappa_a_(kappa_a), kappa_s_(kappa_s)
    {
        energy_groups_center = centers;
        energy_groups_boundary = boundaries;
    }

    double CalcAbsorptionOpacityAtTemperature(ComputationalCell3D const& cell,
                                              double /*energy*/,
                                              double /*temperature*/) const override
    {
        return std::max(kappa_a_ * cell.density, 1e-30);
    }

    double CalcAbsorptionOpacity(ComputationalCell3D const& cell, double energy) const override
    {
        return CalcAbsorptionOpacityAtTemperature(cell, energy, cell.temperature);
    }

    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell,
                                              double /*energy*/,
                                              double /*temperature*/) const override
    {
        return std::max(kappa_s_ * cell.density, 1e-30);
    }

    double CalcScatteringOpacity(ComputationalCell3D const& cell, double energy) const override
    {
        return CalcScatteringOpacityAtTemperature(cell, energy, cell.temperature);
    }

    double CalcScatteringOpacity(ComputationalCell3D const& cell) const override
    {
        return std::max(kappa_s_ * cell.density, 1e-30);
    }

    double CalcScatteringOpacityAtTemperature(ComputationalCell3D const& cell,
                                              double /*temperature*/) const override
    {
        return std::max(kappa_s_ * cell.density, 1e-30);
    }

    double CalcDiffusionCoefficient(ComputationalCell3D const& cell, double /*energy*/) const override
    {
        return kSpeedOfLight / (3.0 * std::max((kappa_a_ + kappa_s_) * cell.density, 1e-30));
    }

    double CalcDiffusionCoefficient(ComputationalCell3D const& cell) const override
    {
        return CalcDiffusionCoefficient(cell, 0.0);
    }

    double CalcPlanckOpacityAtTemperature(ComputationalCell3D const& cell,
                                          double /*temperature*/) const override
    {
        return std::max(kappa_a_ * cell.density, 1e-30);
    }

    double CalcPlanckOpacity(ComputationalCell3D const& cell) const override
    {
        return std::max(kappa_a_ * cell.density, 1e-30);
    }

private:
    double kappa_a_;
    double kappa_s_;
};

class RadialDampedALE3D final : public PointMotion3D
{
public:
    RadialDampedALE3D(double r_star_cm, double r_outer_cm, std::size_t freeze_sticker_slot)
        : r_core_lo_(0.25 * r_star_cm),
          r_core_hi_(0.50 * r_star_cm),
          r_out_lo_(0.92 * r_outer_cm),
          r_out_hi_(0.99 * r_outer_cm),
          freeze_slot_(freeze_sticker_slot)
    {}

    void operator()(const Tessellation3D& tess,
                    const vector<ComputationalCell3D>& cells,
                    double /*time*/,
                    vector<Vector3D>& res) const override
    {
        std::size_t const n = tess.GetPointNo();
        res.resize(n);
        auto smoothstep = [](double x) noexcept -> double {
            double const t = std::clamp(x, 0.0, 1.0);
            return t * t * (3.0 - 2.0 * t);
        };
        for (std::size_t i = 0; i < n; ++i)
        {
            if (freeze_slot_ < MAX_STICKERS && cells[i].stickers[freeze_slot_])
            {
                res[i] = Vector3D(0.0, 0.0, 0.0);
                continue;
            }
            Vector3D const p = tess.GetMeshPoint(i);
            double const r = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
            if (r <= r_core_lo_ || r >= r_out_hi_)
            {
                res[i] = Vector3D(0.0, 0.0, 0.0);
                continue;
            }
            double alpha = 1.0;
            if (r < r_core_hi_)
                alpha = smoothstep((r - r_core_lo_) / (r_core_hi_ - r_core_lo_));
            else if (r > r_out_lo_)
                alpha = smoothstep((r_out_hi_ - r) / (r_out_hi_ - r_out_lo_));
            res[i] = cells[i].velocity * alpha;
        }
    }

    bool MovedPoints() const override { return true; }

private:
    double r_core_lo_;
    double r_core_hi_;
    double r_out_lo_;
    double r_out_hi_;
    std::size_t freeze_slot_;
};

std::vector<Vector3D> BuildSphericalShellPoints(double r_star, double r_outer,
                                                std::size_t n_shells, std::size_t n_ang,
                                                Vector3D& ll_out, Vector3D& ur_out)
{
    double const L = 1.15 * r_outer;
    ll_out = Vector3D(-L, -L, -L);
    ur_out = Vector3D(L, L, L);

    std::vector<Vector3D> pts;
    double const golden_angle = kPi * (3.0 - std::sqrt(5.0));
    auto append_shell = [&](double r_shell, std::size_t count, std::size_t shell_idx) {
        double const twist = 1.137 * static_cast<double>(shell_idx);
        for (std::size_t k = 0; k < count; ++k)
        {
            double const z = 1.0 - 2.0 * (static_cast<double>(k) + 0.5) / static_cast<double>(count);
            double const sin_t = std::sqrt(std::max(0.0, 1.0 - z * z));
            double const phi = golden_angle * static_cast<double>(k) + twist;
            double const jitter =
                1.0 + 1.0e-4 * std::sin(2.3 * static_cast<double>(k) + 1.7 * static_cast<double>(shell_idx));
            double const r = r_shell * jitter;
            pts.emplace_back(r * sin_t * std::cos(phi), r * sin_t * std::sin(phi), r * z);
        }
    };

    append_shell(0.08 * r_star, 6, 0);
    std::size_t const n_in = std::max<std::size_t>(3, (n_shells * 4) / 10);
    std::size_t const n_out = std::max<std::size_t>(3, n_shells - n_in);
    for (std::size_t s = 0; s < n_in; ++s)
    {
        double const frac = (n_in > 1) ? (static_cast<double>(s) / static_cast<double>(n_in - 1)) : 0.0;
        double const r_s = (0.12 * r_star) * std::pow((0.96 * r_star) / (0.12 * r_star), frac);
        append_shell(r_s, n_ang, 1 + s);
    }
    for (std::size_t s = 0; s < n_out; ++s)
    {
        double const frac = (n_out > 1) ? (static_cast<double>(s) / static_cast<double>(n_out - 1)) : 0.0;
        double const r_s = (1.06 * r_star) * std::pow(r_outer / (1.06 * r_star), frac);
        append_shell(r_s, n_ang, 1 + n_in + s);
    }
    append_shell(1.07 * r_outer, n_ang, 1 + n_in + n_out);
    return pts;
}

// ============================================================================
// TEST 1 (G2a): Forced mid-RK2 MPI cell migration in MassTransferTracker
// ============================================================================
void RunForcedMidRk2MigrationTest(int rank, int nprocs)
{
    std::uint64_t const N = 16;
    std::size_t const tracers_per_cell = 8;

    auto owner_s1 = [&](std::uint64_t cid) -> int {
        return static_cast<int>(cid % static_cast<std::uint64_t>(nprocs));
    };
    auto owner_s2 = [&](std::uint64_t cid) -> int {
        return static_cast<int>((cid + 1ULL) % static_cast<std::uint64_t>(nprocs));
    };
    auto init_mass = [](std::uint64_t cid) -> double {
        return 1.0 + 0.05 * static_cast<double>(cid);
    };

    MassTransferTracker tracker(0xA1E202657A8E0001ULL);
    tracker.setEnabled(true);
    tracker.setAutoCommit(false);
    tracker.setRecordMatrixLedger(true);

    // Seed tracers directly on Stage-1 owners with exact rank-invariant IDs.
    std::unordered_map<std::uint64_t, double> init_cell_masses;
    for (std::uint64_t cid = 0; cid < N; ++cid)
    {
        double const m = init_mass(cid);
        if (owner_s1(cid) == rank)
        {
            init_cell_masses[cid] = m;
            for (std::size_t k = 0; k < tracers_per_cell; ++k)
            {
                MassTracer tr;
                tr.tracer_id = cid * tracers_per_cell + static_cast<std::uint64_t>(k);
                tr.parent_cell_id = cid;
                tr.host_cell_id = cid;
                tr.mass = m / static_cast<double>(tracers_per_cell);
                tr.fate_class = static_cast<std::uint8_t>((cid + k) % MassTransferTracker::kFateCount);
                tr.status = static_cast<std::uint8_t>(MassTracerStatus::Active);
                tracker.addTracer(tr);
            }
        }
    }

    MassBudgetSummary const budget_0 = tracker.computeGlobalMassBudget();
    std::vector<std::uint8_t> const ckpt_0 = tracker.serializeCheckpoint();

    auto stage_two_substeps = [&]() {
        // Stage 1 (weight 0.5): owner_s1(cid)
        std::vector<std::pair<std::uint64_t, double>> pre1;
        std::vector<MassTransferEntry> xfer1;
        for (std::uint64_t cid = 0; cid < N; ++cid)
        {
            if (owner_s1(cid) != rank)
                continue;
            double const m = init_mass(cid);
            pre1.emplace_back(cid, m);
            std::uint64_t const nb = (cid + 1ULL) % N;
            MassTransferEntry e;
            e.donor_cell_id = cid;
            e.receiver_cell_id = nb;
            e.mass = 0.25 * m;
            e.donor_owner_rank = owner_s1(cid);
            e.receiver_owner_rank = owner_s1(nb);
            e.kind = static_cast<std::uint8_t>(MassTransferKind::InteriorFace);
            xfer1.push_back(e);
        }
        tracker.recordHydroSubstep(0.0, 0.1, 0.5, std::move(pre1), std::move(xfer1));

        // Stage 2 (weight 0.5): ALL cells migrated to owner_s2(cid) between Stage 1 and Stage 2!
        // Intentionally pass raw initial mass m in pre2 (matching HDSim3D::timeAdvance2),
        // verifying reconcileTracerOwnersFromSubstep migrates BOTH tracers and carried effective_masses!
        std::vector<std::pair<std::uint64_t, double>> pre2;
        std::vector<MassTransferEntry> xfer2;
        for (std::uint64_t cid = 0; cid < N; ++cid)
        {
            if (owner_s2(cid) != rank)
                continue;
            double const m = init_mass(cid);
            pre2.emplace_back(cid, m);
            std::uint64_t const nb = (cid + 3ULL) % N;
            MassTransferEntry e;
            e.donor_cell_id = cid;
            e.receiver_cell_id = nb;
            e.mass = 0.20 * m;
            e.donor_owner_rank = owner_s2(cid);
            e.receiver_owner_rank = owner_s2(nb);
            e.kind = static_cast<std::uint8_t>(MassTransferKind::InteriorFace);
            xfer2.push_back(e);
        }
        tracker.recordHydroSubstep(0.05, 0.1, 0.5, std::move(pre2), std::move(xfer2));
    };

    // 1. Verify 100% rollback invariance across mid-RK2 migrating substeps.
    tracker.beginTransaction();
    stage_two_substeps();
    tracker.rollbackTransaction();
    std::vector<std::uint8_t> const ckpt_after_rb = tracker.serializeCheckpoint();
    AssertTrue(ckpt_after_rb == ckpt_0, "G2a rollback mutated MassTransferTracker state");

    // 2. Commit the migrating 2-stage RK2 transaction.
    tracker.beginTransaction();
    stage_two_substeps();
    tracker.commitTransaction(0.1, 0.1);

    MassBudgetSummary const budget_1 = tracker.computeGlobalMassBudget();
    double const rel_mass_err =
        std::abs(budget_1.total_mass - budget_0.total_mass) / budget_0.total_mass;
    double max_cls_err = 0.0;
    for (std::size_t c = 0; c < MassTransferTracker::kFateCount; ++c)
    {
        double const m0 = budget_0.total_class_mass[c];
        double const m1 = budget_1.total_class_mass[c];
        max_cls_err = std::max(max_cls_err, std::abs(m1 - m0) / std::max(m0, 1e-30));
    }
    AssertTrue(budget_1.active_tracer_count == N * tracers_per_cell, "G2a lost or duplicated tracers");
    AssertTrue(rel_mass_err < 1e-14, "G2a total tracker mass error >= 1e-14");
    AssertTrue(max_cls_err < 1e-14, "G2a class tracker mass error >= 1e-14");

    // Verify 0 stranded tracers: every active tracer must live on owner_s2(tr.host_cell_id).
    std::uint64_t local_stranded = 0;
    for (MassTracer const& tr : tracker.tracers())
    {
        if (owner_s2(tr.host_cell_id) != rank)
            ++local_stranded;
    }
    AssertTrue(GlobalSumU64(local_stranded) == 0ULL, "G2a stranded tracer found after mid-RK2 migration");

    // Verify Stage-2 pre_cell_masses in committed matrix ledger used CARRIED Stage-1 post-step mass!
    AssertTrue(tracker.committedSteps().size() == 2, "G2a expected 2 committed hydro substeps");
    CommittedStepMatrix const& s2_mat = tracker.committedSteps()[1];
    double max_eff_mass_err = 0.0;
    for (auto const& kv : s2_mat.pre_cell_masses)
    {
        std::uint64_t const cid = kv.first;
        std::uint64_t const prev = (cid + N - 1ULL) % N;
        double const expected_m_eff = 0.75 * init_mass(cid) + 0.25 * init_mass(prev);
        max_eff_mass_err = std::max(max_eff_mass_err, std::abs(kv.second - expected_m_eff));
    }
    double const global_max_eff_err = GlobalMaxDouble(max_eff_mass_err);
    AssertTrue(global_max_eff_err < 1e-14,
               "G2a Stage-2 effective_masses did not migrate across ranks");

    // Verify exact adjoint duality between forward extensive and backward intensive propagation.
    std::unordered_map<std::uint64_t, double> term_val;
    for (std::uint64_t cid = 0; cid < N; ++cid)
    {
        if (owner_s2(cid) == rank)
            term_val[cid] = (cid % 3ULL == 0ULL) ? 1.0 : 0.25;
    }
    auto const back = tracker.propagateBackward(term_val, 0.0);
    auto const fwd = tracker.propagateForwardExtensive(init_cell_masses, 0.0, 0.0);
    double lhs = 0.0;
    double rhs = 0.0;
    for (std::uint64_t cid = 0; cid < N; ++cid)
    {
        lhs += init_mass(cid) * back.at(cid);
        double const tv = (cid % 3ULL == 0ULL) ? 1.0 : 0.25;
        rhs += fwd.at(cid) * tv;
    }
    double const adjoint_err = std::abs(lhs - rhs) / std::max(std::abs(lhs), 1e-30);
    AssertTrue(adjoint_err < 1e-13, "G2a adjoint duality mismatch across mid-RK2 migration");

    std::uint64_t const total_mpi_mig = GlobalSumU64(tracker.stats().mpi_migrated_tracers);
    if (nprocs > 1)
        AssertTrue(total_mpi_mig > 0ULL, "G2a expected MPI tracer migrations on np > 1");
    std::uint64_t const hash_hex = HashTracersGlobal(tracker.tracers());

    if (rank == 0)
    {
        std::cout << "PASS_G2A_FORCED_MID_RK2"
                  << " nprocs=" << nprocs
                  << " rel_mass_err=" << std::scientific << std::setprecision(3) << rel_mass_err
                  << " max_cls_err=" << max_cls_err
                  << " max_eff_err=" << global_max_eff_err
                  << " adjoint_err=" << adjoint_err
                  << " mpi_migrated=" << total_mpi_mig
                  << " tracer_hash=0x" << std::hex << std::setw(16) << std::setfill('0') << hash_hex
                  << std::dec << std::endl;
    }
}

struct AleSimResult
{
    std::vector<ComputationalCell3D> cells;
    std::vector<Conserved3D> extensives;
    std::vector<Vector3D> mesh_points;
    double rel_hydro_mass_err = 0.0;
    double rel_tracker_mass_err = 0.0;
    double max_tracker_cls_err = 0.0;
    double max_simplex_err = 0.0;
    double max_ext_simplex_err = 0.0;
    double max_frozen_disp = 0.0;
    double max_active_disp = 0.0;
    std::uint64_t mpi_migrated_tracers = 0;
    std::uint64_t stranded_tracers = 0;
};

AleSimResult Run3DHybridAleSim(int rank,
                               bool include_fate_tracers,
                               bool attach_tracker,
                               std::size_t n_cycles)
{
    double const R_star = 1.0e13;
    double const r_outer = 4.5 * R_star;
    std::size_t const G = ENERGY_GROUPS_NUM;

    std::vector<std::string> const base_tracers{"Entropy", "X_H"};
    std::array<std::string, 6> const fate_names{
        "fate_cap", "fate_esc", "fate_inj", "fate_int", "fate_ret", "fate_unk"
    };
    if (include_fate_tracers)
    {
        std::vector<std::string> fl(fate_names.begin(), fate_names.end());
        ComputationalCell3D::tracerNames = PassiveFateTracers::BuildSortedTracerNames(base_tracers, fl);
    }
    else
    {
        ComputationalCell3D::tracerNames = base_tracers;
        std::sort(ComputationalCell3D::tracerNames.begin(), ComputationalCell3D::tracerNames.end());
    }
    PassiveFateTracers::Configure(ComputationalCell3D::tracerNames);
    ComputationalCell3D::stickerNames = {"freeze_mesh"};

    auto find_slot = [](std::string const& name) -> std::size_t {
        auto it = binary_find(ComputationalCell3D::tracerNames.begin(),
                              ComputationalCell3D::tracerNames.end(), name);
        AssertTrue(it != ComputationalCell3D::tracerNames.end(), "Missing tracer: " + name);
        return static_cast<std::size_t>(it - ComputationalCell3D::tracerNames.begin());
    };
    std::size_t const entropy_slot = find_slot("Entropy");
    std::size_t const xh_slot = find_slot("X_H");
    std::array<std::size_t, 6> fate_slots{};
    if (include_fate_tracers)
    {
        for (std::size_t k = 0; k < 6; ++k)
            fate_slots[k] = find_slot(fate_names[k]);
    }

    Vector3D ll, ur;
    std::vector<Vector3D> const global_points =
        BuildSphericalShellPoints(R_star, r_outer, 8, 20, ll, ur);
    std::vector<Vector3D> local_points;
    if (rank == 0)
        local_points = global_points;
#ifdef RICH_MPI
    local_points = MPI_Spread(local_points, 0, MPI_COMM_WORLD);
#endif

    Voronoi3D tess(ll, ur);
#ifdef RICH_MPI
    tess.BuildParallel(local_points);
#else
    tess.Build(local_points);
#endif

    auto resolve_id = [&](Vector3D const& pt) -> std::size_t {
        std::size_t best = 0;
        double best_d2 = std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < global_points.size(); ++k)
        {
            Vector3D const d = pt - global_points[k];
            double const d2 = d.x * d.x + d.y * d.y + d.z * d.z;
            if (d2 < best_d2)
            {
                best_d2 = d2;
                best = k;
                if (d2 == 0.0)
                    break;
            }
        }
        return best;
    };

    double const gamma_ad = 5.0 / 3.0;
    double const cv_gas = 1.380649e-16 / (0.62 * 1.67262192369e-24 * (gamma_ad - 1.0));
    IdealGas eos(gamma_ad, cv_gas, 1, 0);

    std::vector<double> edges(G + 1, 0.0);
    std::vector<double> centers(G, 0.0);
    double const emin = 0.01 * kEvToErg;
    double const emax = 1.0e5 * kEvToErg;
    edges[0] = emin;
    for (std::size_t g = 0; g < G; ++g)
    {
        edges[g + 1] = emin * std::pow(emax / emin, static_cast<double>(g + 1) / static_cast<double>(G));
        centers[g] = std::sqrt(edges[g] * edges[g + 1]);
    }
    SimpleMultigroupOpacity opacity(0.05, 0.34, centers, edges);

    std::size_t const n_init = tess.GetPointNo();
    std::vector<ComputationalCell3D> init_cells(n_init);
    std::unordered_map<std::uint64_t, Vector3D> init_mp_by_id;
    std::unordered_map<std::uint64_t, bool> is_frozen_by_id;
    for (std::size_t k = 0; k < global_points.size(); ++k)
    {
        Vector3D const& p = global_points[k];
        double const r_p = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
        init_mp_by_id[k] = p;
        is_frozen_by_id[k] = (r_p <= 0.25 * R_star || r_p >= 0.99 * r_outer);
    }

    for (std::size_t i = 0; i < n_init; ++i)
    {
        Vector3D const mp = tess.GetMeshPoint(i);
        Vector3D const cm = tess.GetCellCM(i);
        double const r = std::sqrt(cm.x * cm.x + cm.y * cm.y + cm.z * cm.z);
        double const r_mp = std::sqrt(mp.x * mp.x + mp.y * mp.y + mp.z * mp.z);

        init_cells[i].ID = resolve_id(mp);
        double const x_r = std::max(r / R_star, 0.05);
        init_cells[i].density = 1.0e-9 / (1.0 + x_r * x_r * x_r);
        init_cells[i].temperature = 5.0e4 / (1.0 + 0.5 * x_r);

        // Strong swirling + radial velocity field in [0.4, 3.0] R_* to drive genuine cross-rank MPI migration.
        double const v_rad = (r < 3.0 * R_star) ? (3.5e8 * std::exp(-0.4 * x_r)) : 5.0e6;
        double const v_swirl = (r > 0.35 * R_star && r < 3.5 * R_star) ? 2.5e8 : 0.0;
        double const r_xy = std::sqrt(cm.x * cm.x + cm.y * cm.y);
        Vector3D vel(0.0, 0.0, 0.0);
        if (r > 0.0)
            vel += Vector3D(cm.x / r, cm.y / r, cm.z / r) * v_rad;
        if (r_xy > 0.0)
            vel += Vector3D(-cm.y / r_xy, cm.x / r_xy, 0.0) * v_swirl;
        init_cells[i].velocity = vel;

        init_cells[i].tracers.fill(0.0);
        init_cells[i].stickers.fill(false);
        if (r_mp <= 0.25 * R_star || r_mp >= 0.99 * r_outer)
            init_cells[i].stickers[0] = true;
        init_cells[i].tracers[xh_slot] = 0.71;
        if (include_fate_tracers)
        {
            double const f_int = (r < R_star) ? 0.85 : 0.05;
            double const f_ret = (r >= R_star && r < 2.5 * R_star) ? 0.70 : 0.10;
            double const f_esc = std::max(0.0, 1.0 - f_int - f_ret - 0.05);
            std::array<double, 6> fw{0.01, f_esc, 0.01, f_int, f_ret, 0.03};
            double fsum = 0.0;
            for (double v : fw)
                fsum += v;
            for (std::size_t k = 0; k < 6; ++k)
                init_cells[i].tracers[fate_slots[k]] = fw[k] / fsum;
        }

        init_cells[i].internal_energy = eos.dT2e(init_cells[i].density, init_cells[i].temperature,
                                                 init_cells[i].tracers, ComputationalCell3D::tracerNames);
        init_cells[i].pressure = eos.de2p(init_cells[i].density, init_cells[i].internal_energy,
                                          init_cells[i].tracers, ComputationalCell3D::tracerNames);
        init_cells[i].tracers[entropy_slot] = eos.dp2s(init_cells[i].density, init_cells[i].pressure,
                                                       init_cells[i].tracers, ComputationalCell3D::tracerNames);
        double const u_rad = kRadiationConstant * std::pow(init_cells[i].temperature, 4);
        init_cells[i].Erad = u_rad / init_cells[i].density;
        for (std::size_t g = 0; g < G; ++g)
        {
            double const ug = planck_integral::planck_energy_density_group_integral(
                edges[g], edges[g + 1], init_cells[i].temperature);
            init_cells[i].Eg[g] = std::max(ug / init_cells[i].density, init_cells[i].Erad * 1e-10);
        }
    }

    Hllc3D rs;
    RigidWallGenerator3D ghost;
    std::vector<std::string> calc_tracers{"X_H"};
    if (include_fate_tracers)
    {
        for (std::string const& fn : fate_names)
            calc_tracers.push_back(fn);
    }
    LinearGauss3D interp(eos, ghost, true, 0.2, 0.25, 0.75, false, calc_tracers);
    IsBoundaryFace3D is_boundary;
    IsBulkFace3D is_bulk;
    RegularFlux3D normal_flux(rs);
    RigidWallFlux3D rigid_flux(rs);
    std::vector<std::pair<const ConditionActionFlux1::Condition3D*, const ConditionActionFlux1::Action3D*>> seq{
        {&is_boundary, &rigid_flux},
        {&is_bulk, &normal_flux}
    };
    ConditionActionFlux1 flux(seq, interp);

    MultigroupDiffusionOpenBoundary diff_bnd;
    MultigroupDiffusion diffusion(
        centers, edges, opacity, diff_bnd, eos,
        std::vector<std::string>(), true, true, false, false, 500.0, true, true);

    DefaultExtensiveUpdater eu;
    DefaultCellUpdater cu(false, 0.0, true, 500.0, &diffusion);
    ZeroAccel3D zero_acc;
    ConservativeForce3D force(zero_acc, false);
    auto tsf = std::make_shared<CourantFriedrichsLewy>(0.25, 1.0, force);

    RadialDampedALE3D base_pm(R_star, r_outer, 0);
    RoundCells3D pm(base_pm, eos, 1.0, 0.05, false, 0.0, 0.01, std::vector<std::string>{"freeze_mesh"});
    pm.SetRelativeVelocitySpeed(true);

    Simulation simulation(tess, init_cells, eos, false);
    simulation.SetTimeStepFunction(tsf);

    MassTransferTracker tracker(0x525347414c455453ULL);
    MassBudgetSummary init_budget{};
    if (attach_tracker)
    {
        tracker.setEnabled(true);
        tracker.setAutoCommit(false);
        tracker.setRecordMatrixLedger(false);
        if (include_fate_tracers)
        {
            tracker.seedTracersFromFateFractions(
                tess, simulation.getCells(), simulation.getExtensives(), 8, fate_slots);
        }
        else
        {
            tracker.seedTracersUniformPerCell(tess, simulation.getCells(), simulation.getExtensives(), 8);
        }
        init_budget = tracker.computeGlobalMassBudget();
        eu.SetMassTransferTracker(&tracker);
        eu.SetMassTransferStageWeight(0.5);
    }

    HDSim3D sim(tess, simulation.getCells(), simulation.getExtensives(), eos,
                simulation.getTracker(), pm, *tsf, flux, cu, eu, force,
                std::make_pair(ComputationalCell3D::tracerNames, ComputationalCell3D::stickerNames));
    auto hydro_step = std::make_shared<HydroStep>(sim, HydroStep::TIMEADVANCE_2);
    auto rad_step = std::make_shared<RadiationStep>(
        tess, simulation.getCells(), simulation.getExtensives(), simulation.getTracker(),
#ifdef RICH_MPI
        nullptr,
#endif
        diffusion, false);
    simulation.addPhysics(hydro_step);
    simulation.addPhysics(rad_step);

    double m_init = 0.0;
    for (std::size_t i = 0; i < n_init; ++i)
        m_init += simulation.getExtensives()[i].mass;
    m_init = GlobalSumDouble(m_init);

    simulation.SetTimeStep(5.0e3);
    for (std::size_t c = 0; c < n_cycles; ++c)
    {
        double const t0 = simulation.GetTime();
        if (attach_tracker)
            tracker.beginTransaction();
        simulation.step();
        double const t1 = simulation.GetTime();
        if (attach_tracker)
            tracker.commitTransaction(t1, t1 - t0);
    }

    AleSimResult res;
    auto const& fcells = simulation.getCells();
    auto const& fexts = simulation.getExtensives();
    std::size_t const n_final = tess.GetPointNo();

    double m_final = 0.0;
    double max_simp = 0.0;
    double max_ext_simp = 0.0;
    double max_f_disp = 0.0;
    double max_a_disp = 0.0;
    std::unordered_set<std::uint64_t> owned_ids;
    owned_ids.reserve(n_final);
    res.cells.reserve(n_final);
    res.extensives.reserve(n_final);
    res.mesh_points.reserve(n_final);

    for (std::size_t i = 0; i < n_final; ++i)
    {
        std::uint64_t const cid = static_cast<std::uint64_t>(fcells[i].ID);
        owned_ids.insert(cid);
        res.cells.push_back(fcells[i]);
        res.extensives.push_back(fexts[i]);
        Vector3D const mp = tess.GetMeshPoint(i);
        res.mesh_points.push_back(mp);

        m_final += fexts[i].mass;
        Vector3D const dmp = mp - init_mp_by_id.at(cid);
        double const disp = std::sqrt(dmp.x * dmp.x + dmp.y * dmp.y + dmp.z * dmp.z);
        if (is_frozen_by_id.at(cid))
            max_f_disp = std::max(max_f_disp, disp);
        else
            max_a_disp = std::max(max_a_disp, disp);

        if (include_fate_tracers)
        {
            double ys = 0.0;
            double ms = 0.0;
            for (std::size_t k = 0; k < 6; ++k)
            {
                ys += fcells[i].tracers[fate_slots[k]];
                ms += fexts[i].tracers[fate_slots[k]];
            }
            max_simp = std::max(max_simp, std::abs(ys - 1.0));
            max_ext_simp = std::max(max_ext_simp, std::abs(ms - fexts[i].mass) / std::max(fexts[i].mass, 1e-300));
        }
    }

    m_final = GlobalSumDouble(m_final);
    res.rel_hydro_mass_err = std::abs(m_final - m_init) / std::max(m_init, 1e-300);
    res.max_simplex_err = GlobalMaxDouble(max_simp);
    res.max_ext_simplex_err = GlobalMaxDouble(max_ext_simp);
    res.max_frozen_disp = GlobalMaxDouble(max_f_disp);
    res.max_active_disp = GlobalMaxDouble(max_a_disp);

    if (attach_tracker)
    {
        tracker.syncTracerOwnership(tess, fcells);
        MassBudgetSummary const final_budget = tracker.computeGlobalMassBudget();
        res.rel_tracker_mass_err =
            std::abs(final_budget.total_mass - init_budget.total_mass) / std::max(init_budget.total_mass, 1e-300);
        double max_cls = 0.0;
        for (std::size_t c = 0; c < MassTransferTracker::kFateCount; ++c)
        {
            double const m0 = init_budget.total_class_mass[c];
            double const m1 = final_budget.total_class_mass[c];
            if (m0 > 0.0)
                max_cls = std::max(max_cls, std::abs(m1 - m0) / m0);
            else
                max_cls = std::max(max_cls, std::abs(m1) / std::max(init_budget.total_mass, 1e-300));
        }
        res.max_tracker_cls_err = max_cls;
        res.mpi_migrated_tracers = GlobalSumU64(tracker.stats().mpi_migrated_tracers);

        std::uint64_t loc_stranded = 0;
        for (MassTracer const& tr : tracker.tracers())
        {
            if (tr.status == static_cast<std::uint8_t>(MassTracerStatus::Active) &&
                owned_ids.find(tr.host_cell_id) == owned_ids.end())
                ++loc_stranded;
        }
        res.stranded_tracers = GlobalSumU64(loc_stranded);
    }

    return res;
}

std::uint64_t CountHydroRadMeshBitDiffs(AleSimResult const& a,
                                        AleSimResult const& b,
                                        std::size_t a_entropy, std::size_t b_entropy,
                                        std::size_t a_xh, std::size_t b_xh)
{
    AssertTrue(a.cells.size() == b.cells.size(), "Bitwise check: owned cell count mismatch");
    std::uint64_t diffs = 0;
    for (std::size_t i = 0; i < a.cells.size(); ++i)
    {
        auto const& ca = a.cells[i];
        auto const& cb = b.cells[i];
        auto const& ea = a.extensives[i];
        auto const& eb = b.extensives[i];
        if (ca.ID != cb.ID ||
            !SameVecBits(a.mesh_points[i], b.mesh_points[i]) ||
            !SameDoubleBits(ca.density, cb.density) ||
            !SameDoubleBits(ca.pressure, cb.pressure) ||
            !SameDoubleBits(ca.temperature, cb.temperature) ||
            !SameDoubleBits(ca.internal_energy, cb.internal_energy) ||
            !SameVecBits(ca.velocity, cb.velocity) ||
            !SameDoubleBits(ca.Erad, cb.Erad) ||
            !SameDoubleBits(ea.mass, eb.mass) ||
            !SameVecBits(ea.momentum, eb.momentum) ||
            !SameDoubleBits(ea.energy, eb.energy) ||
            !SameDoubleBits(ea.internal_energy, eb.internal_energy) ||
            !SameDoubleBits(ea.Erad, eb.Erad) ||
            !SameDoubleBits(ca.tracers[a_entropy], cb.tracers[b_entropy]) ||
            !SameDoubleBits(ca.tracers[a_xh], cb.tracers[b_xh]) ||
            !SameDoubleBits(ea.tracers[a_entropy], eb.tracers[b_entropy]) ||
            !SameDoubleBits(ea.tracers[a_xh], eb.tracers[b_xh]))
        {
            ++diffs;
        }
        for (std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
        {
            if (!SameDoubleBits(ca.Eg[g], cb.Eg[g]) || !SameDoubleBits(ea.Eg[g], eb.Eg[g]))
                ++diffs;
        }
    }
    return GlobalSumU64(diffs);
}

} // namespace

int main(int argc, char* argv[])
{
#ifdef RICH_MPI
    MPI_Init(&argc, &argv);
#endif
    int rank = 0;
    int nprocs = 1;
#ifdef RICH_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
#endif

    int exit_code = 0;
    try
    {
        // G2a: Synthetic forced mid-RK2 MPI cell migration + effective_masses + rollback + adjoint duality.
        RunForcedMidRk2MigrationTest(rank, nprocs);

        // G2b: Real 3D hybrid_ale + RoundCells3D(SetRelativeVelocitySpeed=true) + MultigroupDiffusion + MassTransferTracker.
        AleSimResult const ale_notrk = Run3DHybridAleSim(rank, true, false, 8);
        AleSimResult const ale_withtrk = Run3DHybridAleSim(rank, true, true, 8);
        auto slot_of = [](std::string const& name) -> std::size_t {
            auto it = binary_find(ComputationalCell3D::tracerNames.begin(),
                                  ComputationalCell3D::tracerNames.end(), name);
            return static_cast<std::size_t>(it - ComputationalCell3D::tracerNames.begin());
        };
        std::size_t const s_ent8 = slot_of("Entropy");
        std::size_t const s_xh8 = slot_of("X_H");
        std::uint64_t const trk_diffs =
            CountHydroRadMeshBitDiffs(ale_notrk, ale_withtrk, s_ent8, s_ent8, s_xh8, s_xh8);

        AssertTrue(trk_diffs == 0ULL, "G2b MassTransferTracker perturbed hybrid_ale hydro/rad/mesh");
        AssertTrue(ale_withtrk.rel_hydro_mass_err < 1e-13, "G2b hydro mass err >= 1e-13");
        AssertTrue(ale_withtrk.rel_tracker_mass_err < 1e-13, "G2b tracker mass err >= 1e-13");
        AssertTrue(ale_withtrk.max_tracker_cls_err < 1e-13, "G2b tracker class err >= 1e-13");
        AssertTrue(ale_withtrk.stranded_tracers == 0ULL, "G2b stranded tracers after hybrid_ale");
        AssertTrue(ale_withtrk.max_frozen_disp == 0.0, "G2b frozen core/guard generators moved!");
        AssertTrue(ale_withtrk.max_active_disp > 0.0, "G2b active ALE generators did not move!");
        if (nprocs > 1)
            AssertTrue(ale_withtrk.mpi_migrated_tracers > 0ULL, "G2b expected MPI tracer migrations on np > 1");

        if (rank == 0)
        {
            std::cout << "PASS_G2B_3D_HYBRID_ALE_TRACKER"
                      << " nprocs=" << nprocs
                      << " tracker_bit_diffs=" << trk_diffs
                      << " hydro_err=" << std::scientific << std::setprecision(3) << ale_withtrk.rel_hydro_mass_err
                      << " trk_err=" << ale_withtrk.rel_tracker_mass_err
                      << " cls_err=" << ale_withtrk.max_tracker_cls_err
                      << " stranded=" << ale_withtrk.stranded_tracers
                      << " mpi_mig=" << ale_withtrk.mpi_migrated_tracers
                      << " frozen_disp=" << ale_withtrk.max_frozen_disp
                      << " active_disp=" << ale_withtrk.max_active_disp
                      << std::endl;
        }

        // G3: 2-tracer control vs 8-tracer passive-fate 0-bit invariance + simplex < 1e-14 under hybrid_ale.
        AleSimResult const ale_2tr = Run3DHybridAleSim(rank, false, false, 6);
        std::size_t const s_ent2 = slot_of("Entropy");
        std::size_t const s_xh2 = slot_of("X_H");
        AleSimResult const ale_8tr = Run3DHybridAleSim(rank, true, false, 6);
        std::size_t const s_ent8b = slot_of("Entropy");
        std::size_t const s_xh8b = slot_of("X_H");
        std::uint64_t const fate_diffs =
            CountHydroRadMeshBitDiffs(ale_2tr, ale_8tr, s_ent2, s_ent8b, s_xh2, s_xh8b);

        AssertTrue(fate_diffs == 0ULL, "G3 passive fate tracers perturbed hybrid_ale hydro/rad/mesh!");
        AssertTrue(ale_8tr.max_simplex_err < 1e-14, "G3 hybrid_ale fate simplex err >= 1e-14");
        AssertTrue(ale_8tr.max_ext_simplex_err < 1e-14, "G3 hybrid_ale extensive simplex err >= 1e-14");

        if (rank == 0)
        {
            std::cout << "PASS_G3_HYBRID_ALE_PASSIVE_FATE_BITWISE"
                      << " nprocs=" << nprocs
                      << " fate_bit_diffs=" << fate_diffs
                      << " max_simplex_err=" << std::scientific << std::setprecision(3) << ale_8tr.max_simplex_err
                      << " max_ext_simplex_err=" << ale_8tr.max_ext_simplex_err
                      << " active_disp=" << ale_8tr.max_active_disp
                      << std::endl;
        }
    }
    catch (std::exception const& ex)
    {
        std::cerr << "[rank " << rank << "] ERROR: " << ex.what() << std::endl;
        exit_code = 1;
    }

#ifdef RICH_MPI
    MPI_Finalize();
#endif
    return exit_code;
}
