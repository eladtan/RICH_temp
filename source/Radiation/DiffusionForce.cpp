#include "DiffusionForce.hpp"
#include "STAgreyOpacity.hpp"
#include "newtonian/three_dimensional/PassiveFateTracers.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <typeinfo>
#include <boost/math/special_functions/pow.hpp>
#ifdef RICH_MPI
#include "../mpi/mpi_commands.hpp"
#include <unordered_map>
#endif

namespace
{
double CalcEnthalpyEddingtonFactor(Vector3D const& grad, double const diff_coeff, double const er_cell)
{
    if(!(er_cell > 0.0))
        return 1.0;
    double const grad_mag = abs(grad);
    if(!(grad_mag > 0.0) || !(diff_coeff > 0.0))
        return 1.0 / 3.0;
    if(!std::isfinite(grad_mag) || !std::isfinite(diff_coeff))
        return 1.0;
    if(!std::isfinite(er_cell) || er_cell > std::numeric_limits<double>::max() / (2.0 * CG::speed_of_light))
        return 1.0 / 3.0;
    double const denom = CG::speed_of_light * er_cell + 1e-200;
    if(!std::isfinite(denom))
        return 1.0 / 3.0;
    double const log_r = std::log(3.0) + std::log(grad_mag) + std::log(diff_coeff) - std::log(denom);
    if(log_r >= 36.841361487904734)
        return 1.0;
    if(log_r <= -20.0)
        return 1.0 / 3.0;
    double const R = (grad_mag < 1e70 && diff_coeff < 1e70 && denom > 1e-70)
        ? 3.0 * grad_mag * diff_coeff / denom
        : std::exp(log_r);
    double const lambda = R < 1e-2
        ? 1.0 - R * R / 15.0 + 2.0 * boost::math::pow<4>(R) / 315.0
        : 3.0 * (1.0 / std::tanh(R) - 1.0 / R) / R;
    double const limiter_times_r = R < 1e-2
        ? R * (1.0 - R * R / 15.0 + 2.0 * boost::math::pow<4>(R) / 315.0)
        : 3.0 * (1.0 / std::tanh(R) - 1.0 / R);
    return lambda / 3.0 + boost::math::pow<2>(limiter_times_r / 3.0);
}

bool CheckDiffusionAllActiveIdentityLocal(
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D> const& cells,
    IndividualStepContext const& context)
{
    std::size_t const N = tess.GetPointNo();
    std::size_t const total_points = tess.GetTotalPointNumber();
    bool local_ok = !tess.HasPeriodic() &&
        N == tess.GetAllPointsNo() &&
        context.active_indices.size() == N &&
        context.active_mask.size() >= N &&
        total_points >= N &&
        cells.size() >= total_points;
    for(std::size_t i = 0; local_ok && i < N; ++i)
        if(context.active_mask[i] == 0)
            local_ok = false;
    if(local_ok)
    {
        auto const& local_to_canonical = tess.GetIndicesInAllPoints();
        if(local_to_canonical.size() < N)
        {
            local_ok = false;
        }
        else
        {
            auto it = local_to_canonical.begin();
            for(std::size_t c = 0; c < N; ++c, ++it)
            {
                if(it == local_to_canonical.end() ||
                   it->first != c || it->second != c ||
                   tess.GetInputIndexForAllPoint(c) != c)
                {
                    local_ok = false;
                    break;
                }
            }
            for(; local_ok && it != local_to_canonical.end(); ++it)
            {
                if(it->first < N || it->first >= total_points || it->second >= N)
                    local_ok = false;
            }
        }
    }
#ifdef RICH_MPI
    if(local_ok)
    {
        auto const peers = tess.GetDuplicatedProcs();
        auto const& dup_pts = tess.GetDuplicatedPoints();
        auto const& dup_all = tess.GetDuplicatedAllPointIndices();
        auto const& ghost_indices = tess.GetGhostIndeces();
        if(peers.size() != dup_pts.size() ||
           peers.size() != dup_all.size() ||
           peers.size() != ghost_indices.size())
        {
            local_ok = false;
        }
        std::vector<unsigned char> ghost_covered(local_ok ? (total_points - N) : 0, 0);
        for(std::size_t p = 0; local_ok && p < peers.size(); ++p)
        {
            if(dup_pts[p].size() != dup_all[p].size())
            {
                local_ok = false;
                break;
            }
            for(std::size_t k = 0; k < dup_pts[p].size(); ++k)
            {
                std::size_t const idx = dup_pts[p][k];
                if(idx >= N || dup_all[p][k] != idx)
                {
                    local_ok = false;
                    break;
                }
            }
            for(std::size_t g : ghost_indices[p])
            {
                if(g < N || g >= total_points)
                {
                    local_ok = false;
                    break;
                }
                ghost_covered[g - N] = 1;
            }
        }
        for(std::size_t g = N; local_ok && g < total_points; ++g)
            if(ghost_covered[g - N] == 0 && !tess.IsPointOutsideBox(g))
                local_ok = false;
    }
    return local_ok;
#else
    for(std::size_t g = N; local_ok && g < total_points; ++g)
        if(!tess.IsPointOutsideBox(g))
            local_ok = false;
    return local_ok;
#endif
}

#ifdef RICH_MPI
static_assert(sizeof(double) == sizeof(std::uint64_t),
    "DiffusionForce requires 64-bit IEEE double");

constexpr int DIFFUSION_KIN_COUNT_TAG = 1111;
constexpr int DIFFUSION_KIN_PAYLOAD_TAG = 1112;
constexpr int DIFFUSION_R2_COUNT_TAG = 1113;
constexpr int DIFFUSION_R2_PAYLOAD_TAG = 1114;

struct DiffusionR2WirePair
{
    std::uint64_t id;
    double value;
};
static_assert(sizeof(DiffusionR2WirePair) == 16,
    "DiffusionR2WirePair must be 16 bytes");
static_assert(std::is_trivially_copyable<DiffusionR2WirePair>::value,
    "DiffusionR2WirePair must be wire-copyable");

struct DiffusionGhostSourceLookup
{
    bool use_flat_table = false;
    bool has_canonical = false;
    std::size_t all_points_no = 0;
    std::unordered_map<std::size_t, std::size_t> sparse_canonical_to_local;
    std::vector<unsigned char> peer_populated;
};

bool ArePeersValidAndUnique(std::vector<int> const& peers, int comm_size)
{
    if(peers.empty())
        return true;
    for(int p : peers)
        if(p < 0 || p >= comm_size)
            return false;
    if(peers.size() <= 1)
        return true;
    std::vector<int> sorted = peers;
    std::sort(sorted.begin(), sorted.end());
    for(std::size_t i = 1; i < sorted.size(); ++i)
        if(sorted[i] == sorted[i - 1])
            return false;
    return true;
}

// Known-peer directed non-blocking exchange of flat trivially-copyable vectors.
// Precondition: send_to_peer[p_B] on rank A == recv_from_peer[p_A] on rank B
// for every peer pair (A, B) in unique symmetric duplicated_procs.
template<typename T>
void ExchangeDirectedVectors(
    std::vector<int> const& peers,
    std::vector<unsigned char> const& send_to_peer,
    std::vector<unsigned char> const& recv_from_peer,
    std::vector<std::vector<T> > const& outgoing,
    int count_tag,
    int payload_tag,
    int my_rank,
    std::vector<std::vector<T> >& incoming)
{
    static_assert(std::is_trivially_copyable<T>::value,
        "ExchangeDirectedVectors requires trivially copyable T");
    std::size_t const n = peers.size();
    incoming.assign(n, std::vector<T>());
    if(n == 0)
        return;

    std::vector<std::uint64_t> send_counts(n, 0);
    std::vector<std::uint64_t> recv_counts(n, 0);
    std::vector<MPI_Request> requests;
    requests.reserve(2 * n);

    // Phase 1: element-count handshake on active directional edges only.
    for(std::size_t p = 0; p < n; ++p)
    {
        if(send_to_peer[p] != 0)
            send_counts[p] = static_cast<std::uint64_t>(outgoing[p].size());
        if(peers[p] == my_rank)
        {
            if(recv_from_peer[p] != 0)
                recv_counts[p] = send_counts[p];
            continue;
        }
        if(recv_from_peer[p] != 0)
        {
            MPI_Request req;
            MPI_Irecv(&recv_counts[p], 1, MPI_UINT64_T, peers[p], count_tag,
                MPI_COMM_WORLD, &req);
            requests.push_back(req);
        }
    }
    std::size_t const start_idx = static_cast<std::size_t>(my_rank) % n;
    for(std::size_t k = 0; k < n; ++k)
    {
        std::size_t const p = (start_idx + k) % n;
        if(send_to_peer[p] == 0 || peers[p] == my_rank)
            continue;
        MPI_Request req;
        MPI_Isend(&send_counts[p], 1, MPI_UINT64_T, peers[p], count_tag,
            MPI_COMM_WORLD, &req);
        requests.push_back(req);
    }
    if(!requests.empty())
    {
        if(requests.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw UniversalError("DiffusionForce: Phase 1 MPI request count overflow");
        MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
    }

    // Phase 2: flat payload exchange for strictly non-empty edges only.
    constexpr std::size_t kMaxChunkBytes =
        static_cast<std::size_t>(std::numeric_limits<int>::max());
    requests.clear();
    for(std::size_t p = 0; p < n; ++p)
    {
        std::size_t const r_count = static_cast<std::size_t>(recv_counts[p]);
        if(r_count == 0)
            continue;
        if(r_count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw UniversalError("DiffusionForce: receive payload byte overflow");
        if(peers[p] == my_rank)
        {
            incoming[p] = outgoing[p];
            continue;
        }
        incoming[p].resize(r_count);
        char* const base = reinterpret_cast<char*>(incoming[p].data());
        std::size_t remaining = r_count * sizeof(T);
        std::size_t offset = 0;
        while(remaining > 0)
        {
            int const chunk = static_cast<int>(std::min(remaining, kMaxChunkBytes));
            MPI_Request req;
            MPI_Irecv(base + offset, chunk, MPI_BYTE, peers[p], payload_tag,
                MPI_COMM_WORLD, &req);
            requests.push_back(req);
            offset += static_cast<std::size_t>(chunk);
            remaining -= static_cast<std::size_t>(chunk);
        }
    }
    for(std::size_t k = 0; k < n; ++k)
    {
        std::size_t const p = (start_idx + k) % n;
        std::size_t const s_count = static_cast<std::size_t>(send_counts[p]);
        if(s_count == 0 || peers[p] == my_rank)
            continue;
        if(s_count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw UniversalError("DiffusionForce: send payload byte overflow");
        char const* const base = reinterpret_cast<char const*>(outgoing[p].data());
        std::size_t remaining = s_count * sizeof(T);
        std::size_t offset = 0;
        while(remaining > 0)
        {
            int const chunk = static_cast<int>(std::min(remaining, kMaxChunkBytes));
            MPI_Request req;
            MPI_Isend(base + offset, chunk, MPI_BYTE, peers[p], payload_tag,
                MPI_COMM_WORLD, &req);
            requests.push_back(req);
            offset += static_cast<std::size_t>(chunk);
            remaining -= static_cast<std::size_t>(chunk);
        }
    }
    if(!requests.empty())
    {
        if(requests.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw UniversalError("DiffusionForce: Phase 2 MPI request count overflow");
        MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);
    }
}

inline std::uint64_t DoubleToU64(double value)
{
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

inline double U64ToDouble(std::uint64_t bits)
{
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

struct DiffusionGhostSlot
{
    std::size_t id;
    std::size_t slot;
};
#endif

struct DiffusionForceIndScratch
{
    static constexpr std::size_t kSoftCap = 262144;
    static constexpr std::size_t kVecSoftCap = 65536;
    std::vector<double> old_erad;
    std::vector<double> new_limits;
    std::vector<double> gross_outflow_vol_rates;
    std::vector<unsigned char> is_outside_box;
    std::vector<unsigned char> cell_predicted;
    std::vector<unsigned char> boundary_cell_ready;
    std::vector<double> new_Er;
    std::vector<Vector3D> vel;
    std::vector<double> pred_density;
    std::vector<double> pred_temperature;
    std::vector<double> R2;
    std::vector<unsigned char> limiter_needed;
    std::vector<std::size_t> limiter_cells;
    std::vector<std::size_t> neighbors;
    std::vector<std::size_t> needed_ghost_slots;
    std::vector<unsigned char> ghost_needed;
    std::vector<ComputationalCell3D> boundary_cells;
#ifdef RICH_MPI
    std::vector<unsigned char> cell_kin_changed;
    std::vector<unsigned char> ghost_covered;
    std::vector<unsigned char> ghost_has_kin;
    std::vector<DiffusionGhostSlot> ghost_slots;
    std::vector<std::size_t> canonical_to_local;
    std::vector<double> kin;
    std::vector<std::pair<std::size_t, std::size_t> > peer_id_map;
#endif
};

template<class Vec>
void CapDiffusionScratch(Vec& v, std::size_t max_elements)
{
    if(v.capacity() > max_elements)
    {
        Vec empty;
        v.swap(empty);
    }
    else
    {
        v.clear();
    }
}

struct DiffusionForceIndScratchGuard
{
    DiffusionForceIndScratch& s;
    ~DiffusionForceIndScratchGuard()
    {
        CapDiffusionScratch(s.old_erad, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.new_limits, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.gross_outflow_vol_rates, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.is_outside_box, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.cell_predicted, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.boundary_cell_ready, 0);
        CapDiffusionScratch(s.new_Er, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.vel, DiffusionForceIndScratch::kVecSoftCap);
        CapDiffusionScratch(s.pred_density, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.pred_temperature, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.R2, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.limiter_needed, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.limiter_cells, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.neighbors, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.needed_ghost_slots, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.ghost_needed, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.boundary_cells, 0);
#ifdef RICH_MPI
        CapDiffusionScratch(s.cell_kin_changed, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.ghost_covered, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.ghost_has_kin, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.ghost_slots, DiffusionForceIndScratch::kVecSoftCap);
        CapDiffusionScratch(s.canonical_to_local, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.kin, DiffusionForceIndScratch::kSoftCap);
        CapDiffusionScratch(s.peer_id_map, DiffusionForceIndScratch::kVecSoftCap);
#endif
    }
};

#ifdef RICH_MPI
void PopulateDiffusionGhostSourcePeer(
    Tessellation3D const& tess,
    std::vector<std::size_t> const& canonical_to_local,
    DiffusionGhostSourceLookup& lookup,
    std::size_t peer,
    std::vector<std::vector<std::size_t> >& sources)
{
    if(peer >= lookup.peer_populated.size() || lookup.peer_populated[peer] != 0)
        return;
    lookup.peer_populated[peer] = 1;
    auto const& duplicated_all_points = tess.GetDuplicatedAllPointIndices();
    if(peer >= duplicated_all_points.size() || peer >= sources.size())
        return;
    auto const& peer_points = duplicated_all_points[peer];
    if(peer_points.empty())
        return;
    constexpr std::size_t kInvalid = std::numeric_limits<std::size_t>::max();
    auto& peer_sources = sources[peer];
    peer_sources.clear();
    peer_sources.reserve(peer_points.size());
    for(std::size_t all_point : peer_points)
    {
        if(all_point >= lookup.all_points_no)
            continue;
        std::size_t const canonical = tess.GetInputIndexForAllPoint(all_point);
        if(lookup.use_flat_table)
        {
            if(canonical < canonical_to_local.size() &&
               canonical_to_local[canonical] != kInvalid)
                peer_sources.push_back(canonical_to_local[canonical]);
        }
        else if(lookup.has_canonical)
        {
            auto const found = lookup.sparse_canonical_to_local.find(canonical);
            if(found != lookup.sparse_canonical_to_local.end())
                peer_sources.push_back(found->second);
        }
    }
    if(peer_sources.size() > 1)
    {
        std::sort(peer_sources.begin(), peer_sources.end());
        peer_sources.erase(std::unique(peer_sources.begin(), peer_sources.end()),
            peer_sources.end());
    }
}

// Local flat-vector ghost-source collector: avoids per-call std::map RB-tree
// allocations and returns local metadata_valid for fusion into ApplyImpl's
// single pre-exchange collective.  When build_all_peers is false (idle rank),
// still executes 100% of metadata validation but defers per-peer source vector
// extraction/sorting to PopulateDiffusionGhostSourcePeer on demand.
void CollectDiffusionGhostSourcesLocal(
    Tessellation3D const& tess,
    std::vector<std::size_t>& canonical_to_local,
    std::vector<std::vector<std::size_t> >& sources,
    DiffusionGhostSourceLookup& lookup,
    bool build_all_peers,
    bool& metadata_valid)
{
    const std::size_t owned_count = tess.GetPointNo();
    auto const peers = tess.GetDuplicatedProcs();
    auto const& duplicated_all_points = tess.GetDuplicatedAllPointIndices();
    auto const& local_to_canonical = tess.GetIndicesInAllPoints();
    metadata_valid = peers.size() == duplicated_all_points.size() &&
        local_to_canonical.size() >= owned_count;
    constexpr std::size_t kInvalid = std::numeric_limits<std::size_t>::max();
    std::size_t max_canonical = 0;
    bool has_canonical = false;
    for(auto const& mapping : local_to_canonical)
    {
        if(mapping.first >= owned_count)
            continue;
        if(mapping.second == kInvalid)
        {
            metadata_valid = false;
            continue;
        }
        if(!has_canonical || mapping.second > max_canonical)
        {
            max_canonical = mapping.second;
            has_canonical = true;
        }
    }
    std::size_t const all_points_no = tess.GetAllPointsNo();
    // Guard against huge/corrupt canonical indices (e.g. SIZE_MAX - 1) so no
    // rank can throw std::bad_alloc before reaching the collective MPI_Allreduce.
    std::size_t const flat_limit =
        std::max(all_points_no, owned_count) <= std::numeric_limits<std::size_t>::max() - 1048576
        ? std::max(all_points_no, owned_count) + 1048576
        : std::numeric_limits<std::size_t>::max();
    bool const use_flat_table = has_canonical && max_canonical < flat_limit;
    lookup.use_flat_table = use_flat_table;
    lookup.has_canonical = has_canonical;
    lookup.all_points_no = all_points_no;
    lookup.sparse_canonical_to_local.clear();
    if(use_flat_table)
    {
        canonical_to_local.assign(max_canonical + 1, kInvalid);
        for(auto const& mapping : local_to_canonical)
        {
            if(mapping.first >= owned_count || mapping.second == kInvalid)
                continue;
            std::size_t& slot = canonical_to_local[mapping.second];
            if(slot != kInvalid && slot != mapping.first)
                metadata_valid = false;
            else
                slot = mapping.first;
        }
    }
    else if(has_canonical)
    {
        lookup.sparse_canonical_to_local.reserve(owned_count);
        for(auto const& mapping : local_to_canonical)
        {
            if(mapping.first >= owned_count || mapping.second == kInvalid)
                continue;
            auto const inserted = lookup.sparse_canonical_to_local.emplace(mapping.second, mapping.first);
            if(!inserted.second && inserted.first->second != mapping.first)
                metadata_valid = false;
        }
    }

    sources.assign(peers.size(), std::vector<std::size_t>());
    lookup.peer_populated.assign(peers.size(), build_all_peers ? 1 : 0);
    for(std::size_t peer = 0;
        peer < duplicated_all_points.size() && peer < sources.size(); ++peer)
    {
        auto const& peer_points = duplicated_all_points[peer];
        if(peer_points.empty())
            continue;
        if(!build_all_peers)
        {
            for(std::size_t all_point : peer_points)
                if(all_point >= all_points_no)
                    metadata_valid = false;
            continue;
        }
        auto& peer_sources = sources[peer];
        peer_sources.reserve(peer_points.size());
        for(std::size_t all_point : peer_points)
        {
            if(all_point >= all_points_no)
            {
                metadata_valid = false;
                continue;
            }
            std::size_t const canonical = tess.GetInputIndexForAllPoint(all_point);
            if(use_flat_table)
            {
                if(canonical < canonical_to_local.size() &&
                   canonical_to_local[canonical] != kInvalid)
                    peer_sources.push_back(canonical_to_local[canonical]);
            }
            else if(has_canonical)
            {
                auto const found = lookup.sparse_canonical_to_local.find(canonical);
                if(found != lookup.sparse_canonical_to_local.end())
                    peer_sources.push_back(found->second);
            }
        }
        if(peer_sources.size() > 1)
        {
            std::sort(peer_sources.begin(), peer_sources.end());
            peer_sources.erase(std::unique(peer_sources.begin(), peer_sources.end()),
                peer_sources.end());
        }
    }
}

template<class ApplyFn>
void ForEachGhostSlot(
    std::vector<DiffusionGhostSlot> const& ghost_slots,
    std::size_t id,
    ApplyFn&& apply)
{
    auto it = std::lower_bound(ghost_slots.begin(), ghost_slots.end(), id,
        [](DiffusionGhostSlot const& entry, std::size_t target_id)
        {
            return entry.id < target_id;
        });
    for(; it != ghost_slots.end() && it->id == id; ++it)
        apply(it->slot);
}

template<class ShouldSendKinFn, class EnsureGhostSlotsFn>
void exchange_individual_diffusion_kinematics_and_requests(
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D> const& cells,
    IndividualStepContext const& context,
    std::vector<int> const& peers,
    int my_rank,
    bool use_direct_exchange,
    bool rank_sends_kin_or_req,
    std::vector<std::uint64_t> const& send_kin_rank_bits,
    std::vector<std::size_t> const& canonical_to_local,
    DiffusionGhostSourceLookup& source_lookup,
    std::vector<std::vector<std::size_t> >& source_indices,
    ShouldSendKinFn&& should_send_kin,
    bool use_demand_r2,
    std::vector<std::vector<std::size_t> > const& outgoing_r2_req_ids,
    EnsureGhostSlotsFn&& ensure_ghost_slots,
    std::vector<DiffusionGhostSlot> const& ghost_slots,
    std::size_t owned_count,
    std::vector<unsigned char>& ghost_has_kin,
    std::vector<double>& new_Er,
    std::vector<Vector3D>& velocities,
    std::vector<std::pair<std::size_t, std::size_t> >& peer_id_map,
    std::vector<std::vector<std::size_t> >& r2_source_indices,
    std::vector<unsigned char>& send_r2_to_peer)
{
    std::size_t const peer_count = source_indices.size();
    std::vector<std::vector<std::uint64_t> > outgoing(peer_count);
    bool const has_active = !context.active_indices.empty();
    for(std::size_t peer = 0; peer < peer_count; ++peer)
    {
        std::size_t kin_count = 0;
        if(rank_sends_kin_or_req)
        {
            for(std::size_t source : source_indices[peer])
                if(should_send_kin(source))
                    ++kin_count;
        }
        std::size_t const req_count =
            (use_demand_r2 && peer < outgoing_r2_req_ids.size())
            ? outgoing_r2_req_ids[peer].size() : 0;
        if(kin_count == 0 && req_count == 0)
            continue;
        auto& buf = outgoing[peer];
        buf.reserve(1 + 5 * kin_count + req_count);
        buf.push_back(static_cast<std::uint64_t>(kin_count));
        if(kin_count > 0)
        {
            for(std::size_t source : source_indices[peer])
            {
                if(!should_send_kin(source))
                    continue;
                Vector3D const& v = velocities[source];
                buf.push_back(static_cast<std::uint64_t>(cells[source].ID));
                buf.push_back(DoubleToU64(new_Er[source]));
                buf.push_back(DoubleToU64(v.x));
                buf.push_back(DoubleToU64(v.y));
                buf.push_back(DoubleToU64(v.z));
            }
        }
        if(req_count > 0)
        {
            for(std::size_t req_id : outgoing_r2_req_ids[peer])
                buf.push_back(static_cast<std::uint64_t>(req_id));
        }
    }
    std::vector<std::vector<std::uint64_t> > incoming;
    if(use_direct_exchange)
    {
        std::vector<unsigned char> send_to_peer(peer_count, rank_sends_kin_or_req ? 1 : 0);
        std::vector<unsigned char> recv_from_peer(peer_count, 0);
        for(std::size_t p = 0; p < peer_count; ++p)
        {
            std::size_t const pr = static_cast<std::size_t>(peers[p]);
            if(((send_kin_rank_bits[pr >> 6] >> (pr & 63u)) & UINT64_C(1)) != 0)
                recv_from_peer[p] = 1;
        }
        ExchangeDirectedVectors(peers, send_to_peer, recv_from_peer, outgoing,
            DIFFUSION_KIN_COUNT_TAG, DIFFUSION_KIN_PAYLOAD_TAG, my_rank, incoming);
    }
    else
    {
        incoming = MPI_exchange_data(peers, outgoing);
    }
    if(use_demand_r2)
        r2_source_indices.assign(peer_count, std::vector<std::size_t>());
    send_r2_to_peer.assign(peer_count, 0);
    bool any_r2_requested = !use_demand_r2;
    bool any_kin_received = false;
    // Pass 1: validate framing and resolve incoming demand-driven R2 requests
    // before touching ghost_slots, so idle ranks with no active cells and no
    // R2 requests skip scanning/sorting ghost_slots completely.
    for(std::size_t peer = 0; peer < incoming.size(); ++peer)
    {
        auto const& words = incoming[peer];
        if(words.empty())
            continue;
        std::size_t const n_kin = static_cast<std::size_t>(words[0]);
        if(n_kin > (words.size() - 1) / 5)
            throw UniversalError("Corrupt individual diffusion kinematics payload");
        if(n_kin > 0)
            any_kin_received = true;
        std::size_t const req_offset = 1 + 5 * n_kin;
        if(use_demand_r2 && req_offset < words.size() && peer < source_indices.size())
        {
            send_r2_to_peer[peer] = 1;
            PopulateDiffusionGhostSourcePeer(tess, canonical_to_local, source_lookup, peer, source_indices);
            auto const& peer_sources = source_indices[peer];
            if(peer_sources.empty())
                continue;
            peer_id_map.clear();
            peer_id_map.reserve(peer_sources.size());
            for(std::size_t local : peer_sources)
                peer_id_map.emplace_back(cells[local].ID, local);
            std::sort(peer_id_map.begin(), peer_id_map.end(),
                [](std::pair<std::size_t, std::size_t> const& a,
                   std::pair<std::size_t, std::size_t> const& b)
                {
                    return a.first < b.first;
                });
            auto& out_r2 = r2_source_indices[peer];
            out_r2.reserve(words.size() - req_offset);
            for(std::size_t w = req_offset; w < words.size(); ++w)
            {
                std::size_t const req_id = static_cast<std::size_t>(words[w]);
                auto it = std::lower_bound(peer_id_map.begin(), peer_id_map.end(), req_id,
                    [](std::pair<std::size_t, std::size_t> const& entry, std::size_t target)
                    {
                        return entry.first < target;
                    });
                for(; it != peer_id_map.end() && it->first == req_id; ++it)
                    out_r2.push_back(it->second);
            }
            if(out_r2.size() > 1)
            {
                std::sort(out_r2.begin(), out_r2.end());
                out_r2.erase(std::unique(out_r2.begin(), out_r2.end()), out_r2.end());
            }
            if(!out_r2.empty())
                any_r2_requested = true;
        }
    }
    if(!any_kin_received || (!has_active && !any_r2_requested))
        return;
    // Pass 2: apply received active kinematics in peer order (final peer wins).
    ensure_ghost_slots();
    for(std::size_t peer = 0; peer < incoming.size(); ++peer)
    {
        auto const& words = incoming[peer];
        if(words.empty())
            continue;
        std::size_t const n_kin = static_cast<std::size_t>(words[0]);
        for(std::size_t k = 0; k < n_kin; ++k)
        {
            std::size_t const base = 1 + 5 * k;
            std::size_t const id = static_cast<std::size_t>(words[base]);
            double const er_val = U64ToDouble(words[base + 1]);
            Vector3D const v_val(
                U64ToDouble(words[base + 2]),
                U64ToDouble(words[base + 3]),
                U64ToDouble(words[base + 4]));
            ForEachGhostSlot(ghost_slots, id, [&](std::size_t slot)
            {
                new_Er[slot] = er_val;
                velocities[slot] = v_val;
                if(slot >= owned_count && slot - owned_count < ghost_has_kin.size())
                    ghost_has_kin[slot - owned_count] = 1;
            });
        }
    }
}

template<class EnsureGhostSlotsFn>
void exchange_individual_diffusion_r2(
    std::vector<int> const& peers,
    int my_rank,
    bool use_direct_exchange,
    std::vector<unsigned char> const& send_r2_to_peer,
    std::vector<std::vector<std::size_t> > const& outgoing_r2_req_ids,
    std::vector<ComputationalCell3D> const& cells,
    std::vector<std::vector<std::size_t> > const& source_indices,
    bool apply_incoming,
    EnsureGhostSlotsFn&& ensure_ghost_slots,
    std::vector<DiffusionGhostSlot> const& ghost_slots,
    std::vector<double>& values)
{
    if(use_direct_exchange)
    {
        std::size_t const peer_count = peers.size();
        std::vector<std::vector<DiffusionR2WirePair> > outgoing(peer_count);
        std::vector<unsigned char> recv_r2_from_peer(peer_count, 0);
        for(std::size_t peer = 0; peer < peer_count; ++peer)
        {
            if(peer < outgoing_r2_req_ids.size() && !outgoing_r2_req_ids[peer].empty())
                recv_r2_from_peer[peer] = 1;
            if(peer < source_indices.size() && !source_indices[peer].empty())
            {
                outgoing[peer].reserve(source_indices[peer].size());
                for(std::size_t source : source_indices[peer])
                    outgoing[peer].push_back(DiffusionR2WirePair{
                        static_cast<std::uint64_t>(cells[source].ID), values[source]});
            }
        }
        std::vector<std::vector<DiffusionR2WirePair> > incoming;
        ExchangeDirectedVectors(peers, send_r2_to_peer, recv_r2_from_peer, outgoing,
            DIFFUSION_R2_COUNT_TAG, DIFFUSION_R2_PAYLOAD_TAG, my_rank, incoming);
        if(!apply_incoming)
            return;
        for(auto const& peer_values : incoming)
        {
            if(peer_values.empty())
                continue;
            ensure_ghost_slots();
            for(auto const& tagged : peer_values)
                ForEachGhostSlot(ghost_slots, static_cast<std::size_t>(tagged.id), [&](std::size_t slot)
                {
                    values[slot] = tagged.value;
                });
        }
        return;
    }

    using TaggedField = std::pair<std::size_t, double>;
    std::vector<std::vector<TaggedField> > outgoing(source_indices.size());
    for(std::size_t peer = 0; peer < source_indices.size(); ++peer)
    {
        if(source_indices[peer].empty())
            continue;
        outgoing[peer].reserve(source_indices[peer].size());
        for(std::size_t source : source_indices[peer])
            outgoing[peer].emplace_back(cells[source].ID, values[source]);
    }
    auto const incoming = MPI_exchange_data(peers, outgoing);
    if(!apply_incoming)
        return;
    for(auto const& peer_values : incoming)
    {
        if(peer_values.empty())
            continue;
        ensure_ghost_slots();
        for(auto const& tagged : peer_values)
            ForEachGhostSlot(ghost_slots, tagged.first, [&](std::size_t slot)
            {
                values[slot] = tagged.second;
            });
    }
}
#endif
}
// equations taken from "EQUATIONS AND ALGORITHMS FOR MIXED-FRAME FLUX-LIMITED DIFFUSION RADIATION HYDRODYNAMICS"

void DiffusionForce::operator()(const Tessellation3D& tess, const vector<ComputationalCell3D>& cells,
		const vector<Conserved3D>& /*fluxes*/,const vector<Vector3D>& /*point_velocities*/, const double /*t*/,double dt,
		vector<Conserved3D> &extensives) const
{
	ApplyImpl(tess, cells, dt, nullptr, IndividualSourcePhase::Full, extensives);
}

void DiffusionForce::ApplyIndividual(const Tessellation3D& tess,
	const vector<ComputationalCell3D>& cells,
	const vector<Conserved3D>& /*fluxes*/,
	const vector<Vector3D>& /*point_velocities*/,
	double /*time*/,
	const IndividualStepContext& context,
	IndividualSourcePhase phase,
	vector<Conserved3D>& extensives) const
{
	ApplyImpl(tess, cells, 0, &context, phase, extensives);
}

bool DiffusionForce::IndividualFirstHalfCanRunOnEventMesh(
	const IndividualStepContext& /*context*/) const
{
	return true;
}

void DiffusionForce::ApplyIndividualFirstHalfFromCache(
	const vector<ComputationalCell3D>& /*cells*/,
	const vector<Vector3D>& /*point_velocities*/,
	double /*time*/,
	const IndividualStepContext& /*context*/,
	vector<Conserved3D>& /*extensives*/) const
{
	// Deferred to ApplyIndividualFirstHalfOnEventMesh once event_mesh is built.
}

void DiffusionForce::ApplyIndividualFirstHalfOnEventMesh(
	const Tessellation3D& tess,
	const vector<ComputationalCell3D>& cells,
	const vector<Conserved3D>& fluxes,
	const vector<Vector3D>& point_velocities,
	double time,
	const IndividualStepContext& context,
	vector<Conserved3D>& extensives) const
{
	ApplyIndividual(tess, cells, fluxes, point_velocities, time, context,
		IndividualSourcePhase::FirstHalf, extensives);
}

void DiffusionForce::ApplyImpl(const Tessellation3D& tess,
	const vector<ComputationalCell3D>& cells,
	double dt,
	const IndividualStepContext* context,
	IndividualSourcePhase phase,
	vector<Conserved3D>& extensives) const
{
	    int rank = 0;
 #ifdef RICH_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
		size_t const N = tess.GetPointNo();
	    if(cells.size() < N || extensives.size() < N ||
	       (context != nullptr && context->active_mask.size() < N))
	        throw std::invalid_argument("DiffusionForce individual cell counts are inconsistent");
	    if(context != nullptr && diffusion_.implicit_enthalpy_advection_)
	        throw UniversalError("Diffusion::implicit_enthalpy_advection_ is not supported with individual time steps");

        // Global path (context == nullptr) kept strictly separate and untouched (0 ULP Global invariance).
        if(context == nullptr)
        {
            std::vector<size_t> neighbors;
            std::vector<double> old_erad(N, 0.0);
            for(size_t i = 0; i < N; ++i)
                old_erad[i] = extensives[i].Erad;
            std::vector<double> new_Er(N, 0.0);
            for(size_t i = 0; i < N; ++i)
                new_Er[i] = cells[i].Erad * cells[i].density;
            std::vector<double> R2(N, 0.0);
            double max_Er = N == 0 ? 0.0 :
                *std::max_element(new_Er.begin(), new_Er.begin() + N);
#ifdef RICH_MPI
            MPI_exchange_data(tess, new_Er, true);
            MPI_Allreduce(MPI_IN_PLACE, &max_Er, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
            size_t const Nzero = diffusion_.zero_cells_.size();
            std::vector<size_t> zero_indeces;
            for(size_t i = 0; i < Nzero; ++i)
                zero_indeces.push_back(binary_index_find(ComputationalCell3D::stickerNames, diffusion_.zero_cells_[i]));
            ComputationalCell3D dummy_cell;
            double const density_scale =
                (diffusion_.length_scale_ > 0.0 && std::isfinite(diffusion_.length_scale_))
                ? diffusion_.mass_scale_ / (diffusion_.length_scale_ * diffusion_.length_scale_ * diffusion_.length_scale_)
                : 1.0;
            for(size_t i = 0; i < N; ++i)
            {
                bool is_zero = false;
                for(size_t j = 0; j < Nzero; ++j)
                    if(cells[i].stickers[zero_indeces[j]])
                    {
                        is_zero = true;
                        break;
                    }
                if(is_zero)
                    continue;
                if(!momentum_limit_ || !diffusion_.flux_limiter_)
                {
                    R2[i] = 1.0 / 3.0;
                    continue;
                }
                double const volume = tess.GetVolume(i);
                face_vec const& faces = tess.GetCellFaces(i);
                size_t const Nneigh = faces.size();
                tess.GetNeighbors(i, neighbors);
                Vector3D const point = tess.GetMeshPoint(i);
                Vector3D gradE(0, 0, 0);
                for(size_t j = 0; j < Nneigh; ++j)
                {
                    size_t const face_idx = faces[j];
                    size_t const neighbor_j = neighbors[j];
                    Vector3D r_ij = point - tess.GetMeshPoint(neighbor_j);
                    r_ij *= 1.0 / abs(r_ij);
                    double Emid = 0;
                    if(!tess.IsPointOutsideBox(neighbor_j))
                        Emid = 0.5 * (new_Er[i] + new_Er[neighbor_j]);
                    else
                    {
                        Vector3D dummy_v;
                        diffusion_.boundary_calc_.GetOutSideValues(tess, cells, i, neighbor_j, new_Er, Emid, dummy_v);
                        Emid *= 0.5;
                        Emid += 0.5 * new_Er[i];
                    }
                    gradE += r_ij * (tess.GetArea(face_idx) * Emid);
                }
                gradE *= -1.0 / (diffusion_.length_scale_ * volume);
                dummy_cell = cells[i];
                dummy_cell.density *= density_scale;
                double const D = diffusion_.D_coefficient_calcualtor.CalcDiffusionCoefficient(dummy_cell);
                double const lambda = CG::CalcSingleFluxLimiter(gradE, D, new_Er[i]);
                R2[i] = lambda / 3 + boost::math::pow<2>(lambda * abs(gradE) * D
                    / (CG::speed_of_light * new_Er[i]));
                if(!std::isfinite(R2[i]) || R2[i] < 0.3)
                {
                    double const scaled_gradient = abs(gradE) * D /
                        (CG::speed_of_light * new_Er[i] + 1e-200);
                    double const R = 3 * scaled_gradient;
                    double const limiter_times_R = R < 1e-2
                        ? R * (1 - R * R / 15 + 2 * boost::math::pow<4>(R) / 315)
                        : 3 * (1.0 / std::tanh(R) - 1.0 / R);
                    R2[i] = lambda / 3 +
                        boost::math::pow<2>(limiter_times_R / 3);
                }
            }
#ifdef RICH_MPI
            MPI_exchange_data(tess, R2, true);
#endif
            for(size_t i = 0; i < N; ++i)
            {
                bool is_zero = false;
                for(size_t j = 0; j < Nzero; ++j)
                    if(cells[i].stickers[zero_indeces[j]])
                    {
                        is_zero = true;
                        break;
                    }
                if(is_zero)
                    continue;
                face_vec const& faces = tess.GetCellFaces(i);
                size_t const Nneigh = faces.size();
                tess.GetNeighbors(i, neighbors);
                Vector3D const point = tess.GetMeshPoint(i);
                Vector3D const& cell_vel = cells[i].velocity;
                double dE = 0;
                for(size_t j = 0; j < Nneigh && !diffusion_.implicit_enthalpy_advection_; ++j)
                {
                    size_t const face_idx = faces[j];
                    size_t const neighbor_j = neighbors[j];
                    Vector3D r_ij = point - tess.GetMeshPoint(neighbor_j);
                    r_ij *= 1.0 / abs(r_ij);
                    Vector3D velocity_outside;
                    double Er_outside, R2_outside;
                    if(!tess.IsPointOutsideBox(neighbor_j))
                    {
                        velocity_outside = cells[neighbor_j].velocity;
                        Er_outside = new_Er[neighbor_j];
                        R2_outside = R2[neighbor_j];
                    }
                    else
                    {
                        diffusion_.boundary_calc_.GetOutSideValues(tess, cells, i, neighbor_j, new_Er, Er_outside, velocity_outside);
                        R2_outside = R2[i];
                    }
                    double const v_cell0 = ScalarProd(r_ij, cell_vel);
                    double const v_cell1 = ScalarProd(r_ij, velocity_outside);
                    if(v_cell0 * v_cell1 > 0)
                    {
                        double const face_area = tess.GetArea(face_idx);
                        if(v_cell1 > 0)
                            dE += Er_outside * face_area * dt * v_cell1 * (0.5 - 0.5 * R2_outside);
                        else
                            dE += (0.5 - 0.5 * R2[i]) * new_Er[i] * face_area * dt * v_cell0;
                    }
                }
                extensives[i].Erad += dE;
                if(extensives[i].Erad < 0 || (!diffusion_.implicit_enthalpy_advection_ && (R2[i] < 0.3 || R2[i] > 1.1)))
                {
                    UniversalError eo("Negative energy in DiffusionForce2");
                    eo.addEntry("Erad", extensives[i].Erad);
                    eo.addEntry("Ecell", new_Er[i]);
                    eo.addEntry("R2", R2[i]);
                    eo.addEntry("dE", dE);
                    eo.addEntry("Volume", tess.GetVolume(i));
                    eo.addEntry("T", cells[i].temperature);
                    eo.addEntry("density", cells[i].density);
                    eo.addEntry("ID", cells[i].ID);
                    eo.addEntry("X", tess.GetMeshPoint(i).x);
                    eo.addEntry("Y", tess.GetMeshPoint(i).y);
                    eo.addEntry("Z", tess.GetMeshPoint(i).z);
                    throw eo;
                }
            }
            double max_diff = 0;
            size_t max_loc = 0;
            for(size_t i = 0; i < N; ++i)
            {
                double const denominator = tess.GetVolume(i) * (new_Er[i] + 0.005 * max_Er);
                double const absolute_change = std::abs(extensives[i].Erad - old_erad[i]);
                double diff = denominator > 0 ? absolute_change / denominator :
                    (absolute_change > 0 ? std::numeric_limits<double>::infinity() : 0);
                if(extensives[i].internal_energy > 10 * extensives[i].Erad)
                    diff *= 0.5;
                if(diff > max_diff)
                {
                    max_diff = diff;
                    max_loc = i;
                }
            }
            struct
            {
                double val;
                int mpi_id;
            } max_data;
            max_data.mpi_id = rank;
            max_data.val = max_diff;
#ifdef RICH_MPI
            MPI_Allreduce(MPI_IN_PLACE, &max_data, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
            max_diff = max_data.val;
#endif
            if(rank == max_data.mpi_id && max_diff > 0)
            {
                std::cout<<"DiffusionForce dt ID "<<cells[max_loc].ID<<" new Er "<<extensives[max_loc].Erad / tess.GetVolume(max_loc) <<" old Er "<<new_Er[max_loc]<<" max diff "<<max_diff<<" next dt "<<dt * std::min(0.2 / max_diff, 1.1)<<" density "<<cells[max_loc].density<<" T "<<cells[max_loc].temperature<<std::endl;
            }
            next_dt_ = (max_diff > 0) ? dt * std::min(0.3 / max_diff, 1.25) : dt * 1.25;
            return;
        }

        // Individual time step path (context != nullptr): soft-capped thread_local
        // scratch, lazy outside-box cache, two-tier prediction of active cells,
        // local passive limiter_cells (+ their owned neighbors), and changed passive
        // peer sources, plus 2 fused MPI_Allreduces covering all error paths.
        thread_local DiffusionForceIndScratch scratch;
        DiffusionForceIndScratchGuard scratch_guard{scratch};
        std::vector<size_t>& neighbors = scratch.neighbors;
        std::size_t const active_count = context->active_indices.size();
        std::vector<double>& old_erad = scratch.old_erad;
        old_erad.resize(active_count);
        bool local_active_oob = false;
        for(std::size_t k = 0; k < active_count; ++k)
        {
            std::size_t const i = context->active_indices[k];
            if(i >= N)
            {
                local_active_oob = true;
                old_erad[k] = 0.0;
                continue;
            }
            old_erad[k] = extensives[i].Erad;
        }

        const std::size_t field_count = std::min(cells.size(), tess.GetTotalPointNumber());
        auto const& all_face_neighbors = tess.GetAllFaceNeighbors();
        auto const& all_cell_faces = tess.GetAllCellFaces();
        auto const& mesh_points = tess.getMeshPoints();
        bool const use_bulk_geometry =
            all_face_neighbors.size() >= tess.GetTotalFacesNumber() &&
            mesh_points.size() >= tess.GetTotalPointNumber();
        bool const use_bulk_cell_faces = all_cell_faces.size() >= N;
        auto const cell_faces_of = [&](std::size_t idx) -> face_vec const&
        {
            return use_bulk_cell_faces ? all_cell_faces[idx] : tess.GetCellFaces(idx);
        };
        // Lazy tri-state cache: 0 = unknown, 1 = inside, 2 = outside. Avoids
        // O(mesh_points) virtual IsPointOutsideBox calls on sparse/idle events.
        if(use_bulk_geometry && N > 0)
            scratch.is_outside_box.assign(mesh_points.size(), 0);
        else
            scratch.is_outside_box.clear();
        auto const point_outside_box = [&](std::size_t idx) -> bool
        {
            if(idx < scratch.is_outside_box.size())
            {
                unsigned char& state = scratch.is_outside_box[idx];
                if(state == 0)
                    state = tess.IsPointOutsideBox(idx) ? 2 : 1;
                return state == 2;
            }
            return tess.IsPointOutsideBox(idx);
        };

        std::vector<double>& new_Er = scratch.new_Er;
        std::vector<Vector3D>& vel = scratch.vel;
        std::vector<double>& pred_density = scratch.pred_density;
        std::vector<double>& pred_temperature = scratch.pred_temperature;
        std::vector<size_t>& limiter_cells = scratch.limiter_cells;
        std::vector<size_t>& needed_ghost_slots = scratch.needed_ghost_slots;
        std::vector<unsigned char>& cell_predicted = scratch.cell_predicted;
        new_Er.resize(field_count);
        vel.resize(field_count);
        pred_density.resize(N);
        pred_temperature.clear();
        limiter_cells.clear();
        needed_ghost_slots.clear();
        cell_predicted.assign(N, 0);
        bool tracers_overridden = false;
        bool local_non_positive_cell = false;

        for(size_t i = 0; i < N; ++i)
            new_Er[i] = cells[i].Erad * cells[i].density;

        decltype(ComputationalCell3D::tracers) scratch_tracers;
        auto const predict_cell_kinematics = [&](std::size_t i)
        {
            if(i >= N || cell_predicted[i] != 0)
                return;
            double const volume = tess.GetVolume(i);
            double const mass = extensives[i].mass;
            if(!(std::isfinite(volume) && volume > 0.0 &&
                 std::isfinite(mass) && mass > 0.0))
            {
                local_non_positive_cell = true;
                pred_density[i] = cells[i].density;
                vel[i] = cells[i].velocity;
                new_Er[i] = cells[i].Erad * cells[i].density;
                cell_predicted[i] = 1;
                return;
            }
            double const predicted_density = mass / volume;
            pred_density[i] = predicted_density;
            vel[i] = extensives[i].momentum / mass;
            double const predicted_erad = extensives[i].Erad / mass;
            double const effective_erad = (std::isfinite(predicted_erad) && predicted_erad >= 0.0)
                ? predicted_erad : cells[i].Erad;
            new_Er[i] = effective_erad * predicted_density;
            cell_predicted[i] = 1;
        };

        auto const predict_cell_thermo = [&](std::size_t i)
        {
            if(i >= N)
                return;
            if(cell_predicted[i] == 0)
                predict_cell_kinematics(i);
            if(cell_predicted[i] >= 2 || local_non_positive_cell)
                return;
            double const mass = extensives[i].mass;
            if(!(std::isfinite(mass) && mass > 0.0))
            {
                local_non_positive_cell = true;
                return;
            }
            cell_predicted[i] = 2;
            double const predicted_density = pred_density[i];
            bool cell_tracers_changed = false;
            size_t const n_tr = std::min(cells[i].tracers.size(), extensives[i].tracers.size());
            for(size_t tr = 0; tr < n_tr; ++tr)
            {
                if(PassiveFateTracers::IsPassive(tr))
                    continue;
                double const pred_tr = extensives[i].tracers[tr] / mass;
                if(!(std::abs(pred_tr - cells[i].tracers[tr]) <=
                     1e-12 * std::max(1.0, std::abs(cells[i].tracers[tr]))))
                {
                    cell_tracers_changed = true;
                    tracers_overridden = true;
                    break;
                }
            }
            double const predicted_e = extensives[i].internal_energy / mass;
            if(std::isfinite(predicted_e) && predicted_e > 0.0)
            {
                bool const e_changed = !(std::abs(predicted_e - cells[i].internal_energy) <=
                    1e-12 * std::abs(cells[i].internal_energy));
                bool const density_changed = !(std::abs(predicted_density - cells[i].density) <=
                    1e-12 * std::abs(cells[i].density));
                bool const need_eos_T = e_changed || cell_tracers_changed || density_changed;
                if(need_eos_T)
                {
                    try
                    {
                        decltype(ComputationalCell3D::tracers) const* tr_ptr = &cells[i].tracers;
                        if(cell_tracers_changed)
                        {
                            scratch_tracers = cells[i].tracers;
                            for(size_t tr = 0; tr < n_tr; ++tr)
                                scratch_tracers[tr] = extensives[i].tracers[tr] / mass;
                            tr_ptr = &scratch_tracers;
                        }
                        double const new_T = eos_.de2T(predicted_density,
                            predicted_e, *tr_ptr, ComputationalCell3D::tracerNames);
                        if(std::isfinite(new_T) && new_T > 0.0)
                        {
                            if(pred_temperature.empty())
                                pred_temperature.assign(N, 0.0);
                            pred_temperature[i] = new_T;
                        }
                    }
                    catch(UniversalError const&)
                    {
                        // Keep committed cells[i].temperature until DefaultCellUpdater runs.
                    }
                }
            }
        };

        auto const predict_owned_neighbors_kinematics = [&](std::size_t idx)
        {
            if(idx >= N)
                return;
            if(use_bulk_geometry)
            {
                face_vec const& cfaces = cell_faces_of(idx);
                for(std::size_t face_idx : cfaces)
                {
                    auto const& fn = all_face_neighbors[face_idx];
                    std::size_t const neighbor = (fn.first == idx) ? fn.second : fn.first;
                    if(neighbor < N)
                        predict_cell_kinematics(neighbor);
                }
            }
            else
            {
                tess.GetNeighbors(idx, neighbors);
                for(std::size_t neighbor : neighbors)
                    if(neighbor < N)
                        predict_cell_kinematics(neighbor);
            }
        };

        for(size_t const i : context->active_indices)
            if(i < N)
                predict_cell_thermo(i);

        bool const local_all_active_ok = !local_active_oob &&
            CheckDiffusionAllActiveIdentityLocal(tess, cells, *context);

        auto const mark_limiter = [&](size_t idx)
        {
            if(idx < N && scratch.limiter_needed[idx] == 0)
            {
                scratch.limiter_needed[idx] = 1;
                limiter_cells.push_back(idx);
            }
        };
#ifdef RICH_MPI
        int comm_size = 1;
        MPI_Comm_size(MPI_COMM_WORLD, &comm_size);
        std::vector<int> const dup_procs = tess.GetDuplicatedProcs();
        std::vector<std::vector<std::size_t> > ghost_source_indices;
        DiffusionGhostSourceLookup ghost_source_lookup;
        std::vector<std::vector<std::size_t> > r2_source_indices;
        std::vector<std::vector<std::size_t> > outgoing_r2_req_ids;
        std::vector<unsigned char> send_r2_to_peer;
        std::vector<DiffusionGhostSlot>& ghost_slots = scratch.ghost_slots;
        ghost_slots.clear();
        bool ghost_slots_built = false;
        auto const ensure_ghost_slots = [&]()
        {
            if(ghost_slots_built)
                return;
            ghost_slots_built = true;
            if(field_count > N)
            {
                ghost_slots.reserve(field_count - N);
                for(std::size_t ghost = N; ghost < field_count; ++ghost)
                    if(!point_outside_box(ghost))
                        ghost_slots.push_back(DiffusionGhostSlot{cells[ghost].ID, ghost});
                std::sort(ghost_slots.begin(), ghost_slots.end(),
                    [](DiffusionGhostSlot const& a, DiffusionGhostSlot const& b)
                    {
                        return a.id < b.id;
                    });
            }
        };
        auto const kinematics_changed_from_cell = [&](std::size_t i) -> bool
        {
            double const cell_er = cells[i].Erad * cells[i].density;
            if(!(std::abs(new_Er[i] - cell_er) <=
                 1e-13 * std::max(std::abs(cell_er), std::abs(new_Er[i]))))
                return true;
            Vector3D const& cv = cells[i].velocity;
            Vector3D const& pv = vel[i];
            double const v_scale = std::max(1e-300,
                std::max(std::max(std::abs(cv.x), std::abs(cv.y)), std::abs(cv.z)));
            if(!(std::abs(pv.x - cv.x) <= 1e-13 * std::max(v_scale, std::abs(pv.x))) ||
               !(std::abs(pv.y - cv.y) <= 1e-13 * std::max(v_scale, std::abs(pv.y))) ||
               !(std::abs(pv.z - cv.z) <= 1e-13 * std::max(v_scale, std::abs(pv.z))))
                return true;
            return false;
        };
        bool local_metadata_valid = true;
        bool local_demand_r2_ok = true;
        bool const local_peers_unique = ArePeersValidAndUnique(dup_procs, comm_size);
        bool use_direct_exchange = false;
        bool any_changed_passive_peer_source = false;
#endif
        bool partial_prepared = false;
        auto const prepare_partial_data = [&]()
        {
            if(partial_prepared)
                return;
            partial_prepared = true;
            scratch.limiter_needed.assign(N, 0);
            limiter_cells.clear();
            limiter_cells.reserve(std::min(N, active_count * 16 + 64));
            needed_ghost_slots.clear();
            std::size_t const ghost_span = field_count > N ? field_count - N : 0;
            scratch.ghost_needed.assign(ghost_span, 0);
#ifdef RICH_MPI
            local_demand_r2_ok = !tess.HasPeriodic();
#endif
            for(size_t active : context->active_indices)
            {
                if(active >= N)
                    continue;
                mark_limiter(active);
                if(use_bulk_geometry)
                {
                    face_vec const& active_faces = cell_faces_of(active);
                    for(std::size_t face_idx : active_faces)
                    {
                        auto const& fn = all_face_neighbors[face_idx];
                        std::size_t const neighbor = (fn.first == active) ? fn.second : fn.first;
                        if(neighbor < N)
                            mark_limiter(neighbor);
                        else if(!point_outside_box(neighbor))
                        {
                            if(neighbor < field_count)
                            {
                                if(scratch.ghost_needed[neighbor - N] == 0)
                                {
                                    scratch.ghost_needed[neighbor - N] = 1;
                                    needed_ghost_slots.push_back(neighbor);
                                }
                            }
#ifdef RICH_MPI
                            else
                                local_demand_r2_ok = false;
#endif
                        }
                    }
                }
                else
                {
                    tess.GetNeighbors(active, neighbors);
                    for(size_t neighbor : neighbors)
                    {
                        if(neighbor < N)
                            mark_limiter(neighbor);
                        else if(!point_outside_box(neighbor))
                        {
                            if(neighbor < field_count)
                            {
                                if(scratch.ghost_needed[neighbor - N] == 0)
                                {
                                    scratch.ghost_needed[neighbor - N] = 1;
                                    needed_ghost_slots.push_back(neighbor);
                                }
                            }
#ifdef RICH_MPI
                            else
                                local_demand_r2_ok = false;
#endif
                        }
                    }
                }
            }
            // Predict full primitives for passive owned neighbors in limiter_cells
            // and kinematics (new_Er) for their owned neighbors so local active-passive
            // faces and passive R2 gradients see post-flux extensives in both halves.
            for(std::size_t const p : limiter_cells)
            {
                if(!context->isActive(p))
                    predict_cell_thermo(p);
                predict_owned_neighbors_kinematics(p);
            }
#ifdef RICH_MPI
            auto const& ghost_indices = tess.GetGhostIndeces();
            outgoing_r2_req_ids.clear();
            if(local_demand_r2_ok)
            {
                if(ghost_indices.size() != dup_procs.size())
                {
                    local_demand_r2_ok = false;
                }
                else if(!needed_ghost_slots.empty())
                {
                    outgoing_r2_req_ids.resize(dup_procs.size());
                    scratch.ghost_covered.assign(scratch.ghost_needed.size(), 0);
                    for(std::size_t peer = 0; peer < dup_procs.size(); ++peer)
                    {
                        auto& reqs = outgoing_r2_req_ids[peer];
                        for(std::size_t g : ghost_indices[peer])
                        {
                            if(g >= N && g < field_count && scratch.ghost_needed[g - N] != 0)
                            {
                                scratch.ghost_covered[g - N] = 1;
                                reqs.push_back(cells[g].ID);
                            }
                        }
                        if(reqs.size() > 1)
                        {
                            std::sort(reqs.begin(), reqs.end());
                            reqs.erase(std::unique(reqs.begin(), reqs.end()), reqs.end());
                        }
                    }
                    for(std::size_t g : needed_ghost_slots)
                    {
                        if(scratch.ghost_covered[g - N] == 0)
                        {
                            local_demand_r2_ok = false;
                            break;
                        }
                    }
                }
            }
            CollectDiffusionGhostSourcesLocal(
                tess, scratch.canonical_to_local, ghost_source_indices,
                ghost_source_lookup, N > 0, local_metadata_valid);
            scratch.cell_kin_changed.assign(N, 0);
            any_changed_passive_peer_source = false;
            for(auto const& peer_sources : ghost_source_indices)
            {
                for(std::size_t source : peer_sources)
                {
                    if(source >= N || context->isActive(source))
                        continue;
                    if(cell_predicted[source] == 0)
                        predict_cell_kinematics(source);
                    if(!local_non_positive_cell && scratch.cell_kin_changed[source] == 0 &&
                       kinematics_changed_from_cell(source))
                    {
                        scratch.cell_kin_changed[source] = 1;
                        any_changed_passive_peer_source = true;
                    }
                }
            }
#endif
        };

        // Whenever local_all_active_ok == true, CheckDiffusionAllActiveIdentityLocal
        // already proves metadata_valid == true and demand_r2_ok == true, so full
        // steps skip partial prep completely before Fused Collective #1.
        if(!local_all_active_ok)
            prepare_partial_data();

        double max_Er = N == 0 ? 0.0 :
            *std::max_element(new_Er.begin(), new_Er.begin() + static_cast<std::ptrdiff_t>(N));

        bool all_active_identity = local_all_active_ok;
#ifdef RICH_MPI
        // Fused Collective #1: reduces all_active_identity, ghost metadata validity,
        // demand-driven R2 agreement, peer-uniqueness agreement, pre-exchange error
        // flags (active OOB / non-positive cell), and global max_Er in ONE MPI_Allreduce.
        double pre_reduce[7] = {
            local_all_active_ok ? 0.0 : 1.0,
            local_metadata_valid ? 0.0 : 1.0,
            local_demand_r2_ok ? 0.0 : 1.0,
            local_peers_unique ? 0.0 : 1.0,
            local_active_oob ? 1.0 : 0.0,
            local_non_positive_cell ? 1.0 : 0.0,
            max_Er};
        MPI_Allreduce(MPI_IN_PLACE, pre_reduce, 7, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        all_active_identity = (pre_reduce[0] == 0.0);
        bool const global_metadata_valid = (pre_reduce[1] == 0.0);
        bool const use_demand_r2 = (pre_reduce[2] == 0.0);
        bool const global_peers_unique = (pre_reduce[3] == 0.0);
        bool const global_active_oob = (pre_reduce[4] != 0.0);
        bool const global_non_positive_cell = (pre_reduce[5] != 0.0);
        max_Er = pre_reduce[6];
        if(global_active_oob)
            throw std::out_of_range("DiffusionForce active cell is out of range");
        if(global_non_positive_cell)
            throw std::runtime_error("DiffusionForce cannot predict a non-positive cell");
        if(!all_active_identity && !global_metadata_valid)
            throw UniversalError("Individual ghost source metadata is invalid");

        std::vector<unsigned char>& ghost_has_kin = scratch.ghost_has_kin;
        if(all_active_identity)
        {
            std::vector<double>& kin = scratch.kin;
            kin.resize(N * 4);
            for(std::size_t i = 0; i < N; ++i)
            {
                kin[4 * i] = new_Er[i];
                kin[4 * i + 1] = vel[i].x;
                kin[4 * i + 2] = vel[i].y;
                kin[4 * i + 3] = vel[i].z;
            }
            MPI_exchange_data(tess, kin, true, 4);
            for(std::size_t ghost = N; ghost < field_count; ++ghost)
            {
                if(!point_outside_box(ghost))
                {
                    new_Er[ghost] = kin[4 * ghost];
                    vel[ghost].Set(kin[4 * ghost + 1], kin[4 * ghost + 2], kin[4 * ghost + 3]);
                }
            }
        }
        else
        {
            if(local_all_active_ok)
                prepare_partial_data();
            ghost_has_kin.assign(field_count > N ? field_count - N : 0, 0);
            use_direct_exchange =
                use_demand_r2 && global_peers_unique && comm_size > 1 && comm_size <= 4096;
            bool const rank_sends_kin_or_req = (active_count > 0) || any_changed_passive_peer_source;
            std::vector<std::uint64_t> send_kin_rank_bits;
            if(use_direct_exchange)
            {
                std::size_t const words =
                    (static_cast<std::size_t>(comm_size) + 63u) / 64u;
                send_kin_rank_bits.assign(words, 0ull);
                if(rank_sends_kin_or_req && rank >= 0 && rank < comm_size)
                {
                    std::size_t const urank = static_cast<std::size_t>(rank);
                    send_kin_rank_bits[urank >> 6] |= (UINT64_C(1) << (urank & 63u));
                }
                MPI_Allreduce(MPI_IN_PLACE, send_kin_rank_bits.data(),
                    static_cast<int>(words), MPI_UINT64_T, MPI_BOR, MPI_COMM_WORLD);
            }
            auto const should_send_kin = [&](std::size_t source) -> bool
            {
                return context->isActive(source) ||
                    (source < scratch.cell_kin_changed.size() && scratch.cell_kin_changed[source] != 0);
            };
            // Single round-trip exchange: sends active and changed-passive (new_Er, velocity)
            // kinematics and piggybacks exact demand-driven R2 ghost-ID requests.
            exchange_individual_diffusion_kinematics_and_requests(
                tess, cells, *context, dup_procs, rank,
                use_direct_exchange, rank_sends_kin_or_req, send_kin_rank_bits,
                scratch.canonical_to_local, ghost_source_lookup,
                ghost_source_indices, should_send_kin, use_demand_r2, outgoing_r2_req_ids,
                ensure_ghost_slots, ghost_slots,
                N, ghost_has_kin, new_Er, vel,
                scratch.peer_id_map, r2_source_indices, send_r2_to_peer);
            if(!use_demand_r2)
            {
                for(std::size_t peer = 0; peer < ghost_source_indices.size(); ++peer)
                    PopulateDiffusionGhostSourcePeer(
                        tess, scratch.canonical_to_local, ghost_source_lookup,
                        peer, ghost_source_indices);
                r2_source_indices = ghost_source_indices;
            }
            for(auto const& peer_sources : r2_source_indices)
            {
                for(std::size_t local : peer_sources)
                {
                    mark_limiter(local);
                    if(local < N)
                    {
                        predict_cell_thermo(local);
                        predict_owned_neighbors_kinematics(local);
                    }
                }
            }
        }
#else
        if(local_active_oob)
            throw std::out_of_range("DiffusionForce active cell is out of range");
        if(local_non_positive_cell)
            throw std::runtime_error("DiffusionForce cannot predict a non-positive cell");
#endif

        auto const ghost_or_owned_Er = [&](std::size_t idx) -> double
        {
            if(idx < N)
                return new_Er[idx];
#ifdef RICH_MPI
            if(all_active_identity || (idx - N < scratch.ghost_has_kin.size() && scratch.ghost_has_kin[idx - N] != 0))
                return new_Er[idx];
#endif
            return cells[idx].Erad * cells[idx].density;
        };
        auto const ghost_or_owned_vel = [&](std::size_t idx) -> Vector3D const&
        {
            if(idx < N)
                return cell_predicted[idx] != 0 ? vel[idx] : cells[idx].velocity;
#ifdef RICH_MPI
            if(all_active_identity || (idx - N < scratch.ghost_has_kin.size() && scratch.ghost_has_kin[idx - N] != 0))
                return vel[idx];
#endif
            return cells[idx].velocity;
        };

        std::vector<double>& R2 = scratch.R2;
        if(all_active_identity)
        {
            R2.assign(field_count, std::numeric_limits<double>::quiet_NaN());
            std::fill_n(R2.begin(), N, 0.0);
        }
        else if(!limiter_cells.empty() || !needed_ghost_slots.empty())
        {
            R2.resize(field_count);
            for(size_t const i : limiter_cells)
                R2[i] = 0.0;
            for(size_t const g : needed_ghost_slots)
                R2[g] = std::numeric_limits<double>::quiet_NaN();
        }

        size_t const Nzero = diffusion_.zero_cells_.size();
        std::vector<size_t> zero_indeces;
        zero_indeces.reserve(Nzero);
        for(size_t i = 0; i < Nzero; ++i)
            zero_indeces.push_back(binary_index_find(ComputationalCell3D::stickerNames, diffusion_.zero_cells_[i]));
        ComputationalCell3D dummy_cell;
        STAgreyOpacity const* const sta_opacity =
            (typeid(diffusion_.D_coefficient_calcualtor) == typeid(STAgreyOpacity))
            ? static_cast<STAgreyOpacity const*>(&diffusion_.D_coefficient_calcualtor)
            : nullptr;
        double const density_scale =
            (diffusion_.length_scale_ > 0.0 && std::isfinite(diffusion_.length_scale_))
            ? diffusion_.mass_scale_ / (diffusion_.length_scale_ * diffusion_.length_scale_ * diffusion_.length_scale_)
            : 1.0;
        bool const reset_active_limits = (phase != IndividualSourcePhase::SecondHalf) ||
            (individual_time_step_limits_.size() != N);

        std::vector<ComputationalCell3D>& boundary_cells = scratch.boundary_cells;
        std::vector<unsigned char>& boundary_cell_ready = scratch.boundary_cell_ready;
        boundary_cells.clear();
        boundary_cell_ready.clear();
        auto const prepare_boundary_cell = [&](std::size_t i)
        {
            if(boundary_cells.empty())
            {
                boundary_cells.resize(N);
                boundary_cell_ready.assign(N, 0);
            }
            if(boundary_cell_ready[i] != 0)
                return;
            boundary_cell_ready[i] = 1;
            ComputationalCell3D& bc = boundary_cells[i];
            bc = cells[i];
            if(cell_predicted[i] != 0)
            {
                double const mass = extensives[i].mass;
                if(std::isfinite(mass) && mass > 0.0)
                {
                    bc.density = pred_density[i];
                    bc.velocity = vel[i];
                    double const pred_erad = extensives[i].Erad / mass;
                    if(std::isfinite(pred_erad) && pred_erad >= 0.0)
                        bc.Erad = pred_erad;
                    size_t const n_tr = std::min(bc.tracers.size(), extensives[i].tracers.size());
                    for(size_t tr = 0; tr < n_tr; ++tr)
                        bc.tracers[tr] = extensives[i].tracers[tr] / mass;
                    if(i < pred_temperature.size() && pred_temperature[i] > 0.0)
                        bc.temperature = pred_temperature[i];
                    double const pred_e = extensives[i].internal_energy / mass;
                    if(std::isfinite(pred_e) && pred_e > 0.0)
                    {
                        bc.internal_energy = pred_e;
                        try
                        {
                            double const new_P = eos_.de2p(bc.density, bc.internal_energy,
                                bc.tracers, ComputationalCell3D::tracerNames);
                            if(std::isfinite(new_P) && new_P > 0.0)
                                bc.pressure = new_P;
                        }
                        catch(UniversalError const&)
                        {
                            // Keep committed cells[i].pressure until DefaultCellUpdater runs.
                        }
                    }
                }
            }
        };

        auto const calc_cell_r2 = [&](size_t i)
        {
            for(size_t j = 0; j < Nzero; ++j)
                if(cells[i].stickers[zero_indeces[j]])
                    return;
            if(!momentum_limit_ || !diffusion_.flux_limiter_)
            {
                R2[i] = 1.0 / 3.0;
                return;
            }
            double const volume = tess.GetVolume(i);
            face_vec const& faces = cell_faces_of(i);
            size_t const Nneigh = faces.size();
            if(!use_bulk_geometry)
                tess.GetNeighbors(i, neighbors);
            Vector3D const point = use_bulk_geometry ? mesh_points[i] : tess.GetMeshPoint(i);
            Vector3D gradE(0, 0, 0);
            for(size_t j = 0; j < Nneigh; ++j)
            {
                size_t const face_idx = faces[j];
                size_t const neighbor_j = use_bulk_geometry
                    ? (all_face_neighbors[face_idx].first == i
                        ? all_face_neighbors[face_idx].second
                        : all_face_neighbors[face_idx].first)
                    : neighbors[j];
                Vector3D r_ij = point - (use_bulk_geometry ? mesh_points[neighbor_j] : tess.GetMeshPoint(neighbor_j));
                r_ij *= 1.0 / abs(r_ij);
                double Emid = 0;
                if(!point_outside_box(neighbor_j))
                    Emid = 0.5 * (new_Er[i] + ghost_or_owned_Er(neighbor_j));
                else
                {
                    Vector3D dummy_v;
                    prepare_boundary_cell(i);
                    diffusion_.boundary_calc_.GetOutSideValues(tess, boundary_cells, i, neighbor_j, new_Er, Emid, dummy_v);
                    Emid *= 0.5;
                    Emid += 0.5 * new_Er[i];
                }
                gradE += r_ij * (tess.GetArea(face_idx) * Emid);
            }
            gradE *= -1.0 / (diffusion_.length_scale_ * volume);
            double const cell_rho_unscaled = cell_predicted[i] != 0 ? pred_density[i] : cells[i].density;
            double D = 0.0;
            if(sta_opacity != nullptr)
            {
                double const scaled_rho = cell_rho_unscaled * density_scale;
                double const cell_T = (i < pred_temperature.size() && pred_temperature[i] > 0.0)
                    ? pred_temperature[i] : cells[i].temperature;
                if(scaled_rho > 0.0 && cell_T > 0.0 &&
                   std::isfinite(scaled_rho) && std::isfinite(cell_T))
                {
                    D = sta_opacity->CalcDiffusionCoefficientFast(
                        scaled_rho, std::log(scaled_rho), std::log(cell_T));
                }
                else
                {
                    dummy_cell = cells[i];
                    dummy_cell.density = scaled_rho;
                    dummy_cell.temperature = cell_T;
                    D = diffusion_.D_coefficient_calcualtor.CalcDiffusionCoefficient(dummy_cell);
                }
            }
            else
            {
                dummy_cell = cells[i];
                dummy_cell.density = cell_rho_unscaled;
                if(i < pred_temperature.size() && pred_temperature[i] > 0.0)
                    dummy_cell.temperature = pred_temperature[i];
                if(tracers_overridden && cell_predicted[i] >= 2 &&
                   std::isfinite(extensives[i].mass) && extensives[i].mass > 0.0)
                {
                    double const inv_m = 1.0 / extensives[i].mass;
                    size_t const n_tr = std::min(dummy_cell.tracers.size(), extensives[i].tracers.size());
                    for(size_t tr = 0; tr < n_tr; ++tr)
                        dummy_cell.tracers[tr] = extensives[i].tracers[tr] * inv_m;
                }
                dummy_cell.density *= density_scale;
                D = diffusion_.D_coefficient_calcualtor.CalcDiffusionCoefficient(dummy_cell);
            }
            double const lambda = CG::CalcSingleFluxLimiter(gradE, D, new_Er[i]);
            R2[i] = lambda / 3 + boost::math::pow<2>(lambda * abs(gradE) * D
                / (CG::speed_of_light * new_Er[i]));
            if(!std::isfinite(R2[i]) || R2[i] < 0.3)
            {
                double const scaled_gradient = abs(gradE) * D /
                    (CG::speed_of_light * new_Er[i] + 1e-200);
                double const R = 3 * scaled_gradient;
                double const limiter_times_R = R < 1e-2
                    ? R * (1 - R * R / 15 + 2 * boost::math::pow<4>(R) / 315)
                    : 3 * (1.0 / std::tanh(R) - 1.0 / R);
                R2[i] = lambda / 3 +
                    boost::math::pow<2>(limiter_times_R / 3);
            }
        };
        if(all_active_identity)
        {
            for(size_t i = 0; i < N; ++i)
                calc_cell_r2(i);
        }
        else
        {
            for(size_t const i : limiter_cells)
                calc_cell_r2(i);
        }
#ifdef RICH_MPI
        if(all_active_identity)
            MPI_exchange_data(tess, R2, true);
        else
            exchange_individual_diffusion_r2(
                dup_procs, rank, use_direct_exchange, send_r2_to_peer,
                outgoing_r2_req_ids, cells, r2_source_indices,
                active_count > 0, ensure_ghost_slots, ghost_slots, R2);
#endif
        // Partial hydro builds close two source layers. Every physical
        // neighbor of an active cell must therefore have a complete owner
        // target whose R2 was computed above, never an inferred ghost gradient.
        int neighbors_ready = 1;
        if(all_active_identity)
        {
            for(std::size_t i = 0; i < N; ++i)
                if(!std::isfinite(R2[i]))
                    neighbors_ready = 0;
            for(std::size_t g = N; g < field_count; ++g)
                if(!point_outside_box(g) && !std::isfinite(R2[g]))
                    neighbors_ready = 0;
        }
        else if(active_count > 0)
        {
            for(std::size_t active : context->active_indices)
            {
                if(use_bulk_geometry)
                {
                    face_vec const& active_faces = cell_faces_of(active);
                    for(std::size_t face_idx : active_faces)
                    {
                        auto const& fn = all_face_neighbors[face_idx];
                        std::size_t const neighbor = (fn.first == active) ? fn.second : fn.first;
                        if(!point_outside_box(neighbor) &&
                            (neighbor >= R2.size() || !std::isfinite(R2[neighbor])))
                            neighbors_ready = 0;
                    }
                }
                else
                {
                    tess.GetNeighbors(active, neighbors);
                    for(std::size_t neighbor : neighbors)
                        if(!point_outside_box(neighbor) &&
                            (neighbor >= R2.size() || !std::isfinite(R2[neighbor])))
                            neighbors_ready = 0;
                }
            }
        }

        std::vector<double>& gross_outflow_vol_rates = scratch.gross_outflow_vol_rates;
        gross_outflow_vol_rates.assign(active_count, 0.0);
        std::vector<double>& new_limits = scratch.new_limits;
        new_limits.resize(active_count);
        bool local_bad_energy_or_r2 = false;
        std::size_t bad_cell_index = 0;
        double bad_cell_Erad = 0.0;
        double bad_cell_dE = 0.0;
        double bad_cell_R2 = 0.0;
        double max_diff = 0.0;
        size_t max_loc = 0;
        if(!local_non_positive_cell && neighbors_ready != 0 && active_count > 0)
        {
            double const fraction = phase == IndividualSourcePhase::Full ? 1.0 : 0.5;
            double const pos_factor = phase == IndividualSourcePhase::Full ? 0.3 : 1.0;
            for(std::size_t k = 0; k < active_count; ++k)
            {
                size_t const i = context->active_indices[k];
                bool is_zero = false;
                for(size_t j = 0; j < Nzero; ++j)
                    if(cells[i].stickers[zero_indeces[j]])
                    {
                        is_zero = true;
                        break;
                    }
                if(!is_zero)
                {
                    face_vec const& faces = cell_faces_of(i);
                    size_t const Nneigh = faces.size();
                    if(!use_bulk_geometry)
                        tess.GetNeighbors(i, neighbors);
                    Vector3D const point = use_bulk_geometry ? mesh_points[i] : tess.GetMeshPoint(i);
                    Vector3D const& cell_vel = vel[i];
                    double dE = 0.0;
                    double gross_outflow_vol_rate = 0.0;
                    double const applied_dt = fraction * context->cellTimeStep(i);
                    for(size_t j = 0; j < Nneigh && !diffusion_.implicit_enthalpy_advection_; ++j)
                    {
                        size_t const face_idx = faces[j];
                        size_t const neighbor_j = use_bulk_geometry
                            ? (all_face_neighbors[face_idx].first == i
                                ? all_face_neighbors[face_idx].second
                                : all_face_neighbors[face_idx].first)
                            : neighbors[j];
                        Vector3D r_ij = point - (use_bulk_geometry ? mesh_points[neighbor_j] : tess.GetMeshPoint(neighbor_j));
                        r_ij *= 1.0 / abs(r_ij);
                        Vector3D velocity_outside;
                        double Er_outside, R2_outside;
                        if(!point_outside_box(neighbor_j))
                        {
                            velocity_outside = ghost_or_owned_vel(neighbor_j);
                            Er_outside = ghost_or_owned_Er(neighbor_j);
                            R2_outside = R2[neighbor_j];
                        }
                        else
                        {
                            prepare_boundary_cell(i);
                            diffusion_.boundary_calc_.GetOutSideValues(tess, boundary_cells, i, neighbor_j, new_Er, Er_outside, velocity_outside);
                            R2_outside = R2[i];
                        }
                        double const v_cell0 = ScalarProd(r_ij, cell_vel);
                        double const v_cell1 = ScalarProd(r_ij, velocity_outside);
                        if(v_cell0 * v_cell1 > 0)
                        {
                            double const face_area = tess.GetArea(face_idx);
                            if(v_cell1 > 0)
                                dE += Er_outside * face_area * applied_dt * v_cell1 * (0.5 - 0.5 * R2_outside);
                            else
                            {
                                dE += (0.5 - 0.5 * R2[i]) * new_Er[i] * face_area * applied_dt * v_cell0;
                                double const out_vol_rate = (0.5 - 0.5 * R2[i]) * face_area * (-v_cell0);
                                if(out_vol_rate > 0.0)
                                    gross_outflow_vol_rate += out_vol_rate;
                            }
                        }
                    }
                    gross_outflow_vol_rates[k] = gross_outflow_vol_rate;
                    extensives[i].Erad += dE;
                    if(!(extensives[i].Erad >= 0.0) ||
                       (!diffusion_.implicit_enthalpy_advection_ && !(R2[i] >= 0.3 && R2[i] <= 1.1)))
                    {
                        local_bad_energy_or_r2 = true;
                        bad_cell_index = i;
                        bad_cell_Erad = extensives[i].Erad;
                        bad_cell_dE = dE;
                        bad_cell_R2 = R2[i];
                        break;
                    }
                }

                double const volume = tess.GetVolume(i);
                double const denominator = volume * (new_Er[i] + 0.005 * max_Er);
                double const absolute_change = std::abs(extensives[i].Erad - old_erad[k]);
                double diff = denominator > 0 ? absolute_change / denominator :
                    (absolute_change > 0 ? std::numeric_limits<double>::infinity() : 0);
                if(extensives[i].internal_energy > 10 * extensives[i].Erad)
                    diff *= 0.5;
                double const applied_dt_cell = context->cellTimeStep(i);
                double const nominal_dt = context->nominalCellTimeStep(i);
                double candidate = diff > 0 ?
                    std::min(fraction * applied_dt_cell * 0.3 / diff, nominal_dt * 2.0) :
                    nominal_dt * 2.0;
                // Unpadded positivity bound on GROSS explicit enthalpy outflow:
                // cannot be masked by canceling inflow or by 0.005 * max_Er padding.
                double const gross_vol_rate = gross_outflow_vol_rates[k];
                if(gross_vol_rate > 0.0 && volume > 0.0 &&
                   std::isfinite(gross_vol_rate) && std::isfinite(volume))
                {
                    double const pos_numer = pos_factor * volume;
                    if(gross_vol_rate >= 1.0 || pos_numer < std::numeric_limits<double>::max() * gross_vol_rate)
                    {
                        double const pos_candidate = pos_numer / gross_vol_rate;
                        if(std::isfinite(pos_candidate))
                            candidate = std::min(candidate, pos_candidate);
                    }
                }
                double const prev_limit = (!reset_active_limits && i < individual_time_step_limits_.size())
                    ? individual_time_step_limits_[i]
                    : std::numeric_limits<double>::infinity();
                new_limits[k] = std::min(prev_limit, candidate);
                if(diff > max_diff)
                {
                    max_diff = diff;
                    max_loc = i;
                }
            }
        }

        int max_rank = rank;
        bool any_non_positive_cell = local_non_positive_cell;
        bool any_missing_neighbor_r2 = (neighbors_ready == 0);
        bool any_bad_energy_or_r2 = local_bad_energy_or_r2;
        int bad_energy_rank = local_bad_energy_or_r2 ? rank : -1;
#ifdef RICH_MPI
        // Fused Collective #2: combines non-positive cell, neighbors_ready,
        // negative-energy/bad-R2 error reduction, and diagnostic max_diff MPI_MAXLOC
        // in ONE MPI_Allreduce so no rank can throw and deadlock surviving ranks.
        struct
        {
            double val;
            int mpi_id;
        } post_reduce[4] = {
            {local_non_positive_cell ? 1.0 : 0.0, rank},
            {neighbors_ready != 0 ? 0.0 : 1.0, rank},
            {local_bad_energy_or_r2 ? 1.0 : 0.0, rank},
            {max_diff, rank}};
        MPI_Allreduce(MPI_IN_PLACE, post_reduce, 4, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
        any_non_positive_cell = (post_reduce[0].val != 0.0);
        any_missing_neighbor_r2 = (post_reduce[1].val != 0.0);
        any_bad_energy_or_r2 = (post_reduce[2].val != 0.0);
        bad_energy_rank = post_reduce[2].mpi_id;
        max_diff = post_reduce[3].val;
        max_rank = post_reduce[3].mpi_id;
#endif
        if(any_non_positive_cell || any_missing_neighbor_r2 || any_bad_energy_or_r2)
        {
            for(std::size_t k = 0; k < active_count; ++k)
                extensives[context->active_indices[k]].Erad = old_erad[k];
            if(any_non_positive_cell)
                throw std::runtime_error("DiffusionForce cannot predict a non-positive cell");
            if(any_missing_neighbor_r2)
                throw std::runtime_error("DiffusionForce is missing an owner-computed neighbor R2");
            UniversalError eo("Negative energy in DiffusionForce2");
            if(local_bad_energy_or_r2)
            {
                std::size_t const i = bad_cell_index;
                double const cell_rho = cell_predicted[i] != 0 ? pred_density[i] : cells[i].density;
                double const cell_T = (i < pred_temperature.size() && pred_temperature[i] > 0.0)
                    ? pred_temperature[i] : cells[i].temperature;
                eo.addEntry("Erad", bad_cell_Erad);
                eo.addEntry("Ecell", new_Er[i]);
                eo.addEntry("R2", bad_cell_R2);
                eo.addEntry("dE", bad_cell_dE);
                eo.addEntry("Volume", tess.GetVolume(i));
                eo.addEntry("T", cell_T);
                eo.addEntry("density", cell_rho);
                eo.addEntry("ID", cells[i].ID);
                eo.addEntry("X", tess.GetMeshPoint(i).x);
                eo.addEntry("Y", tess.GetMeshPoint(i).y);
                eo.addEntry("Z", tess.GetMeshPoint(i).z);
            }
            else
            {
                eo.addEntry("failing_rank", bad_energy_rank);
            }
            throw eo;
        }

        if(individual_time_step_limits_.size() != N)
            individual_time_step_limits_.resize(N, std::numeric_limits<double>::infinity());
        for(std::size_t k = 0; k < active_count; ++k)
            individual_time_step_limits_[context->active_indices[k]] = new_limits[k];

        double representative_dt = dt;
        if(max_loc < N)
            representative_dt = context->cellTimeStep(max_loc);
        if(rank == max_rank && max_diff > 0)
        {
            double const loc_rho = cell_predicted[max_loc] != 0 ? pred_density[max_loc] : cells[max_loc].density;
            double const loc_T = (max_loc < pred_temperature.size() && pred_temperature[max_loc] > 0.0)
                ? pred_temperature[max_loc] : cells[max_loc].temperature;
            std::cout<<"DiffusionForce dt ID "<<cells[max_loc].ID<<" new Er "<<extensives[max_loc].Erad / tess.GetVolume(max_loc) <<" old Er "<<new_Er[max_loc]<<" max diff "<<max_diff<<" next dt "<<representative_dt * std::min(0.2 / max_diff, 1.1)<<" density "<<loc_rho<<" T "<<loc_T<<std::endl;
        }
        next_dt_ = std::numeric_limits<double>::infinity();
        for(size_t i : context->active_indices)
            if(i < individual_time_step_limits_.size())
                next_dt_ = std::min(next_dt_, individual_time_step_limits_[i]);
	}


double DiffusionForce::SuggestInverseTimeStep(void)const
{
	    return 1.0 / next_dt_;
}

void DiffusionForce::SynchronizedIndividualLimits(const Tessellation3D& tess,
	const vector<ComputationalCell3D>& cells,
	const vector<Conserved3D>& extensives,
	double /*time*/,
	vector<double>& limits,
	vector<Vector3D>& /*accelerations*/) const
{
	size_t const N = tess.GetPointNo();
	int local_valid = (cells.size() >= N && extensives.size() >= N && limits.size() >= N) ? 1 : 0;
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &local_valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
	if(local_valid == 0)
		throw std::invalid_argument("DiffusionForce synchronized individual cell counts are inconsistent");
	if(diffusion_.implicit_enthalpy_advection_)
		throw UniversalError("Diffusion::implicit_enthalpy_advection_ is not supported with individual time steps");

	std::vector<double> new_Er(N, 0.0);
	std::vector<Vector3D> velocities(N, Vector3D());
	double max_Er = 0.0;
	for(size_t i = 0; i < N; ++i)
	{
		new_Er[i] = cells[i].Erad * cells[i].density;
		velocities[i] = cells[i].velocity;
		if(new_Er[i] > max_Er)
			max_Er = new_Er[i];
	}
#ifdef RICH_MPI
	MPI_exchange_data(tess, new_Er, true);
	MPI_exchange_data(tess, velocities, true);
	MPI_Allreduce(MPI_IN_PLACE, &max_Er, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif

	size_t const Nzero = diffusion_.zero_cells_.size();
	std::vector<size_t> zero_indeces;
	zero_indeces.reserve(Nzero);
	for(size_t i = 0; i < Nzero; ++i)
		zero_indeces.push_back(binary_index_find(ComputationalCell3D::stickerNames, diffusion_.zero_cells_[i]));

	auto is_zero_cell = [&](size_t i) -> bool {
		for(size_t j = 0; j < Nzero; ++j)
			if(cells[i].stickers[zero_indeces[j]])
				return true;
		return false;
	};

	std::vector<double> R2(N, 0.0);
	std::vector<size_t> neighbors;
	auto const& all_face_neighbors = tess.GetAllFaceNeighbors();
	auto const& mesh_points = tess.getMeshPoints();
	bool const use_bulk_geometry =
		all_face_neighbors.size() >= tess.GetTotalFacesNumber() &&
		mesh_points.size() >= tess.GetTotalPointNumber();
	std::vector<unsigned char> is_outside_box;
	if(use_bulk_geometry && N > 0)
	{
		is_outside_box.resize(mesh_points.size(), 0);
		for(std::size_t idx = 0; idx < mesh_points.size(); ++idx)
			is_outside_box[idx] = tess.IsPointOutsideBox(idx) ? 1 : 0;
	}
	auto const point_outside_box = [&](std::size_t idx) -> bool
	{
		return idx < is_outside_box.size() ? (is_outside_box[idx] != 0) : tess.IsPointOutsideBox(idx);
	};
	ComputationalCell3D dummy_cell;
	STAgreyOpacity const* const sta_opacity =
		(typeid(diffusion_.D_coefficient_calcualtor) == typeid(STAgreyOpacity))
		? static_cast<STAgreyOpacity const*>(&diffusion_.D_coefficient_calcualtor)
		: nullptr;
	bool const compute_flux_limited_R2 = diffusion_.flux_limiter_ && momentum_limit_ &&
		diffusion_.length_scale_ > 0.0 && std::isfinite(diffusion_.length_scale_);
	double const inv_length_scale = compute_flux_limited_R2 ? 1.0 / diffusion_.length_scale_ : 0.0;
	double const density_scale = compute_flux_limited_R2
		? diffusion_.mass_scale_ * inv_length_scale * inv_length_scale * inv_length_scale
		: 1.0;
	for(size_t i = 0; i < N; ++i)
	{
		if(is_zero_cell(i))
			continue;
		if(!compute_flux_limited_R2)
		{
			R2[i] = 1.0 / 3.0;
			continue;
		}
		double const volume = tess.GetVolume(i);
		if(!(volume > 0.0))
		{
			R2[i] = 1.0 / 3.0;
			continue;
		}
		face_vec const& faces = tess.GetCellFaces(i);
		size_t const Nneigh = faces.size();
		if(!use_bulk_geometry)
			tess.GetNeighbors(i, neighbors);
		Vector3D const point = use_bulk_geometry ? mesh_points[i] : tess.GetMeshPoint(i);
		Vector3D gradE(0, 0, 0);
		for(size_t j = 0; j < Nneigh; ++j)
		{
			size_t const face_idx = faces[j];
			size_t const neighbor_j = use_bulk_geometry
				? (all_face_neighbors[face_idx].first == i
					? all_face_neighbors[face_idx].second
					: all_face_neighbors[face_idx].first)
				: neighbors[j];
			Vector3D r_ij = point - (use_bulk_geometry ? mesh_points[neighbor_j] : tess.GetMeshPoint(neighbor_j));
			double const r_ij_len = abs(r_ij);
			if(!(r_ij_len > 0.0))
				continue;
			r_ij *= 1.0 / r_ij_len;
			double Emid = 0.0;
			if(!point_outside_box(neighbor_j))
				Emid = 0.5 * (new_Er[i] + new_Er[neighbor_j]);
			else
			{
				Vector3D dummy_v;
				diffusion_.boundary_calc_.GetOutSideValues(tess, cells, i, neighbor_j, new_Er, Emid, dummy_v);
				Emid = 0.5 * Emid + 0.5 * new_Er[i];
			}
			gradE += r_ij * (tess.GetArea(face_idx) * Emid);
		}
		gradE *= -inv_length_scale / volume;
		double D = 0.0;
		if(sta_opacity != nullptr)
		{
			double const scaled_rho = cells[i].density * density_scale;
			double const cell_T = cells[i].temperature;
			if(scaled_rho > 0.0 && cell_T > 0.0 &&
			   std::isfinite(scaled_rho) && std::isfinite(cell_T))
			{
				D = sta_opacity->CalcDiffusionCoefficientFast(
					scaled_rho, std::log(scaled_rho), std::log(cell_T));
			}
			else
			{
				dummy_cell = cells[i];
				dummy_cell.density = scaled_rho;
				D = diffusion_.D_coefficient_calcualtor.CalcDiffusionCoefficient(dummy_cell);
			}
		}
		else
		{
			dummy_cell = cells[i];
			dummy_cell.density *= density_scale;
			D = diffusion_.D_coefficient_calcualtor.CalcDiffusionCoefficient(dummy_cell);
		}
		R2[i] = CalcEnthalpyEddingtonFactor(gradE, D, new_Er[i]);
	}
#ifdef RICH_MPI
	MPI_exchange_data(tess, R2, true);
#endif

	for(size_t i = 0; i < N; ++i)
	{
		if(is_zero_cell(i))
			continue;
		face_vec const& faces = tess.GetCellFaces(i);
		size_t const Nneigh = faces.size();
		if(!use_bulk_geometry)
			tess.GetNeighbors(i, neighbors);
		Vector3D const point = use_bulk_geometry ? mesh_points[i] : tess.GetMeshPoint(i);
		double dE_rate = 0.0;
		double gross_outflow_vol_rate = 0.0;
		for(size_t j = 0; j < Nneigh; ++j)
		{
			size_t const face_idx = faces[j];
			size_t const neighbor_j = use_bulk_geometry
				? (all_face_neighbors[face_idx].first == i
					? all_face_neighbors[face_idx].second
					: all_face_neighbors[face_idx].first)
				: neighbors[j];
			Vector3D r_ij = point - (use_bulk_geometry ? mesh_points[neighbor_j] : tess.GetMeshPoint(neighbor_j));
			double const r_ij_len = abs(r_ij);
			if(!(r_ij_len > 0.0))
				continue;
			r_ij *= 1.0 / r_ij_len;
			Vector3D velocity_outside;
			double Er_outside = 0.0;
			double R2_outside = 0.0;
			if(!point_outside_box(neighbor_j))
			{
				velocity_outside = velocities[neighbor_j];
				Er_outside = new_Er[neighbor_j];
				R2_outside = R2[neighbor_j];
			}
			else
			{
				diffusion_.boundary_calc_.GetOutSideValues(tess, cells, i, neighbor_j, new_Er, Er_outside, velocity_outside);
				R2_outside = R2[i];
			}
			double const v_cell0 = ScalarProd(r_ij, velocities[i]);
			double const v_cell1 = ScalarProd(r_ij, velocity_outside);
			if(v_cell0 * v_cell1 > 0.0)
			{
				double const face_area = tess.GetArea(face_idx);
				if(v_cell1 > 0.0)
					dE_rate += Er_outside * face_area * v_cell1 * (0.5 - 0.5 * R2_outside);
				else
				{
					dE_rate += (0.5 - 0.5 * R2[i]) * new_Er[i] * face_area * v_cell0;
					double const out_vol_rate = (0.5 - 0.5 * R2[i]) * face_area * (-v_cell0);
					if(out_vol_rate > 0.0)
						gross_outflow_vol_rate += out_vol_rate;
				}
			}
		}
		double effective_rate = std::abs(dE_rate);
		if(extensives[i].internal_energy > 10.0 * extensives[i].Erad)
			effective_rate *= 0.5;
		double const denominator = tess.GetVolume(i) * (new_Er[i] + 0.005 * max_Er);
		if(effective_rate > 0.0 && std::isfinite(effective_rate) &&
		   denominator > 0.0 && std::isfinite(denominator))
		{
			double const numer = 0.3 * denominator;
			if(effective_rate >= 1.0 || numer < std::numeric_limits<double>::max() * effective_rate)
				limits[i] = std::min(limits[i], numer / effective_rate);
		}
		// Unpadded positivity bound on GROSS explicit enthalpy outflow.
		// Individual hydro applies two 0.5 * dt half-kicks, so 1.0 * volume / rate
		// bounds dE_out <= 0.50 * E_rad per half-kick (2x headroom at zero inflow).
		double const volume = tess.GetVolume(i);
		if(gross_outflow_vol_rate > 0.0 && volume > 0.0 &&
		   std::isfinite(gross_outflow_vol_rate) && std::isfinite(volume))
		{
			double const pos_numer = 1.0 * volume;
			if(gross_outflow_vol_rate >= 1.0 || pos_numer < std::numeric_limits<double>::max() * gross_outflow_vol_rate)
				limits[i] = std::min(limits[i], pos_numer / gross_outflow_vol_rate);
		}
	}
}

void DiffusionForce::SuggestIndividualTimeSteps(
	const Tessellation3D& /*tess*/,
	const vector<ComputationalCell3D>& /*cells*/,
	const IndividualStepContext& context,
	vector<double>& time_step_limits) const
{
	for(size_t index : context.active_indices)
	{
		if(index >= time_step_limits.size())
			throw std::out_of_range("DiffusionForce timestep cell is out of range");
		if(index < individual_time_step_limits_.size())
			time_step_limits[index] = std::min(time_step_limits[index],
				individual_time_step_limits_[index]);
	}
}
