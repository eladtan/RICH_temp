#include "DiffusionForce.hpp"
#include "STAgreyOpacity.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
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

bool CheckDiffusionAllActiveIdentity(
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
    int ok_int = local_ok ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &ok_int, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    return ok_int != 0;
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

// Flat-vector replacement for CollectIndividualGhostSourceIndices: avoids
// building a per-call std::map RB-tree over all owned cells while enforcing
// the exact same collective metadata check, and fuses the optional
// demand-driven R2 filter agreement into the same MPI_Allreduce.
std::vector<std::vector<std::size_t> > CollectDiffusionGhostSources(
    Tessellation3D const& tess,
    bool local_demand_r2_ok,
    bool& use_demand_r2)
{
    const std::size_t owned_count = tess.GetPointNo();
    auto const peers = tess.GetDuplicatedProcs();
    auto const& duplicated_all_points = tess.GetDuplicatedAllPointIndices();
    auto const& local_to_canonical = tess.GetIndicesInAllPoints();
    bool metadata_valid = peers.size() == duplicated_all_points.size() &&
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
    std::vector<std::size_t> canonical_to_local;
    std::unordered_map<std::size_t, std::size_t> sparse_canonical_to_local;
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
        sparse_canonical_to_local.reserve(owned_count);
        for(auto const& mapping : local_to_canonical)
        {
            if(mapping.first >= owned_count || mapping.second == kInvalid)
                continue;
            auto const inserted = sparse_canonical_to_local.emplace(mapping.second, mapping.first);
            if(!inserted.second && inserted.first->second != mapping.first)
                metadata_valid = false;
        }
    }

    std::vector<std::vector<std::size_t> > sources(peers.size());
    for(std::size_t peer = 0;
        peer < duplicated_all_points.size() && peer < sources.size(); ++peer)
    {
        auto const& peer_points = duplicated_all_points[peer];
        sources[peer].reserve(peer_points.size());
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
                    sources[peer].push_back(canonical_to_local[canonical]);
            }
            else if(has_canonical)
            {
                auto const found = sparse_canonical_to_local.find(canonical);
                if(found != sparse_canonical_to_local.end())
                    sources[peer].push_back(found->second);
            }
        }
        std::sort(sources[peer].begin(), sources[peer].end());
        sources[peer].erase(std::unique(sources[peer].begin(), sources[peer].end()),
            sources[peer].end());
    }

    int votes[2] = {metadata_valid ? 1 : 0, local_demand_r2_ok ? 1 : 0};
    MPI_Allreduce(MPI_IN_PLACE, votes, 2, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(votes[0] == 0)
        throw UniversalError("Individual ghost source metadata is invalid");
    use_demand_r2 = (votes[1] != 0);
    return sources;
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

template<class EnsureGhostSlotsFn>
void exchange_individual_diffusion_kinematics_and_requests(
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D> const& cells,
    IndividualStepContext const& context,
    std::vector<std::vector<std::size_t> > const& source_indices,
    bool use_demand_r2,
    std::vector<std::vector<std::size_t> > const& outgoing_r2_req_ids,
    EnsureGhostSlotsFn&& ensure_ghost_slots,
    std::vector<DiffusionGhostSlot> const& ghost_slots,
    std::vector<double>& new_Er,
    std::vector<Vector3D>& velocities,
    std::vector<std::vector<std::size_t> >& r2_source_indices)
{
    std::size_t const peer_count = source_indices.size();
    std::vector<std::vector<std::uint64_t> > outgoing(peer_count);
    for(std::size_t peer = 0; peer < peer_count; ++peer)
    {
        std::size_t active_count = 0;
        for(std::size_t source : source_indices[peer])
            if(context.isActive(source))
                ++active_count;
        std::size_t const req_count =
            (use_demand_r2 && peer < outgoing_r2_req_ids.size())
            ? outgoing_r2_req_ids[peer].size() : 0;
        if(active_count == 0 && req_count == 0)
            continue;
        auto& buf = outgoing[peer];
        buf.reserve(1 + 5 * active_count + req_count);
        buf.push_back(static_cast<std::uint64_t>(active_count));
        for(std::size_t source : source_indices[peer])
        {
            if(!context.isActive(source))
                continue;
            Vector3D const& v = velocities[source];
            buf.push_back(static_cast<std::uint64_t>(cells[source].ID));
            buf.push_back(DoubleToU64(new_Er[source]));
            buf.push_back(DoubleToU64(v.x));
            buf.push_back(DoubleToU64(v.y));
            buf.push_back(DoubleToU64(v.z));
        }
        if(req_count > 0)
        {
            for(std::size_t req_id : outgoing_r2_req_ids[peer])
                buf.push_back(static_cast<std::uint64_t>(req_id));
        }
    }
    auto const incoming = MPI_exchange_data(tess.GetDuplicatedProcs(), outgoing);
    if(use_demand_r2)
        r2_source_indices.assign(peer_count, std::vector<std::size_t>());
    std::vector<std::pair<std::size_t, std::size_t> > peer_id_map;
    // Several communication paths may supply the same ID. Match the
    // tessellation synchronization rule: the final peer's value wins.
    for(std::size_t peer = 0; peer < incoming.size(); ++peer)
    {
        auto const& words = incoming[peer];
        if(words.empty())
            continue;
        std::size_t const n_kin = static_cast<std::size_t>(words[0]);
        if(n_kin > (words.size() - 1) / 5)
            throw UniversalError("Corrupt individual diffusion kinematics payload");
        std::size_t const req_offset = 1 + 5 * n_kin;
        if(n_kin > 0)
        {
            ensure_ghost_slots();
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
                });
            }
        }
        if(use_demand_r2 && req_offset < words.size() && peer < source_indices.size())
        {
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
        }
    }
}

template<class EnsureGhostSlotsFn>
void exchange_individual_diffusion_r2(
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D> const& cells,
    std::vector<std::vector<std::size_t> > const& source_indices,
    EnsureGhostSlotsFn&& ensure_ghost_slots,
    std::vector<DiffusionGhostSlot> const& ghost_slots,
    std::vector<double>& values)
{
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
    auto const incoming = MPI_exchange_data(tess.GetDuplicatedProcs(), outgoing);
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
	    std::vector<size_t> neighbors;
		size_t const N = tess.GetPointNo();
	    if(cells.size() < N || extensives.size() < N ||
	       (context != nullptr && context->active_mask.size() < N))
	        throw std::invalid_argument("DiffusionForce individual cell counts are inconsistent");
	    if(context != nullptr && diffusion_.implicit_enthalpy_advection_)
	        throw UniversalError("Diffusion::implicit_enthalpy_advection_ is not supported with individual time steps");
	    std::vector<double> old_erad;
	    if(context == nullptr)
	    {
	        old_erad.resize(N, 0.0);
	        for(size_t i = 0; i < N; ++i)
	            old_erad[i] = extensives[i].Erad;
	    }
	    else if(!context->active_indices.empty())
	    {
	        old_erad.assign(N, 0.0);
	        for(size_t i : context->active_indices)
	        {
	            if(i >= N)
	                throw std::out_of_range("DiffusionForce active cell is out of range");
	            old_erad[i] = extensives[i].Erad;
	        }
	    }
        const std::size_t field_count = context == nullptr ? N :
            std::min(cells.size(), tess.GetTotalPointNumber());
        auto const& all_face_neighbors = tess.GetAllFaceNeighbors();
        auto const& mesh_points = tess.getMeshPoints();
        bool const use_bulk_geometry = (context != nullptr) &&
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
        std::vector<double> new_Er(field_count, 0.0);
        std::vector<Vector3D> vel;
        std::vector<double> pred_density;
        std::vector<double> pred_temperature;
        bool tracers_overridden = false;
        bool all_active_identity = false;
        std::vector<size_t> limiter_cells;
#ifdef RICH_MPI
        std::vector<std::vector<std::size_t> > ghost_source_indices;
        std::vector<std::vector<std::size_t> > r2_source_indices;
        std::vector<DiffusionGhostSlot> ghost_slots;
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
#endif
	    if(context == nullptr)
	    {
	        for(size_t i = 0; i < N; ++i)
	            new_Er[i] = cells[i].Erad * cells[i].density;
	    }
	    else
	    {
	        vel.resize(field_count);
	        pred_density.resize(N);
	        for(size_t i = 0; i < N; ++i)
	        {
	            pred_density[i] = cells[i].density;
	            vel[i] = cells[i].velocity;
	            new_Er[i] = cells[i].Erad * cells[i].density;
	        }
	        for(size_t ghost = N; ghost < field_count; ++ghost)
	        {
	            if(!point_outside_box(ghost))
	            {
	                vel[ghost] = cells[ghost].velocity;
	                new_Er[ghost] = cells[ghost].Erad * cells[ghost].density;
	            }
	        }
	        // Only active cells carry updated extensives; passive closure cells
	        // keep their committed primitives (cells[i]).  Avoid copying the full
	        // ComputationalCell3D array and skip OndrejEOS::de2T whenever e and
	        // tracers are unchanged (gravity kicks in FirstHalf/SecondHalf only
	        // change momentum/energy; FirstHalf moving-mesh volume change leaves
	        // committed pre-flux T intact).
	        decltype(ComputationalCell3D::tracers) scratch_tracers;
	        for(size_t const i : context->active_indices)
	        {
	            double const volume = tess.GetVolume(i);
	            double const mass = extensives[i].mass;
	            if(!(std::isfinite(volume) && volume > 0 &&
	                 std::isfinite(mass) && mass > 0))
	                throw std::runtime_error("DiffusionForce cannot predict a non-positive cell");
	            double const predicted_density = mass / volume;
	            pred_density[i] = predicted_density;
	            vel[i] = extensives[i].momentum / mass;
	            double const predicted_erad = extensives[i].Erad / mass;
	            double const effective_erad = (std::isfinite(predicted_erad) && predicted_erad >= 0)
	                ? predicted_erad : cells[i].Erad;
	            new_Er[i] = effective_erad * predicted_density;
	            bool cell_tracers_changed = false;
	            size_t const n_tr = std::min(cells[i].tracers.size(), extensives[i].tracers.size());
	            for(size_t tr = 0; tr < n_tr; ++tr)
	            {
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
	            if(std::isfinite(predicted_e) && predicted_e > 0)
	            {
	                bool const e_changed = !(std::abs(predicted_e - cells[i].internal_energy) <=
	                    1e-12 * std::abs(cells[i].internal_energy));
	                bool const density_changed = !(std::abs(predicted_density - cells[i].density) <=
	                    1e-12 * std::abs(cells[i].density));
	                bool const need_eos_T = e_changed || cell_tracers_changed ||
	                    (phase != IndividualSourcePhase::FirstHalf && density_changed);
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
	                        if(std::isfinite(new_T) && new_T > 0)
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
	        }
            all_active_identity = CheckDiffusionAllActiveIdentity(tess, cells, *context);
            if(all_active_identity)
            {
#ifdef RICH_MPI
                std::vector<double> kin(N * 4);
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
#endif
            }
            else
            {
                std::vector<unsigned char> limiter_needed(N, 0);
                limiter_cells.reserve(std::min(N, context->active_indices.size() * 16 + 64));
                auto const mark_limiter = [&](size_t idx)
                {
                    if(idx < N && limiter_needed[idx] == 0)
                    {
                        limiter_needed[idx] = 1;
                        limiter_cells.push_back(idx);
                    }
                };
#ifdef RICH_MPI
                std::vector<unsigned char> ghost_needed(field_count > N ? field_count - N : 0, 0);
                bool local_demand_r2_ok = !tess.HasPeriodic();
#endif
                for(size_t active : context->active_indices)
                {
                    mark_limiter(active);
                    if(use_bulk_geometry)
                    {
                        face_vec const& active_faces = tess.GetCellFaces(active);
                        for(std::size_t face_idx : active_faces)
                        {
                            auto const& fn = all_face_neighbors[face_idx];
                            std::size_t const neighbor = (fn.first == active) ? fn.second : fn.first;
                            if(neighbor < N)
                                mark_limiter(neighbor);
#ifdef RICH_MPI
                            else if(!point_outside_box(neighbor))
                            {
                                if(neighbor < field_count)
                                    ghost_needed[neighbor - N] = 1;
                                else
                                    local_demand_r2_ok = false;
                            }
#endif
                        }
                    }
                    else
                    {
                        tess.GetNeighbors(active, neighbors);
                        for(size_t neighbor : neighbors)
                        {
                            if(neighbor < N)
                                mark_limiter(neighbor);
#ifdef RICH_MPI
                            else if(!point_outside_box(neighbor))
                            {
                                if(neighbor < field_count)
                                    ghost_needed[neighbor - N] = 1;
                                else
                                    local_demand_r2_ok = false;
                            }
#endif
                        }
                    }
                }
#ifdef RICH_MPI
                auto const peers = tess.GetDuplicatedProcs();
                auto const& ghost_indices = tess.GetGhostIndeces();
                std::vector<std::vector<std::size_t> > outgoing_r2_req_ids;
                if(local_demand_r2_ok)
                {
                    if(ghost_indices.size() != peers.size())
                    {
                        local_demand_r2_ok = false;
                    }
                    else
                    {
                        outgoing_r2_req_ids.resize(peers.size());
                        std::vector<unsigned char> ghost_covered(ghost_needed.size(), 0);
                        for(std::size_t peer = 0; peer < peers.size(); ++peer)
                        {
                            auto& reqs = outgoing_r2_req_ids[peer];
                            for(std::size_t g : ghost_indices[peer])
                            {
                                if(g >= N && g < field_count && ghost_needed[g - N] != 0)
                                {
                                    ghost_covered[g - N] = 1;
                                    reqs.push_back(cells[g].ID);
                                }
                            }
                            if(reqs.size() > 1)
                            {
                                std::sort(reqs.begin(), reqs.end());
                                reqs.erase(std::unique(reqs.begin(), reqs.end()), reqs.end());
                            }
                        }
                        for(std::size_t k = 0; k < ghost_needed.size(); ++k)
                        {
                            if(ghost_needed[k] != 0 && ghost_covered[k] == 0)
                            {
                                local_demand_r2_ok = false;
                                break;
                            }
                        }
                    }
                }
                bool use_demand_r2 = false;
                ghost_source_indices = CollectDiffusionGhostSources(tess,
                    local_demand_r2_ok, use_demand_r2);
                // Single round-trip exchange: sends active-only (new_Er, velocity)
                // kinematics (passive cells already match peer's SyncPartialBuildDataReadOnly
                // copy) and piggybacks exact demand-driven R2 ghost-ID requests.
                exchange_individual_diffusion_kinematics_and_requests(
                    tess, cells, *context, ghost_source_indices,
                    use_demand_r2, outgoing_r2_req_ids,
                    ensure_ghost_slots, ghost_slots,
                    new_Er, vel, r2_source_indices);
                if(!use_demand_r2)
                    r2_source_indices = ghost_source_indices;
                for(auto const& peer_sources : r2_source_indices)
                    for(std::size_t local : peer_sources)
                        mark_limiter(local);
#endif
            }
		    }
        std::vector<double> R2(field_count,
            std::numeric_limits<double>::quiet_NaN());
        std::fill_n(R2.begin(), N, 0.0);
			double max_Er = N == 0 ? 0.0 :
				*std::max_element(new_Er.begin(), new_Er.begin() + N);
#ifdef RICH_MPI
    if(context == nullptr)
        MPI_exchange_data(tess, new_Er, true);
    MPI_Allreduce(MPI_IN_PLACE, &max_Er, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
    size_t const Nzero = diffusion_.zero_cells_.size();
    std::vector<size_t> zero_indeces;
    for(size_t i = 0; i < Nzero; ++i)
        zero_indeces.push_back(binary_index_find(ComputationalCell3D::stickerNames, diffusion_.zero_cells_[i]));
	    ComputationalCell3D dummy_cell;
	    STAgreyOpacity const* const sta_opacity = (context != nullptr)
	        ? dynamic_cast<STAgreyOpacity const*>(&diffusion_.D_coefficient_calcualtor)
	        : nullptr;
	    double const density_scale =
	        (diffusion_.length_scale_ > 0.0 && std::isfinite(diffusion_.length_scale_))
	        ? diffusion_.mass_scale_ / (diffusion_.length_scale_ * diffusion_.length_scale_ * diffusion_.length_scale_)
	        : 1.0;
	    if(context != nullptr &&
	       (phase != IndividualSourcePhase::SecondHalf || individual_time_step_limits_.size() != N))
	        individual_time_step_limits_.assign(N, std::numeric_limits<double>::infinity());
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
	        // Calculate gradient of radiation field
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
	            r_ij *= 1.0 / abs(r_ij);
	            double Emid = 0;
	            if(!point_outside_box(neighbor_j))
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
	        double D = 0.0;
	        if(sta_opacity != nullptr)
	        {
	            double const scaled_rho = pred_density[i] * density_scale;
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
	            if(context != nullptr)
	            {
	                dummy_cell.density = pred_density[i];
	                if(i < pred_temperature.size() && pred_temperature[i] > 0.0)
	                    dummy_cell.temperature = pred_temperature[i];
	                if(tracers_overridden && context->isActive(i))
	                {
	                    double const inv_m = 1.0 / extensives[i].mass;
	                    size_t const n_tr = std::min(dummy_cell.tracers.size(), extensives[i].tracers.size());
	                    for(size_t tr = 0; tr < n_tr; ++tr)
	                        dummy_cell.tracers[tr] = extensives[i].tracers[tr] * inv_m;
	                }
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
	    if(context == nullptr || all_active_identity)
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
    if(context == nullptr || all_active_identity)
        MPI_exchange_data(tess, R2, true);
    else
        exchange_individual_diffusion_r2(tess, cells, r2_source_indices,
            ensure_ghost_slots, ghost_slots, R2);
#endif
    if(context != nullptr)
    {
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
        else
        {
            for(std::size_t active : context->active_indices)
            {
                if(use_bulk_geometry)
                {
                    face_vec const& active_faces = tess.GetCellFaces(active);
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
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &neighbors_ready, 1, MPI_INT, MPI_MIN,
            MPI_COMM_WORLD);
#endif
        if(neighbors_ready == 0)
            throw std::runtime_error("DiffusionForce is missing an owner-computed neighbor R2");
    }
	    std::vector<double> gross_outflow_vol_rates;
	    if(context != nullptr && !context->active_indices.empty())
	        gross_outflow_vol_rates.assign(N, 0.0);
	    std::vector<ComputationalCell3D> boundary_cells;
	    auto const apply_enthalpy_cell = [&](size_t i)
	    {
	        for(size_t j = 0; j < Nzero; ++j)
	            if(cells[i].stickers[zero_indeces[j]])
	                return;
	        face_vec const& faces = tess.GetCellFaces(i);
	        size_t const Nneigh = faces.size();
	        if(!use_bulk_geometry)
	            tess.GetNeighbors(i, neighbors);
	        Vector3D const point = use_bulk_geometry ? mesh_points[i] : tess.GetMeshPoint(i);
	        Vector3D const& cell_vel = context == nullptr ? cells[i].velocity : vel[i];
	        double dE = 0;
	        double gross_outflow_vol_rate = 0.0;
	        double const full_dt = context == nullptr ? dt : context->cellTimeStep(i);
	        double const fraction = context == nullptr || phase == IndividualSourcePhase::Full ? 1.0 : 0.5;
	        double const applied_dt = fraction * full_dt;
	        bool boundary_cell_prepared = false;
	        // With Diffusion::implicit_enthalpy_advection_ the enthalpy flux is part of the radiation solve (BuildMatrix)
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
	            // Add enthalpy advection, remember that we already had some advection in the hydro
	            if(!point_outside_box(neighbor_j))
	            {
	                velocity_outside = context == nullptr ? cells[neighbor_j].velocity : vel[neighbor_j];
	                Er_outside = new_Er[neighbor_j];
	                R2_outside = R2[neighbor_j];
	            }
	            else
	            {
	                if(context == nullptr)
	                    diffusion_.boundary_calc_.GetOutSideValues(tess, cells, i, neighbor_j, new_Er, Er_outside, velocity_outside);
	                else
	                {
	                    if(!boundary_cell_prepared)
	                    {
	                        if(boundary_cells.empty())
	                            boundary_cells.resize(N);
	                        boundary_cells[i] = cells[i];
	                        boundary_cells[i].velocity = cell_vel;
	                        boundary_cells[i].density = pred_density[i];
	                        if(i < pred_temperature.size() && pred_temperature[i] > 0.0)
	                            boundary_cells[i].temperature = pred_temperature[i];
	                        boundary_cell_prepared = true;
	                    }
	                    diffusion_.boundary_calc_.GetOutSideValues(tess, boundary_cells, i, neighbor_j, new_Er, Er_outside, velocity_outside);
	                }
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
	                    if(context != nullptr)
	                    {
	                        double const out_vol_rate = (0.5 - 0.5 * R2[i]) * face_area * (-v_cell0);
	                        if(out_vol_rate > 0.0)
	                            gross_outflow_vol_rate += out_vol_rate;
	                    }
	                }
	            }
	        }
	        if(context != nullptr)
	            gross_outflow_vol_rates[i] = gross_outflow_vol_rate;
	        extensives[i].Erad += dE;
	        if(extensives[i].Erad < 0 || (!diffusion_.implicit_enthalpy_advection_ && (R2[i] < 0.3 || R2[i] > 1.1)))
	        {
	            double const cell_rho = context == nullptr ? cells[i].density : pred_density[i];
	            double const cell_T = (context != nullptr && i < pred_temperature.size() && pred_temperature[i] > 0.0)
	                ? pred_temperature[i] : cells[i].temperature;
	            UniversalError eo("Negative energy in DiffusionForce2");
	            eo.addEntry("Erad", extensives[i].Erad);
	            eo.addEntry("Ecell", new_Er[i]);
	            eo.addEntry("R2", R2[i]);
	            eo.addEntry("dE", dE);
	            eo.addEntry("Volume", tess.GetVolume(i));
	            eo.addEntry("T", cell_T);
	            eo.addEntry("density", cell_rho);
	            eo.addEntry("ID", cells[i].ID);
	            eo.addEntry("X", tess.GetMeshPoint(i).x);
	            eo.addEntry("Y", tess.GetMeshPoint(i).y);
	            eo.addEntry("Z", tess.GetMeshPoint(i).z);
	            throw eo;
	        }
	    };
	    if(context == nullptr)
	    {
	        for(size_t i = 0; i < N; ++i)
	            apply_enthalpy_cell(i);
	    }
	    else
	    {
	        for(size_t const i : context->active_indices)
	            apply_enthalpy_cell(i);
	    }

    double max_diff = 0;
    size_t max_loc = 0;
	    auto const update_diff_and_limit = [&](size_t i)
	    {
	        double const denominator = tess.GetVolume(i) * (new_Er[i] + 0.005 * max_Er);
	        double const absolute_change = std::abs(extensives[i].Erad - old_erad[i]);
	        double diff = denominator > 0 ? absolute_change / denominator :
	            (absolute_change > 0 ? std::numeric_limits<double>::infinity() : 0);
	        if(extensives[i].internal_energy > 10 * extensives[i].Erad)
	            diff *= 0.5;
	        if(context != nullptr)
	        {
	            double const applied_dt = context->cellTimeStep(i);
	            double const nominal_dt =
	                context->nominalCellTimeStep(i);
	            double const fraction = phase == IndividualSourcePhase::Full ? 1.0 : 0.5;
	            double candidate = diff > 0 ?
	                std::min(
	                    fraction * applied_dt * 0.3 / diff,
	                    nominal_dt * 2.0) :
	                nominal_dt * 2.0;
	            // Unpadded positivity bound on GROSS explicit enthalpy outflow:
	            // cannot be masked by canceling inflow or by 0.005 * max_Er padding.
	            // Individual half-kicks apply 0.5 * dt, so pos_factor = 1.0 guarantees
	            // dE_out <= 0.50 * E_rad per half-kick (2x safety headroom even at
	            // zero upwind inflow) without creating phantom fine bins below CFL.
	            double const gross_vol_rate = gross_outflow_vol_rates[i];
	            double const volume = tess.GetVolume(i);
	            if(gross_vol_rate > 0.0 && volume > 0.0 &&
	               std::isfinite(gross_vol_rate) && std::isfinite(volume))
	            {
	                double const pos_factor = phase == IndividualSourcePhase::Full ? 0.3 : 1.0;
	                double const pos_numer = pos_factor * volume;
	                if(gross_vol_rate >= 1.0 || pos_numer < std::numeric_limits<double>::max() * gross_vol_rate)
	                {
	                    double const pos_candidate = pos_numer / gross_vol_rate;
	                    if(std::isfinite(pos_candidate))
	                        candidate = std::min(candidate, pos_candidate);
	                }
	            }
	            individual_time_step_limits_[i] =
	                std::min(individual_time_step_limits_[i], candidate);
	        }
	        if(diff > max_diff)
	        {
	            max_diff = diff;
	            max_loc = i;
	        }
	    };
	    if(context == nullptr)
	    {
	        for(size_t i = 0; i < N; ++i)
	            update_diff_and_limit(i);
	    }
	    else
	    {
	        for(size_t const i : context->active_indices)
	            update_diff_and_limit(i);
	    }
    struct
    {
        double val;
        int mpi_id;
    }max_data;
    max_data.mpi_id = rank;
    max_data.val = max_diff;
#ifdef RICH_MPI   
    MPI_Allreduce(MPI_IN_PLACE, &max_data, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
    max_diff = max_data.val;
#endif
	    double representative_dt = dt;
	    if(context != nullptr && max_loc < N)
	        representative_dt = context->cellTimeStep(max_loc);
	    if(rank == max_data.mpi_id && max_diff > 0)
	    {
	        double const loc_rho = context == nullptr ? cells[max_loc].density : pred_density[max_loc];
	        double const loc_T = (context != nullptr && max_loc < pred_temperature.size() && pred_temperature[max_loc] > 0.0)
	            ? pred_temperature[max_loc] : cells[max_loc].temperature;
	        std::cout<<"DiffusionForce dt ID "<<cells[max_loc].ID<<" new Er "<<extensives[max_loc].Erad / tess.GetVolume(max_loc) <<" old Er "<<new_Er[max_loc]<<" max diff "<<max_diff<<" next dt "<<representative_dt * std::min(0.2 / max_diff, 1.1)<<" density "<<loc_rho<<" T "<<loc_T<<std::endl;
	    }
	    if(context == nullptr)
	        next_dt_ = (max_diff > 0) ? dt * std::min(0.3 / max_diff, 1.25) : dt * 1.25;
	    else
	    {
	        next_dt_ = std::numeric_limits<double>::infinity();
	        for(size_t i : context->active_indices)
	            if(i < individual_time_step_limits_.size())
	                next_dt_ = std::min(next_dt_, individual_time_step_limits_[i]);
	    }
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
		dynamic_cast<STAgreyOpacity const*>(&diffusion_.D_coefficient_calcualtor);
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
