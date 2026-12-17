#include "DiffusionForce.hpp"
#include <algorithm>
#include <array>
#include <cmath>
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

#ifdef RICH_MPI
struct DiffusionGhostSlot
{
    std::size_t id;
    std::size_t slot;
};

// Flat-vector replacement for CollectIndividualGhostSourceIndices: avoids
// building a per-call std::map RB-tree over all owned cells while enforcing
// the exact same collective metadata check.
std::vector<std::vector<std::size_t> > CollectDiffusionGhostSources(
    Tessellation3D const& tess)
{
    const std::size_t owned_count = tess.GetPointNo();
    auto const& peers = tess.GetDuplicatedProcs();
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

    int metadata_valid_int = metadata_valid ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &metadata_valid_int, 1, MPI_INT, MPI_MIN,
        MPI_COMM_WORLD);
    if(metadata_valid_int == 0)
        throw UniversalError("Individual ghost source metadata is invalid");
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

void exchange_individual_diffusion_kinematics(
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D> const& cells,
    std::vector<std::vector<std::size_t> > const& source_indices,
    std::vector<DiffusionGhostSlot> const& ghost_slots,
    std::vector<double>& new_Er,
    std::vector<Vector3D>& velocities)
{
    using TaggedKinematics = std::pair<std::size_t, std::array<double, 4> >;
    std::vector<std::vector<TaggedKinematics> > outgoing(source_indices.size());
    for(std::size_t peer = 0; peer < source_indices.size(); ++peer)
    {
        outgoing[peer].reserve(source_indices[peer].size());
        for(std::size_t source : source_indices[peer])
        {
            Vector3D const& v = velocities[source];
            outgoing[peer].emplace_back(
                cells[source].ID,
                std::array<double, 4>{new_Er[source], v.x, v.y, v.z});
        }
    }
    auto const incoming = MPI_exchange_data(tess.GetDuplicatedProcs(), outgoing);
    // Several communication paths may supply the same ID. Match the
    // tessellation synchronization rule: the final peer's value wins.
    for(auto const& peer_values : incoming)
        for(auto const& tagged : peer_values)
            ForEachGhostSlot(ghost_slots, tagged.first, [&](std::size_t slot)
            {
                new_Er[slot] = tagged.second[0];
                velocities[slot] = Vector3D(
                    tagged.second[1], tagged.second[2], tagged.second[3]);
            });
}

void exchange_individual_diffusion_r2(
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D> const& cells,
    std::vector<std::vector<std::size_t> > const& source_indices,
    std::vector<DiffusionGhostSlot> const& ghost_slots,
    std::vector<double>& values)
{
    using TaggedField = std::pair<std::size_t, double>;
    std::vector<std::vector<TaggedField> > outgoing(source_indices.size());
    for(std::size_t peer = 0; peer < source_indices.size(); ++peer)
    {
        outgoing[peer].reserve(source_indices[peer].size());
        for(std::size_t source : source_indices[peer])
            outgoing[peer].emplace_back(cells[source].ID, values[source]);
    }
    auto const incoming = MPI_exchange_data(tess.GetDuplicatedProcs(), outgoing);
    for(auto const& peer_values : incoming)
        for(auto const& tagged : peer_values)
            ForEachGhostSlot(ghost_slots, tagged.first, [&](std::size_t slot)
            {
                values[slot] = tagged.second;
            });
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
	    face_vec faces;
		size_t const N = tess.GetPointNo();
	    if(cells.size() < N || extensives.size() < N ||
	       (context != nullptr && context->active_mask.size() < N))
	        throw std::invalid_argument("DiffusionForce individual cell counts are inconsistent");
	    if(context != nullptr && diffusion_.implicit_enthalpy_advection_)
	        throw UniversalError("Diffusion::implicit_enthalpy_advection_ is not supported with individual time steps");
	    std::vector<double> old_erad(N, 0.0);
	    if(context == nullptr)
	    {
	        for(size_t i = 0; i < N; ++i)
	            old_erad[i] = extensives[i].Erad;
	    }
	    else
	    {
	        for(size_t i : context->active_indices)
	        {
	            if(i >= N)
	                throw std::out_of_range("DiffusionForce active cell is out of range");
	            old_erad[i] = extensives[i].Erad;
	        }
	    }
        const std::size_t field_count = context == nullptr ? N :
            std::min(cells.size(), tess.GetTotalPointNumber());
        std::vector<double> new_Er(field_count, 0.0);
        std::vector<Vector3D> vel;
        std::vector<double> pred_density;
        std::vector<double> pred_temperature;
        bool tracers_overridden = false;
#ifdef RICH_MPI
        std::vector<std::vector<std::size_t> > ghost_source_indices;
        std::vector<DiffusionGhostSlot> ghost_slots;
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
	            if(!tess.IsPointOutsideBox(ghost))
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
#ifdef RICH_MPI
            ghost_source_indices = CollectDiffusionGhostSources(tess);
            if(field_count > N)
            {
                ghost_slots.reserve(field_count - N);
                for(std::size_t ghost = N; ghost < field_count; ++ghost)
                    if(!tess.IsPointOutsideBox(ghost))
                        ghost_slots.push_back(DiffusionGhostSlot{cells[ghost].ID, ghost});
                std::sort(ghost_slots.begin(), ghost_slots.end(),
                    [](DiffusionGhostSlot const& a, DiffusionGhostSlot const& b)
                    {
                        return a.id < b.id;
                    });
            }
            // Exchange only compact (new_Er, velocity) kinematics (40 B/ghost vs
            // 200+ B ComputationalCell3D); both come from the same owner-predicted state.
            exchange_individual_diffusion_kinematics(tess, cells, ghost_source_indices,
                ghost_slots, new_Er, vel);
#endif
		    }
        std::vector<double> flux_limiter(N, 0.0), R2(field_count,
            std::numeric_limits<double>::quiet_NaN());
        std::fill_n(R2.begin(), N, 0.0);
	    std::vector<size_t> limiter_cells;
	    if(context != nullptr)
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
	        for(size_t active : context->active_indices)
	        {
	            mark_limiter(active);
	            tess.GetNeighbors(active, neighbors);
	            for(size_t neighbor : neighbors)
	                if(neighbor < N)
	                    mark_limiter(neighbor);
	        }
#ifdef RICH_MPI
            for(auto const& peer_sources : ghost_source_indices)
                for(std::size_t local : peer_sources)
                    mark_limiter(local);
#endif
	    }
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
	            flux_limiter[i] = 1.0;
	            R2[i] = 1.0 / 3.0;
	            return;
	        }
	        double const volume = tess.GetVolume(i);
	        // Calculate gradient of radiation field
	        faces = tess.GetCellFaces(i);
	        tess.GetNeighbors(i, neighbors);
	        size_t const Nneigh = neighbors.size();
	        Vector3D const point = tess.GetMeshPoint(i);
	        Vector3D gradE(0, 0, 0);
	        for(size_t j = 0; j < Nneigh; ++j)
	        {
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
	            gradE += r_ij * (tess.GetArea(faces[j]) * Emid);
	        }
	        gradE *= -1.0 / (diffusion_.length_scale_ * volume);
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
	        dummy_cell.density *= diffusion_.mass_scale_ / (diffusion_.length_scale_ * diffusion_.length_scale_ * diffusion_.length_scale_);
	        double const D = diffusion_.D_coefficient_calcualtor.CalcDiffusionCoefficient(dummy_cell);
	        flux_limiter[i] = CG::CalcSingleFluxLimiter(gradE, D, new_Er[i]);
	        R2[i] = flux_limiter[i] / 3 + boost::math::pow<2>(flux_limiter[i] * abs(gradE) * D
	            / (CG::speed_of_light * new_Er[i]));
	        if(!std::isfinite(R2[i]) || R2[i] < 0.3)
	        {
	            double const scaled_gradient = abs(gradE) * D /
	                (CG::speed_of_light * new_Er[i] + 1e-200);
	            double const R = 3 * scaled_gradient;
	            double const limiter_times_R = R < 1e-2
	                ? R * (1 - R * R / 15 + 2 * boost::math::pow<4>(R) / 315)
	                : 3 * (1.0 / std::tanh(R) - 1.0 / R);
	            R2[i] = flux_limiter[i] / 3 +
	                boost::math::pow<2>(limiter_times_R / 3);
	        }
	    };
	    if(context == nullptr)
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
    if(context == nullptr)
        MPI_exchange_data(tess, R2, true);
    else
        exchange_individual_diffusion_r2(tess, cells, ghost_source_indices,
            ghost_slots, R2);
#endif
    if(context != nullptr)
    {
        // Partial hydro builds close two source layers. Every physical
        // neighbor of an active cell must therefore have a complete owner
        // target whose R2 was computed above, never an inferred ghost gradient.
        int neighbors_ready = 1;
        for(std::size_t active : context->active_indices)
        {
            tess.GetNeighbors(active, neighbors);
            for(std::size_t neighbor : neighbors)
                if(!tess.IsPointOutsideBox(neighbor) &&
                    (neighbor >= R2.size() || !std::isfinite(R2[neighbor])))
                    neighbors_ready = 0;
        }
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &neighbors_ready, 1, MPI_INT, MPI_MIN,
            MPI_COMM_WORLD);
#endif
        if(neighbors_ready == 0)
            throw std::runtime_error("DiffusionForce is missing an owner-computed neighbor R2");
    }
	    std::vector<double> gross_outflow_vol_rates;
	    if(context != nullptr)
	        gross_outflow_vol_rates.assign(N, 0.0);
	    std::vector<ComputationalCell3D> boundary_cells;
	    auto const apply_enthalpy_cell = [&](size_t i)
	    {
	        for(size_t j = 0; j < Nzero; ++j)
	            if(cells[i].stickers[zero_indeces[j]])
	                return;
	        faces = tess.GetCellFaces(i);
	        tess.GetNeighbors(i, neighbors);
	        size_t const Nneigh = neighbors.size();
	        Vector3D const point = tess.GetMeshPoint(i);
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
	            size_t const neighbor_j = neighbors[j];
	            Vector3D r_ij = point - tess.GetMeshPoint(neighbor_j);
	            r_ij *= 1.0 / abs(r_ij);
	            Vector3D velocity_outside;
	            double Er_outside, R2_outside;
	            // Add enthalpy advection, remember that we already had some advection in the hydro
	            if(!tess.IsPointOutsideBox(neighbor_j))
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
	                if(v_cell1 > 0)
	                    dE += Er_outside * tess.GetArea(faces[j]) * applied_dt * v_cell1 * (0.5 - 0.5 * R2_outside);
	                else
	                {
	                    dE += (0.5 - 0.5 * R2[i]) * new_Er[i] * tess.GetArea(faces[j]) * applied_dt * v_cell0;
	                    if(context != nullptr)
	                    {
	                        double const out_vol_rate = (0.5 - 0.5 * R2[i]) * tess.GetArea(faces[j]) * (-v_cell0);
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
	face_vec faces;
	ComputationalCell3D dummy_cell;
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
		faces = tess.GetCellFaces(i);
		tess.GetNeighbors(i, neighbors);
		size_t const Nneigh = neighbors.size();
		Vector3D const point = tess.GetMeshPoint(i);
		Vector3D gradE(0, 0, 0);
		for(size_t j = 0; j < Nneigh; ++j)
		{
			size_t const neighbor_j = neighbors[j];
			Vector3D r_ij = point - tess.GetMeshPoint(neighbor_j);
			double const r_ij_len = abs(r_ij);
			if(!(r_ij_len > 0.0))
				continue;
			r_ij *= 1.0 / r_ij_len;
			double Emid = 0.0;
			if(!tess.IsPointOutsideBox(neighbor_j))
				Emid = 0.5 * (new_Er[i] + new_Er[neighbor_j]);
			else
			{
				Vector3D dummy_v;
				diffusion_.boundary_calc_.GetOutSideValues(tess, cells, i, neighbor_j, new_Er, Emid, dummy_v);
				Emid = 0.5 * Emid + 0.5 * new_Er[i];
			}
			gradE += r_ij * (tess.GetArea(faces[j]) * Emid);
		}
		gradE *= -inv_length_scale / volume;
		dummy_cell = cells[i];
		dummy_cell.density *= density_scale;
		double const D = diffusion_.D_coefficient_calcualtor.CalcDiffusionCoefficient(dummy_cell);
		R2[i] = CalcEnthalpyEddingtonFactor(gradE, D, new_Er[i]);
	}
#ifdef RICH_MPI
	MPI_exchange_data(tess, R2, true);
#endif

	for(size_t i = 0; i < N; ++i)
	{
		if(is_zero_cell(i))
			continue;
		faces = tess.GetCellFaces(i);
		tess.GetNeighbors(i, neighbors);
		size_t const Nneigh = neighbors.size();
		Vector3D const point = tess.GetMeshPoint(i);
		double dE_rate = 0.0;
		double gross_outflow_vol_rate = 0.0;
		for(size_t j = 0; j < Nneigh; ++j)
		{
			size_t const neighbor_j = neighbors[j];
			Vector3D r_ij = point - tess.GetMeshPoint(neighbor_j);
			double const r_ij_len = abs(r_ij);
			if(!(r_ij_len > 0.0))
				continue;
			r_ij *= 1.0 / r_ij_len;
			Vector3D velocity_outside;
			double Er_outside = 0.0;
			double R2_outside = 0.0;
			if(!tess.IsPointOutsideBox(neighbor_j))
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
				if(v_cell1 > 0.0)
					dE_rate += Er_outside * tess.GetArea(faces[j]) * v_cell1 * (0.5 - 0.5 * R2_outside);
				else
				{
					dE_rate += (0.5 - 0.5 * R2[i]) * new_Er[i] * tess.GetArea(faces[j]) * v_cell0;
					double const out_vol_rate = (0.5 - 0.5 * R2[i]) * tess.GetArea(faces[j]) * (-v_cell0);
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
