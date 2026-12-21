#include "default_extensive_updater.hpp"
#include "MassTransferTracker.hpp"
#include "newtonian/three_dimensional/simulation/ActiveMeshView.hpp"
#include "ExtensiveUpdaterKernels.hpp"
#include "VOLT/VOLT.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unistd.h>
#include <utility>

#ifdef RICH_MPI
#include "../../mpi/mpi_commands.hpp"
#endif

// Flat VOLT arrays for DefaultExtensiveUpdater (full-mesh operator() and ITS UpdateIndividual), kept between calls
struct DefaultExtensiveUpdaterArrays
{
	// Full-mesh cached CSR + flat arrays
	TessellationStamp meshStamp;
	std::size_t meshFluxes = 0;
	VOLT::vector<std::size_t> faceOffsets, faces;
	VOLT::vector<std::uint8_t> first;
	VOLT::vector<double> deltas, velocities, extensives;

	// ITS compact touched-cell arrays
	VOLT::vector<std::size_t> indDeltaOffsets, indDeltaIndices;
	VOLT::vector<double> indDeltas, indExtensives, indOldEk, indOldEtherm, indOldE;
	VOLT::vector<std::uint64_t> indInvalidMask;
};

namespace
{
bool ExtensiveUpdateRunsSerial()
{
	return VOLT::detail::Effective("rich.hydro.update", false).backend == VOLT::Backend::Serial;
}

void ApplyFaceToConserved(Conserved3D &e, const double *delta, Vector3D const& v, bool first)
{
	const double correction = delta[extensive::Energy] -
		(v.x * delta[extensive::MomentumX] + v.y * delta[extensive::MomentumY] + v.z * delta[extensive::MomentumZ]) +
		0.5 * (v.x * v.x + v.y * v.y + v.z * v.z) * delta[extensive::Mass];
	const double sign = first ? -1.0 : 1.0;
	e.mass += sign * delta[extensive::Mass];
	e.momentum.x += sign * delta[extensive::MomentumX];
	e.momentum.y += sign * delta[extensive::MomentumY];
	e.momentum.z += sign * delta[extensive::MomentumZ];
	e.energy += sign * delta[extensive::Energy];
	e.internal_energy += sign * delta[extensive::InternalEnergy];
	e.Erad += sign * delta[extensive::Erad];
	e.Erad_dt += sign * delta[extensive::EradDt];
	e.Erad_dt_dt += sign * delta[extensive::EradDtDt];
	for(std::size_t j = 0; j < ENERGY_GROUPS_NUM; ++j)
		e.Eg[j] += sign * delta[extensive::FirstGroup + j];
	for(std::size_t j = 0; j < MAX_TRACERS; ++j)
		e.tracers[j] += sign * delta[extensive::FirstTracer + j];
	e.internal_energy += sign * correction;
}

void ToFields(Conserved3D const& c, double *out)
{
	out[extensive::Mass] = c.mass;
	out[extensive::MomentumX] = c.momentum.x;
	out[extensive::MomentumY] = c.momentum.y;
	out[extensive::MomentumZ] = c.momentum.z;
	out[extensive::Energy] = c.energy;
	out[extensive::InternalEnergy] = c.internal_energy;
	out[extensive::Erad] = c.Erad;
	out[extensive::EradDt] = c.Erad_dt;
	out[extensive::EradDtDt] = c.Erad_dt_dt;
	for(std::size_t j = 0; j < ENERGY_GROUPS_NUM; ++j)
		out[extensive::FirstGroup + j] = c.Eg[j];
	for(std::size_t j = 0; j < MAX_TRACERS; ++j)
		out[extensive::FirstTracer + j] = c.tracers[j];
}

void FromFields(const double *in, Conserved3D &c)
{
	c.mass = in[extensive::Mass];
	c.momentum.x = in[extensive::MomentumX];
	c.momentum.y = in[extensive::MomentumY];
	c.momentum.z = in[extensive::MomentumZ];
	c.energy = in[extensive::Energy];
	c.internal_energy = in[extensive::InternalEnergy];
	c.Erad = in[extensive::Erad];
	c.Erad_dt = in[extensive::EradDt];
	c.Erad_dt_dt = in[extensive::EradDtDt];
	for(std::size_t j = 0; j < ENERGY_GROUPS_NUM; ++j)
		c.Eg[j] = in[extensive::FirstGroup + j];
	for(std::size_t j = 0; j < MAX_TRACERS; ++j)
		c.tracers[j] = in[extensive::FirstTracer + j];
}
bool write_all(int descriptor, const std::string& message)
{
	std::size_t offset = 0;
	while(offset < message.size())
	{
		const ssize_t written = ::write(descriptor,
			message.data() + offset, message.size() - offset);
		if(written > 0)
		{
			offset += static_cast<std::size_t>(written);
			continue;
		}
		if(written < 0 && errno == EINTR)
			continue;
		if(written == 0)
			errno = EIO;
		return false;
	}
	return true;
}

struct PendingIndividualHydroDelta
{
	std::size_t cell_index = 0;
	std::size_t counterpart_cell_id = 0;
	int counterpart_owner = -1;
	Conserved3D delta;
};

struct ActiveFaceDelta
{
	std::size_t first_idx = 0;
	std::size_t second_idx = 0;
	bool first_physical = false;
	bool second_physical = false;
	bool first_owned = false;
	bool second_owned = false;
	Conserved3D first_delta;
	Conserved3D second_delta;
};

#ifdef RICH_MPI
struct IndividualHydroDelta
{
	size_t cell_id = 0;
	size_t counterpart_cell_id = 0;
	int counterpart_owner = -1;
	Conserved3D delta;

	force_inline size_t dump(Serializer* serializer) const
	{
		size_t bytes = 0;
		bytes += serializer->insert(cell_id);
		bytes += serializer->insert(counterpart_cell_id);
		bytes += serializer->insert(counterpart_owner);
		bytes += serializer->insert(delta);
		return bytes;
	}

	force_inline size_t load(const Serializer* serializer, size_t byte_offset)
	{
		size_t bytes = 0;
		bytes += serializer->extract(cell_id, byte_offset);
		bytes += serializer->extract(counterpart_cell_id, byte_offset + bytes);
		bytes += serializer->extract(counterpart_owner, byte_offset + bytes);
		bytes += serializer->extract(delta, byte_offset + bytes);
		return bytes;
	}
};

struct IndividualHydroScale
{
	size_t cell_id = 0;
	size_t counterpart_cell_id = 0;
	double scale = 1;

	force_inline size_t dump(Serializer* serializer) const
	{
		size_t bytes = 0;
		bytes += serializer->insert(cell_id);
		bytes += serializer->insert(counterpart_cell_id);
		bytes += serializer->insert(scale);
		return bytes;
	}

	force_inline size_t load(const Serializer* serializer,
		size_t byte_offset)
	{
		size_t bytes = 0;
		bytes += serializer->extract(cell_id, byte_offset);
		bytes += serializer->extract(counterpart_cell_id, byte_offset + bytes);
		bytes += serializer->extract(scale, byte_offset + bytes);
		return bytes;
	}
};

struct StableFaceEndpoint
{
	size_t cell_id = 0;
	size_t counterpart_cell_id = 0;

	bool operator==(StableFaceEndpoint const& other) const
	{
		return cell_id == other.cell_id &&
			counterpart_cell_id == other.counterpart_cell_id;
	}
};

struct StableFaceEndpointHash
{
	size_t operator()(StableFaceEndpoint const& endpoint) const
	{
		size_t const first = std::hash<size_t>()(endpoint.cell_id);
		size_t const second =
			std::hash<size_t>()(endpoint.counterpart_cell_id);
		return first ^ (second + 0x9e3779b9 + (first << 6) + (first >> 2));
	}
};

// B9: the all-to-all over the duplicated-point peers only.  Outgoing and the result are indexed by rank, as for
// MPI_Exchange_all_to_all, and the serialization is the same, so callers see the same packets in the same order.
// Lost is set when a packet is addressed to a rank that is not a peer (the caller folds it into its error reduction).
// Moves each peer's outgoing buffer into PeerData (zero packet copies) and returns capped empty buffers to Outgoing.
template <class T>
std::vector<std::vector<T> > ExchangeWithDuplicatedPeers(std::vector<std::vector<T> >& Outgoing,
    std::vector<int> const& Peers, bool& Lost)
{
    std::vector<unsigned char> IsPeer(Outgoing.size(), 0);
    std::vector<std::vector<T> > PeerData(Peers.size());
    for(std::size_t Index = 0; Index < Peers.size(); ++Index) {
        if(Peers[Index] >= 0 && static_cast<std::size_t>(Peers[Index]) < Outgoing.size()) {
            std::size_t const Peer = static_cast<std::size_t>(Peers[Index]);
            IsPeer[Peer] = 1;
            PeerData[Index] = std::move(Outgoing[Peer]);
        }
    }
    for(std::size_t Rank = 0; Rank < Outgoing.size(); ++Rank)
        if(IsPeer[Rank] == 0 && !Outgoing[Rank].empty())
            Lost = true;
    std::vector<std::vector<T> > Received = MPI_exchange_data(Peers, PeerData);
    for(std::size_t Index = 0; Index < Peers.size(); ++Index) {
        if(Peers[Index] >= 0 && static_cast<std::size_t>(Peers[Index]) < Outgoing.size()) {
            std::size_t const Peer = static_cast<std::size_t>(Peers[Index]);
            PeerData[Index].clear();
            if(PeerData[Index].capacity() <= 16384)
                Outgoing[Peer] = std::move(PeerData[Index]);
        }
    }
    std::vector<std::vector<T> > Incoming(Outgoing.size());
    for(std::size_t Index = 0; Index < Peers.size() && Index < Received.size(); ++Index)
        if(Peers[Index] >= 0 && static_cast<std::size_t>(Peers[Index]) < Incoming.size())
            Incoming[static_cast<std::size_t>(Peers[Index])] = std::move(Received[Index]);
    return Incoming;
}

// Same as ExchangeWithDuplicatedPeers, also routing any self-addressed packets
// locally without MPI so partial meshes with same-rank non-target recipients
// preserve the exact ascending-rank incoming layout of MPI_Exchange_all_to_all.
template <class T>
std::vector<std::vector<T> > ExchangeWithDuplicatedPeersAndSelf(
    std::vector<std::vector<T> >& Outgoing,
    std::vector<int> const& Peers, int SelfRank, bool& Lost)
{
    std::vector<unsigned char> IsPeer(Outgoing.size(), 0);
    if(SelfRank >= 0 && static_cast<std::size_t>(SelfRank) < Outgoing.size())
        IsPeer[static_cast<std::size_t>(SelfRank)] = 1;
    std::vector<std::vector<T> > PeerData(Peers.size());
    for(std::size_t Index = 0; Index < Peers.size(); ++Index) {
        if(Peers[Index] >= 0 && static_cast<std::size_t>(Peers[Index]) < Outgoing.size()) {
            std::size_t const Peer = static_cast<std::size_t>(Peers[Index]);
            IsPeer[Peer] = 1;
            PeerData[Index] = std::move(Outgoing[Peer]);
        }
    }
    for(std::size_t Rank = 0; Rank < Outgoing.size(); ++Rank)
        if(IsPeer[Rank] == 0 && !Outgoing[Rank].empty())
            Lost = true;
    std::vector<std::vector<T> > Received = MPI_exchange_data(Peers, PeerData);
    for(std::size_t Index = 0; Index < Peers.size(); ++Index) {
        if(Peers[Index] >= 0 && static_cast<std::size_t>(Peers[Index]) < Outgoing.size()) {
            std::size_t const Peer = static_cast<std::size_t>(Peers[Index]);
            PeerData[Index].clear();
            if(PeerData[Index].capacity() <= 16384)
                Outgoing[Peer] = std::move(PeerData[Index]);
        }
    }
    std::vector<std::vector<T> > Incoming(Outgoing.size());
    if(SelfRank >= 0 && static_cast<std::size_t>(SelfRank) < Outgoing.size())
        Incoming[static_cast<std::size_t>(SelfRank)] =
            std::move(Outgoing[static_cast<std::size_t>(SelfRank)]);
    for(std::size_t Index = 0; Index < Peers.size() && Index < Received.size(); ++Index)
        if(Peers[Index] >= 0 && static_cast<std::size_t>(Peers[Index]) < Incoming.size())
            Incoming[static_cast<std::size_t>(Peers[Index])] = std::move(Received[Index]);
    return Incoming;
}

// Compact peer+self exchange returning ONLY non-empty source-rank buckets in
// exact ascending rank order (0 allocations and 0 scans of rank_count on idle
// ranks with no peers and no outgoing packets).  Lost is set if any rank in
// TouchedRanks is neither SelfRank nor a peer in Peers.
template <class T>
std::vector<std::vector<T> > ExchangeWithDuplicatedPeersAndSelfCompact(
    std::vector<std::vector<T> >& Outgoing,
    std::vector<int> const& Peers, int SelfRank,
    std::vector<std::size_t> const& TouchedRanks, bool& Lost)
{
    if(Peers.empty() && TouchedRanks.empty())
        return {};
    std::size_t const RankCount = Outgoing.size();
    std::vector<std::vector<T> > PeerData(Peers.size());
    for(std::size_t Index = 0; Index < Peers.size(); ++Index) {
        if(Peers[Index] >= 0 && static_cast<std::size_t>(Peers[Index]) < RankCount) {
            std::size_t const Peer = static_cast<std::size_t>(Peers[Index]);
            PeerData[Index] = std::move(Outgoing[Peer]);
            Outgoing[Peer].clear();
        }
    }
    for(std::size_t const Rank : TouchedRanks) {
        if(Rank >= RankCount)
            continue;
        if(SelfRank >= 0 && Rank == static_cast<std::size_t>(SelfRank))
            continue;
        if(!Outgoing[Rank].empty())
            Lost = true;
    }
    std::vector<std::vector<T> > Received =
        Peers.empty() ? std::vector<std::vector<T> >() : MPI_exchange_data(Peers, PeerData);
    for(std::size_t Index = 0; Index < Peers.size(); ++Index) {
        if(Peers[Index] >= 0 && static_cast<std::size_t>(Peers[Index]) < RankCount) {
            std::size_t const Peer = static_cast<std::size_t>(Peers[Index]);
            PeerData[Index].clear();
            if(PeerData[Index].capacity() <= 16384)
                Outgoing[Peer] = std::move(PeerData[Index]);
        }
    }
    std::vector<std::pair<int, std::vector<T>*> > NonEmpty;
    NonEmpty.reserve(Received.size() + 1);
    std::vector<T> SelfPackets;
    if(SelfRank >= 0 && static_cast<std::size_t>(SelfRank) < RankCount &&
       !Outgoing[static_cast<std::size_t>(SelfRank)].empty()) {
        SelfPackets = std::move(Outgoing[static_cast<std::size_t>(SelfRank)]);
        NonEmpty.emplace_back(SelfRank, &SelfPackets);
    }
    for(std::size_t Index = 0; Index < Peers.size() && Index < Received.size(); ++Index) {
        if(Peers[Index] >= 0 && static_cast<std::size_t>(Peers[Index]) < RankCount &&
           !Received[Index].empty())
            NonEmpty.emplace_back(Peers[Index], &Received[Index]);
    }
    std::sort(NonEmpty.begin(), NonEmpty.end(),
        [](auto const& a, auto const& b) { return a.first < b.first; });
    std::vector<std::vector<T> > SortedIncoming;
    SortedIncoming.reserve(NonEmpty.size());
    for(auto const& entry : NonEmpty)
        SortedIncoming.push_back(std::move(*entry.second));
    return SortedIncoming;
}

#endif

template <class T>
void SoftCapScratchVector(std::vector<T>& v, std::size_t max_capacity)
{
	v.clear();
	if(v.capacity() > max_capacity)
		std::vector<T>().swap(v);
}

struct IndividualUpdateScratch
{
	std::vector<PendingIndividualHydroDelta> local_deltas;
	std::vector<std::pair<std::size_t, std::size_t> > canonical_work_indices;
	std::vector<std::size_t> CanonicalToWork;
	std::vector<std::size_t> WorkToCanonical;
#ifdef RICH_MPI
	std::vector<int> point_owner;
	std::vector<int> sorted_peers;
	std::vector<std::vector<IndividualHydroDelta> > outgoing;
	std::vector<std::size_t> touched_outgoing_ranks;
#endif
	std::vector<std::uint8_t> active_face_flags;
	std::vector<std::size_t> active_faces;
	std::vector<ActiveFaceDelta> active_face_deltas;
	std::vector<std::size_t> work_cell_ids;
	std::vector<std::size_t> cell_to_touched_slot;
	std::vector<std::size_t> TouchedIndices;
	std::vector<std::size_t> touched_delta_counts;
	std::vector<std::size_t> delta_offsets;
	std::vector<std::size_t> delta_indices;
	std::vector<std::size_t> delta_cursor;
	std::vector<double> erad_loss;
	std::vector<double> group_loss;
	std::vector<double> radiation_scale;
	std::vector<std::uint8_t> slot_has_outflow;
	std::vector<double> serial_old_ek;
	std::vector<double> serial_old_etherm;
	std::vector<double> serial_old_e;
	std::vector<std::uint64_t> serial_invalid_mask;
	std::vector<std::pair<std::size_t, std::size_t> > write_targets;
};

IndividualUpdateScratch& SharedIndividualUpdateScratch()
{
	thread_local IndividualUpdateScratch scratch;
	return scratch;
}

void report_applied_individual_hydro_deltas(
	const std::vector<PendingIndividualHydroDelta>& deltas,
	std::size_t locally_constructed_delta_count,
	const vector<Conserved3D>& fluxes,
	const Tessellation3D& tess,
	const IndividualStepContext& context,
	const vector<ComputationalCell3D>& cells,
	const vector<Conserved3D>& extensives,
	const std::vector<std::size_t>& work_cell_ids,
	const vector<Vector3D>& face_velocities,
	const vector<Vector3D>& point_velocities,
	const std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> >& face_states,
	std::size_t invalid_index,
	const char* phase,
	int rank)
{
	const std::size_t cell_id = work_cell_ids[invalid_index];
	const std::string record_id = std::to_string(rank) + ":" +
		std::to_string(context.event_tick) + ":" + std::to_string(cell_id);
	double applied_mass_sum = 0;
	std::size_t correction_count = 0;
	std::size_t local_correction_count = 0;
	for(std::size_t i = 0; i < deltas.size(); ++i)
		if(deltas[i].cell_index == invalid_index)
		{
			applied_mass_sum += deltas[i].delta.mass;
			++correction_count;
			if(i < locally_constructed_delta_count)
				++local_correction_count;
		}

	const double post_mass = extensives[invalid_index].mass;
	const double reconstructed_pre_mass = post_mass - applied_mass_sum;
	std::ostringstream record;
	record << std::setprecision(17)
		<< "INDIVIDUAL_HYDRO_INVALID_MASS_APPLIED"
		<< " record_id=" << record_id
		<< " rank=" << rank
		<< " work_index=" << invalid_index
		<< " cell_id=" << cell_id
		<< " phase=" << phase
		<< " active=" <<
			(invalid_index < context.active_mask.size() &&
			 context.isActive(invalid_index) ? 1 : 0)
		<< " previous_event_tick=" << context.previous_event_tick
		<< " event_tick=" << context.event_tick
		<< " previous_event_time=" << context.previous_event_time
		<< " event_time=" << context.event_time;
	if(invalid_index < context.cell_time_steps.size())
		record << " cell_dt=" << context.cellTimeStep(invalid_index);
	if(invalid_index < context.cell_time_bins.size())
		record << " cell_bin=" << static_cast<unsigned>(context.cell_time_bins[invalid_index]);
	if(invalid_index < context.primitive_ticks.size())
		record << " primitive_tick=" << context.primitive_ticks[invalid_index];
	record << " reconstructed_pre_mass=" << reconstructed_pre_mass
		<< " post_mass=" << post_mass
		<< " applied_mass_sum=" << applied_mass_sum
		<< " correction_count=" << correction_count
		<< " local_correction_count=" << local_correction_count
		<< " received_correction_count=" <<
			correction_count - local_correction_count << '\n';

	double replayed_mass = reconstructed_pre_mass;
	std::size_t correction_index = 0;
	for(std::size_t i = 0; i < deltas.size(); ++i)
	{
		const PendingIndividualHydroDelta& pending = deltas[i];
		if(pending.cell_index != invalid_index)
			continue;
		const double mass_before = replayed_mass;
		replayed_mass += pending.delta.mass;
		record << std::setprecision(17)
			<< "INDIVIDUAL_HYDRO_INVALID_MASS_DELTA"
			<< " record_id=" << record_id
			<< " correction_index=" << correction_index
			<< " origin=" <<
				(i < locally_constructed_delta_count ? "local" : "received")
			<< " target_work_index=" << pending.cell_index
			<< " target_cell_id=" << cell_id
			<< " counterpart_cell_id=" << pending.counterpart_cell_id
			<< " counterpart_owner=" << pending.counterpart_owner
			<< " running_mass_before=" << mass_before
			<< " delta_mass=" << pending.delta.mass
			<< " running_mass_after=" << replayed_mass
			<< " delta=" << pending.delta;

		bool flux_found = false;
		if(i < locally_constructed_delta_count &&
			pending.counterpart_owner >= 0)
			for(std::size_t face = 0;
				face < fluxes.size() && face < tess.GetTotalFacesNumber(); ++face)
			{
				const auto neighbors = tess.GetFaceNeighbors(face);
				if(neighbors.first >= cells.size() ||
					neighbors.second >= cells.size())
					continue;
				const std::size_t first_id = cells[neighbors.first].ID;
				const std::size_t second_id = cells[neighbors.second].ID;
				if(!((first_id == cell_id &&
						second_id == pending.counterpart_cell_id) ||
					(second_id == cell_id &&
						first_id == pending.counterpart_cell_id)))
					continue;
				double face_dt = 0;
				const bool first_physical =
					neighbors.first < context.cell_time_steps.size() &&
					!tess.IsPointOutsideBox(neighbors.first);
				const bool second_physical =
					neighbors.second < context.cell_time_steps.size() &&
					!tess.IsPointOutsideBox(neighbors.second);
				if(first_physical && second_physical)
					face_dt = context.hydroFaceTimeStep(
						neighbors.first, neighbors.second);
				else if(first_physical)
					face_dt = context.cellTimeStep(neighbors.first);
				else if(second_physical)
					face_dt = context.cellTimeStep(neighbors.second);
				record << " flux_available=1"
					<< " face=" << face
					<< " area=" << tess.GetArea(face)
					<< " face_dt=" << face_dt
					<< " dt_area=" << face_dt * tess.GetArea(face)
					<< " flux=" << fluxes[face];
				record << " face_velocity_available=" << (face < face_velocities.size());
				if(face < face_velocities.size())
					record << " face_velocity=" << face_velocities[face];
				if(neighbors.first < point_velocities.size())
					record << " left_point_velocity=" << point_velocities[neighbors.first];
				if(neighbors.second < point_velocities.size())
					record << " right_point_velocity=" << point_velocities[neighbors.second];
				record << " reconstructed_states_available=" << (face < face_states.size());
				if(face < face_states.size())
				{
					auto const& left = face_states[face].first;
					auto const& right = face_states[face].second;
					record << " left_density=" << left.density
						<< " left_pressure=" << left.pressure
						<< " left_internal_energy=" << left.internal_energy
						<< " left_velocity=" << left.velocity
						<< " right_density=" << right.density
						<< " right_pressure=" << right.pressure
						<< " right_internal_energy=" << right.internal_energy
						<< " right_velocity=" << right.velocity;
				}
				flux_found = true;
				break;
			}
		if(!flux_found)
			record << " flux_available=0 flux_unavailable_reason=" <<
				(i >= locally_constructed_delta_count ?
				 "received_packet_does_not_retain_sender_flux" :
				 "no_physical_counterpart");
		record << '\n';
		++correction_index;
	}
	record << std::setprecision(17)
		<< "INDIVIDUAL_HYDRO_INVALID_MASS_APPLIED_SUMMARY"
		<< " record_id=" << record_id
		<< " replayed_post_mass=" << replayed_mass
		<< " actual_post_mass=" << post_mass << '\n';
	PersistIndividualHydroDiagnosticRecord(record_id, record.str());
}

void RecordGlobalMassTransfers(
	MassTransferTracker& tracker,
	double stage_weight,
	vector<Conserved3D> const& fluxes,
	Tessellation3D const& tess,
	double dt,
	double time,
	vector<ComputationalCell3D> const& cells,
	std::vector<double> const& pre_masses)
{
	int my_rank = 0;
#ifdef RICH_MPI
	MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
#endif
	std::size_t const n_owned = tess.GetPointNo();
	std::size_t const n_fluxes = fluxes.size();

	std::vector<std::pair<std::uint64_t, double>> pre_cell_masses;
	pre_cell_masses.reserve(n_owned);
	for(std::size_t i = 0; i < n_owned && i < cells.size() && i < pre_masses.size(); ++i)
		pre_cell_masses.emplace_back(static_cast<std::uint64_t>(cells[i].ID), pre_masses[i]);

	std::vector<MassTransferEntry> transfers;
	if(n_owned == 0 || n_fluxes == 0 || stage_weight == 0.0 || dt == 0.0)
	{
		tracker.recordHydroSubstep(time, dt, stage_weight,
			std::move(pre_cell_masses), std::move(transfers));
		return;
	}

	std::size_t const point_count = tess.getMeshPoints().size();
	std::vector<int> pt_owner(point_count, -1);
	for(std::size_t i = 0; i < n_owned && i < point_count; ++i)
		pt_owner[i] = my_rank;
#ifdef RICH_MPI
	{
		std::vector<int> const& dup_procs = tess.GetDuplicatedProcs();
		std::vector<std::vector<std::size_t>> const& ghost_idx = tess.GetGhostIndeces();
		for(std::size_t p = 0; p < dup_procs.size() && p < ghost_idx.size(); ++p)
		{
			for(std::size_t g : ghost_idx[p])
				if(g < point_count)
					pt_owner[g] = dup_procs[p];
		}
	}
#endif

	auto resolve_endpoint = [&](std::size_t idx, bool is_bnd_face,
		std::uint64_t& out_id, int& out_rank, bool& out_phys)
	{
		if(idx < n_owned && idx < cells.size())
		{
			out_phys = true;
			out_id = static_cast<std::uint64_t>(cells[idx].ID);
			out_rank = my_rank;
			return;
		}
		if(is_bnd_face)
		{
			out_phys = false;
			out_id = MassTransferTracker::kBoundaryCellId;
			out_rank = -1;
			return;
		}
		if(idx < point_count && pt_owner[idx] >= 0 && idx < cells.size())
		{
			out_phys = true;
			out_id = static_cast<std::uint64_t>(cells[idx].ID);
			out_rank = pt_owner[idx];
			return;
		}
		if(tess.IsPeriodicImage(idx))
		{
			std::size_t const phys = tess.ResolvePeriodicImageIndex(idx);
			if(phys < n_owned && phys < cells.size())
			{
				out_phys = true;
				out_id = static_cast<std::uint64_t>(cells[phys].ID);
				out_rank = my_rank;
				return;
			}
			if(phys < cells.size())
			{
				out_phys = true;
				out_id = static_cast<std::uint64_t>(cells[phys].ID);
				out_rank = (phys < point_count && pt_owner[phys] >= 0) ? pt_owner[phys] : my_rank;
				return;
			}
		}
		if(!tess.IsPointOutsideBox(idx) && idx < cells.size())
		{
			out_phys = true;
			out_id = static_cast<std::uint64_t>(cells[idx].ID);
			out_rank = (idx < point_count && pt_owner[idx] >= 0) ? pt_owner[idx] : my_rank;
			return;
		}
		out_phys = false;
		out_id = MassTransferTracker::kBoundaryCellId;
		out_rank = -1;
	};

	transfers.reserve(n_fluxes);
	for(std::size_t face = 0; face < n_fluxes; ++face)
	{
		auto const nb = tess.GetFaceNeighbors(face);
		bool const first_owned = nb.first < n_owned;
		bool const second_owned = nb.second < n_owned;
		if(!first_owned && !second_owned)
			continue;

		double const dm_raw = stage_weight * fluxes[face].mass * dt * tess.GetArea(face);
		if(dm_raw == 0.0 || !std::isfinite(dm_raw))
			continue;

		bool const is_bnd = tess.BoundaryFace(face);
		std::uint64_t first_id = 0;
		std::uint64_t second_id = 0;
		int first_rank = -1;
		int second_rank = -1;
		bool first_phys = false;
		bool second_phys = false;
		resolve_endpoint(nb.first, is_bnd, first_id, first_rank, first_phys);
		resolve_endpoint(nb.second, is_bnd, second_id, second_rank, second_phys);

		if(first_phys && second_phys)
		{
			// Interior face (local, periodic, or MPI cross-rank): record strictly on donor's owning rank.
			if(dm_raw > 0.0 && first_owned)
			{
				MassTransferEntry e;
				e.donor_cell_id = first_id;
				e.receiver_cell_id = second_id;
				e.mass = dm_raw;
				e.donor_owner_rank = my_rank;
				e.receiver_owner_rank = second_rank;
				e.kind = static_cast<std::uint8_t>(MassTransferKind::InteriorFace);
				e.face_centroid = tess.FaceCM(face);
				transfers.push_back(e);
			}
			else if(dm_raw < 0.0 && second_owned)
			{
				MassTransferEntry e;
				e.donor_cell_id = second_id;
				e.receiver_cell_id = first_id;
				e.mass = -dm_raw;
				e.donor_owner_rank = my_rank;
				e.receiver_owner_rank = first_rank;
				e.kind = static_cast<std::uint8_t>(MassTransferKind::InteriorFace);
				e.face_centroid = tess.FaceCM(face);
				transfers.push_back(e);
			}
		}
		else if(first_phys && !second_phys && first_owned)
		{
			Vector3D const outward = tess.GetMeshPoint(nb.second) - tess.GetMeshPoint(nb.first);
			MassTransferEntry e;
			e.boundary_tag = MassTransferTracker::ComputeBoundaryTag(outward);
			e.face_centroid = tess.FaceCM(face);
			if(dm_raw > 0.0)
			{
				e.donor_cell_id = first_id;
				e.receiver_cell_id = MassTransferTracker::kBoundaryCellId;
				e.mass = dm_raw;
				e.donor_owner_rank = my_rank;
				e.receiver_owner_rank = -1;
				e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryOutflow);
			}
			else
			{
				e.donor_cell_id = MassTransferTracker::kBoundaryCellId;
				e.receiver_cell_id = first_id;
				e.mass = -dm_raw;
				e.donor_owner_rank = -1;
				e.receiver_owner_rank = my_rank;
				e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryInflow);
			}
			transfers.push_back(e);
		}
		else if(second_phys && !first_phys && second_owned)
		{
			Vector3D const outward = tess.GetMeshPoint(nb.first) - tess.GetMeshPoint(nb.second);
			MassTransferEntry e;
			e.boundary_tag = MassTransferTracker::ComputeBoundaryTag(outward);
			e.face_centroid = tess.FaceCM(face);
			if(dm_raw < 0.0)
			{
				e.donor_cell_id = second_id;
				e.receiver_cell_id = MassTransferTracker::kBoundaryCellId;
				e.mass = -dm_raw;
				e.donor_owner_rank = my_rank;
				e.receiver_owner_rank = -1;
				e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryOutflow);
			}
			else
			{
				e.donor_cell_id = MassTransferTracker::kBoundaryCellId;
				e.receiver_cell_id = second_id;
				e.mass = dm_raw;
				e.donor_owner_rank = -1;
				e.receiver_owner_rank = my_rank;
				e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryInflow);
			}
			transfers.push_back(e);
		}
	}

	tracker.recordHydroSubstep(time, dt, stage_weight,
		std::move(pre_cell_masses), std::move(transfers));
}
}

std::uint64_t IndividualHydroInvalidComponentMask(Conserved3D const& state)
{
	std::uint64_t mask = 0;
	if(!std::isfinite(state.Erad) || state.Erad < 0) mask |= 1;
	if(!std::isfinite(state.Erad_dt)) mask |= 2;
	if(!std::isfinite(state.Erad_dt_dt)) mask |= 4;
	for(double const group_energy : state.Eg)
		if(!std::isfinite(group_energy) || group_energy < 0) mask |= 8;
	if(!std::isfinite(state.mass) || !(state.mass > 0)) mask |= 16;
	if(!std::isfinite(state.energy)) mask |= 32;
	if(!std::isfinite(state.internal_energy)) mask |= 64;
	if(!std::isfinite(state.momentum.x) || !std::isfinite(state.momentum.y) ||
		!std::isfinite(state.momentum.z)) mask |= 128;
	return mask;
}

void PersistIndividualHydroDiagnosticRecord(const std::string& record_id,
	const std::string& record)
{
	const std::string path = "individual_hydro_invalid_mass." + record_id +
		".pid" + std::to_string(static_cast<long long>(::getpid())) + ".log";
	const std::string partial_path = path + ".partial";
	const int descriptor = ::open(partial_path.c_str(),
		O_WRONLY | O_CREAT | O_EXCL, 0644);
	bool written = false;
	int diagnostic_errno = 0;
	if(descriptor >= 0)
	{
		const bool write_succeeded = write_all(descriptor, record);
		diagnostic_errno = write_succeeded ? 0 : errno;
		const bool close_succeeded = ::close(descriptor) == 0;
		if(!close_succeeded && write_succeeded)
			diagnostic_errno = errno;
		if(write_succeeded && close_succeeded)
		{
			written = ::link(partial_path.c_str(), path.c_str()) == 0;
			if(!written)
				diagnostic_errno = errno;
		}
		::unlink(partial_path.c_str());
	}
	else
		diagnostic_errno = errno;

	std::ostringstream notice;
	notice << "INDIVIDUAL_HYDRO_DIAGNOSTIC_FILE"
		<< " record_id=" << record_id
		<< " path=" << path
		<< " bytes=" << record.size()
		<< " status=" << (written ? "written" : "failed");
	if(!written)
		notice << " errno=" << diagnostic_errno
			<< " full_record=not_persisted";
	notice << '\n';
	write_all(STDERR_FILENO, notice.str());
}

DefaultExtensiveUpdater::DefaultExtensiveUpdater(void){}

void DefaultExtensiveUpdater::UpdateIndividual(
	const vector<Conserved3D>& fluxes,
	const Tessellation3D& tess,
	const IndividualStepContext& context,
	const vector<ComputationalCell3D>& cells,
	vector<Conserved3D>& extensives,
	double time,
	const vector<Vector3D>& edge_velocities,
	const vector<Vector3D>& point_velocities,
	const std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> >& interp_values,
	const vector<ComputationalCell3D>* canonical_cells,
	vector<Conserved3D>* canonical_extensives) const
{
	LastCanonicalWrites_.clear();
	LastCanonicalWritesComplete_ = false;
	const std::size_t norg = tess.GetPointNo();
	if(extensives.size() < norg || cells.size() < norg ||
		context.active_mask.size() < norg ||
		context.cell_time_steps.size() < norg)
		throw std::invalid_argument("Individual extensive update has inconsistent cell counts");
	if((canonical_cells == nullptr) != (canonical_extensives == nullptr))
		throw std::invalid_argument(
			"Individual hydro canonical cell and extent arrays must be supplied together");
	const std::size_t canonical_count = canonical_cells == nullptr ? 0 :
		canonical_cells->size();
	if(canonical_extensives != nullptr &&
		canonical_extensives->size() != canonical_count)
		throw std::invalid_argument(
			"Individual hydro canonical cell and extent counts differ");

	// All-active identity full-mesh serial fast path: when every rank agrees via
	// SetAllActiveIdentity(true), the update backend is Serial (preserving GPU/OpenMP
	// execution and persistent device buffers otherwise), and pre-mutation validation
	// succeeds, accumulate face fluxes directly in place (matching Global-dt operator()
	// per-rank face integration rather than single-owner boundary-delta exchange) with
	// zero MPI boundary-delta exchange, zero ActiveFaceDelta / PendingIndividualHydroDelta
	// buffers, zero unordered_map lookups, and zero CSR build.  Falls through untouched
	// to the general transactional engine if any rank fails a precondition or has an
	// invalid pre-flux input / mixed-direction radiation flux.
	if(AllActiveIdentity_ && ExtensiveUpdateRunsSerial())
	{
		constexpr std::size_t radiation_group_count = ENERGY_GROUPS_NUM;
		static_assert(radiation_group_count > 0,
			"Individual hydro radiation limiting requires at least one group");
		const std::size_t nfluxes = fluxes.size();
		const std::size_t point_count = tess.getMeshPoints().size();
		bool local_fast_ok = canonical_cells != nullptr &&
			canonical_extensives != nullptr &&
			canonical_count == norg &&
			!tess.HasPeriodic() &&
			norg == tess.GetAllPointsNo() &&
			nfluxes <= tess.GetTotalFacesNumber() &&
			norg <= std::numeric_limits<std::size_t>::max() / radiation_group_count;

		if(local_fast_ok)
		{
			Tessellation3D::AllPointsMap const& local_to_global =
				tess.GetIndicesInAllPoints();
			if(local_to_global.size() < norg)
				local_fast_ok = false;
			else
			{
				auto it = local_to_global.begin();
				for(std::size_t i = 0; i < norg; ++i, ++it)
				{
					if(it == local_to_global.end() || it->first != i || it->second != i ||
						tess.GetInputIndexForAllPoint(i) != i)
					{
						local_fast_ok = false;
						break;
					}
				}
			}
		}

		if(local_fast_ok)
		{
			CanonicalIdIndex& CanonicalIds = SharedCanonicalIdIndex();
			CanonicalIds.Refresh(*canonical_cells, canonical_count);
			if(!CanonicalIds.Unique())
				local_fast_ok = false;
		}

		for(std::size_t i = 0; local_fast_ok && i < norg; ++i)
		{
			if(!context.isActive(i) ||
				cells[i].ID != (*canonical_cells)[i].ID ||
				IndividualHydroInvalidComponentMask(extensives[i]) != 0)
			{
				local_fast_ok = false;
				break;
			}
		}

		int fast_rank = 0;
#ifdef RICH_MPI
		int fast_rank_count = 1;
		MPI_Comm_rank(MPI_COMM_WORLD, &fast_rank);
		MPI_Comm_size(MPI_COMM_WORLD, &fast_rank_count);
		const std::vector<int> fast_dup_procs = tess.GetDuplicatedProcs();
		const std::vector<std::vector<std::size_t> >& fast_dup_all =
			tess.GetDuplicatedAllPointIndices();
		const std::vector<std::vector<std::size_t> >& fast_ghost_indices =
			tess.GetGhostIndeces();
		std::vector<std::uint8_t> has_owner;
		if(local_fast_ok)
		{
			if(fast_dup_procs.size() != fast_ghost_indices.size() ||
				fast_dup_procs.size() != fast_dup_all.size())
				local_fast_ok = false;
			else
			{
				std::vector<int> sorted_peers(fast_dup_procs);
				std::sort(sorted_peers.begin(), sorted_peers.end());
				if(std::adjacent_find(sorted_peers.begin(), sorted_peers.end()) != sorted_peers.end() ||
					std::binary_search(sorted_peers.begin(), sorted_peers.end(), fast_rank))
					local_fast_ok = false;
				for(int peer : fast_dup_procs)
				{
					if(peer < 0 || peer >= fast_rank_count)
					{
						local_fast_ok = false;
						break;
					}
				}
			}
		}
		if(local_fast_ok)
		{
			has_owner.assign(point_count, 0);
			for(std::size_t i = 0; i < norg && i < point_count; ++i)
				has_owner[i] = 1;
			if(norg > point_count)
				local_fast_ok = false;
			for(std::size_t p = 0; local_fast_ok && p < fast_dup_all.size(); ++p)
			{
				for(std::size_t idx : fast_dup_all[p])
				{
					if(idx >= norg)
					{
						local_fast_ok = false;
						break;
					}
				}
				for(std::size_t g : fast_ghost_indices[p])
				{
					if(g >= point_count)
					{
						local_fast_ok = false;
						break;
					}
					has_owner[g] = 1;
				}
			}
		}
#endif

		// Pass 1 (read-only): validate face endpoints and accumulate conservative
		// upward-rounded radiation outflow losses before mutating any state.
		std::vector<double> erad_loss;
		std::vector<double> group_loss;
		std::vector<std::uint8_t> has_rad_outflow;
		if(local_fast_ok && norg > 0)
		{
			erad_loss.assign(norg, 0.0);
			group_loss.assign(norg * radiation_group_count, 0.0);
			has_rad_outflow.assign(norg, 0);
			for(std::size_t face = 0; face < nfluxes; ++face)
			{
				const auto neighbors = tess.GetFaceNeighbors(face);
				const bool first_owned = neighbors.first < norg;
				const bool second_owned = neighbors.second < norg;
				if(!first_owned && !second_owned)
					continue;
				if(neighbors.first >= point_count || neighbors.second >= point_count)
				{
					local_fast_ok = false;
					break;
				}
				const bool first_outside = tess.IsPointOutsideBox(neighbors.first);
				const bool second_outside = tess.IsPointOutsideBox(neighbors.second);
				const bool first_physical = !first_outside;
				const bool second_physical = !second_outside;
				if((first_physical && (neighbors.first >= cells.size() ||
					neighbors.first >= context.active_mask.size() ||
					neighbors.first >= context.cell_time_steps.size()
#ifdef RICH_MPI
					|| has_owner[neighbors.first] == 0
#endif
					)) ||
					(second_physical && (neighbors.second >= cells.size() ||
					neighbors.second >= context.active_mask.size() ||
					neighbors.second >= context.cell_time_steps.size()
#ifdef RICH_MPI
					|| has_owner[neighbors.second] == 0
#endif
					)))
				{
					local_fast_ok = false;
					break;
				}
				if(!first_physical && !second_physical)
					continue;

				double face_dt = 0.0;
				if(first_physical && second_physical)
					face_dt = context.hydroFaceTimeStep(neighbors.first, neighbors.second);
				else if(first_physical)
					face_dt = context.cellTimeStep(neighbors.first);
				else
					face_dt = context.cellTimeStep(neighbors.second);
				const double dt_area = face_dt * tess.GetArea(face);
				if(!std::isfinite(dt_area))
				{
					local_fast_ok = false;
					break;
				}

				const Conserved3D& fl = fluxes[face];
				if(!std::isfinite(fl.Erad) || !std::isfinite(fl.Erad_dt) ||
					!std::isfinite(fl.Erad_dt_dt))
				{
					local_fast_ok = false;
					break;
				}
				bool any_rad_nonzero = (fl.Erad != 0.0) ||
					(fl.Erad_dt != 0.0) || (fl.Erad_dt_dt != 0.0);
				for(std::size_t g = 0; g < radiation_group_count; ++g)
				{
					if(!std::isfinite(fl.Eg[g]))
					{
						local_fast_ok = false;
						break;
					}
					if(fl.Eg[g] != 0.0)
						any_rad_nonzero = true;
				}
				if(!local_fast_ok)
					break;
				if(!any_rad_nonzero)
					continue;

				const double d_erad = fl.Erad * dt_area;
				const double d_erad_dt = fl.Erad_dt * dt_area;
				const double d_erad_dt_dt = fl.Erad_dt_dt * dt_area;
				if(!std::isfinite(d_erad) || !std::isfinite(d_erad_dt) ||
					!std::isfinite(d_erad_dt_dt))
				{
					local_fast_ok = false;
					break;
				}
				bool has_pos = d_erad > 0.0;
				bool has_neg = d_erad < 0.0;
				std::array<double, radiation_group_count> d_eg;
				for(std::size_t g = 0; g < radiation_group_count; ++g)
				{
					d_eg[g] = fl.Eg[g] * dt_area;
					if(!std::isfinite(d_eg[g]))
					{
						local_fast_ok = false;
						break;
					}
					if(d_eg[g] > 0.0)
						has_pos = true;
					if(d_eg[g] < 0.0)
						has_neg = true;
				}
				if(!local_fast_ok || (has_pos && has_neg))
				{
					local_fast_ok = false;
					break;
				}
				if(first_owned && first_physical && has_pos)
				{
					if(d_erad > 0.0)
					{
						erad_loss[neighbors.first] = std::nextafter(
							erad_loss[neighbors.first] + d_erad,
							std::numeric_limits<double>::infinity());
						if(!std::isfinite(erad_loss[neighbors.first]))
						{
							local_fast_ok = false;
							break;
						}
					}
					for(std::size_t g = 0; g < radiation_group_count; ++g)
					{
						if(d_eg[g] > 0.0)
						{
							const std::size_t key =
								neighbors.first * radiation_group_count + g;
							group_loss[key] = std::nextafter(
								group_loss[key] + d_eg[g],
								std::numeric_limits<double>::infinity());
							if(!std::isfinite(group_loss[key]))
							{
								local_fast_ok = false;
								break;
							}
						}
					}
					if(!local_fast_ok)
						break;
					has_rad_outflow[neighbors.first] = 1;
				}
				if(second_owned && second_physical && has_neg)
				{
					if(d_erad < 0.0)
					{
						erad_loss[neighbors.second] = std::nextafter(
							erad_loss[neighbors.second] - d_erad,
							std::numeric_limits<double>::infinity());
						if(!std::isfinite(erad_loss[neighbors.second]))
						{
							local_fast_ok = false;
							break;
						}
					}
					for(std::size_t g = 0; g < radiation_group_count; ++g)
					{
						if(d_eg[g] < 0.0)
						{
							const std::size_t key =
								neighbors.second * radiation_group_count + g;
							group_loss[key] = std::nextafter(
								group_loss[key] - d_eg[g],
								std::numeric_limits<double>::infinity());
							if(!std::isfinite(group_loss[key]))
							{
								local_fast_ok = false;
								break;
							}
						}
					}
					if(!local_fast_ok)
						break;
					has_rad_outflow[neighbors.second] = 1;
				}
			}
		}

		std::vector<double> radiation_scale;
		int local_any_rad_limited = 0;
		if(local_fast_ok && norg > 0)
		{
			radiation_scale.assign(norg, 1.0);
			constexpr double radiation_reserve_fraction = 1e-12;
			std::vector<std::size_t> cell_faces;
			auto donor_application_is_safe = [&](std::size_t cell, double scale) -> bool
			{
				double predicted_erad = extensives[cell].Erad;
				std::array<double, radiation_group_count> predicted_groups;
				for(std::size_t g = 0; g < radiation_group_count; ++g)
					predicted_groups[g] = extensives[cell].Eg[g];
				face_vec const& raw_faces = tess.GetCellFaces(cell);
				cell_faces.clear();
				cell_faces.reserve(raw_faces.size());
				for(std::size_t f : raw_faces)
					if(f < nfluxes)
						cell_faces.push_back(f);
				std::sort(cell_faces.begin(), cell_faces.end());
				for(std::size_t f : cell_faces)
				{
					const auto nb = tess.GetFaceNeighbors(f);
					const bool is_first = nb.first == cell;
					const bool is_second = nb.second == cell;
					if(!is_first && !is_second)
						continue;
					const bool fp = !tess.IsPointOutsideBox(nb.first);
					const bool sp = !tess.IsPointOutsideBox(nb.second);
					if((is_first && !fp) || (is_second && !sp))
						continue;
					double fdt = 0.0;
					if(fp && sp)
						fdt = context.hydroFaceTimeStep(nb.first, nb.second);
					else if(fp)
						fdt = context.cellTimeStep(nb.first);
					else
						fdt = context.cellTimeStep(nb.second);
					const double dta = fdt * tess.GetArea(f);
					const double sign = is_first ? -1.0 : 1.0;
					const double de = fluxes[f].Erad * dta * sign;
					bool has_neg = de < 0.0;
					std::array<double, radiation_group_count> dg;
					for(std::size_t g = 0; g < radiation_group_count; ++g)
					{
						dg[g] = fluxes[f].Eg[g] * dta * sign;
						if(dg[g] < 0.0)
							has_neg = true;
					}
					if(!has_neg)
						continue;
					predicted_erad += de * scale;
					for(std::size_t g = 0; g < radiation_group_count; ++g)
						predicted_groups[g] += dg[g] * scale;
				}
				if(predicted_erad < 0.0 || !std::isfinite(predicted_erad))
					return false;
				for(std::size_t g = 0; g < radiation_group_count; ++g)
					if(predicted_groups[g] < 0.0 || !std::isfinite(predicted_groups[g]))
						return false;
				return true;
			};

			for(std::size_t i = 0; i < norg; ++i)
			{
				if(has_rad_outflow[i] == 0)
					continue;
				bool need_replay_check = false;
				const double safe_erad = std::nextafter(
					extensives[i].Erad * (1.0 - radiation_reserve_fraction), 0.0);
				if(erad_loss[i] > safe_erad)
				{
					const double ratio = safe_erad > 0.0 ? safe_erad / erad_loss[i] : 0.0;
					radiation_scale[i] = ratio > 0.0 ?
						std::nextafter(std::min(1.0, ratio), 0.0) : 0.0;
					need_replay_check = true;
				}
				else if(erad_loss[i] > 0.99 * extensives[i].Erad)
					need_replay_check = true;
				for(std::size_t g = 0; g < radiation_group_count; ++g)
				{
					const std::size_t key = i * radiation_group_count + g;
					const double safe_group = std::nextafter(
						extensives[i].Eg[g] * (1.0 - radiation_reserve_fraction), 0.0);
					if(group_loss[key] > safe_group)
					{
						const double ratio =
							safe_group > 0.0 ? safe_group / group_loss[key] : 0.0;
						const double group_scale = ratio > 0.0 ?
							std::nextafter(std::min(1.0, ratio), 0.0) : 0.0;
						radiation_scale[i] =
							std::min(radiation_scale[i], group_scale);
						need_replay_check = true;
					}
					else if(group_loss[key] > 0.99 * extensives[i].Eg[g])
						need_replay_check = true;
				}
				if(need_replay_check && !donor_application_is_safe(i, radiation_scale[i]))
				{
					radiation_scale[i] = std::nextafter(radiation_scale[i], 0.0);
					if(!donor_application_is_safe(i, radiation_scale[i]))
						radiation_scale[i] = 0.0;
					if(!donor_application_is_safe(i, radiation_scale[i]))
					{
						local_fast_ok = false;
						break;
					}
				}
				if(radiation_scale[i] < 1.0)
					local_any_rad_limited = 1;
			}
		}

		int fast_flags[2] = {local_fast_ok ? 0 : 1, local_any_rad_limited};
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, fast_flags, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
		if(fast_flags[0] == 0)
		{
			const bool any_rad_limited = fast_flags[1] != 0;
			std::vector<double>().swap(erad_loss);
			std::vector<double>().swap(group_loss);
			std::vector<std::uint8_t>().swap(has_rad_outflow);
#ifdef RICH_MPI
			std::vector<std::uint8_t>().swap(has_owner);
			if(any_rad_limited)
			{
				const std::vector<std::vector<double> > incoming_scales =
					MPI_exchange_data_indexed(fast_dup_procs, radiation_scale, fast_dup_all);
				radiation_scale.resize(point_count, 1.0);
				for(std::size_t p = 0;
					p < incoming_scales.size() && p < fast_ghost_indices.size(); ++p)
				{
					const std::size_t cnt =
						std::min(incoming_scales[p].size(), fast_ghost_indices[p].size());
					for(std::size_t j = 0; j < cnt; ++j)
						radiation_scale[fast_ghost_indices[p][j]] = incoming_scales[p][j];
				}
			}
			else
				std::vector<double>().swap(radiation_scale);
#else
			if(any_rad_limited)
				radiation_scale.resize(point_count, 1.0);
			else
				std::vector<double>().swap(radiation_scale);
#endif

			arrays_.reset();
			oldEk_.resize(norg);
			oldEtherm_.resize(norg);
			oldE_.resize(norg);
			for(std::size_t i = 0; i < norg; ++i)
			{
				const Conserved3D& ext = extensives[i];
				oldEk_[i] = 0.5 * (ext.momentum.x * ext.momentum.x +
					ext.momentum.y * ext.momentum.y +
					ext.momentum.z * ext.momentum.z) / ext.mass;
				oldEtherm_[i] = ext.internal_energy;
				oldE_[i] = ext.energy;
			}

			std::vector<std::uint8_t> touched(norg, 0);
			double delta[extensive::fields];
			for(std::size_t face = 0; face < nfluxes; ++face)
			{
				const auto neighbors = tess.GetFaceNeighbors(face);
				const bool first_owned = neighbors.first < norg;
				const bool second_owned = neighbors.second < norg;
				if(!first_owned && !second_owned)
					continue;
				const bool first_physical = !tess.IsPointOutsideBox(neighbors.first);
				const bool second_physical = !tess.IsPointOutsideBox(neighbors.second);
				if(!first_physical && !second_physical)
					continue;
				double face_dt = 0.0;
				if(first_physical && second_physical)
					face_dt = context.hydroFaceTimeStep(neighbors.first, neighbors.second);
				else if(first_physical)
					face_dt = context.cellTimeStep(neighbors.first);
				else
					face_dt = context.cellTimeStep(neighbors.second);
				const double dt_area = face_dt * tess.GetArea(face);
				ToFields(fluxes[face], delta);
				for(std::size_t k = 0; k < extensive::fields; ++k)
					delta[k] *= dt_area;
				delta[extensive::InternalEnergy] = 0.0;

				if(any_rad_limited)
				{
					bool pos_rad = delta[extensive::Erad] > 0.0;
					bool neg_rad = delta[extensive::Erad] < 0.0;
					for(std::size_t g = 0; g < radiation_group_count; ++g)
					{
						if(delta[extensive::FirstGroup + g] > 0.0)
							pos_rad = true;
						if(delta[extensive::FirstGroup + g] < 0.0)
							neg_rad = true;
					}
					double face_scale = 1.0;
					if(pos_rad)
						face_scale = first_physical ? radiation_scale[neighbors.first] : 1.0;
					else if(neg_rad)
						face_scale = second_physical ? radiation_scale[neighbors.second] : 1.0;
					if(face_scale < 1.0)
					{
						delta[extensive::Erad] *= face_scale;
						delta[extensive::EradDt] *= face_scale;
						delta[extensive::EradDtDt] *= face_scale;
						for(std::size_t g = 0; g < radiation_group_count; ++g)
							delta[extensive::FirstGroup + g] *= face_scale;
					}
				}

				if(first_owned)
				{
					if(first_physical)
						ApplyFaceToConserved(extensives[neighbors.first], delta,
							cells[neighbors.first].velocity, true);
					touched[neighbors.first] = 1;
				}
				if(second_owned)
				{
					if(second_physical)
						ApplyFaceToConserved(extensives[neighbors.second], delta,
							cells[neighbors.second].velocity, false);
					touched[neighbors.second] = 1;
				}
			}

			constexpr std::uint64_t no_invalid_id =
				std::numeric_limits<std::uint64_t>::max();
			struct FastInvalidInfo
			{
				std::uint64_t cell_id = no_invalid_id;
				std::uint64_t component_mask = 0;
				std::uint64_t group = no_invalid_id;
				std::uint64_t mass_cell_id = no_invalid_id;
				std::size_t mass_index = std::numeric_limits<std::size_t>::max();
			};
			auto scan_invalid = [&]() -> FastInvalidInfo
			{
				FastInvalidInfo info;
				for(std::size_t i = 0; i < norg; ++i)
				{
					if(touched[i] == 0)
						continue;
					const std::uint64_t cmask =
						IndividualHydroInvalidComponentMask(extensives[i]);
					if(cmask == 0)
						continue;
					std::uint64_t cell_group = no_invalid_id;
					if((cmask & 8) != 0)
					{
						for(std::size_t g = 0; g < radiation_group_count; ++g)
							if(!std::isfinite(extensives[i].Eg[g]) ||
								extensives[i].Eg[g] < 0.0)
							{
								cell_group = std::min(cell_group,
									static_cast<std::uint64_t>(g));
							}
					}
					const std::uint64_t cid =
						static_cast<std::uint64_t>(cells[i].ID);
					if((cmask & 16) != 0 && cid < info.mass_cell_id)
					{
						info.mass_cell_id = cid;
						info.mass_index = i;
					}
					if(cid < info.cell_id)
					{
						info.cell_id = cid;
						info.component_mask = cmask;
						info.group = cell_group;
					}
					else if(cid == info.cell_id)
					{
						info.component_mask |= cmask;
						info.group = std::min(info.group, cell_group);
					}
				}
				return info;
			};

			const FastInvalidInfo before_info = scan_invalid();
			FastInvalidInfo after_info;
			if(before_info.cell_id == no_invalid_id)
			{
				// Stage 2: exact ITS 0.95-1.05 dual-energy synchronization
				for(std::size_t i = 0; i < norg; ++i)
				{
					if(touched[i] == 0)
						continue;
					Conserved3D& ext = extensives[i];
					const double dEtherm = ext.internal_energy - oldEtherm_[i];
					const double Eknew = 0.5 * (ext.momentum.x * ext.momentum.x +
						ext.momentum.y * ext.momentum.y +
						ext.momentum.z * ext.momentum.z) / ext.mass;
					const double dEk = Eknew - oldEk_[i];
					const double dE = ext.energy - oldE_[i];
					if(dEtherm * (dE - dEk) > 0.0 &&
						std::abs(dEtherm) > 0.95 * std::abs(dE - dEk) &&
						std::abs(dEtherm) < 1.05 * std::abs(dE - dEk))
					{
						const double synchronized_internal_energy = ext.energy - Eknew;
						if(synchronized_internal_energy > 0.0 &&
							std::isfinite(synchronized_internal_energy))
						{
							ext.internal_energy = synchronized_internal_energy;
						}
					}
				}
				after_info = scan_invalid();
			}

			std::uint64_t global_invalid_ids[2] = {
				before_info.cell_id, after_info.cell_id};
#ifdef RICH_MPI
			MPI_Allreduce(MPI_IN_PLACE, global_invalid_ids, 2, MPI_UINT64_T,
				MPI_MIN, MPI_COMM_WORLD);
#endif
			if(global_invalid_ids[0] != no_invalid_id ||
				global_invalid_ids[1] != no_invalid_id)
			{
				const bool is_before = global_invalid_ids[0] != no_invalid_id;
				const char* phase = is_before ?
					"before_dual_energy_synchronization" :
					"after_dual_energy_synchronization";
				const FastInvalidInfo& local_info = is_before ? before_info : after_info;
				const std::uint64_t invalid_cell_id =
					is_before ? global_invalid_ids[0] : global_invalid_ids[1];
				std::uint64_t invalid_component_mask =
					local_info.cell_id == invalid_cell_id ? local_info.component_mask : 0;
				std::uint64_t invalid_group =
					local_info.cell_id == invalid_cell_id ? local_info.group : no_invalid_id;
				std::uint64_t invalid_mass_cell_id = local_info.mass_cell_id;
#ifdef RICH_MPI
				MPI_Allreduce(MPI_IN_PLACE, &invalid_component_mask, 1, MPI_UINT64_T,
					MPI_BOR, MPI_COMM_WORLD);
				MPI_Allreduce(MPI_IN_PLACE, &invalid_group, 1, MPI_UINT64_T,
					MPI_MIN, MPI_COMM_WORLD);
				MPI_Allreduce(MPI_IN_PLACE, &invalid_mass_cell_id, 1, MPI_UINT64_T,
					MPI_MIN, MPI_COMM_WORLD);
#endif
				if(local_info.mass_cell_id == invalid_mass_cell_id &&
					local_info.mass_index < norg)
				{
					const std::size_t bad_idx = local_info.mass_index;
					std::vector<std::size_t> diag_ids(norg);
					for(std::size_t i = 0; i < norg; ++i)
						diag_ids[i] = cells[i].ID;
					std::vector<PendingIndividualHydroDelta> diag_deltas;
					for(std::size_t face = 0; face < nfluxes; ++face)
					{
						const auto nb = tess.GetFaceNeighbors(face);
						const bool is_first = nb.first == bad_idx;
						const bool is_second = nb.second == bad_idx;
						if(!is_first && !is_second)
							continue;
						const bool fp = !tess.IsPointOutsideBox(nb.first);
						const bool sp = !tess.IsPointOutsideBox(nb.second);
						if(!fp && !sp)
							continue;
						double fdt = 0.0;
						if(fp && sp)
							fdt = context.hydroFaceTimeStep(nb.first, nb.second);
						else if(fp)
							fdt = context.cellTimeStep(nb.first);
						else
							fdt = context.cellTimeStep(nb.second);
						Conserved3D fdelta = fluxes[face] * (fdt * tess.GetArea(face));
						fdelta.internal_energy = 0.0;
						if(any_rad_limited)
						{
							bool pr = fdelta.Erad > 0.0;
							bool nr = fdelta.Erad < 0.0;
							for(std::size_t g = 0; g < radiation_group_count; ++g)
							{
								if(fdelta.Eg[g] > 0.0) pr = true;
								if(fdelta.Eg[g] < 0.0) nr = true;
							}
							double fscale = 1.0;
							if(pr)
								fscale = fp ? radiation_scale[nb.first] : 1.0;
							else if(nr)
								fscale = sp ? radiation_scale[nb.second] : 1.0;
							if(fscale < 1.0)
							{
								fdelta.Erad *= fscale;
								fdelta.Erad_dt *= fscale;
								fdelta.Erad_dt_dt *= fscale;
								for(std::size_t g = 0; g < radiation_group_count; ++g)
									fdelta.Eg[g] *= fscale;
							}
						}
						const double sign = is_first ? -1.0 : 1.0;
						const std::size_t other = is_first ? nb.second : nb.first;
						const bool other_physical = is_first ? sp : fp;
						PendingIndividualHydroDelta pending;
						pending.cell_index = bad_idx;
						pending.delta = fdelta * sign;
						pending.delta.internal_energy = sign * (fdelta.energy -
							ScalarProd(cells[bad_idx].velocity, fdelta.momentum) +
							0.5 * ScalarProd(cells[bad_idx].velocity, cells[bad_idx].velocity) *
								fdelta.mass);
						if(other_physical)
						{
							pending.counterpart_cell_id = cells[other].ID;
							pending.counterpart_owner = fast_rank;
						}
						diag_deltas.push_back(pending);
					}
					report_applied_individual_hydro_deltas(diag_deltas,
						diag_deltas.size(), fluxes, tess, context, cells, extensives,
						diag_ids, edge_velocities, point_velocities, interp_values,
						bad_idx, phase, fast_rank);
				}
				if(invalid_mass_cell_id != invalid_cell_id)
				{
					for(std::size_t i = 0; i < norg; ++i)
					{
						if(touched[i] == 0 ||
							static_cast<std::uint64_t>(cells[i].ID) != invalid_cell_id)
							continue;
						const std::string record_id = std::to_string(fast_rank) + ":" +
							std::to_string(context.event_tick) + ":" +
							std::to_string(invalid_cell_id);
						std::ostringstream record;
						record << std::setprecision(17) << "INDIVIDUAL_HYDRO_INVALID_STATE"
							<< " record_id=" << record_id << " phase=" << phase
							<< " component_mask=" << invalid_component_mask
							<< " state=" << extensives[i] << '\n';
						PersistIndividualHydroDiagnosticRecord(record_id, record.str());
						break;
					}
				}
#ifdef RICH_MPI
				MPI_Barrier(MPI_COMM_WORLD);
#endif
				const std::string group_detail = invalid_group != no_invalid_id ?
					" group " + std::to_string(invalid_group) : "";
				throw std::runtime_error(
					"Individual hydro update produced an invalid "
					"state " + std::string(phase) + " for cell ID " +
					std::to_string(invalid_cell_id) + group_detail +
					" component mask " +
					std::to_string(invalid_component_mask));
			}

			if(mass_transfer_tracker_ != nullptr && mass_transfer_tracker_->isEnabled())
			{
				std::vector<std::pair<std::uint64_t, double>> mt_pre_masses;
				mt_pre_masses.reserve(norg);
				for(std::size_t i = 0; i < norg; ++i)
					mt_pre_masses.emplace_back(static_cast<std::uint64_t>(cells[i].ID), (*canonical_extensives)[i].mass);

				std::vector<int> mt_pt_owner(point_count, -1);
				for(std::size_t i = 0; i < norg && i < point_count; ++i)
					mt_pt_owner[i] = fast_rank;
#ifdef RICH_MPI
				for(std::size_t p = 0; p < fast_dup_procs.size() && p < fast_ghost_indices.size(); ++p)
					for(std::size_t g : fast_ghost_indices[p])
						if(g < point_count)
							mt_pt_owner[g] = fast_dup_procs[p];
#endif
				std::vector<MassTransferEntry> mt_transfers;
				mt_transfers.reserve(nfluxes);
				for(std::size_t face = 0; face < nfluxes; ++face)
				{
					auto const nb = tess.GetFaceNeighbors(face);
					bool const f_owned = nb.first < norg;
					bool const s_owned = nb.second < norg;
					if(!f_owned && !s_owned)
						continue;
					bool const f_phys = !tess.IsPointOutsideBox(nb.first);
					bool const s_phys = !tess.IsPointOutsideBox(nb.second);
					if(!f_phys && !s_phys)
						continue;
					double f_dt = 0.0;
					if(f_phys && s_phys)
						f_dt = context.hydroFaceTimeStep(nb.first, nb.second);
					else if(f_phys)
						f_dt = context.cellTimeStep(nb.first);
					else
						f_dt = context.cellTimeStep(nb.second);
					double const dm_raw = fluxes[face].mass * (f_dt * tess.GetArea(face));
					if(dm_raw == 0.0 || !std::isfinite(dm_raw))
						continue;

					if(f_phys && s_phys)
					{
						if(dm_raw > 0.0 && f_owned)
						{
							MassTransferEntry e;
							e.donor_cell_id = static_cast<std::uint64_t>(cells[nb.first].ID);
							e.receiver_cell_id = static_cast<std::uint64_t>(cells[nb.second].ID);
							e.mass = dm_raw;
							e.donor_owner_rank = fast_rank;
							e.receiver_owner_rank = (nb.second < point_count && mt_pt_owner[nb.second] >= 0)
								? mt_pt_owner[nb.second] : fast_rank;
							e.kind = static_cast<std::uint8_t>(MassTransferKind::InteriorFace);
							e.face_centroid = tess.FaceCM(face);
							mt_transfers.push_back(e);
						}
						else if(dm_raw < 0.0 && s_owned)
						{
							MassTransferEntry e;
							e.donor_cell_id = static_cast<std::uint64_t>(cells[nb.second].ID);
							e.receiver_cell_id = static_cast<std::uint64_t>(cells[nb.first].ID);
							e.mass = -dm_raw;
							e.donor_owner_rank = fast_rank;
							e.receiver_owner_rank = (nb.first < point_count && mt_pt_owner[nb.first] >= 0)
								? mt_pt_owner[nb.first] : fast_rank;
							e.kind = static_cast<std::uint8_t>(MassTransferKind::InteriorFace);
							e.face_centroid = tess.FaceCM(face);
							mt_transfers.push_back(e);
						}
					}
					else if(f_phys && !s_phys && f_owned)
					{
						Vector3D const outward = tess.GetMeshPoint(nb.second) - tess.GetMeshPoint(nb.first);
						MassTransferEntry e;
						e.boundary_tag = MassTransferTracker::ComputeBoundaryTag(outward);
						e.face_centroid = tess.FaceCM(face);
						if(dm_raw > 0.0)
						{
							e.donor_cell_id = static_cast<std::uint64_t>(cells[nb.first].ID);
							e.receiver_cell_id = MassTransferTracker::kBoundaryCellId;
							e.mass = dm_raw;
							e.donor_owner_rank = fast_rank;
							e.receiver_owner_rank = -1;
							e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryOutflow);
						}
						else
						{
							e.donor_cell_id = MassTransferTracker::kBoundaryCellId;
							e.receiver_cell_id = static_cast<std::uint64_t>(cells[nb.first].ID);
							e.mass = -dm_raw;
							e.donor_owner_rank = -1;
							e.receiver_owner_rank = fast_rank;
							e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryInflow);
						}
						mt_transfers.push_back(e);
					}
					else if(s_phys && !f_phys && s_owned)
					{
						Vector3D const outward = tess.GetMeshPoint(nb.first) - tess.GetMeshPoint(nb.second);
						MassTransferEntry e;
						e.boundary_tag = MassTransferTracker::ComputeBoundaryTag(outward);
						e.face_centroid = tess.FaceCM(face);
						if(dm_raw < 0.0)
						{
							e.donor_cell_id = static_cast<std::uint64_t>(cells[nb.second].ID);
							e.receiver_cell_id = MassTransferTracker::kBoundaryCellId;
							e.mass = -dm_raw;
							e.donor_owner_rank = fast_rank;
							e.receiver_owner_rank = -1;
							e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryOutflow);
						}
						else
						{
							e.donor_cell_id = MassTransferTracker::kBoundaryCellId;
							e.receiver_cell_id = static_cast<std::uint64_t>(cells[nb.second].ID);
							e.mass = dm_raw;
							e.donor_owner_rank = -1;
							e.receiver_owner_rank = fast_rank;
							e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryInflow);
						}
						mt_transfers.push_back(e);
					}
				}
				double const mt_dt = std::max(0.0, context.event_time - context.previous_event_time);
				mass_transfer_tracker_->recordHydroSubstep(
					time, mt_dt, 1.0, std::move(mt_pre_masses), std::move(mt_transfers));
			}

			std::size_t write_count = 0;
			for(std::size_t i = 0; i < norg; ++i)
				if(touched[i] != 0)
					++write_count;
			LastCanonicalWrites_.resize(write_count);
			std::size_t write_pos = 0;
			for(std::size_t i = 0; i < norg; ++i)
			{
				if(touched[i] == 0)
					continue;
				Conserved3D& Canonical = (*canonical_extensives)[i];
				LastCanonicalWrites_[write_pos++] = {i, Canonical.mass,
					Canonical.energy, Canonical.internal_energy};
				Canonical = extensives[i];
			}
			LastCanonicalWritesComplete_ = true;
			extensives.resize(norg);
			return;
		}
	}

	IndividualUpdateScratch& scratch = SharedIndividualUpdateScratch();
	constexpr std::size_t NoWorkIndex = std::numeric_limits<std::size_t>::max();
	std::atomic<int> radiation_scale_modified{0};
	struct ScratchCleanupGuard
	{
		IndividualUpdateScratch& s;
		std::atomic<int>& rad_modified;
		~ScratchCleanupGuard()
		{
			for(auto const& mapping : s.canonical_work_indices)
			{
				if(mapping.second < s.CanonicalToWork.size())
					s.CanonicalToWork[mapping.second] = NoWorkIndex;
				if(mapping.first < s.WorkToCanonical.size())
					s.WorkToCanonical[mapping.first] = NoWorkIndex;
			}
			for(std::size_t const cell : s.TouchedIndices)
				if(cell < s.cell_to_touched_slot.size())
					s.cell_to_touched_slot[cell] = NoWorkIndex;
			if(rad_modified.load(std::memory_order_relaxed) != 0)
			{
				for(std::size_t const cell : s.TouchedIndices)
					if(cell < s.radiation_scale.size())
						s.radiation_scale[cell] = 1.0;
			}
			if(s.CanonicalToWork.capacity() > 262144)
				std::vector<std::size_t>().swap(s.CanonicalToWork);
			if(s.WorkToCanonical.capacity() > 262144)
				std::vector<std::size_t>().swap(s.WorkToCanonical);
			if(s.cell_to_touched_slot.capacity() > 262144)
				std::vector<std::size_t>().swap(s.cell_to_touched_slot);
			if(s.radiation_scale.capacity() > 262144)
				std::vector<double>().swap(s.radiation_scale);
#ifdef RICH_MPI
			for(std::size_t const r : s.touched_outgoing_ranks)
			{
				if(r < s.outgoing.size())
				{
					s.outgoing[r].clear();
					if(s.outgoing[r].capacity() > 16384)
						std::vector<IndividualHydroDelta>().swap(s.outgoing[r]);
				}
			}
			s.touched_outgoing_ranks.clear();
			SoftCapScratchVector(s.point_owner, 262144);
			SoftCapScratchVector(s.sorted_peers, 65536);
#endif
			SoftCapScratchVector(s.local_deltas, 65536);
			SoftCapScratchVector(s.canonical_work_indices, 131072);
			SoftCapScratchVector(s.active_face_flags, 524288);
			SoftCapScratchVector(s.active_faces, 262144);
			SoftCapScratchVector(s.active_face_deltas, 65536);
			SoftCapScratchVector(s.work_cell_ids, 262144);
			SoftCapScratchVector(s.TouchedIndices, 262144);
			SoftCapScratchVector(s.touched_delta_counts, 262144);
			SoftCapScratchVector(s.delta_offsets, 262144);
			SoftCapScratchVector(s.delta_indices, 262144);
			SoftCapScratchVector(s.delta_cursor, 262144);
			SoftCapScratchVector(s.erad_loss, 262144);
			SoftCapScratchVector(s.group_loss, 262144);
			SoftCapScratchVector(s.slot_has_outflow, 262144);
			SoftCapScratchVector(s.serial_old_ek, 131072);
			SoftCapScratchVector(s.serial_old_etherm, 131072);
			SoftCapScratchVector(s.serial_old_e, 131072);
			SoftCapScratchVector(s.serial_invalid_mask, 131072);
			SoftCapScratchVector(s.write_targets, 131072);
		}
	};
	ScratchCleanupGuard scratch_guard{scratch, radiation_scale_modified};

	std::vector<PendingIndividualHydroDelta>& local_deltas = scratch.local_deltas;
	local_deltas.clear();
	std::unordered_map<std::size_t, std::size_t> owned_index_by_id;
	unsigned local_mapping_issues = 0;
    // All-active identity: every canonical cell is a target at its own index, so the persistent
    // canonical index answers every lookup the per-event target map would, and no cell is appended.
    bool const Identity = AllActiveIdentity_;
    bool const UseDirectCanonicalMap = !Identity && canonical_cells != nullptr;
    std::vector<std::pair<std::size_t, std::size_t> >& canonical_work_indices =
        scratch.canonical_work_indices;
    canonical_work_indices.clear();
    std::unordered_map<std::size_t, std::size_t> const* canonical_index_by_id = nullptr;
    std::vector<std::size_t>& CanonicalToWork = scratch.CanonicalToWork;
    std::vector<std::size_t>& WorkToCanonical = scratch.WorkToCanonical;

    if(UseDirectCanonicalMap)
    {
        CanonicalIdIndex& CanonicalIds = SharedCanonicalIdIndex();
        CanonicalIds.Refresh(*canonical_cells, canonical_count);
        canonical_index_by_id = &CanonicalIds.Map();
        bool const CanonicalUnique = CanonicalIds.Unique();
        if(!CanonicalUnique)
            local_mapping_issues |= 256u;
        if(CanonicalToWork.size() < canonical_count)
            CanonicalToWork.resize(canonical_count, NoWorkIndex);
        if(WorkToCanonical.size() < extensives.size())
            WorkToCanonical.resize(extensives.size(), NoWorkIndex);
        canonical_work_indices.reserve(norg);
        Tessellation3D::AllPointsMap const& AllPointsMapRef = tess.GetIndicesInAllPoints();
        auto MapIt = AllPointsMapRef.begin();
        auto const MapEnd = AllPointsMapRef.end();
        for(std::size_t i = 0; i < norg; ++i)
        {
            while(MapIt != MapEnd && MapIt->first < i)
                ++MapIt;
            std::size_t CanonicalIndex = NoWorkIndex;
            if(CanonicalUnique && MapIt != MapEnd && MapIt->first == i &&
               MapIt->second < canonical_count &&
               (*canonical_cells)[MapIt->second].ID == cells[i].ID)
                CanonicalIndex = MapIt->second;
            else
            {
                auto const Found = canonical_index_by_id->find(cells[i].ID);
                if(Found != canonical_index_by_id->end())
                    CanonicalIndex = Found->second;
            }
            if(CanonicalIndex == NoWorkIndex)
            {
                local_mapping_issues |= 512u;
                if(!owned_index_by_id.emplace(cells[i].ID, i).second)
                    local_mapping_issues |= 128u;
            }
            else if(CanonicalToWork[CanonicalIndex] != NoWorkIndex)
                local_mapping_issues |= 128u;
            else
            {
                canonical_work_indices.emplace_back(i, CanonicalIndex);
                CanonicalToWork[CanonicalIndex] = i;
                WorkToCanonical[i] = CanonicalIndex;
            }
        }
    }
    else
    {
    if(!Identity) {
	owned_index_by_id.reserve(norg);
	for(std::size_t i = 0; i < norg; ++i)
		if(!owned_index_by_id.emplace(cells[i].ID, i).second)
			local_mapping_issues |= 128u;
    }
    else {
        bool IdentityTargets = canonical_cells != nullptr && canonical_count == norg;
        for(std::size_t Index = 0; IdentityTargets && Index < norg; ++Index)
            IdentityTargets = cells[Index].ID == (*canonical_cells)[Index].ID;
        if(!IdentityTargets)
            local_mapping_issues |= 1024u;
    }

	// A partial target set need not contain an inactive owned recipient of a
	// remote face flux.  Append such canonical extents to this transaction so
	// conservation and the radiation positivity limiter remain cell-local,
	// while the passive primitive stays untouched.  A recipient is appended
	// when its first delta arrives.  Every other canonical cell is checked in
	// place below; appending it too (every owned cell, each event) only gave
	// it the same validation and a donor scale of exactly 1.  Its stable-ID
	// lookup is kept across events and rehashed only when the IDs change.
	if(canonical_cells != nullptr)
	{
		CanonicalIdIndex& CanonicalIds = SharedCanonicalIdIndex();
		CanonicalIds.Refresh(*canonical_cells, canonical_count);
		canonical_index_by_id = &CanonicalIds.Map();
		if(!CanonicalIds.Unique())
			local_mapping_issues |= 256u;
        if(Identity) {
            // The targets are the canonical cells, so repeated canonical IDs are repeated target IDs.
            if(!CanonicalIds.Unique())
                local_mapping_issues |= 128u;
            canonical_work_indices.reserve(norg);
            for(std::size_t Index = 0; Index < norg && Index < canonical_count; ++Index)
                canonical_work_indices.emplace_back(Index, Index);
        }
        else {
		canonical_work_indices.reserve(owned_index_by_id.size());
		for(auto const& entry : owned_index_by_id)
		{
			auto const canonical = canonical_index_by_id->find(entry.first);
			if(canonical == canonical_index_by_id->end())
			{
				local_mapping_issues |= 512u;
				continue;
			}
			canonical_work_indices.emplace_back(entry.second,
				canonical->second);
		}
        }
	}
    }
    // Work index of an owned (or appended) cell by stable ID, or NoWorkIndex.
    auto const FindOwned = [&](std::size_t CellId) -> std::size_t {
        if(Identity) {
            if(canonical_index_by_id == nullptr)
                return NoWorkIndex;
            auto const Found = canonical_index_by_id->find(CellId);
            return Found == canonical_index_by_id->end() ? NoWorkIndex : Found->second;
        }
        if(UseDirectCanonicalMap) {
            auto const Found = canonical_index_by_id->find(CellId);
            return Found == canonical_index_by_id->end() ? NoWorkIndex : CanonicalToWork[Found->second];
        }
        auto const Found = owned_index_by_id.find(CellId);
        return Found == owned_index_by_id.end() ? NoWorkIndex : Found->second;
    };

	// A canonical cell that is not in the transaction; its radiation donor
	// scale is exactly 1 (no outflow, validated state).
	auto const IsPassiveCanonicalId = [&](std::size_t CellId)
	{
		if(UseDirectCanonicalMap) {
			auto const Found = canonical_index_by_id->find(CellId);
			return Found != canonical_index_by_id->end() &&
				CanonicalToWork[Found->second] == NoWorkIndex;
		}
		return FindOwned(CellId) == NoWorkIndex &&
			canonical_index_by_id != nullptr && canonical_index_by_id->count(CellId) != 0;
	};
#ifndef RICH_MPI
	if(local_mapping_issues != 0)
		throw std::runtime_error(
			"Individual hydro stable cell IDs are not unique");
#endif

	const bool serial_update = ExtensiveUpdateRunsSerial();
	const std::size_t nfluxes = fluxes.size();
	auto const& all_face_neighbors = tess.GetAllFaceNeighbors();
	bool const use_bulk_face_neighbors = all_face_neighbors.size() >= nfluxes;
	auto const get_face_neighbors = [&](std::size_t face)
	{
		return use_bulk_face_neighbors ? all_face_neighbors[face] : tess.GetFaceNeighbors(face);
	};
	std::vector<std::size_t>& active_faces = scratch.active_faces;
	active_faces.clear();

	int rank = 0;
#ifdef RICH_MPI
	int rank_count = 1;
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &rank_count);

	const std::size_t point_count = tess.getMeshPoints().size();
	std::vector<int>& point_owner = scratch.point_owner;
	point_owner.assign(point_count, -1);
	Tessellation3D::AllPointsMap const& local_to_global =
		tess.GetIndicesInAllPoints();
	if(local_to_global.size() < norg)
		local_mapping_issues |= 1u;
	for(auto const& mapping : local_to_global)
	{
		if(mapping.first >= point_owner.size())
		{
			local_mapping_issues |= 2u;
			continue;
		}
		point_owner[mapping.first] = rank;
	}
	const std::vector<int> duplicated_procs = tess.GetDuplicatedProcs();
	const std::vector<std::vector<std::size_t> >& ghost_indices = tess.GetGhostIndeces();
	if(duplicated_procs.size() != ghost_indices.size())
		local_mapping_issues |= 4u;
    // Duplicated-point peer exchange requires each peer to appear once and differ from rank.
    unsigned LocalPeersInvalid = 0u;
    {
        std::vector<int>& SortedPeers = scratch.sorted_peers;
        SortedPeers.assign(duplicated_procs.begin(), duplicated_procs.end());
        std::sort(SortedPeers.begin(), SortedPeers.end());
        if(std::adjacent_find(SortedPeers.begin(), SortedPeers.end()) != SortedPeers.end() ||
            std::binary_search(SortedPeers.begin(), SortedPeers.end(), rank))
        {
            if(Identity)
                local_mapping_issues |= 2048u;
            else
                LocalPeersInvalid = 1u;
        }
    }
	for(std::size_t i = 0; i < duplicated_procs.size() && i < ghost_indices.size(); ++i)
	{
		if(duplicated_procs[i] < 0 || duplicated_procs[i] >= rank_count)
			local_mapping_issues |= 8u;
		for(std::size_t ghost : ghost_indices[i])
		{
			if(ghost >= point_owner.size())
			{
				local_mapping_issues |= 16u;
				continue;
			}
			// SyncPartialBuildData uses the same last-peer-wins order for
			// duplicate mesh slots after many-rank rebuilds.
			point_owner[ghost] = duplicated_procs[i];
		}
	}
	// Fused single pass over all_face_neighbors: validates MPI endpoint ownership
	// and collects active faces owned by this rank in exact ascending face order.
	if(serial_update)
	{
		unsigned face_mapping_bits = 0;
		for(std::size_t face = 0; face < nfluxes; ++face)
		{
			const auto neighbors = get_face_neighbors(face);
			const bool first_active = context.isActive(neighbors.first);
			const bool second_active = context.isActive(neighbors.second);
			if(!first_active && !second_active)
				continue;
			const bool first_owned = neighbors.first < norg;
			const bool second_owned = neighbors.second < norg;
			if(!first_owned && !second_owned)
				continue;
			unsigned local_bits = 0;
			bool endpoint_physical[2] = {false, false};
			const std::size_t endpoints[2] = {neighbors.first, neighbors.second};
			for(int ep = 0; ep < 2; ++ep)
			{
				const std::size_t endpoint = endpoints[ep];
				if(endpoint >= point_owner.size())
				{
					local_bits |= 32u;
					continue;
				}
				// Box-boundary generator points deliberately have neither a hydro
				// state nor an MPI owner.  They cannot receive a physical update.
				if(tess.IsPointOutsideBox(endpoint))
					continue;
				if(endpoint >= cells.size() ||
					endpoint >= context.active_mask.size() ||
					endpoint >= context.cell_time_steps.size())
				{
					local_bits |= 32u;
					continue;
				}
				if(point_owner[endpoint] < 0)
					local_bits |= 64u;
				endpoint_physical[ep] = true;
			}
			if(local_bits != 0)
			{
				face_mapping_bits |= local_bits;
				continue;
			}
			const bool first_physical = endpoint_physical[0];
			const bool second_physical = endpoint_physical[1];
			if(!first_physical && !second_physical)
				continue;
			if(first_physical && second_physical && first_owned != second_owned)
			{
				const int first_rank = point_owner[neighbors.first];
				const int second_rank = point_owner[neighbors.second];
				// A lone active endpoint owns its face.  This guarantees that a rank
				// with no locally active cells need not build a passive target cell.
				// Active-active faces use the stable endpoint key as the tie-breaker.
				const bool first_is_owner = first_active != second_active ? first_active :
					(cells[neighbors.first].ID < cells[neighbors.second].ID ||
					 (cells[neighbors.first].ID == cells[neighbors.second].ID && first_rank < second_rank));
				const int face_owner = first_is_owner ? first_rank : second_rank;
				if(face_owner != rank)
					continue;
			}
			active_faces.push_back(face);
		}
		local_mapping_issues |= face_mapping_bits;
	}
	else
	{
		std::vector<std::uint8_t>& active_face_flags = scratch.active_face_flags;
		active_face_flags.assign(nfluxes, 0);
		std::atomic<unsigned> face_mapping_issues{0};
		VOLT::HostParallelFor("rich.hydro.update", nfluxes, [&](std::size_t face)
		{
			const auto neighbors = get_face_neighbors(face);
			const bool first_active = context.isActive(neighbors.first);
			const bool second_active = context.isActive(neighbors.second);
			if(!first_active && !second_active)
				return;
			const bool first_owned = neighbors.first < norg;
			const bool second_owned = neighbors.second < norg;
			if(!first_owned && !second_owned)
				return;
			unsigned local_bits = 0;
			bool endpoint_physical[2] = {false, false};
			const std::size_t endpoints[2] = {neighbors.first, neighbors.second};
			for(int ep = 0; ep < 2; ++ep)
			{
				const std::size_t endpoint = endpoints[ep];
				if(endpoint >= point_owner.size())
				{
					local_bits |= 32u;
					continue;
				}
				if(tess.IsPointOutsideBox(endpoint))
					continue;
				if(endpoint >= cells.size() ||
					endpoint >= context.active_mask.size() ||
					endpoint >= context.cell_time_steps.size())
				{
					local_bits |= 32u;
					continue;
				}
				if(point_owner[endpoint] < 0)
					local_bits |= 64u;
				endpoint_physical[ep] = true;
			}
			if(local_bits != 0)
			{
				face_mapping_issues.fetch_or(local_bits, std::memory_order_relaxed);
				return;
			}
			const bool first_physical = endpoint_physical[0];
			const bool second_physical = endpoint_physical[1];
			if(!first_physical && !second_physical)
				return;
			if(first_physical && second_physical && first_owned != second_owned)
			{
				const int first_rank = point_owner[neighbors.first];
				const int second_rank = point_owner[neighbors.second];
				const bool first_is_owner = first_active != second_active ? first_active :
					(cells[neighbors.first].ID < cells[neighbors.second].ID ||
					 (cells[neighbors.first].ID == cells[neighbors.second].ID && first_rank < second_rank));
				const int face_owner = first_is_owner ? first_rank : second_rank;
				if(face_owner != rank)
					return;
			}
			active_face_flags[face] = 1;
		});
		local_mapping_issues |= face_mapping_issues.load(std::memory_order_relaxed);
		for(std::size_t face = 0; face < nfluxes; ++face)
			if(active_face_flags[face] != 0)
				active_faces.push_back(face);
	}
	unsigned mapping_issues = local_mapping_issues;
	bool UsePeerExchange = Identity;
	if(!Identity)
	{
		unsigned Issues[2] = {local_mapping_issues, LocalPeersInvalid};
		MPI_Allreduce(MPI_IN_PLACE, Issues, 2, MPI_UNSIGNED, MPI_BOR, MPI_COMM_WORLD);
		mapping_issues = Issues[0];
		UsePeerExchange = Issues[1] == 0u;
	}
	else
		MPI_Allreduce(MPI_IN_PLACE, &mapping_issues, 1, MPI_UNSIGNED, MPI_BOR,
			MPI_COMM_WORLD);
	if(mapping_issues != 0)
		throw std::runtime_error(
			"Individual hydro MPI ownership mapping is inconsistent (issue mask " +
			std::to_string(mapping_issues) + ")");
	std::vector<std::vector<IndividualHydroDelta> >& outgoing = scratch.outgoing;
	std::vector<std::size_t>& touched_outgoing_ranks = scratch.touched_outgoing_ranks;
	if(outgoing.size() != static_cast<std::size_t>(rank_count))
		outgoing.resize(static_cast<std::size_t>(rank_count));
#else
	if(serial_update)
	{
		for(std::size_t face = 0; face < nfluxes; ++face)
		{
			const auto neighbors = get_face_neighbors(face);
			if(!context.isActive(neighbors.first) && !context.isActive(neighbors.second))
				continue;
			const bool first_physical =
				neighbors.first < context.cell_time_steps.size() &&
				!tess.IsPointOutsideBox(neighbors.first);
			const bool second_physical =
				neighbors.second < context.cell_time_steps.size() &&
				!tess.IsPointOutsideBox(neighbors.second);
			if(!first_physical && !second_physical)
				continue;
			if(neighbors.first >= norg && neighbors.second >= norg)
				continue;
			active_faces.push_back(face);
		}
	}
	else
	{
		std::vector<std::uint8_t>& active_face_flags = scratch.active_face_flags;
		active_face_flags.assign(nfluxes, 0);
		VOLT::HostParallelFor("rich.hydro.update", nfluxes, [&](std::size_t face)
		{
			const auto neighbors = get_face_neighbors(face);
			if(!context.isActive(neighbors.first) && !context.isActive(neighbors.second))
				return;
			const bool first_physical =
				neighbors.first < context.cell_time_steps.size() &&
				!tess.IsPointOutsideBox(neighbors.first);
			const bool second_physical =
				neighbors.second < context.cell_time_steps.size() &&
				!tess.IsPointOutsideBox(neighbors.second);
			if(!first_physical && !second_physical)
				return;
			if(neighbors.first >= norg && neighbors.second >= norg)
				return;
			active_face_flags[face] = 1;
		});
		for(std::size_t face = 0; face < nfluxes; ++face)
			if(active_face_flags[face] != 0)
				active_faces.push_back(face);
	}
#endif

	// The kinetic/thermal split uses the velocity of the primitive the flux
	// was reconstructed from: the energy carried by the delta is kinetic at
	// that velocity.  Splitting with the cell's running momentum instead
	// (tried 2026-09-18) charged the velocity mismatch to the thermal energy
	// and multiplied radiation negative-energy retries eightfold.
	auto make_applied_delta = [&cells](Conserved3D const& face_delta,
		std::size_t index, double sign)
	{
		Conserved3D applied = face_delta * sign;
		applied.internal_energy = sign * (face_delta.energy -
			ScalarProd(cells[index].velocity, face_delta.momentum) +
			0.5 * ScalarProd(cells[index].velocity, cells[index].velocity) * face_delta.mass);
		return applied;
	};

	constexpr std::size_t radiation_group_count = ENERGY_GROUPS_NUM;
	static_assert(radiation_group_count > 0,
		"Individual hydro radiation limiting requires at least one group");
	constexpr std::uint64_t nonfinite_delta_issue = 1;
	constexpr std::uint64_t mixed_direction_issue = 2;
	constexpr std::uint64_t invalid_erad_issue = 4;
	constexpr std::uint64_t invalid_group_issue = 8;
	constexpr std::uint64_t invalid_derivative_issue = 16;
	constexpr std::uint64_t overflowed_loss_issue = 32;
	constexpr std::uint64_t invalid_material_issue = 64;
	const std::uint64_t no_radiation_issue_cell =
		std::numeric_limits<std::uint64_t>::max();
	const std::size_t no_radiation_issue_group =
		std::numeric_limits<std::size_t>::max();
	std::uint64_t local_radiation_issue_cell = no_radiation_issue_cell;
	std::uint64_t local_radiation_issue_mask = 0;
	std::size_t local_radiation_issue_group = no_radiation_issue_group;
	std::atomic<int> LocalAnyRadiationLimited{0};
	std::atomic<int> local_donor_logic_error{0};
	std::size_t locally_constructed_delta_count = 0;
	std::size_t delta_count = 0;
	std::size_t touched_count = 0;
	bool local_packet_error = false;
	bool const use_streaming_partial = serial_update && UseDirectCanonicalMap;
	bool streaming_has_full_deltas = false;

	std::vector<std::size_t>& work_cell_ids = scratch.work_cell_ids;
	std::vector<std::size_t>& cell_to_touched_slot = scratch.cell_to_touched_slot;
	std::vector<std::size_t>& TouchedIndices = scratch.TouchedIndices;
	std::vector<std::size_t>& touched_delta_counts = scratch.touched_delta_counts;
	std::vector<std::size_t>& delta_offsets = scratch.delta_offsets;
	std::vector<std::size_t>& delta_indices = scratch.delta_indices;
	std::vector<double>& erad_loss = scratch.erad_loss;
	std::vector<double>& group_loss = scratch.group_loss;
	std::vector<double>& radiation_scale = scratch.radiation_scale;
	std::vector<std::uint8_t>& slot_has_outflow = scratch.slot_has_outflow;
	TouchedIndices.clear();
	touched_delta_counts.clear();

	auto RecordRadiationIssueSerial =
		[&local_radiation_issue_cell, &local_radiation_issue_mask,
			&local_radiation_issue_group]
		(std::uint64_t cell_id, std::uint64_t issue,
			std::size_t group = std::numeric_limits<std::size_t>::max())
	{
		if(cell_id < local_radiation_issue_cell)
		{
			local_radiation_issue_cell = cell_id;
			local_radiation_issue_mask = issue;
			local_radiation_issue_group = group;
		}
		else if(cell_id == local_radiation_issue_cell)
		{
			local_radiation_issue_mask |= issue;
			local_radiation_issue_group =
				std::min(local_radiation_issue_group, group);
		}
	};

	if(use_streaming_partial)
	{
		// 0-ULP in-place streaming partial fast path: avoids allocating and
		// randomly scattering PendingIndividualHydroDelta/CSR for the ~98.5%
		// locally-owned internal faces.  local_deltas holds only incoming remote
		// boundary packets (~1.5% of faces) unless radiation limiting triggers.
		if(cell_to_touched_slot.size() < extensives.size())
			cell_to_touched_slot.resize(extensives.size(), NoWorkIndex);
		erad_loss.clear();
		group_loss.clear();
		slot_has_outflow.clear();
		auto const touch_cell = [&](std::size_t cell) -> std::size_t
		{
			std::size_t slot = cell_to_touched_slot[cell];
			if(slot == NoWorkIndex)
			{
				slot = TouchedIndices.size();
				TouchedIndices.push_back(cell);
				cell_to_touched_slot[cell] = slot;
				erad_loss.push_back(0.0);
				group_loss.resize((slot + 1) * radiation_group_count, 0.0);
				slot_has_outflow.push_back(0);
			}
			return slot;
		};
		auto const record_local_rad_loss =
			[&](std::size_t cell, std::size_t slot, Conserved3D const& fl,
				double dt_area, double sign)
		{
			const double prop_erad = (fl.Erad * dt_area) * sign;
			const double prop_erad_dt = (fl.Erad_dt * dt_area) * sign;
			const double prop_erad_dt_dt = (fl.Erad_dt_dt * dt_area) * sign;
			bool has_pos = prop_erad > 0;
			bool has_neg = prop_erad < 0;
			if(!std::isfinite(prop_erad) || !std::isfinite(prop_erad_dt) ||
				!std::isfinite(prop_erad_dt_dt))
				RecordRadiationIssueSerial(
					static_cast<std::uint64_t>(cells[cell].ID), nonfinite_delta_issue);
			if(prop_erad < 0)
			{
				erad_loss[slot] = std::nextafter(
					erad_loss[slot] - prop_erad,
					std::numeric_limits<double>::infinity());
				if(!std::isfinite(erad_loss[slot]))
					RecordRadiationIssueSerial(
						static_cast<std::uint64_t>(cells[cell].ID), overflowed_loss_issue);
			}
			for(std::size_t group = 0; group < radiation_group_count; ++group)
			{
				const double proposed = (fl.Eg[group] * dt_area) * sign;
				if(!std::isfinite(proposed))
					RecordRadiationIssueSerial(
						static_cast<std::uint64_t>(cells[cell].ID),
						nonfinite_delta_issue, group);
				has_pos = has_pos || proposed > 0;
				has_neg = has_neg || proposed < 0;
				if(proposed < 0)
				{
					const std::size_t key = slot * radiation_group_count + group;
					group_loss[key] = std::nextafter(
						group_loss[key] - proposed,
						std::numeric_limits<double>::infinity());
					if(!std::isfinite(group_loss[key]))
						RecordRadiationIssueSerial(
							static_cast<std::uint64_t>(cells[cell].ID),
							overflowed_loss_issue, group);
				}
			}
			if(has_pos && has_neg)
				RecordRadiationIssueSerial(
					static_cast<std::uint64_t>(cells[cell].ID), mixed_direction_issue);
			if(has_neg)
				slot_has_outflow[slot] = 1;
		};

		for(std::size_t const face : active_faces)
		{
			const auto neighbors = get_face_neighbors(face);
			const bool first_physical =
				neighbors.first < context.cell_time_steps.size() &&
				!tess.IsPointOutsideBox(neighbors.first);
			const bool second_physical =
				neighbors.second < context.cell_time_steps.size() &&
				!tess.IsPointOutsideBox(neighbors.second);
			double face_dt = 0;
			if(first_physical && second_physical)
				face_dt = context.hydroFaceTimeStep(neighbors.first, neighbors.second);
			else if(first_physical)
				face_dt = context.cellTimeStep(neighbors.first);
			else
				face_dt = context.cellTimeStep(neighbors.second);

			const double dt_area = face_dt * tess.GetArea(face);
			const Conserved3D& fl = fluxes[face];
			const bool first_owned = neighbors.first < norg;
			const bool second_owned = neighbors.second < norg;
			bool zero_rad_finite_dt = std::isfinite(dt_area) &&
				fl.Erad == 0.0 && fl.Erad_dt == 0.0 && fl.Erad_dt_dt == 0.0;
			for(std::size_t g = 0; zero_rad_finite_dt && g < radiation_group_count; ++g)
				if(fl.Eg[g] != 0.0)
					zero_rad_finite_dt = false;

			if(first_owned)
			{
				std::size_t const slot = touch_cell(neighbors.first);
				if(first_physical && !zero_rad_finite_dt)
					record_local_rad_loss(neighbors.first, slot, fl, dt_area, -1.0);
			}
#ifdef RICH_MPI
			else if(first_physical)
			{
				Conserved3D delta = fl * dt_area;
				delta.internal_energy = 0;
				std::size_t const dst = static_cast<std::size_t>(point_owner[neighbors.first]);
				auto& dst_vec = outgoing[dst];
				if(dst_vec.empty())
					touched_outgoing_ranks.push_back(dst);
				dst_vec.emplace_back();
				IndividualHydroDelta& packet = dst_vec.back();
				packet.cell_id = cells[neighbors.first].ID;
				if(second_physical)
				{
					packet.counterpart_cell_id = cells[neighbors.second].ID;
					packet.counterpart_owner = point_owner[neighbors.second];
				}
				packet.delta = make_applied_delta(delta, neighbors.first, -1);
			}
#endif
			if(second_owned)
			{
				std::size_t const slot = touch_cell(neighbors.second);
				if(second_physical && !zero_rad_finite_dt)
					record_local_rad_loss(neighbors.second, slot, fl, dt_area, 1.0);
			}
#ifdef RICH_MPI
			else if(second_physical)
			{
				Conserved3D delta = fl * dt_area;
				delta.internal_energy = 0;
				std::size_t const dst = static_cast<std::size_t>(point_owner[neighbors.second]);
				auto& dst_vec = outgoing[dst];
				if(dst_vec.empty())
					touched_outgoing_ranks.push_back(dst);
				dst_vec.emplace_back();
				IndividualHydroDelta& packet = dst_vec.back();
				packet.cell_id = cells[neighbors.second].ID;
				if(first_physical)
				{
					packet.counterpart_cell_id = cells[neighbors.first].ID;
					packet.counterpart_owner = point_owner[neighbors.first];
				}
				packet.delta = make_applied_delta(delta, neighbors.second, 1);
			}
#endif
		}

#ifdef RICH_MPI
		bool LostIdentityPackets = false;
		std::vector<std::vector<IndividualHydroDelta> > incoming = UsePeerExchange
			? ExchangeWithDuplicatedPeersAndSelfCompact(
				outgoing, duplicated_procs, rank, touched_outgoing_ranks, LostIdentityPackets)
			: MPI_Exchange_all_to_all(outgoing, MPI_COMM_WORLD);
		local_packet_error = LostIdentityPackets;
		for(const auto& rank_packets : incoming)
			for(const IndividualHydroDelta& packet : rank_packets)
			{
				if(FindOwned(packet.cell_id) != NoWorkIndex)
					continue;
				if(canonical_index_by_id == nullptr)
				{
					local_packet_error = true;
					continue;
				}
				auto const canonical = canonical_index_by_id->find(packet.cell_id);
				if(canonical == canonical_index_by_id->end())
				{
					local_packet_error = true;
					continue;
				}
				std::size_t const WorkIndex = extensives.size();
				extensives.push_back((*canonical_extensives)[canonical->second]);
				canonical_work_indices.emplace_back(WorkIndex, canonical->second);
				CanonicalToWork[canonical->second] = WorkIndex;
				if(WorkToCanonical.size() <= WorkIndex)
					WorkToCanonical.resize(WorkIndex + 1, NoWorkIndex);
				WorkToCanonical[WorkIndex] = canonical->second;
			}
		if(!local_packet_error)
		{
			if(cell_to_touched_slot.size() < extensives.size())
				cell_to_touched_slot.resize(extensives.size(), NoWorkIndex);
			for(const auto& rank_packets : incoming)
			{
				for(const IndividualHydroDelta& packet : rank_packets)
				{
					PendingIndividualHydroDelta pending;
					pending.cell_index = FindOwned(packet.cell_id);
					if(pending.cell_index == NoWorkIndex)
					{
						local_packet_error = true;
						break;
					}
					pending.counterpart_cell_id = packet.counterpart_cell_id;
					pending.counterpart_owner = packet.counterpart_owner;
					pending.delta = packet.delta;
					std::size_t const cell = pending.cell_index;
					std::size_t const slot = touch_cell(cell);
					std::uint64_t const cell_id = static_cast<std::uint64_t>(packet.cell_id);
					bool has_pos = pending.delta.Erad > 0;
					bool has_neg = pending.delta.Erad < 0;
					if(!std::isfinite(pending.delta.Erad) ||
						!std::isfinite(pending.delta.Erad_dt) ||
						!std::isfinite(pending.delta.Erad_dt_dt))
						RecordRadiationIssueSerial(cell_id, nonfinite_delta_issue);
					if(pending.delta.Erad < 0)
					{
						erad_loss[slot] = std::nextafter(
							erad_loss[slot] - pending.delta.Erad,
							std::numeric_limits<double>::infinity());
						if(!std::isfinite(erad_loss[slot]))
							RecordRadiationIssueSerial(cell_id, overflowed_loss_issue);
					}
					for(std::size_t group = 0; group < radiation_group_count; ++group)
					{
						const double proposed = pending.delta.Eg[group];
						if(!std::isfinite(proposed))
							RecordRadiationIssueSerial(cell_id, nonfinite_delta_issue, group);
						has_pos = has_pos || proposed > 0;
						has_neg = has_neg || proposed < 0;
						if(proposed < 0)
						{
							const std::size_t key = slot * radiation_group_count + group;
							group_loss[key] = std::nextafter(
								group_loss[key] - proposed,
								std::numeric_limits<double>::infinity());
							if(!std::isfinite(group_loss[key]))
								RecordRadiationIssueSerial(
									cell_id, overflowed_loss_issue, group);
						}
					}
					if(has_pos && has_neg)
						RecordRadiationIssueSerial(cell_id, mixed_direction_issue);
					if(has_neg)
						slot_has_outflow[slot] = 1;
					local_deltas.push_back(pending);
				}
				if(local_packet_error)
					break;
			}
		}
		std::vector<std::vector<IndividualHydroDelta> >().swap(incoming);
#endif
		touched_count = TouchedIndices.size();
		const std::size_t work_count = extensives.size();
		if(!local_packet_error)
		{
			auto const RecordStateIssuesWithMask =
				[&](Conserved3D const& State, std::uint64_t state_mask, std::uint64_t CellId)
			{
				const std::size_t NoGroup = std::numeric_limits<std::size_t>::max();
				if((state_mask & (16 | 32 | 64 | 128)) != 0)
					RecordRadiationIssueSerial(CellId, invalid_material_issue, NoGroup);
				if((state_mask & 1) != 0)
					RecordRadiationIssueSerial(CellId, invalid_erad_issue, NoGroup);
				if((state_mask & (2 | 4)) != 0)
					RecordRadiationIssueSerial(CellId, invalid_derivative_issue, NoGroup);
				if((state_mask & 8) != 0)
					for(std::size_t group = 0; group < radiation_group_count; ++group)
					{
						const double available = State.Eg[group];
						if(!std::isfinite(available) || available < 0)
							RecordRadiationIssueSerial(CellId, invalid_group_issue, group);
					}
			};
			for(auto const& Mapping : canonical_work_indices)
			{
				Conserved3D const& State = extensives[Mapping.first];
				std::uint64_t const state_mask = IndividualHydroInvalidComponentMask(State);
				if(state_mask != 0)
					RecordStateIssuesWithMask(State, state_mask,
						static_cast<std::uint64_t>((*canonical_cells)[Mapping.second].ID));
			}
			// Check every passive canonical cell without touching (*canonical_cells)[c]
			// unless an invalid state is actually detected (saves ~7.8 MB/rank DRAM).
			for(std::size_t canonical = 0; canonical < canonical_count; ++canonical)
			{
				if(CanonicalToWork[canonical] != NoWorkIndex)
					continue;
				Conserved3D const& State = (*canonical_extensives)[canonical];
				std::uint64_t const state_mask = IndividualHydroInvalidComponentMask(State);
				if(state_mask != 0)
					RecordStateIssuesWithMask(State, state_mask,
						static_cast<std::uint64_t>((*canonical_cells)[canonical].ID));
			}

			if(local_radiation_issue_cell == no_radiation_issue_cell)
			{
				if(radiation_scale.size() < work_count)
					radiation_scale.resize(work_count, 1.0);
				constexpr double radiation_reserve_fraction = 1e-12;
				std::vector<std::size_t> cell_faces;
				auto streaming_donor_is_safe = [&](std::size_t cell, double scale) -> bool
				{
					double predicted_erad = extensives[cell].Erad;
					std::array<double, radiation_group_count> predicted_groups;
					for(std::size_t group = 0; group < radiation_group_count; ++group)
						predicted_groups[group] = extensives[cell].Eg[group];
					if(cell < norg)
					{
						face_vec const& raw_faces = tess.GetCellFaces(cell);
						cell_faces.clear();
						cell_faces.reserve(raw_faces.size());
						for(std::size_t const f : raw_faces)
							if(f < nfluxes &&
							   std::binary_search(active_faces.begin(), active_faces.end(), f))
								cell_faces.push_back(f);
						std::sort(cell_faces.begin(), cell_faces.end());
						cell_faces.erase(
							std::unique(cell_faces.begin(), cell_faces.end()),
							cell_faces.end());
						for(std::size_t const f : cell_faces)
						{
							const auto nb = get_face_neighbors(f);
							const bool fp =
								nb.first < context.cell_time_steps.size() &&
								!tess.IsPointOutsideBox(nb.first);
							const bool sp =
								nb.second < context.cell_time_steps.size() &&
								!tess.IsPointOutsideBox(nb.second);
							double fdt = 0;
							if(fp && sp)
								fdt = context.hydroFaceTimeStep(nb.first, nb.second);
							else if(fp)
								fdt = context.cellTimeStep(nb.first);
							else
								fdt = context.cellTimeStep(nb.second);
							const double dta = fdt * tess.GetArea(f);
							const Conserved3D& fl = fluxes[f];
							auto apply_side = [&](double sign)
							{
								const double de = (fl.Erad * dta) * sign;
								bool has_neg = de < 0;
								std::array<double, radiation_group_count> dg;
								for(std::size_t g = 0; g < radiation_group_count; ++g)
								{
									dg[g] = (fl.Eg[g] * dta) * sign;
									if(dg[g] < 0)
										has_neg = true;
								}
								if(!has_neg)
									return;
								predicted_erad += de * scale;
								for(std::size_t g = 0; g < radiation_group_count; ++g)
									predicted_groups[g] += dg[g] * scale;
							};
							if(nb.first == cell && fp)
								apply_side(-1.0);
							if(nb.second == cell && sp)
								apply_side(1.0);
						}
					}
					for(PendingIndividualHydroDelta const& pending : local_deltas)
					{
						if(pending.cell_index != cell)
							continue;
						bool has_neg = pending.delta.Erad < 0;
						for(std::size_t g = 0; !has_neg && g < radiation_group_count; ++g)
							has_neg = pending.delta.Eg[g] < 0;
						if(!has_neg)
							continue;
						predicted_erad += pending.delta.Erad * scale;
						for(std::size_t g = 0; g < radiation_group_count; ++g)
							predicted_groups[g] += pending.delta.Eg[g] * scale;
					}
					if(predicted_erad < 0 || !std::isfinite(predicted_erad))
						return false;
					for(std::size_t g = 0; g < radiation_group_count; ++g)
						if(predicted_groups[g] < 0 || !std::isfinite(predicted_groups[g]))
							return false;
					return true;
				};
				for(std::size_t t = 0; t < touched_count; ++t)
				{
					if(slot_has_outflow[t] == 0)
						continue;
					std::size_t const cell = TouchedIndices[t];
					double cell_scale = 1.0;
					bool need_replay = false;
					const double safe_erad =
						std::nextafter(extensives[cell].Erad *
							(1 - radiation_reserve_fraction), 0.0);
					if(erad_loss[t] > safe_erad)
					{
						const double ratio =
							safe_erad > 0 ? safe_erad / erad_loss[t] : 0;
						cell_scale = ratio > 0 ?
							std::nextafter(std::min(1.0, ratio), 0.0) : 0;
						need_replay = true;
					}
					else if(erad_loss[t] > 0.99 * extensives[cell].Erad)
						need_replay = true;
					for(std::size_t group = 0; group < radiation_group_count; ++group)
					{
						const std::size_t key = t * radiation_group_count + group;
						const double safe_group =
							std::nextafter(extensives[cell].Eg[group] *
								(1 - radiation_reserve_fraction), 0.0);
						if(group_loss[key] > safe_group)
						{
							const double ratio =
								safe_group > 0 ? safe_group / group_loss[key] : 0;
							const double group_scale = ratio > 0 ?
								std::nextafter(std::min(1.0, ratio), 0.0) : 0;
							cell_scale = std::min(cell_scale, group_scale);
							need_replay = true;
						}
						else if(group_loss[key] > 0.99 * extensives[cell].Eg[group])
							need_replay = true;
					}
					if(need_replay && !streaming_donor_is_safe(cell, cell_scale))
					{
						cell_scale = std::nextafter(cell_scale, 0.0);
						if(!streaming_donor_is_safe(cell, cell_scale))
							cell_scale = 0;
						if(!streaming_donor_is_safe(cell, cell_scale))
						{
							local_donor_logic_error.store(1, std::memory_order_relaxed);
							continue;
						}
					}
					if(cell_scale < 1.0)
					{
						radiation_scale_modified.store(1, std::memory_order_relaxed);
						radiation_scale[cell] = cell_scale;
						LocalAnyRadiationLimited.store(1, std::memory_order_relaxed);
					}
				}
			}
		}
	}
	else
	{
	local_deltas.reserve(active_faces.size() * 2);
	if(serial_update)
	{
		for(std::size_t const face : active_faces)
		{
			const auto neighbors = get_face_neighbors(face);
			const bool first_physical =
				neighbors.first < context.cell_time_steps.size() &&
				!tess.IsPointOutsideBox(neighbors.first);
			const bool second_physical =
				neighbors.second < context.cell_time_steps.size() &&
				!tess.IsPointOutsideBox(neighbors.second);
			double face_dt = 0;
			if(first_physical && second_physical)
				face_dt = context.hydroFaceTimeStep(neighbors.first, neighbors.second);
			else if(first_physical)
				face_dt = context.cellTimeStep(neighbors.first);
			else
				face_dt = context.cellTimeStep(neighbors.second);

			Conserved3D delta = fluxes[face] * (face_dt * tess.GetArea(face));
			delta.internal_energy = 0;
			const bool first_owned = neighbors.first < norg;
			const bool second_owned = neighbors.second < norg;
			if(first_owned)
			{
				PendingIndividualHydroDelta pending;
				pending.cell_index = neighbors.first;
				if(first_physical)
					pending.delta = make_applied_delta(delta, neighbors.first, -1);
				if(second_physical)
				{
					pending.counterpart_cell_id = cells[neighbors.second].ID;
					pending.counterpart_owner = rank;
#ifdef RICH_MPI
					pending.counterpart_owner = point_owner[neighbors.second];
#endif
				}
				local_deltas.push_back(pending);
			}
#ifdef RICH_MPI
			else if(first_physical)
			{
				std::size_t const dst = static_cast<std::size_t>(point_owner[neighbors.first]);
				auto& dst_vec = outgoing[dst];
				if(dst_vec.empty())
					touched_outgoing_ranks.push_back(dst);
				dst_vec.emplace_back();
				IndividualHydroDelta& packet = dst_vec.back();
				packet.cell_id = cells[neighbors.first].ID;
				if(second_physical)
				{
					packet.counterpart_cell_id = cells[neighbors.second].ID;
					packet.counterpart_owner = point_owner[neighbors.second];
				}
				packet.delta = make_applied_delta(delta, neighbors.first, -1);
			}
#endif
			if(second_owned)
			{
				PendingIndividualHydroDelta pending;
				pending.cell_index = neighbors.second;
				if(second_physical)
					pending.delta = make_applied_delta(delta, neighbors.second, 1);
				if(first_physical)
				{
					pending.counterpart_cell_id = cells[neighbors.first].ID;
					pending.counterpart_owner = rank;
#ifdef RICH_MPI
					pending.counterpart_owner = point_owner[neighbors.first];
#endif
				}
				local_deltas.push_back(pending);
			}
#ifdef RICH_MPI
			else if(second_physical)
			{
				std::size_t const dst = static_cast<std::size_t>(point_owner[neighbors.second]);
				auto& dst_vec = outgoing[dst];
				if(dst_vec.empty())
					touched_outgoing_ranks.push_back(dst);
				dst_vec.emplace_back();
				IndividualHydroDelta& packet = dst_vec.back();
				packet.cell_id = cells[neighbors.second].ID;
				if(first_physical)
				{
					packet.counterpart_cell_id = cells[neighbors.first].ID;
					packet.counterpart_owner = point_owner[neighbors.first];
				}
				packet.delta = make_applied_delta(delta, neighbors.second, 1);
			}
#endif
		}
	}
	else
	{
		std::vector<ActiveFaceDelta>& active_face_deltas = scratch.active_face_deltas;
		active_face_deltas.resize(active_faces.size());
		VOLT::HostParallelFor("rich.hydro.update", active_faces.size(), [&](std::size_t k)
		{
			std::size_t const face = active_faces[k];
			const auto neighbors = get_face_neighbors(face);
			const bool first_physical =
				neighbors.first < context.cell_time_steps.size() &&
				!tess.IsPointOutsideBox(neighbors.first);
			const bool second_physical =
				neighbors.second < context.cell_time_steps.size() &&
				!tess.IsPointOutsideBox(neighbors.second);
			double face_dt = 0;
			if(first_physical && second_physical)
				face_dt = context.hydroFaceTimeStep(neighbors.first, neighbors.second);
			else if(first_physical)
				face_dt = context.cellTimeStep(neighbors.first);
			else
				face_dt = context.cellTimeStep(neighbors.second);

			Conserved3D delta = fluxes[face] * (face_dt * tess.GetArea(face));
			delta.internal_energy = 0;
			ActiveFaceDelta& entry = active_face_deltas[k];
			entry.first_idx = neighbors.first;
			entry.second_idx = neighbors.second;
			entry.first_physical = first_physical;
			entry.second_physical = second_physical;
			entry.first_owned = neighbors.first < norg;
			entry.second_owned = neighbors.second < norg;
			if(first_physical)
				entry.first_delta = make_applied_delta(delta, neighbors.first, -1);
			if(second_physical)
				entry.second_delta = make_applied_delta(delta, neighbors.second, 1);
		});

		for(ActiveFaceDelta const& entry : active_face_deltas)
		{
			if(entry.first_owned)
			{
				PendingIndividualHydroDelta pending;
				pending.cell_index = entry.first_idx;
				pending.delta = entry.first_delta;
				if(entry.second_physical)
				{
					pending.counterpart_cell_id = cells[entry.second_idx].ID;
					pending.counterpart_owner = rank;
#ifdef RICH_MPI
					pending.counterpart_owner = point_owner[entry.second_idx];
#endif
				}
				local_deltas.push_back(pending);
			}
#ifdef RICH_MPI
			else if(entry.first_physical)
			{
				std::size_t const dst = static_cast<std::size_t>(point_owner[entry.first_idx]);
				auto& dst_vec = outgoing[dst];
				if(dst_vec.empty())
					touched_outgoing_ranks.push_back(dst);
				dst_vec.emplace_back();
				IndividualHydroDelta& packet = dst_vec.back();
				packet.cell_id = cells[entry.first_idx].ID;
				if(entry.second_physical)
				{
					packet.counterpart_cell_id = cells[entry.second_idx].ID;
					packet.counterpart_owner = point_owner[entry.second_idx];
				}
				packet.delta = entry.first_delta;
			}
#endif
			if(entry.second_owned)
			{
				PendingIndividualHydroDelta pending;
				pending.cell_index = entry.second_idx;
				pending.delta = entry.second_delta;
				if(entry.first_physical)
				{
					pending.counterpart_cell_id = cells[entry.first_idx].ID;
					pending.counterpart_owner = rank;
#ifdef RICH_MPI
					pending.counterpart_owner = point_owner[entry.first_idx];
#endif
				}
				local_deltas.push_back(pending);
			}
#ifdef RICH_MPI
			else if(entry.second_physical)
			{
				std::size_t const dst = static_cast<std::size_t>(point_owner[entry.second_idx]);
				auto& dst_vec = outgoing[dst];
				if(dst_vec.empty())
					touched_outgoing_ranks.push_back(dst);
				dst_vec.emplace_back();
				IndividualHydroDelta& packet = dst_vec.back();
				packet.cell_id = cells[entry.second_idx].ID;
				if(entry.first_physical)
				{
					packet.counterpart_cell_id = cells[entry.first_idx].ID;
					packet.counterpart_owner = point_owner[entry.first_idx];
				}
				packet.delta = entry.second_delta;
			}
#endif
		}
	}
	// This scalar separates locally constructed and received corrections in a
	// failure record without adding per-correction state to the normal path.
	locally_constructed_delta_count = local_deltas.size();
#ifdef RICH_MPI
    // Duplicated-point peer exchange: only duplicated-point peers (or self for same-rank supports)
    // can receive deltas; the result is indexed by source rank, preserving ascending rank order.
    bool LostIdentityPackets = false;
	std::vector<std::vector<IndividualHydroDelta> > incoming = Identity ?
        ExchangeWithDuplicatedPeers(outgoing, duplicated_procs, LostIdentityPackets) :
        (UsePeerExchange ?
            ExchangeWithDuplicatedPeersAndSelfCompact(
                outgoing, duplicated_procs, rank, touched_outgoing_ranks, LostIdentityPackets) :
            MPI_Exchange_all_to_all(outgoing, MPI_COMM_WORLD));
	local_packet_error = LostIdentityPackets;
	for(const auto& rank_packets : incoming)
		for(const IndividualHydroDelta& packet : rank_packets)
		{
			if(FindOwned(packet.cell_id) != NoWorkIndex)
				continue;
			if(canonical_index_by_id == nullptr)
			{
				local_packet_error = true;
				continue;
			}
			auto const canonical = canonical_index_by_id->find(packet.cell_id);
			if(canonical == canonical_index_by_id->end())
			{
				local_packet_error = true;
				continue;
			}
			// First delta for a passive canonical recipient: append its extent.
			std::size_t const WorkIndex = extensives.size();
			extensives.push_back((*canonical_extensives)[canonical->second]);
			canonical_work_indices.emplace_back(WorkIndex, canonical->second);
			if(UseDirectCanonicalMap)
			{
				CanonicalToWork[canonical->second] = WorkIndex;
				if(WorkToCanonical.size() <= WorkIndex)
					WorkToCanonical.resize(WorkIndex + 1, NoWorkIndex);
				WorkToCanonical[WorkIndex] = canonical->second;
			}
			else
				owned_index_by_id.emplace(packet.cell_id, WorkIndex);
		}
	if(!local_packet_error)
	{
		for(const auto& rank_packets : incoming)
		{
			for(const IndividualHydroDelta& packet : rank_packets)
			{
				PendingIndividualHydroDelta pending;
				pending.cell_index = FindOwned(packet.cell_id);
				if(pending.cell_index == NoWorkIndex)
				{
					local_packet_error = true;
					break;
				}
				pending.counterpart_cell_id = packet.counterpart_cell_id;
				pending.counterpart_owner = packet.counterpart_owner;
				pending.delta = packet.delta;
				local_deltas.push_back(pending);
			}
			if(local_packet_error)
				break;
		}
	}
	std::vector<std::vector<IndividualHydroDelta> >().swap(incoming);
#endif
	// The transaction is complete: owned targets, mesh slots, then the
	// appended recipients.
	const std::size_t work_count = extensives.size();
	if(!local_packet_error)
	{
		// Only owned targets [0, norg) and appended recipients in canonical_work_indices
		// are ever read through work_cell_ids; skip filling ghost slots.
		work_cell_ids.resize(work_count);
		const std::size_t owned_id_count =
			std::min(norg, std::min(cells.size(), work_count));
		if(serial_update)
		{
			for(std::size_t i = 0; i < owned_id_count; ++i)
				work_cell_ids[i] = cells[i].ID;
			if(canonical_cells != nullptr)
			{
				for(auto const& mapping : canonical_work_indices)
					work_cell_ids[mapping.first] = (*canonical_cells)[mapping.second].ID;
			}
		}
		else
		{
			VOLT::HostParallelFor("rich.hydro.update", owned_id_count, [&](std::size_t i)
			{
				work_cell_ids[i] = cells[i].ID;
			});
			if(canonical_cells != nullptr)
			{
				VOLT::HostParallelFor("rich.hydro.update", canonical_work_indices.size(), [&](std::size_t k)
				{
					auto const& mapping = canonical_work_indices[k];
					work_cell_ids[mapping.first] = (*canonical_cells)[mapping.second].ID;
				});
			}
		}

		// Build CSR of deltas per touched cell in exact local-face then ascending-rank order,
		// preserving TouchedIndices first-seen order (and thus LastCanonicalWrites_ order).
		delta_count = local_deltas.size();
		if(cell_to_touched_slot.size() < work_count)
			cell_to_touched_slot.resize(work_count, NoWorkIndex);
		for(std::size_t p = 0; p < delta_count; ++p)
		{
			std::size_t const cell = local_deltas[p].cell_index;
			std::size_t slot = cell_to_touched_slot[cell];
			if(slot == NoWorkIndex)
			{
				slot = TouchedIndices.size();
				TouchedIndices.push_back(cell);
				cell_to_touched_slot[cell] = slot;
				touched_delta_counts.push_back(1);
			}
			else
				++touched_delta_counts[slot];
		}
		touched_count = TouchedIndices.size();
		delta_offsets.resize(touched_count + 1);
		delta_offsets[0] = 0;
		for(std::size_t t = 0; t < touched_count; ++t)
			delta_offsets[t + 1] = delta_offsets[t] + touched_delta_counts[t];
		delta_indices.resize(delta_count);
		{
			std::vector<std::size_t>& delta_cursor = scratch.delta_cursor;
			delta_cursor.assign(delta_offsets.begin(),
				delta_offsets.begin() + static_cast<std::ptrdiff_t>(touched_count));
			for(std::size_t p = 0; p < delta_count; ++p)
			{
				std::size_t const slot = cell_to_touched_slot[local_deltas[p].cell_index];
				delta_indices[delta_cursor[slot]++] = p;
			}
		}

		if(touched_count > std::numeric_limits<std::size_t>::max() /
			radiation_group_count)
			throw std::overflow_error("Individual hydro radiation limiter size overflow");
		const std::size_t radiation_value_count =
			touched_count * radiation_group_count;
		erad_loss.assign(touched_count, 0.0);
		group_loss.assign(radiation_value_count, 0.0);
		if(radiation_scale.size() < work_count)
			radiation_scale.resize(work_count, 1.0);
		slot_has_outflow.assign(touched_count, 0);
		std::mutex radiation_issue_mutex;
		auto RecordRadiationIssueForId =
			[&local_radiation_issue_cell, &local_radiation_issue_mask,
				&local_radiation_issue_group, &radiation_issue_mutex]
			(std::uint64_t cell_id, std::uint64_t issue, std::size_t group)
		{
			std::lock_guard<std::mutex> lock(radiation_issue_mutex);
			if(cell_id < local_radiation_issue_cell)
			{
				local_radiation_issue_cell = cell_id;
				local_radiation_issue_mask = issue;
				local_radiation_issue_group = group;
			}
			else if(cell_id == local_radiation_issue_cell)
			{
				local_radiation_issue_mask |= issue;
				local_radiation_issue_group =
					std::min(local_radiation_issue_group, group);
			}
		};
		auto record_radiation_issue =
			[&work_cell_ids, &RecordRadiationIssueForId]
			(std::size_t cell, std::uint64_t issue,
				std::size_t group = std::numeric_limits<std::size_t>::max())
		{
			RecordRadiationIssueForId(
				static_cast<std::uint64_t>(work_cell_ids[cell]), issue, group);
		};
		VOLT::HostParallelFor("rich.hydro.update", touched_count, [&](std::size_t t)
		{
			std::size_t const cell = TouchedIndices[t];
			bool any_outflow = false;
			for(std::size_t pos = delta_offsets[t]; pos < delta_offsets[t + 1]; ++pos)
			{
				const PendingIndividualHydroDelta& pending = local_deltas[delta_indices[pos]];
				bool has_positive_radiation = pending.delta.Erad > 0;
				bool has_negative_radiation = pending.delta.Erad < 0;
				if(!std::isfinite(pending.delta.Erad) ||
					!std::isfinite(pending.delta.Erad_dt) ||
					!std::isfinite(pending.delta.Erad_dt_dt))
					record_radiation_issue(cell, nonfinite_delta_issue);
				if(pending.delta.Erad < 0)
				{
					erad_loss[t] = std::nextafter(
						erad_loss[t] - pending.delta.Erad,
						std::numeric_limits<double>::infinity());
					if(!std::isfinite(erad_loss[t]))
						record_radiation_issue(cell, overflowed_loss_issue);
				}
				for(std::size_t group = 0; group < radiation_group_count; ++group)
				{
					const double proposed = pending.delta.Eg[group];
					if(!std::isfinite(proposed))
						record_radiation_issue(cell, nonfinite_delta_issue, group);
					has_positive_radiation = has_positive_radiation || proposed > 0;
					has_negative_radiation = has_negative_radiation || proposed < 0;
					if(proposed < 0)
					{
						const std::size_t key = t * radiation_group_count + group;
						group_loss[key] = std::nextafter(
							group_loss[key] - proposed,
							std::numeric_limits<double>::infinity());
						if(!std::isfinite(group_loss[key]))
							record_radiation_issue(
								cell, overflowed_loss_issue, group);
					}
				}
				if(has_positive_radiation && has_negative_radiation)
					record_radiation_issue(cell, mixed_direction_issue);
				if(has_negative_radiation)
					any_outflow = true;
			}
			slot_has_outflow[t] = any_outflow ? 1 : 0;
		});
		auto const RecordStateIssuesWithMask =
			[&](Conserved3D const& State, std::uint64_t state_mask, std::uint64_t CellId)
		{
			const std::size_t NoGroup = std::numeric_limits<std::size_t>::max();
			if((state_mask & (16 | 32 | 64 | 128)) != 0)
				RecordRadiationIssueForId(CellId, invalid_material_issue, NoGroup);
			if((state_mask & 1) != 0)
				RecordRadiationIssueForId(CellId, invalid_erad_issue, NoGroup);
			if((state_mask & (2 | 4)) != 0)
				RecordRadiationIssueForId(CellId, invalid_derivative_issue, NoGroup);
			if((state_mask & 8) != 0)
			for(std::size_t group = 0; group < radiation_group_count; ++group)
			{
				const double available = State.Eg[group];
				if(!std::isfinite(available) || available < 0)
					RecordRadiationIssueForId(CellId, invalid_group_issue, group);
			}
		};
		if(Identity)
		{
			VOLT::HostParallelFor("rich.hydro.update", norg, [&](std::size_t Owned)
			{
				std::uint64_t const state_mask = IndividualHydroInvalidComponentMask(extensives[Owned]);
				if(state_mask != 0)
					RecordStateIssuesWithMask(extensives[Owned], state_mask,
						static_cast<std::uint64_t>(work_cell_ids[Owned]));
			});
		}
		else if(UseDirectCanonicalMap)
		{
			VOLT::HostParallelFor("rich.hydro.update", canonical_work_indices.size(), [&](std::size_t k)
			{
				auto const& Mapping = canonical_work_indices[k];
				std::uint64_t const state_mask = IndividualHydroInvalidComponentMask(extensives[Mapping.first]);
				if(state_mask != 0)
					RecordStateIssuesWithMask(extensives[Mapping.first], state_mask,
						static_cast<std::uint64_t>(work_cell_ids[Mapping.first]));
			});
		}
		else
		{
			VOLT::HostParallelFor("rich.hydro.update", norg, [&](std::size_t Owned)
			{
				std::uint64_t const state_mask = IndividualHydroInvalidComponentMask(extensives[Owned]);
				if(state_mask != 0)
					RecordStateIssuesWithMask(extensives[Owned], state_mask,
						static_cast<std::uint64_t>(work_cell_ids[Owned]));
			});
		}
		// Canonical cells outside the transaction get the same checks in place,
		// reading (*canonical_cells)[c].ID only when an invalid state is found.
		if(canonical_cells != nullptr)
		{
			if(UseDirectCanonicalMap)
			{
				VOLT::HostParallelFor("rich.hydro.update", canonical_count, [&](std::size_t canonical)
				{
					if(CanonicalToWork[canonical] == NoWorkIndex)
					{
						Conserved3D const& State = (*canonical_extensives)[canonical];
						std::uint64_t const state_mask = IndividualHydroInvalidComponentMask(State);
						if(state_mask != 0)
							RecordStateIssuesWithMask(State, state_mask,
								static_cast<std::uint64_t>((*canonical_cells)[canonical].ID));
					}
				});
			}
			else if(!Identity)
			{
				std::vector<unsigned char> InTransaction(canonical_count, 0);
				for(auto const& mapping : canonical_work_indices)
					InTransaction[mapping.second] = 1;
				VOLT::HostParallelFor("rich.hydro.update", canonical_count, [&](std::size_t canonical)
				{
					if(InTransaction[canonical] == 0)
					{
						Conserved3D const& State = (*canonical_extensives)[canonical];
						std::uint64_t const state_mask = IndividualHydroInvalidComponentMask(State);
						if(state_mask != 0)
							RecordStateIssuesWithMask(State, state_mask,
								static_cast<std::uint64_t>((*canonical_cells)[canonical].ID));
					}
				});
			}
		}

		// Compute donor radiation scales locally whenever this rank has no pre-flux
		// state/delta issue, so packet error + pre-flux validation + any-limited flag
		// + donor-preservation check fuse into ONE single collective below.
		if(local_radiation_issue_cell == no_radiation_issue_cell)
		{
			constexpr double radiation_reserve_fraction = 1e-12;
			auto donor_application_is_safe =
				[&extensives, &local_deltas, &delta_offsets, &delta_indices, radiation_group_count](
					std::size_t slot, std::size_t cell, double scale)
			{
				double predicted_erad = extensives[cell].Erad;
				std::array<double, radiation_group_count> predicted_groups;
				for(std::size_t group = 0; group < radiation_group_count; ++group)
					predicted_groups[group] = extensives[cell].Eg[group];
				for(std::size_t pos = delta_offsets[slot]; pos < delta_offsets[slot + 1]; ++pos)
				{
					const PendingIndividualHydroDelta& pending = local_deltas[delta_indices[pos]];
					bool has_negative_radiation = pending.delta.Erad < 0;
					for(std::size_t group = 0; !has_negative_radiation && group < radiation_group_count; ++group)
						has_negative_radiation = pending.delta.Eg[group] < 0;
					if(!has_negative_radiation)
						continue;
					predicted_erad += pending.delta.Erad * scale;
					for(std::size_t group = 0; group < radiation_group_count; ++group)
						predicted_groups[group] += pending.delta.Eg[group] * scale;
				}
				if(predicted_erad < 0 || !std::isfinite(predicted_erad))
					return false;
				for(std::size_t group = 0; group < radiation_group_count; ++group)
					if(predicted_groups[group] < 0 ||
						!std::isfinite(predicted_groups[group]))
						return false;
				return true;
			};
			VOLT::HostParallelFor("rich.hydro.update", touched_count, [&](std::size_t t)
			{
				if(slot_has_outflow[t] == 0)
					return;
				std::size_t const cell = TouchedIndices[t];
				double cell_scale = 1.0;
				const double safe_erad =
					std::nextafter(extensives[cell].Erad *
						(1 - radiation_reserve_fraction), 0.0);
				if(erad_loss[t] > safe_erad)
				{
					const double ratio =
						safe_erad > 0 ? safe_erad / erad_loss[t] : 0;
					cell_scale = ratio > 0 ?
						std::nextafter(std::min(1.0, ratio), 0.0) : 0;
				}
				for(std::size_t group = 0; group < radiation_group_count; ++group)
				{
					const std::size_t key = t * radiation_group_count + group;
					const double safe_group =
						std::nextafter(extensives[cell].Eg[group] *
							(1 - radiation_reserve_fraction), 0.0);
					if(group_loss[key] > safe_group)
					{
						const double ratio =
							safe_group > 0 ? safe_group / group_loss[key] : 0;
						const double group_scale = ratio > 0 ?
							std::nextafter(std::min(1.0, ratio), 0.0) : 0;
						cell_scale = std::min(cell_scale, group_scale);
					}
				}
				if(!donor_application_is_safe(t, cell, cell_scale))
				{
					cell_scale = std::nextafter(cell_scale, 0.0);
					if(!donor_application_is_safe(t, cell, cell_scale))
						cell_scale = 0;
					if(!donor_application_is_safe(t, cell, cell_scale))
					{
						local_donor_logic_error.store(1, std::memory_order_relaxed);
						return;
					}
				}
				if(cell_scale < 1.0)
				{
					radiation_scale_modified.store(1, std::memory_order_relaxed);
					radiation_scale[cell] = cell_scale;
					LocalAnyRadiationLimited.store(1, std::memory_order_relaxed);
				}
			});
		}
	}
	}

	// Single fused pre-apply collective (replaces 3 separate Allreduces:
	// packet_error, radiation_issue_cell, and AnyRadiationLimited) while
	// preserving exact error precedence and diagnostics.
	std::uint64_t pre_apply[4] = {
		local_packet_error ? 0ULL : 1ULL,
		local_radiation_issue_cell,
		LocalAnyRadiationLimited.load(std::memory_order_relaxed) != 0 ? 0ULL : 1ULL,
		local_donor_logic_error.load(std::memory_order_relaxed) != 0 ? 0ULL : 1ULL
	};
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, pre_apply, 4, MPI_UINT64_T,
		MPI_MIN, MPI_COMM_WORLD);
#endif
	if(pre_apply[0] == 0ULL)
		throw std::runtime_error("Individual hydro received a delta for an unknown stable cell ID");
	std::uint64_t const radiation_issue_cell = pre_apply[1];
	if(radiation_issue_cell != no_radiation_issue_cell)
	{
		std::uint64_t radiation_issue_mask =
			local_radiation_issue_cell == radiation_issue_cell ?
			local_radiation_issue_mask : 0;
		std::uint64_t radiation_issue_group =
			local_radiation_issue_cell == radiation_issue_cell ?
			static_cast<std::uint64_t>(local_radiation_issue_group) :
			std::numeric_limits<std::uint64_t>::max();
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, &radiation_issue_mask, 1, MPI_UINT64_T,
			MPI_BOR, MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE, &radiation_issue_group, 1, MPI_UINT64_T,
			MPI_MIN, MPI_COMM_WORLD);
#endif
		const std::string group_detail =
			radiation_issue_group != std::numeric_limits<std::uint64_t>::max() ?
			" group " + std::to_string(radiation_issue_group) : "";
		if((radiation_issue_mask & invalid_material_issue) != 0)
		{
			std::uint64_t component_mask = 0;
			Conserved3D const* InvalidState = nullptr;
			std::size_t const InvalidWork = FindOwned(radiation_issue_cell);
			if(InvalidWork != NoWorkIndex)
				InvalidState = &extensives[InvalidWork];
			else if(canonical_index_by_id != nullptr)
			{
				auto const canonical = canonical_index_by_id->find(radiation_issue_cell);
				if(canonical != canonical_index_by_id->end())
					InvalidState = &(*canonical_extensives)[canonical->second];
			}
			if(InvalidState != nullptr)
			{
				component_mask = IndividualHydroInvalidComponentMask(*InvalidState);
				const std::string record_id = std::to_string(rank) + ":" +
					std::to_string(context.event_tick) + ":" + std::to_string(radiation_issue_cell);
				std::ostringstream record;
				record << std::setprecision(17) << "INDIVIDUAL_HYDRO_INVALID_INPUT"
					<< " record_id=" << record_id << " phase=before_flux_application"
					<< " component_mask=" << component_mask
					<< " state=" << *InvalidState << '\n';
				PersistIndividualHydroDiagnosticRecord(record_id, record.str());
			}
#ifdef RICH_MPI
			MPI_Allreduce(MPI_IN_PLACE, &component_mask, 1, MPI_UINT64_T,
				MPI_BOR, MPI_COMM_WORLD);
#endif
			throw std::runtime_error("Individual hydro invalid input before_flux_application for cell ID " +
				std::to_string(radiation_issue_cell) + " component mask " + std::to_string(component_mask));
		}
		throw std::runtime_error(
			"Individual hydro radiation limiter rejected cell ID " +
			std::to_string(radiation_issue_cell) + group_detail +
			" issue mask " + std::to_string(radiation_issue_mask));
	}
	if(pre_apply[3] == 0ULL)
		throw std::logic_error(
			"Individual hydro radiation limiter could not preserve "
			"the pre-event radiation state");
	int const AnyRadiationLimited = (pre_apply[2] == 0ULL) ? 1 : 0;
	if(AnyRadiationLimited != 0)
	{
	if(use_streaming_partial)
	{
		// Materialize full local+remote deltas only on the rare radiation-limited
		// event so the counterpart scale exchange runs verbatim identically.
		const std::size_t work_count = extensives.size();
		work_cell_ids.resize(work_count);
		const std::size_t owned_id_count =
			std::min(norg, std::min(cells.size(), work_count));
		for(std::size_t i = 0; i < owned_id_count; ++i)
			work_cell_ids[i] = cells[i].ID;
		for(auto const& mapping : canonical_work_indices)
			work_cell_ids[mapping.first] = (*canonical_cells)[mapping.second].ID;
		std::vector<PendingIndividualHydroDelta> full_deltas;
		full_deltas.reserve(active_faces.size() * 2 + local_deltas.size());
		for(std::size_t const face : active_faces)
		{
			const auto neighbors = get_face_neighbors(face);
			const bool first_physical =
				neighbors.first < context.cell_time_steps.size() &&
				!tess.IsPointOutsideBox(neighbors.first);
			const bool second_physical =
				neighbors.second < context.cell_time_steps.size() &&
				!tess.IsPointOutsideBox(neighbors.second);
			double face_dt = 0;
			if(first_physical && second_physical)
				face_dt = context.hydroFaceTimeStep(neighbors.first, neighbors.second);
			else if(first_physical)
				face_dt = context.cellTimeStep(neighbors.first);
			else
				face_dt = context.cellTimeStep(neighbors.second);
			Conserved3D delta = fluxes[face] * (face_dt * tess.GetArea(face));
			delta.internal_energy = 0;
			if(neighbors.first < norg)
			{
				PendingIndividualHydroDelta pending;
				pending.cell_index = neighbors.first;
				if(first_physical)
					pending.delta = make_applied_delta(delta, neighbors.first, -1);
				if(second_physical)
				{
					pending.counterpart_cell_id = cells[neighbors.second].ID;
					pending.counterpart_owner = rank;
#ifdef RICH_MPI
					pending.counterpart_owner = point_owner[neighbors.second];
#endif
				}
				full_deltas.push_back(pending);
			}
			if(neighbors.second < norg)
			{
				PendingIndividualHydroDelta pending;
				pending.cell_index = neighbors.second;
				if(second_physical)
					pending.delta = make_applied_delta(delta, neighbors.second, 1);
				if(first_physical)
				{
					pending.counterpart_cell_id = cells[neighbors.first].ID;
					pending.counterpart_owner = rank;
#ifdef RICH_MPI
					pending.counterpart_owner = point_owner[neighbors.first];
#endif
				}
				full_deltas.push_back(pending);
			}
		}
		locally_constructed_delta_count = full_deltas.size();
		full_deltas.insert(full_deltas.end(), local_deltas.begin(), local_deltas.end());
		local_deltas.swap(full_deltas);
		delta_count = local_deltas.size();
		streaming_has_full_deltas = true;
	}
	std::vector<double> radiation_counterpart_scale(local_deltas.size(), 1);
#ifdef RICH_MPI
	std::vector<std::vector<IndividualHydroScale> >
		radiation_scale_outgoing(rank_count);
	std::unordered_map<StableFaceEndpoint, std::size_t,
		StableFaceEndpointHash> radiation_pending_by_endpoint;
	radiation_pending_by_endpoint.reserve(local_deltas.size());
	bool local_radiation_scale_mapping_error = false;
	for(std::size_t pending_index = 0;
		pending_index < local_deltas.size(); ++pending_index)
	{
		const PendingIndividualHydroDelta& pending =
			local_deltas[pending_index];
		if(pending.counterpart_owner < 0)
			continue;
		if(pending.counterpart_owner == rank)
		{
			std::size_t const counterpart = FindOwned(pending.counterpart_cell_id);
			if(counterpart != NoWorkIndex)
				radiation_counterpart_scale[pending_index] =
					radiation_scale[counterpart];
			else if(!IsPassiveCanonicalId(pending.counterpart_cell_id))
				local_radiation_scale_mapping_error = true;
		}
		else if(pending.counterpart_owner < rank_count)
		{
			const StableFaceEndpoint endpoint = {
				work_cell_ids[pending.cell_index],
				pending.counterpart_cell_id};
			if(!radiation_pending_by_endpoint.emplace(
				endpoint, pending_index).second)
				local_radiation_scale_mapping_error = true;
			IndividualHydroScale packet;
			packet.cell_id = pending.counterpart_cell_id;
			packet.counterpart_cell_id =
				work_cell_ids[pending.cell_index];
			packet.scale = radiation_scale[pending.cell_index];
			radiation_scale_outgoing[pending.counterpart_owner].push_back(
				packet);
		}
		else
			local_radiation_scale_mapping_error = true;
	}
	int radiation_scale_mapping_error =
		local_radiation_scale_mapping_error ? 1 : 0;
	MPI_Allreduce(MPI_IN_PLACE, &radiation_scale_mapping_error, 1, MPI_INT,
		MPI_MAX, MPI_COMM_WORLD);
	if(radiation_scale_mapping_error != 0)
		throw std::runtime_error(
			"Individual hydro radiation limiter could not map a face endpoint");
    bool LostIdentityScales = false;
	const std::vector<std::vector<IndividualHydroScale> >
		radiation_scale_incoming = Identity ?
        ExchangeWithDuplicatedPeers(radiation_scale_outgoing, duplicated_procs, LostIdentityScales) :
        (UsePeerExchange ?
            ExchangeWithDuplicatedPeersAndSelf(radiation_scale_outgoing, duplicated_procs, rank, LostIdentityScales) :
            MPI_Exchange_all_to_all(radiation_scale_outgoing, MPI_COMM_WORLD));
	std::vector<unsigned char> received_radiation_scale(
		local_deltas.size(), 0);
	bool local_radiation_scale_packet_error = LostIdentityScales;
	for(const auto& rank_packets : radiation_scale_incoming)
		for(const IndividualHydroScale& packet : rank_packets)
		{
			const StableFaceEndpoint endpoint = {
				packet.cell_id, packet.counterpart_cell_id};
			const auto found =
				radiation_pending_by_endpoint.find(endpoint);
			if(found == radiation_pending_by_endpoint.end() ||
				!std::isfinite(packet.scale) ||
				packet.scale < 0 ||
				packet.scale > 1 ||
				received_radiation_scale[found->second] != 0)
			{
				local_radiation_scale_packet_error = true;
				continue;
			}
			radiation_counterpart_scale[found->second] = packet.scale;
			received_radiation_scale[found->second] = 1;
		}
	for(std::size_t pending_index = 0;
		pending_index < local_deltas.size(); ++pending_index)
		if(local_deltas[pending_index].counterpart_owner >= 0 &&
			local_deltas[pending_index].counterpart_owner != rank &&
			received_radiation_scale[pending_index] == 0)
			local_radiation_scale_packet_error = true;
	int radiation_scale_packet_error =
		local_radiation_scale_packet_error ? 1 : 0;
	MPI_Allreduce(MPI_IN_PLACE, &radiation_scale_packet_error, 1, MPI_INT,
		MPI_MAX, MPI_COMM_WORLD);
	if(radiation_scale_packet_error != 0)
		throw std::runtime_error(
			"Individual hydro radiation limiter received inconsistent face "
			"scales");
#else
	for(std::size_t pending_index = 0;
		pending_index < local_deltas.size(); ++pending_index)
	{
		const PendingIndividualHydroDelta& pending =
			local_deltas[pending_index];
		if(pending.counterpart_owner < 0)
			continue;
		std::size_t const counterpart = FindOwned(pending.counterpart_cell_id);
		if(counterpart != NoWorkIndex)
			radiation_counterpart_scale[pending_index] =
				radiation_scale[counterpart];
		else if(!IsPassiveCanonicalId(pending.counterpart_cell_id))
			throw std::runtime_error(
				"Individual hydro radiation limiter could not map a face "
				"endpoint");
	}
#endif
	VOLT::HostParallelFor("rich.hydro.update", delta_count, [&](std::size_t pending_index)
	{
		PendingIndividualHydroDelta& pending = local_deltas[pending_index];
		bool radiation_outflow = pending.delta.Erad < 0;
		bool radiation_inflow = pending.delta.Erad > 0;
		for(std::size_t group = 0; group < radiation_group_count; ++group)
		{
			radiation_outflow =
				radiation_outflow || pending.delta.Eg[group] < 0;
			radiation_inflow =
				radiation_inflow || pending.delta.Eg[group] > 0;
		}
		double face_scale = 1;
		if(radiation_outflow)
			face_scale = radiation_scale[pending.cell_index];
		else if(radiation_inflow)
			face_scale = radiation_counterpart_scale[pending_index];
		else
			return;
		if(!(face_scale < 1))
			return;
		pending.delta.Erad *= face_scale;
		for(std::size_t group = 0; group < radiation_group_count; ++group)
			pending.delta.Eg[group] *= face_scale;
		pending.delta.Erad_dt *= face_scale;
		pending.delta.Erad_dt_dt *= face_scale;
	});
	}

	std::vector<double> mt_pre_touched_masses;
	bool const mt_individual_active =
		(mass_transfer_tracker_ != nullptr && mass_transfer_tracker_->isEnabled());
	if(mt_individual_active && touched_count > 0)
	{
		mt_pre_touched_masses.resize(touched_count);
		for(std::size_t t = 0; t < touched_count; ++t)
			mt_pre_touched_masses[t] = extensives[TouchedIndices[t]].mass;
	}

	std::vector<double>& serial_old_ek = scratch.serial_old_ek;
	std::vector<double>& serial_old_etherm = scratch.serial_old_etherm;
	std::vector<double>& serial_old_e = scratch.serial_old_e;
	std::vector<std::uint64_t>& serial_invalid_mask = scratch.serial_invalid_mask;
	DefaultExtensiveUpdaterArrays* data_ptr = nullptr;
	const std::size_t K = extensive::fields;
	if(use_streaming_partial)
	{
		arrays_.reset();
		if(touched_count > 0)
		{
			serial_old_ek.resize(touched_count);
			serial_old_etherm.resize(touched_count);
			serial_old_e.resize(touched_count);
			serial_invalid_mask.resize(touched_count);
			for(std::size_t t = 0; t < touched_count; ++t)
			{
				Conserved3D const& ext = extensives[TouchedIndices[t]];
				serial_old_ek[t] = 0.5 * (ext.momentum.x * ext.momentum.x + ext.momentum.y * ext.momentum.y +
					ext.momentum.z * ext.momentum.z) / ext.mass;
				serial_old_etherm[t] = ext.internal_energy;
				serial_old_e[t] = ext.energy;
			}
			if(!streaming_has_full_deltas)
			{
				double face_delta[extensive::fields];
				for(std::size_t const face : active_faces)
				{
					const auto neighbors = get_face_neighbors(face);
					const bool first_physical =
						neighbors.first < context.cell_time_steps.size() &&
						!tess.IsPointOutsideBox(neighbors.first);
					const bool second_physical =
						neighbors.second < context.cell_time_steps.size() &&
						!tess.IsPointOutsideBox(neighbors.second);
					double face_dt = 0;
					if(first_physical && second_physical)
						face_dt = context.hydroFaceTimeStep(neighbors.first, neighbors.second);
					else if(first_physical)
						face_dt = context.cellTimeStep(neighbors.first);
					else
						face_dt = context.cellTimeStep(neighbors.second);
					const double dt_area = face_dt * tess.GetArea(face);
					ToFields(fluxes[face], face_delta);
					for(std::size_t k = 0; k < extensive::fields; ++k)
						face_delta[k] *= dt_area;
					face_delta[extensive::InternalEnergy] = 0.0;
					if(neighbors.first < norg && first_physical)
						ApplyFaceToConserved(extensives[neighbors.first], face_delta,
							cells[neighbors.first].velocity, true);
					if(neighbors.second < norg && second_physical)
						ApplyFaceToConserved(extensives[neighbors.second], face_delta,
							cells[neighbors.second].velocity, false);
				}
			}
			for(PendingIndividualHydroDelta const& pending : local_deltas)
			{
				Conserved3D& ext = extensives[pending.cell_index];
				const Conserved3D& d = pending.delta;
				ext.mass += d.mass;
				ext.momentum.x += d.momentum.x;
				ext.momentum.y += d.momentum.y;
				ext.momentum.z += d.momentum.z;
				ext.energy += d.energy;
				ext.internal_energy += d.internal_energy;
				ext.Erad += d.Erad;
				ext.Erad_dt += d.Erad_dt;
				ext.Erad_dt_dt += d.Erad_dt_dt;
				for(std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
					ext.Eg[g] += d.Eg[g];
				for(std::size_t tr = 0; tr < MAX_TRACERS; ++tr)
					ext.tracers[tr] += d.tracers[tr];
			}
			for(std::size_t t = 0; t < touched_count; ++t)
				serial_invalid_mask[t] = IndividualHydroInvalidComponentMask(extensives[TouchedIndices[t]]);
		}
	}
	else if(serial_update)
	{
		arrays_.reset();
		if(touched_count > 0)
		{
			serial_old_ek.resize(touched_count);
			serial_old_etherm.resize(touched_count);
			serial_old_e.resize(touched_count);
			serial_invalid_mask.resize(touched_count);
			for(std::size_t t = 0; t < touched_count; ++t)
			{
				Conserved3D& ext = extensives[TouchedIndices[t]];
				serial_old_ek[t] = 0.5 * (ext.momentum.x * ext.momentum.x + ext.momentum.y * ext.momentum.y +
					ext.momentum.z * ext.momentum.z) / ext.mass;
				serial_old_etherm[t] = ext.internal_energy;
				serial_old_e[t] = ext.energy;
				for(std::size_t pos = delta_offsets[t]; pos < delta_offsets[t + 1]; ++pos)
				{
					const Conserved3D& d = local_deltas[delta_indices[pos]].delta;
					ext.mass += d.mass;
					ext.momentum.x += d.momentum.x;
					ext.momentum.y += d.momentum.y;
					ext.momentum.z += d.momentum.z;
					ext.energy += d.energy;
					ext.internal_energy += d.internal_energy;
					ext.Erad += d.Erad;
					ext.Erad_dt += d.Erad_dt;
					ext.Erad_dt_dt += d.Erad_dt_dt;
					for(std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
						ext.Eg[g] += d.Eg[g];
					for(std::size_t tr = 0; tr < MAX_TRACERS; ++tr)
						ext.tracers[tr] += d.tracers[tr];
				}
				serial_invalid_mask[t] = IndividualHydroInvalidComponentMask(ext);
			}
		}
	}
	else
	{
		if(!arrays_)
			arrays_ = std::make_shared<DefaultExtensiveUpdaterArrays>();
		data_ptr = arrays_.get();
		DefaultExtensiveUpdaterArrays& data = *data_ptr;
		if(touched_count > 0)
		{
			data.indDeltaOffsets.resize(touched_count + 1, VOLT::uninitialized);
			data.indDeltaIndices.resize(delta_count, VOLT::uninitialized);
			data.indDeltas.resize(delta_count * K, VOLT::uninitialized);
			data.indExtensives.resize(touched_count * K, VOLT::uninitialized);
			data.indOldEk.clear();
			data.indOldEk.resize(touched_count, VOLT::uninitialized);
			data.indOldEtherm.clear();
			data.indOldEtherm.resize(touched_count, VOLT::uninitialized);
			data.indOldE.clear();
			data.indOldE.resize(touched_count, VOLT::uninitialized);
			data.indInvalidMask.clear();
			data.indInvalidMask.resize(touched_count, VOLT::uninitialized);

			VOLT::vector<std::size_t>& flat_offsets = data.indDeltaOffsets;
			VOLT::HostParallelFor("rich.hydro.update", touched_count + 1, [&](std::size_t t)
			{
				flat_offsets[t] = delta_offsets[t];
			});
			VOLT::vector<std::size_t>& flat_indices = data.indDeltaIndices;
			VOLT::vector<double>& flat_deltas = data.indDeltas;
			VOLT::HostParallelFor("rich.hydro.update", delta_count, [&](std::size_t p)
			{
				flat_indices[p] = delta_indices[p];
				ToFields(local_deltas[p].delta, flat_deltas.data() + p * K);
			});
			VOLT::vector<double>& flat_extensives = data.indExtensives;
			VOLT::HostParallelFor("rich.hydro.update", touched_count, [&](std::size_t t)
			{
				ToFields(extensives[TouchedIndices[t]], flat_extensives.data() + t * K);
			});

			// VOLT Stage 1: apply CSR deltas in exact local-face then ascending-rank order and validate pre-sync state
			{
				VOLT::Stage stage("rich.hydro.update");
				extensive::IndividualApplyAndCheck kernel;
				kernel.deltaOffsets = stage.Read(data.indDeltaOffsets);
				kernel.deltaIndices = stage.Read(data.indDeltaIndices);
				kernel.deltas = stage.Read(data.indDeltas);
				kernel.extensives = stage.Write(data.indExtensives);
				kernel.oldEk = stage.Write(data.indOldEk);
				kernel.oldEtherm = stage.Write(data.indOldEtherm);
				kernel.oldE = stage.Write(data.indOldE);
				kernel.invalidMask = stage.Write(data.indInvalidMask);
				stage.For(touched_count, kernel);
			}
		}
	}

	constexpr std::uint64_t no_invalid_id = std::numeric_limits<std::uint64_t>::max();
	struct LocalInvalidInfo
	{
		std::uint64_t cell_id = no_invalid_id;
		std::uint64_t mass_cell_id = no_invalid_id;
		std::size_t mass_index = std::numeric_limits<std::size_t>::max();
		std::uint64_t component_mask = 0;
		std::uint64_t group = no_invalid_id;
	};
	auto scan_local_invalid = [&]() -> LocalInvalidInfo
	{
		LocalInvalidInfo info;
		if(touched_count == 0)
			return info;
		const std::uint64_t* masks_ptr = serial_update
			? serial_invalid_mask.data()
			: std::as_const(data_ptr->indInvalidMask).data();
		const double* flat_ext_ptr = nullptr;
		for(std::size_t t = 0; t < touched_count; ++t)
		{
			std::uint64_t const component_mask = masks_ptr[t];
			if(component_mask == 0)
				continue;
			std::size_t const i = TouchedIndices[t];
			std::uint64_t cell_invalid_group = no_invalid_id;
			if((component_mask & 8) != 0)
			{
				if(serial_update)
				{
					for(std::size_t group = 0; group < radiation_group_count; ++group)
						if(!std::isfinite(extensives[i].Eg[group]) ||
							extensives[i].Eg[group] < 0)
						{
							cell_invalid_group =
								std::min(cell_invalid_group,
									static_cast<std::uint64_t>(group));
						}
				}
				else
				{
					if(flat_ext_ptr == nullptr)
						flat_ext_ptr = std::as_const(data_ptr->indExtensives).data();
					const double* e = flat_ext_ptr + t * extensive::fields;
					for(std::size_t group = 0; group < radiation_group_count; ++group)
						if(!std::isfinite(e[extensive::FirstGroup + group]) ||
							e[extensive::FirstGroup + group] < 0)
						{
							cell_invalid_group =
								std::min(cell_invalid_group,
									static_cast<std::uint64_t>(group));
						}
				}
			}
			const std::uint64_t cell_id = static_cast<std::uint64_t>(
				(use_streaming_partial && !streaming_has_full_deltas)
					? (i < norg ? cells[i].ID : (*canonical_cells)[WorkToCanonical[i]].ID)
					: work_cell_ids[i]);
			if((component_mask & 16) != 0 &&
				cell_id < info.mass_cell_id)
			{
				info.mass_cell_id = cell_id;
				info.mass_index = i;
			}
			if(cell_id < info.cell_id)
			{
				info.cell_id = cell_id;
				info.component_mask = component_mask;
				info.group = cell_invalid_group;
			}
			else if(cell_id == info.cell_id)
			{
				info.component_mask |= component_mask;
				info.group = std::min(info.group, cell_invalid_group);
			}
		}
		return info;
	};

	const LocalInvalidInfo before_info = scan_local_invalid();
	LocalInvalidInfo after_info;
	bool ran_stage2 = false;
	// Stage 2: run exact 0.95-1.05 dual-energy synchronization locally whenever
	// Stage 1 produced no local invalid cell, fusing before+after checks into
	// one 2-element MPI_Allreduce (identical to the Identity fast path).
	if(before_info.cell_id == no_invalid_id)
	{
		if(touched_count > 0)
		{
			if(serial_update)
			{
				for(std::size_t t = 0; t < touched_count; ++t)
				{
					Conserved3D& ext = extensives[TouchedIndices[t]];
					const double dEtherm = ext.internal_energy - serial_old_etherm[t];
					const double Eknew = 0.5 * (ext.momentum.x * ext.momentum.x + ext.momentum.y * ext.momentum.y +
						ext.momentum.z * ext.momentum.z) / ext.mass;
					const double dEk = Eknew - serial_old_ek[t];
					const double dE = ext.energy - serial_old_e[t];
					if(dEtherm * (dE - dEk) > 0 &&
						std::abs(dEtherm) > 0.95 * std::abs(dE - dEk) &&
						std::abs(dEtherm) < 1.05 * std::abs(dE - dEk))
					{
						const double synchronized_internal_energy = ext.energy - Eknew;
						if(synchronized_internal_energy > 0 && std::isfinite(synchronized_internal_energy))
						{
							ext.internal_energy = synchronized_internal_energy;
						}
					}
					serial_invalid_mask[t] = IndividualHydroInvalidComponentMask(ext);
				}
			}
			else
			{
				DefaultExtensiveUpdaterArrays& data = *data_ptr;
				{
					VOLT::Stage stage("rich.hydro.update");
					extensive::IndividualSyncDualEnergy kernel;
					kernel.oldEk = stage.Read(data.indOldEk);
					kernel.oldEtherm = stage.Read(data.indOldEtherm);
					kernel.oldE = stage.Read(data.indOldE);
					kernel.extensives = stage.Write(data.indExtensives);
					kernel.invalidMask = stage.Write(data.indInvalidMask);
					stage.For(touched_count, kernel);
				}
				const VOLT::vector<double>& updated = data.indExtensives;
				VOLT::HostParallelFor("rich.hydro.update", touched_count, [&](std::size_t t)
				{
					FromFields(updated.data() + t * K, extensives[TouchedIndices[t]]);
				});
			}
		}
		ran_stage2 = true;
		after_info = scan_local_invalid();
	}

	std::uint64_t global_invalid_ids[2] = {
		before_info.cell_id, after_info.cell_id};
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, global_invalid_ids, 2, MPI_UINT64_T,
		MPI_MIN, MPI_COMM_WORLD);
#endif
	if(global_invalid_ids[0] != no_invalid_id ||
		global_invalid_ids[1] != no_invalid_id)
	{
		bool const is_before = (global_invalid_ids[0] != no_invalid_id);
		char const* const phase = is_before
			? "before_dual_energy_synchronization"
			: "after_dual_energy_synchronization";
		LocalInvalidInfo const& local_info = is_before ? before_info : after_info;
		std::uint64_t const invalid_cell_id =
			is_before ? global_invalid_ids[0] : global_invalid_ids[1];
		std::uint64_t invalid_component_mask =
			local_info.cell_id == invalid_cell_id ? local_info.component_mask : 0;
		std::uint64_t invalid_group =
			local_info.cell_id == invalid_cell_id ? local_info.group : no_invalid_id;
		std::uint64_t invalid_mass_cell_id = local_info.mass_cell_id;
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, &invalid_component_mask, 1,
			MPI_UINT64_T, MPI_BOR, MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE, &invalid_group, 1,
			MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE, &invalid_mass_cell_id, 1,
			MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
#endif
		if(!serial_update && !ran_stage2 && touched_count > 0 && data_ptr != nullptr)
		{
			const VOLT::vector<double>& updated = data_ptr->indExtensives;
			VOLT::HostParallelFor("rich.hydro.update", touched_count, [&](std::size_t t)
			{
				FromFields(updated.data() + t * extensive::fields, extensives[TouchedIndices[t]]);
			});
		}
		if(local_info.mass_cell_id == invalid_mass_cell_id &&
			local_info.mass_index < extensives.size())
		{
			if(use_streaming_partial && !streaming_has_full_deltas)
			{
				const std::size_t work_count = extensives.size();
				work_cell_ids.resize(work_count);
				const std::size_t owned_id_count =
					std::min(norg, std::min(cells.size(), work_count));
				for(std::size_t i = 0; i < owned_id_count; ++i)
					work_cell_ids[i] = cells[i].ID;
				for(auto const& mapping : canonical_work_indices)
					work_cell_ids[mapping.first] = (*canonical_cells)[mapping.second].ID;
				const std::size_t bad_idx = local_info.mass_index;
				std::vector<PendingIndividualHydroDelta> diag_deltas;
				for(std::size_t const face : active_faces)
				{
					const auto neighbors = get_face_neighbors(face);
					const bool is_first = (neighbors.first == bad_idx && bad_idx < norg);
					const bool is_second = (neighbors.second == bad_idx && bad_idx < norg);
					if(!is_first && !is_second)
						continue;
					const bool first_physical =
						neighbors.first < context.cell_time_steps.size() &&
						!tess.IsPointOutsideBox(neighbors.first);
					const bool second_physical =
						neighbors.second < context.cell_time_steps.size() &&
						!tess.IsPointOutsideBox(neighbors.second);
					double face_dt = 0;
					if(first_physical && second_physical)
						face_dt = context.hydroFaceTimeStep(neighbors.first, neighbors.second);
					else if(first_physical)
						face_dt = context.cellTimeStep(neighbors.first);
					else
						face_dt = context.cellTimeStep(neighbors.second);
					Conserved3D delta = fluxes[face] * (face_dt * tess.GetArea(face));
					delta.internal_energy = 0;
					if(is_first)
					{
						PendingIndividualHydroDelta pending;
						pending.cell_index = neighbors.first;
						if(first_physical)
							pending.delta = make_applied_delta(delta, neighbors.first, -1);
						if(second_physical)
						{
							pending.counterpart_cell_id = cells[neighbors.second].ID;
							pending.counterpart_owner = rank;
#ifdef RICH_MPI
							pending.counterpart_owner = point_owner[neighbors.second];
#endif
						}
						diag_deltas.push_back(pending);
					}
					if(is_second)
					{
						PendingIndividualHydroDelta pending;
						pending.cell_index = neighbors.second;
						if(second_physical)
							pending.delta = make_applied_delta(delta, neighbors.second, 1);
						if(first_physical)
						{
							pending.counterpart_cell_id = cells[neighbors.first].ID;
							pending.counterpart_owner = rank;
#ifdef RICH_MPI
							pending.counterpart_owner = point_owner[neighbors.first];
#endif
						}
						diag_deltas.push_back(pending);
					}
				}
				const std::size_t diag_local_count = diag_deltas.size();
				for(PendingIndividualHydroDelta const& pending : local_deltas)
					if(pending.cell_index == bad_idx)
						diag_deltas.push_back(pending);
				report_applied_individual_hydro_deltas(diag_deltas,
					diag_local_count, fluxes, tess, context,
					cells, extensives, work_cell_ids, edge_velocities,
					point_velocities, interp_values, bad_idx,
					phase, rank);
			}
			else
			{
				report_applied_individual_hydro_deltas(local_deltas,
					locally_constructed_delta_count, fluxes, tess, context,
					cells, extensives, work_cell_ids, edge_velocities,
					point_velocities, interp_values, local_info.mass_index,
					phase, rank);
			}
		}
		if(invalid_mass_cell_id != invalid_cell_id &&
			local_info.cell_id == invalid_cell_id)
		{
			auto const PersistInvalid = [&](std::size_t i) -> bool
			{
				const std::uint64_t cid = static_cast<std::uint64_t>(
					(use_streaming_partial && !streaming_has_full_deltas)
						? (i < norg ? cells[i].ID : (*canonical_cells)[WorkToCanonical[i]].ID)
						: work_cell_ids[i]);
				if(cid != invalid_cell_id)
					return false;
				const std::string record_id = std::to_string(rank) + ":" +
					std::to_string(context.event_tick) + ":" + std::to_string(invalid_cell_id);
				std::ostringstream record;
				record << std::setprecision(17) << "INDIVIDUAL_HYDRO_INVALID_STATE"
					<< " record_id=" << record_id << " phase=" << phase
					<< " component_mask=" << invalid_component_mask
					<< " state=" << extensives[i] << '\n';
				PersistIndividualHydroDiagnosticRecord(record_id, record.str());
				return true;
			};
			for(std::size_t const i : TouchedIndices)
				if(PersistInvalid(i))
					break;
		}
#ifdef RICH_MPI
		MPI_Barrier(MPI_COMM_WORLD);
#endif
		const std::string group_detail =
			invalid_group != no_invalid_id ?
			" group " + std::to_string(invalid_group) : "";
		throw std::runtime_error(
			"Individual hydro update produced an invalid "
			"state " + std::string(phase) + " for cell ID " +
			std::to_string(invalid_cell_id) + group_detail +
			" component mask " +
			std::to_string(invalid_component_mask));
	}
	if(canonical_extensives != nullptr)
	{
		std::vector<std::pair<std::size_t, std::size_t> >& write_targets =
			scratch.write_targets;
		write_targets.clear();
		write_targets.reserve(touched_count);
		if(Identity)
		{
			for(std::size_t const WorkIndex : TouchedIndices)
				if(WorkIndex < canonical_count)
					write_targets.emplace_back(WorkIndex, WorkIndex);
		}
		else
		{
			for(std::size_t const WorkIndex : TouchedIndices)
			{
				if(WorkIndex >= WorkToCanonical.size())
					continue;
				std::size_t const CanonicalIndex = WorkToCanonical[WorkIndex];
				if(CanonicalIndex == NoWorkIndex)
					continue;
				write_targets.emplace_back(WorkIndex, CanonicalIndex);
			}
		}
		LastCanonicalWrites_.resize(write_targets.size());
		if(serial_update)
		{
			for(std::size_t k = 0; k < write_targets.size(); ++k)
			{
				std::size_t const WorkIndex = write_targets[k].first;
				std::size_t const CanonicalIndex = write_targets[k].second;
				Conserved3D& Canonical = (*canonical_extensives)[CanonicalIndex];
				LastCanonicalWrites_[k] = {CanonicalIndex, Canonical.mass,
					Canonical.energy, Canonical.internal_energy};
				Canonical = extensives[WorkIndex];
			}
		}
		else
		{
			VOLT::HostParallelFor("rich.hydro.update", write_targets.size(), [&](std::size_t k)
			{
				std::size_t const WorkIndex = write_targets[k].first;
				std::size_t const CanonicalIndex = write_targets[k].second;
				Conserved3D& Canonical = (*canonical_extensives)[CanonicalIndex];
				LastCanonicalWrites_[k] = {CanonicalIndex, Canonical.mass,
					Canonical.energy, Canonical.internal_energy};
				Canonical = extensives[WorkIndex];
			});
		}
		LastCanonicalWritesComplete_ = true;
	}
	if(mt_individual_active)
	{
		auto const mt_get_cell_id = [&](std::size_t work_idx) -> std::uint64_t
		{
			if(use_streaming_partial && !streaming_has_full_deltas)
				return static_cast<std::uint64_t>(
					work_idx < norg ? cells[work_idx].ID : (*canonical_cells)[WorkToCanonical[work_idx]].ID);
			return static_cast<std::uint64_t>(work_cell_ids[work_idx]);
		};

		std::vector<std::pair<std::uint64_t, double>> mt_pre_masses;
		mt_pre_masses.reserve(touched_count);
		for(std::size_t t = 0; t < touched_count; ++t)
			mt_pre_masses.emplace_back(mt_get_cell_id(TouchedIndices[t]), mt_pre_touched_masses[t]);

		std::vector<MassTransferEntry> mt_transfers;
		mt_transfers.reserve(active_faces.size() + local_deltas.size());

		if(use_streaming_partial && !streaming_has_full_deltas)
		{
			// Locally applied face updates for owned endpoints (< norg)
			for(std::size_t const face : active_faces)
			{
				auto const nb = get_face_neighbors(face);
				bool const f_phys =
					nb.first < context.cell_time_steps.size() && !tess.IsPointOutsideBox(nb.first);
				bool const s_phys =
					nb.second < context.cell_time_steps.size() && !tess.IsPointOutsideBox(nb.second);
				if(!f_phys && !s_phys)
					continue;
				double f_dt = 0.0;
				if(f_phys && s_phys)
					f_dt = context.hydroFaceTimeStep(nb.first, nb.second);
				else if(f_phys)
					f_dt = context.cellTimeStep(nb.first);
				else
					f_dt = context.cellTimeStep(nb.second);
				double const dm_raw = fluxes[face].mass * (f_dt * tess.GetArea(face));
				if(dm_raw == 0.0 || !std::isfinite(dm_raw))
					continue;

				bool const f_owned = nb.first < norg;
				bool const s_owned = nb.second < norg;
				if(f_phys && s_phys)
				{
					if(dm_raw > 0.0 && f_owned)
					{
						MassTransferEntry e;
						e.donor_cell_id = static_cast<std::uint64_t>(cells[nb.first].ID);
						e.receiver_cell_id = static_cast<std::uint64_t>(cells[nb.second].ID);
						e.mass = dm_raw;
						e.donor_owner_rank = rank;
#ifdef RICH_MPI
						e.receiver_owner_rank = point_owner[nb.second];
#else
						e.receiver_owner_rank = rank;
#endif
						e.kind = static_cast<std::uint8_t>(MassTransferKind::InteriorFace);
						e.face_centroid = tess.FaceCM(face);
						mt_transfers.push_back(e);
					}
					else if(dm_raw < 0.0 && s_owned)
					{
						MassTransferEntry e;
						e.donor_cell_id = static_cast<std::uint64_t>(cells[nb.second].ID);
						e.receiver_cell_id = static_cast<std::uint64_t>(cells[nb.first].ID);
						e.mass = -dm_raw;
						e.donor_owner_rank = rank;
#ifdef RICH_MPI
						e.receiver_owner_rank = point_owner[nb.first];
#else
						e.receiver_owner_rank = rank;
#endif
						e.kind = static_cast<std::uint8_t>(MassTransferKind::InteriorFace);
						e.face_centroid = tess.FaceCM(face);
						mt_transfers.push_back(e);
					}
				}
				else if(f_phys && !s_phys && f_owned)
				{
					Vector3D const outward = tess.GetMeshPoint(nb.second) - tess.GetMeshPoint(nb.first);
					MassTransferEntry e;
					e.boundary_tag = MassTransferTracker::ComputeBoundaryTag(outward);
					e.face_centroid = tess.FaceCM(face);
					if(dm_raw > 0.0)
					{
						e.donor_cell_id = static_cast<std::uint64_t>(cells[nb.first].ID);
						e.receiver_cell_id = MassTransferTracker::kBoundaryCellId;
						e.mass = dm_raw;
						e.donor_owner_rank = rank;
						e.receiver_owner_rank = -1;
						e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryOutflow);
					}
					else
					{
						e.donor_cell_id = MassTransferTracker::kBoundaryCellId;
						e.receiver_cell_id = static_cast<std::uint64_t>(cells[nb.first].ID);
						e.mass = -dm_raw;
						e.donor_owner_rank = -1;
						e.receiver_owner_rank = rank;
						e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryInflow);
					}
					mt_transfers.push_back(e);
				}
				else if(s_phys && !f_phys && s_owned)
				{
					Vector3D const outward = tess.GetMeshPoint(nb.first) - tess.GetMeshPoint(nb.second);
					MassTransferEntry e;
					e.boundary_tag = MassTransferTracker::ComputeBoundaryTag(outward);
					e.face_centroid = tess.FaceCM(face);
					if(dm_raw < 0.0)
					{
						e.donor_cell_id = static_cast<std::uint64_t>(cells[nb.second].ID);
						e.receiver_cell_id = MassTransferTracker::kBoundaryCellId;
						e.mass = -dm_raw;
						e.donor_owner_rank = rank;
						e.receiver_owner_rank = -1;
						e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryOutflow);
					}
					else
					{
						e.donor_cell_id = MassTransferTracker::kBoundaryCellId;
						e.receiver_cell_id = static_cast<std::uint64_t>(cells[nb.second].ID);
						e.mass = dm_raw;
						e.donor_owner_rank = -1;
						e.receiver_owner_rank = rank;
						e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryInflow);
					}
					mt_transfers.push_back(e);
				}
			}
			// Incoming MPI and self-routed non-target IndividualHydroDelta packets:
			// record strictly when this owned cell is the donor (delta.mass < 0).
			for(PendingIndividualHydroDelta const& pending : local_deltas)
			{
				double const dm_applied = pending.delta.mass;
				if(dm_applied == 0.0 || !std::isfinite(dm_applied))
					continue;
				std::uint64_t const my_cid = mt_get_cell_id(pending.cell_index);
				if(pending.counterpart_owner >= 0)
				{
					if(dm_applied < 0.0)
					{
						MassTransferEntry e;
						e.donor_cell_id = my_cid;
						e.receiver_cell_id = static_cast<std::uint64_t>(pending.counterpart_cell_id);
						e.mass = -dm_applied;
						e.donor_owner_rank = rank;
						e.receiver_owner_rank = pending.counterpart_owner;
						e.kind = static_cast<std::uint8_t>(MassTransferKind::InteriorFace);
						mt_transfers.push_back(e);
					}
				}
				else
				{
					MassTransferEntry e;
					if(dm_applied < 0.0)
					{
						e.donor_cell_id = my_cid;
						e.receiver_cell_id = MassTransferTracker::kBoundaryCellId;
						e.mass = -dm_applied;
						e.donor_owner_rank = rank;
						e.receiver_owner_rank = -1;
						e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryOutflow);
					}
					else
					{
						e.donor_cell_id = MassTransferTracker::kBoundaryCellId;
						e.receiver_cell_id = my_cid;
						e.mass = dm_applied;
						e.donor_owner_rank = -1;
						e.receiver_owner_rank = rank;
						e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryInflow);
					}
					mt_transfers.push_back(e);
				}
			}
		}
		else
		{
			// Full local_deltas path (includes both local and MPI-received IndividualHydroDelta):
			// interior transfers recorded strictly on donor side (delta.mass < 0).
			for(PendingIndividualHydroDelta const& pending : local_deltas)
			{
				if(pending.counterpart_owner < 0)
					continue;
				double const dm_applied = pending.delta.mass;
				if(!(dm_applied < 0.0) || !std::isfinite(dm_applied))
					continue;
				MassTransferEntry e;
				e.donor_cell_id = mt_get_cell_id(pending.cell_index);
				e.receiver_cell_id = static_cast<std::uint64_t>(pending.counterpart_cell_id);
				e.mass = -dm_applied;
				e.donor_owner_rank = rank;
				e.receiver_owner_rank = pending.counterpart_owner;
				e.kind = static_cast<std::uint8_t>(MassTransferKind::InteriorFace);
				mt_transfers.push_back(e);
			}
			// Outer physical boundary faces are always local in active_faces and provide exact centroid + tag.
			for(std::size_t const face : active_faces)
			{
				auto const nb = get_face_neighbors(face);
				bool const f_phys =
					nb.first < context.cell_time_steps.size() && !tess.IsPointOutsideBox(nb.first);
				bool const s_phys =
					nb.second < context.cell_time_steps.size() && !tess.IsPointOutsideBox(nb.second);
				if(f_phys == s_phys)
					continue;
				double const f_dt = f_phys ? context.cellTimeStep(nb.first) : context.cellTimeStep(nb.second);
				double const dm_raw = fluxes[face].mass * (f_dt * tess.GetArea(face));
				if(dm_raw == 0.0 || !std::isfinite(dm_raw))
					continue;
				if(f_phys && nb.first < norg)
				{
					Vector3D const outward = tess.GetMeshPoint(nb.second) - tess.GetMeshPoint(nb.first);
					MassTransferEntry e;
					e.boundary_tag = MassTransferTracker::ComputeBoundaryTag(outward);
					e.face_centroid = tess.FaceCM(face);
					if(dm_raw > 0.0)
					{
						e.donor_cell_id = static_cast<std::uint64_t>(cells[nb.first].ID);
						e.receiver_cell_id = MassTransferTracker::kBoundaryCellId;
						e.mass = dm_raw;
						e.donor_owner_rank = rank;
						e.receiver_owner_rank = -1;
						e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryOutflow);
					}
					else
					{
						e.donor_cell_id = MassTransferTracker::kBoundaryCellId;
						e.receiver_cell_id = static_cast<std::uint64_t>(cells[nb.first].ID);
						e.mass = -dm_raw;
						e.donor_owner_rank = -1;
						e.receiver_owner_rank = rank;
						e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryInflow);
					}
					mt_transfers.push_back(e);
				}
				else if(s_phys && nb.second < norg)
				{
					Vector3D const outward = tess.GetMeshPoint(nb.first) - tess.GetMeshPoint(nb.second);
					MassTransferEntry e;
					e.boundary_tag = MassTransferTracker::ComputeBoundaryTag(outward);
					e.face_centroid = tess.FaceCM(face);
					if(dm_raw < 0.0)
					{
						e.donor_cell_id = static_cast<std::uint64_t>(cells[nb.second].ID);
						e.receiver_cell_id = MassTransferTracker::kBoundaryCellId;
						e.mass = -dm_raw;
						e.donor_owner_rank = rank;
						e.receiver_owner_rank = -1;
						e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryOutflow);
					}
					else
					{
						e.donor_cell_id = MassTransferTracker::kBoundaryCellId;
						e.receiver_cell_id = static_cast<std::uint64_t>(cells[nb.second].ID);
						e.mass = dm_raw;
						e.donor_owner_rank = -1;
						e.receiver_owner_rank = rank;
						e.kind = static_cast<std::uint8_t>(MassTransferKind::BoundaryInflow);
					}
					mt_transfers.push_back(e);
				}
			}
		}

		double const mt_dt = std::max(0.0, context.event_time - context.previous_event_time);
		mass_transfer_tracker_->recordHydroSubstep(
			time, mt_dt, 1.0, std::move(mt_pre_masses), std::move(mt_transfers));
	}
	extensives.resize(norg);
}

void DefaultExtensiveUpdater::operator()(const vector<Conserved3D>& fluxes, const Tessellation3D& tess,
	const double dt, const vector<ComputationalCell3D>& cells, vector<Conserved3D>& extensives, double time,
				 std::vector<Vector3D> const& /*face_vel*/,
				 const vector<Vector3D>& /*point_velocities*/,
				 std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > const& /*interp_values*/) const
{
	size_t N = tess.GetPointNo();
	size_t Nfluxes = fluxes.size();
#ifdef RICH_DEBUG
	VOLT::HostParallelFor("rich.hydro.update", Nfluxes, [&](size_t i)
	{
		size_t n0 = tess.GetFaceNeighbors(i).first;
		size_t n1 = tess.GetFaceNeighbors(i).second;
		bool good = true;
		if (!std::isfinite(fluxes[i].energy))
			good = false;
		if (!std::isfinite(fluxes[i].internal_energy))
			good = false;
		if (!std::isfinite(fluxes[i].momentum.x))
			good = false;
		if (!std::isfinite(fluxes[i].momentum.y))
			good = false;
		if (!std::isfinite(fluxes[i].momentum.z))
			good = false;
		if (!std::isfinite(fluxes[i].mass))
			good = false;
		for (size_t j = 0; j < fluxes[i].tracers.size(); ++j)
		{
			if (!std::isfinite(fluxes[i].tracers[j]))
				good = false;
		}
		if (!good)
		{
			UniversalError eo("Bad flux");
			eo.addEntry("Face index", i);
			eo.addEntry("Area", tess.GetArea(i));
			eo.addEntry("First neigh", n0);
			eo.addEntry("Second neigh", n1);
			eo.addEntry("Norg", N);
			eo.addEntry("Energy flux", fluxes[i].energy);
			eo.addEntry("Internal Energy flux", fluxes[i].internal_energy);
			eo.addEntry("Mass flux", fluxes[i].mass);
			eo.addEntry("Momentum x flux", fluxes[i].momentum.x);
			eo.addEntry("Momentum y flux", fluxes[i].momentum.y);
			eo.addEntry("Momentum z flux", fluxes[i].momentum.z);
			for (size_t j = 0; j < fluxes[i].tracers.size(); ++j)
				eo.addEntry("Tracer flux", fluxes[i].tracers[j]);
			eo.addEntry("Left cell density", cells[n0].density);
			eo.addEntry("Left cell pressure", cells[n0].pressure);
			eo.addEntry("Left cell Vx", cells[n0].velocity.x);
			eo.addEntry("Left cell Vy", cells[n0].velocity.y);
			eo.addEntry("Left cell Vz", cells[n0].velocity.z);
			eo.addEntry("Left cell internal energy", cells[n0].internal_energy);
			eo.addEntry("Left cell ID", cells[n0].ID);
			eo.addEntry("Right cell density", cells[n1].density);
			eo.addEntry("Right cell pressure", cells[n1].pressure);
			eo.addEntry("Right cell Vx", cells[n1].velocity.x);
			eo.addEntry("Right cell Vy", cells[n1].velocity.y);
			eo.addEntry("Right cell Vz", cells[n1].velocity.z);
			eo.addEntry("Right cell internal energy", cells[n1].internal_energy);
			eo.addEntry("Right cell ID", cells[n1].ID);
			throw eo;
		}
	});
#endif
	bool const mt_active =
		(mass_transfer_tracker_ != nullptr && mass_transfer_tracker_->isEnabled());
	if (N == 0)
	{
		extensives.resize(0);
		if (mt_active)
		{
			std::vector<double> const empty_pre;
			RecordGlobalMassTransfers(*mass_transfer_tracker_, mass_transfer_stage_weight_,
				fluxes, tess, dt, time, cells, empty_pre);
		}
		return;
	}
	std::vector<double> mt_pre_masses;
	if (mt_active)
	{
		mt_pre_masses.resize(N);
		for (size_t i = 0; i < N; ++i)
			mt_pre_masses[i] = extensives[i].mass;
	}
	if (ExtensiveUpdateRunsSerial())
	{
		arrays_.reset();
		std::vector<double> oldEk(N), oldEtherm(N), oldE(N);
		for (size_t i = 0; i < N; ++i)
		{
			const Conserved3D &ext = extensives[i];
			oldEk[i] = 0.5 * (ext.momentum.x * ext.momentum.x + ext.momentum.y * ext.momentum.y +
				ext.momentum.z * ext.momentum.z) / ext.mass;
			oldEtherm[i] = ext.internal_energy;
			oldE[i] = ext.energy;
		}
		double delta[extensive::fields];
		for (size_t face = 0; face < Nfluxes; ++face)
		{
			const auto neighbors = tess.GetFaceNeighbors(face);
			const bool has_first = neighbors.first < N;
			const bool has_second = neighbors.second < N;
			if (!has_first && !has_second)
				continue;
			ToFields(fluxes[face], delta);
			extensive::FaceDelta(delta, dt, tess.GetArea(face));
			if (has_first)
				ApplyFaceToConserved(extensives[neighbors.first], delta, cells[neighbors.first].velocity, true);
			if (has_second)
				ApplyFaceToConserved(extensives[neighbors.second], delta, cells[neighbors.second].velocity, false);
		}
		for (size_t i = 0; i < N; ++i)
		{
			Conserved3D &ext = extensives[i];
			const double dEtherm = ext.internal_energy - oldEtherm[i];
			const double Eknew = 0.5 * (ext.momentum.x * ext.momentum.x + ext.momentum.y * ext.momentum.y +
				ext.momentum.z * ext.momentum.z) / ext.mass;
			const double dEk = Eknew - oldEk[i];
			const double dE = ext.energy - oldE[i];
			if (dEtherm * (dE - dEk) > 0 &&
				std::abs(dEtherm) > 0.95 * std::abs(dE - dEk) &&
				std::abs(dEtherm) < 1.05 * std::abs(dE - dEk))
			{
				ext.internal_energy = ext.energy - Eknew;
			}
			else
			{
				ext.energy = ext.internal_energy + Eknew;
			}
		}
		extensives.resize(tess.GetPointNo());
		if (mt_active)
		{
			RecordGlobalMassTransfers(*mass_transfer_tracker_, mass_transfer_stage_weight_,
				fluxes, tess, dt, time, cells, mt_pre_masses);
		}
		return;
	}
	if (!arrays_)
		arrays_ = std::make_shared<DefaultExtensiveUpdaterArrays>();
	DefaultExtensiveUpdaterArrays &data = *arrays_;
	const size_t K = extensive::fields;

	data.velocities.resize(3 * N, VOLT::uninitialized);
	data.extensives.resize(N * K, VOLT::uninitialized);
	VOLT::vector<double> &velocities = data.velocities;
	VOLT::vector<double> &flat_extensives = data.extensives;
	VOLT::HostParallelFor("rich.hydro.update", N, [&](size_t i)
	{
		velocities[3 * i] = cells[i].velocity.x;
		velocities[3 * i + 1] = cells[i].velocity.y;
		velocities[3 * i + 2] = cells[i].velocity.z;
		ToFields(extensives[i], flat_extensives.data() + i * K);
	});

	if (data.meshStamp.Changed(tess) || data.meshFluxes != Nfluxes)
	{
		data.faceOffsets.resize(N + 1, VOLT::uninitialized);
		VOLT::vector<size_t> &offsets = data.faceOffsets;
		offsets[0] = 0;
		VOLT::HostParallelFor("rich.hydro.update", N, [&](size_t i)
		{
			face_vec const& cellFaces = tess.GetCellFaces(i);
			offsets[i + 1] = static_cast<size_t>(std::count_if(cellFaces.begin(), cellFaces.end(),
				[Nfluxes](size_t face) { return face < Nfluxes; }));
		});
		for (size_t i = 0; i < N; ++i)
			offsets[i + 1] += offsets[i];
		data.faces.resize(offsets[N], VOLT::uninitialized);
		data.first.resize(offsets[N], VOLT::uninitialized);
		VOLT::vector<size_t> &faces = data.faces;
		VOLT::vector<std::uint8_t> &first = data.first;
		VOLT::HostParallelFor("rich.hydro.update", N, [&](size_t i)
		{
			face_vec const& cellFaces = tess.GetCellFaces(i);
			std::copy_if(cellFaces.begin(), cellFaces.end(), faces.begin() + static_cast<std::ptrdiff_t>(offsets[i]),
				[Nfluxes](size_t face) { return face < Nfluxes; });
			std::sort(faces.begin() + static_cast<std::ptrdiff_t>(offsets[i]),
				faces.begin() + static_cast<std::ptrdiff_t>(offsets[i + 1]));
			for (size_t k = offsets[i]; k < offsets[i + 1]; ++k)
				first[k] = tess.GetFaceNeighbors(faces[k]).first == i ? 1 : 0;
		});
		data.meshFluxes = Nfluxes;
	}

	data.deltas.resize(Nfluxes * K, VOLT::uninitialized);
	VOLT::vector<double> &deltas = data.deltas;
	VOLT::HostParallelFor("rich.hydro.update", Nfluxes, [&](size_t i)
	{
		ToFields(fluxes[i], deltas.data() + i * K);
		extensive::FaceDelta(deltas.data() + i * K, dt, tess.GetArea(i));
	});

	{
		VOLT::Stage stage("rich.hydro.update");
		extensive::DefaultCellUpdates kernel;
		kernel.faceOffsets = stage.Read(data.faceOffsets);
		kernel.faces = stage.Read(data.faces);
		kernel.first = stage.Read(data.first);
		kernel.deltas = stage.Read(data.deltas);
		kernel.velocities = stage.Read(data.velocities);
		kernel.extensives = stage.Write(data.extensives);
		stage.For(N, kernel);
	}
	const VOLT::vector<double> &updated = data.extensives;
	VOLT::HostParallelFor("rich.hydro.update", N, [&](size_t i)
	{
		FromFields(updated.data() + i * K, extensives[i]);
	});
	extensives.resize(tess.GetPointNo());
	if (mt_active)
	{
		RecordGlobalMassTransfers(*mass_transfer_tracker_, mass_transfer_stage_weight_,
			fluxes, tess, dt, time, cells, mt_pre_masses);
	}
}
