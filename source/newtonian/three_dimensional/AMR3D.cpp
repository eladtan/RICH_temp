#include "AMR3D.hpp"
#include "newtonian/three_dimensional/simulation/steps/IndividualStep.hpp"
#include "newtonian/three_dimensional/simulation/RuntimeLog.hpp"
#include <boost/array.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <string>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <limits>
#include <stack>
#include <map>
#include <memory>
#include <mutex>
#include <typeinfo>
#include <unordered_set>
#include <unordered_map>
#include "3D/tessellation/utils/PolyClip.hpp"
#include "misc/universal_error.hpp"
#include "misc/utils.hpp"
#include "newtonian/three_dimensional/Ghost3D.hpp"
#include "newtonian/three_dimensional/LinearGauss3D.hpp"
#include "newtonian/three_dimensional/SpatialReconstruction3D.hpp"
#include "newtonian/three_dimensional/conserved_3d.hpp"
#include "newtonian/three_dimensional/cell_updater_3d.hpp"
#include "3D/tessellation/Neighbors.hpp"

//#define debug_amr 1

namespace
{
	const size_t removal_target_order = 2;
	const double removal_volume_growth_limit = 3.0;
	// Multiplies the face-weighted transfer estimate (restored from commit 169d6261). Larger is stricter.
	const double removal_volume_claim_safety_factor = 1.5;
	// Polyhedron reconstruction accumulates roundoff across many planes. The
	// remap is rescaled to the exact source volume after this consistency check.
	const double removal_source_geometry_consistency_limit = 1e-8;
	// Default of AMR3D::SetRemovalPartitionLimit
	const double removal_partition_correction_limit = 1e-5;

	struct AMRLivenessRegistry
	{
		std::mutex mutex;
		std::atomic<std::size_t> active_count{0};
		std::unordered_map<AMR3D const*, std::shared_ptr<std::atomic<bool> > > tokens;
	};

	AMRLivenessRegistry& AMRLivenessTable()
	{
		static AMRLivenessRegistry* registry = new AMRLivenessRegistry();
		return *registry;
	}

	std::shared_ptr<std::atomic<bool> > AcquireAMRLivenessToken(AMR3D const* amr)
	{
		AMRLivenessRegistry& registry = AMRLivenessTable();
		std::lock_guard<std::mutex> lock(registry.mutex);
		auto& slot = registry.tokens[amr];
		if(!slot)
		{
			slot = std::make_shared<std::atomic<bool> >(true);
			registry.active_count.fetch_add(1, std::memory_order_release);
		}
		return slot;
	}

	void ReleaseAMRLivenessToken(AMR3D const* amr) noexcept
	{
		AMRLivenessRegistry& registry = AMRLivenessTable();
		if(registry.active_count.load(std::memory_order_acquire) == 0)
			return;
		std::shared_ptr<std::atomic<bool> > token;
		try
		{
			std::lock_guard<std::mutex> lock(registry.mutex);
			auto const it = registry.tokens.find(amr);
			if(it != registry.tokens.end())
			{
				token = std::move(it->second);
				registry.tokens.erase(it);
				registry.active_count.fetch_sub(1, std::memory_order_release);
			}
		}
		catch(...)
		{
		}
		if(token)
			token->store(false, std::memory_order_release);
	}

	double RemovalFaceConductance(Tessellation3D const& tess, size_t face,
		size_t first, size_t second)
	{
		const double area = tess.GetArea(face);
		const double distance = fastabs(tess.GetMeshPoint(first) - tess.GetMeshPoint(second));
		if (!(area > 0) || !(distance > std::numeric_limits<double>::min()) ||
			!std::isfinite(area) || !std::isfinite(distance))
			return 0;
		return area / distance;
	}

	double WeightedRemovalClaim(double source_volume, double boundary_conductance,
		double total_conductance)
	{
		if (!(source_volume > 0) || !(boundary_conductance > 0))
			return 0;
		if (!(total_conductance > 0) || !std::isfinite(total_conductance) ||
			boundary_conductance >= total_conductance)
			return source_volume;
		const double weight = removal_volume_claim_safety_factor *
			(boundary_conductance / total_conductance);
		if (!std::isfinite(weight) || weight >= 1.0)
			return source_volume;
		return source_volume * weight;
	}

#ifdef RICH_MPI
	// Records, on the full mesh an individual AMR pass rebuilt, the face neighbours of every owned cell by stable ID
	// with the owner's rank: the rules of the event-mesh recorder in HDSim3D (mirrors skipped, remote ghosts by the
	// ID in their exchanged ID array), so the records equal those a full event mesh would write.  Requires
	// ghost cell IDs exchanged via MPI_exchange_data(tess, cell_ids, true).  Collective: unless every rank
	// passes the checks (owned count equal to `expected_owned`, ghost slots inside the ghost range and
	// claimed by one peer), no rank keeps its records.
	void CaptureAMRAdjacency(Tessellation3D const& tess, vector<size_t> const& cell_ids,
		size_t expected_owned, int rank, IndividualAMRChangeSet& changes)
	{
		size_t const owned = tess.GetPointNo();
		size_t const mesh_size = tess.getMeshPoints().size();
		int local_ok = (owned == expected_owned && owned <= cell_ids.size() && owned <= mesh_size) ? 1 : 0;
		vector<int> ghost_owner(mesh_size, -1);
		if(local_ok != 0)
		{
			vector<int> const duplicate_ranks = tess.GetDuplicatedProcs();
			vector<vector<size_t> > const& ghost_indices = tess.GetGhostIndeces();
			if(ghost_indices.size() > duplicate_ranks.size())
				local_ok = 0;
			for(size_t peer = 0; local_ok != 0 && peer < ghost_indices.size(); ++peer)
				for(size_t ghost : ghost_indices[peer])
				{
					if(ghost < owned || ghost >= mesh_size || ghost >= cell_ids.size() ||
					   (ghost_owner[ghost] >= 0 && ghost_owner[ghost] != duplicate_ranks[peer]))
					{
						local_ok = 0;
						break;
					}
					ghost_owner[ghost] = duplicate_ranks[peer];
				}
		}
		int global_ok = local_ok;
		MPI_Allreduce(MPI_IN_PLACE, &global_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
		if(global_ok != 0)
		{
			changes.adjacency.resize(owned);
			vector<size_t> neighbors;
			for(size_t local = 0; local < owned; ++local)
			{
				IndividualAMRChangeSet::AdjacencyEntry& entry = changes.adjacency[local];
				entry.cell_id = cell_ids[local];
				tess.GetNeighbors(local, neighbors);
				entry.neighbor_ids.reserve(neighbors.size());
				entry.neighbor_owners.reserve(neighbors.size());
				for(size_t neighbor : neighbors)
				{
					if(neighbor >= mesh_size || tess.IsPointOutsideBox(neighbor))
						continue;
					if(neighbor < owned)
					{
						entry.neighbor_ids.push_back(cell_ids[neighbor]);
						entry.neighbor_owners.push_back(rank);
						continue;
					}
					int const owner = ghost_owner[neighbor];
					if(owner < 0 || owner == rank || neighbor >= cell_ids.size())
						continue;
					entry.neighbor_ids.push_back(cell_ids[neighbor]);
					entry.neighbor_owners.push_back(owner);
				}
			}
		}
	}

	// Sparse, deduplicated 2-hop MPI neighbor query bit-identical to
	// GetKOrderNeighbors(tess, points, 2, true, comm) on non-periodic meshes.
	// Handles all local 1/2-hop neighbors purely locally (zero self-rank MPI),
	// deduplicates remote ghost queries per peer, and uses flat O(1) lookups
	// plus MPI_Exchange_all_to_all_sparse instead of dense 960-way MPI_Alltoallv.
	PointsToNeighborsMap GetTwoHopNeighborsFast(
		Tessellation3D const& tess,
		std::vector<size_t> const& points,
		MPI_Comm const& comm)
	{
		if (tess.HasPeriodic())
			return GetKOrderNeighbors(tess, points, 2, true, comm);

		int rank = 0;
		int size = 1;
		MPI_Comm_rank(comm, &rank);
		MPI_Comm_size(comm, &size);
		size_t const ws = static_cast<size_t>(size);
		size_t const n_org = tess.GetPointNo();
		size_t const mesh_size = tess.getMeshPoints().size();
		constexpr size_t kInvalid = std::numeric_limits<size_t>::max();

		int invalid_point = 0;
		for (size_t point_idx : points)
			if (point_idx >= n_org)
				invalid_point = 1;
		MPI_Allreduce(MPI_IN_PLACE, &invalid_point, 1, MPI_INT, MPI_MAX, comm);
		if (invalid_point != 0)
			throw std::runtime_error(
				"GetKOrderNeighbors received a non-owned local point index");

		std::vector<int> const dup_procs = tess.GetDuplicatedProcs();
		std::vector<std::vector<size_t> > const& ghost_indices = tess.GetGhostIndeces();
		std::vector<std::vector<size_t> > const& dup_points = tess.GetDuplicatedPoints();

		int ghost_mapping_error = (dup_procs.size() == ghost_indices.size()) ? 0 : 1;
		std::vector<int> ghost_owner_rank(mesh_size, -1);
		std::vector<size_t> ghost_pos_in_peer(mesh_size, kInvalid);
		std::vector<size_t> peer_to_dup(ws, kInvalid);
		for (size_t peer = 0; peer < dup_procs.size(); ++peer)
		{
			int const p = dup_procs[peer];
			if (p < 0 || p >= size)
			{
				ghost_mapping_error = 1;
				continue;
			}
			if (peer_to_dup[static_cast<size_t>(p)] == kInvalid)
				peer_to_dup[static_cast<size_t>(p)] = peer;
		}
		if (ghost_mapping_error == 0)
		{
			for (size_t peer = 0; peer < ghost_indices.size(); ++peer)
			{
				int const owner = dup_procs[peer];
				for (size_t pos = 0; pos < ghost_indices[peer].size(); ++pos)
				{
					size_t const g = ghost_indices[peer][pos];
					if (g >= mesh_size || ghost_owner_rank[g] >= 0)
					{
						ghost_mapping_error = 1;
						continue;
					}
					ghost_owner_rank[g] = owner;
					ghost_pos_in_peer[g] = pos;
				}
			}
		}

		// Deduplicate input points while keeping sorted order.
		std::vector<size_t> unique_points = points;
		std::sort(unique_points.begin(), unique_points.end());
		unique_points.erase(
			std::unique(unique_points.begin(), unique_points.end()),
			unique_points.end());

		size_t const n_q = unique_points.size();
		std::vector<std::vector<RemotePoint> > per_point_neighbors(n_q);
		std::vector<std::pair<size_t, size_t> > need_expand; // (q_idx, ghost_idx)
		std::vector<std::pair<size_t, size_t> > need_id_only; // (q_idx, ghost_idx)

		std::vector<size_t> ghost_expand_slot(mesh_size, kInvalid);
		std::vector<size_t> ghost_id_slot(mesh_size, kInvalid);
		std::vector<std::vector<size_t> > expand_pos_by_peer(ws);
		std::vector<std::vector<size_t> > id_pos_by_peer(ws);

		std::vector<size_t> nb1, nb2;
		for (size_t qi = 0; qi < n_q; ++qi)
		{
			size_t const p = unique_points[qi];
			std::vector<RemotePoint>& out = per_point_neighbors[qi];
			out.reserve(64);
			out.emplace_back(rank, p, 0);
			tess.GetNeighbors(p, nb1);
			for (size_t n1 : nb1)
			{
				if (tess.IsPointOutsideBox(n1))
					continue;
				if (n1 < n_org)
				{
					out.emplace_back(rank, n1, 1);
					tess.GetNeighbors(n1, nb2);
					for (size_t n2 : nb2)
					{
						if (tess.IsPointOutsideBox(n2))
							continue;
						if (n2 < n_org)
						{
							out.emplace_back(rank, n2, 2);
						}
						else
						{
							if (n2 >= mesh_size || ghost_owner_rank[n2] < 0)
							{
								ghost_mapping_error = 1;
								continue;
							}
							need_id_only.emplace_back(qi, n2);
						}
					}
				}
				else
				{
					if (n1 >= mesh_size || ghost_owner_rank[n1] < 0)
					{
						ghost_mapping_error = 1;
						continue;
					}
					need_expand.emplace_back(qi, n1);
					if (ghost_expand_slot[n1] == kInvalid)
					{
						size_t const pr = static_cast<size_t>(ghost_owner_rank[n1]);
						ghost_expand_slot[n1] = expand_pos_by_peer[pr].size();
						expand_pos_by_peer[pr].push_back(ghost_pos_in_peer[n1]);
					}
				}
			}
		}

		// Register id-only ghosts that are NOT already queried as expand ghosts.
		for (auto const& pair : need_id_only)
		{
			size_t const g = pair.second;
			if (ghost_expand_slot[g] == kInvalid && ghost_id_slot[g] == kInvalid)
			{
				size_t const pr = static_cast<size_t>(ghost_owner_rank[g]);
				ghost_id_slot[g] = id_pos_by_peer[pr].size();
				id_pos_by_peer[pr].push_back(ghost_pos_in_peer[g]);
			}
		}

		std::vector<std::vector<size_t> > q1_send(ws);
		int has_local_q1 = 0;
		for (size_t r = 0; r < ws; ++r)
		{
			size_t const ne = expand_pos_by_peer[r].size();
			size_t const ni = id_pos_by_peer[r].size();
			if (ne + ni == 0)
				continue;
			has_local_q1 = 1;
			q1_send[r].reserve(1 + ne + ni);
			q1_send[r].push_back(ne);
			q1_send[r].insert(q1_send[r].end(),
				expand_pos_by_peer[r].begin(), expand_pos_by_peer[r].end());
			q1_send[r].insert(q1_send[r].end(),
				id_pos_by_peer[r].begin(), id_pos_by_peer[r].end());
		}

		int q1_flags[2] = {ghost_mapping_error, has_local_q1};
		MPI_Allreduce(MPI_IN_PLACE, q1_flags, 2, MPI_INT, MPI_MAX, comm);
		if (q1_flags[0] != 0)
			throw std::runtime_error(
				"GetKOrderNeighbors found inconsistent MPI ghost ownership metadata");

		if (q1_flags[1] != 0)
		{
			// Build O(1) inputIndex -> localIndex table on receiver.
			auto const& indices_map = tess.GetIndicesInAllPoints();
			size_t const all_points_size = tess.getAllPoints().size();
			size_t max_input_idx = 0;
			for (auto const& mapping : indices_map)
				if (mapping.first < n_org && mapping.second > max_input_idx)
					max_input_idx = mapping.second;
			bool const use_flat_input = max_input_idx <= all_points_size * 2 + 64;
			std::vector<size_t> flat_input_to_local;
			std::unordered_map<size_t, size_t> hash_input_to_local;
			if (use_flat_input)
			{
				flat_input_to_local.assign(max_input_idx + 1, kInvalid);
				for (auto const& mapping : indices_map)
					if (mapping.first < n_org)
						flat_input_to_local[mapping.second] = mapping.first;
			}
			else
			{
				hash_input_to_local.reserve(n_org);
				for (auto const& mapping : indices_map)
					if (mapping.first < n_org)
						hash_input_to_local.emplace(mapping.second, mapping.first);
			}

			auto resolveRemoteGhost = [&](int sender_rank, size_t ghost_pos, int& dup_err) -> size_t
			{
				if (sender_rank < 0 || sender_rank >= size)
				{
					dup_err = 1;
					return kInvalid;
				}
				size_t const peer_idx = peer_to_dup[static_cast<size_t>(sender_rank)];
				if (peer_idx == kInvalid || peer_idx >= dup_points.size())
				{
					dup_err = 1;
					return kInvalid;
				}
				std::vector<size_t> const& dup_of_rank = dup_points[peer_idx];
				if (ghost_pos >= dup_of_rank.size())
				{
					dup_err = 1;
					return kInvalid;
				}
				size_t const compact_idx = dup_of_rank[ghost_pos];
				if (compact_idx >= all_points_size)
				{
					dup_err = 1;
					return kInvalid;
				}
				size_t const input_idx = tess.GetInputIndexForAllPoint(compact_idx);
				if (use_flat_input)
				{
					if (input_idx >= flat_input_to_local.size() ||
						flat_input_to_local[input_idx] == kInvalid)
					{
						dup_err = 1;
						return kInvalid;
					}
					return flat_input_to_local[input_idx];
				}
				auto const it = hash_input_to_local.find(input_idx);
				if (it == hash_input_to_local.end())
				{
					dup_err = 1;
					return kInvalid;
				}
				return it->second;
			};

			// Exchange 1: receive unique ghost queries from peers.
			std::vector<std::vector<size_t> > q1_recv =
				MPI_Exchange_all_to_all_sparse(q1_send, comm);

			int dup_err = 0;
			std::vector<std::vector<size_t> > expand_locals(ws);
			std::vector<std::vector<size_t> > id_locals(ws);
			std::vector<unsigned char> seen_expand_local(n_org, 0);
			std::vector<size_t> unique_expand_locals;
			for (size_t s = 0; s < ws; ++s)
			{
				if (q1_recv[s].empty())
					continue;
				size_t const ne = q1_recv[s][0];
				if (1 + ne > q1_recv[s].size())
				{
					dup_err = 1;
					continue;
				}
				size_t const ni = q1_recv[s].size() - 1 - ne;
				expand_locals[s].resize(ne, kInvalid);
				id_locals[s].resize(ni, kInvalid);
				for (size_t k = 0; k < ne; ++k)
				{
					size_t const u = resolveRemoteGhost(static_cast<int>(s), q1_recv[s][1 + k], dup_err);
					expand_locals[s][k] = u;
					if (u != kInvalid && seen_expand_local[u] == 0)
					{
						seen_expand_local[u] = 1;
						unique_expand_locals.push_back(u);
					}
				}
				for (size_t k = 0; k < ni; ++k)
					id_locals[s][k] = resolveRemoteGhost(static_cast<int>(s), q1_recv[s][1 + ne + k], dup_err);
			}

			// Inspect 1-hop neighbors of each unique_expand_local to find any
			// hop-2 remote ghosts that must be resolved on their owner rank.
			std::vector<size_t> hop2_ghost_slot(mesh_size, kInvalid);
			std::vector<std::vector<size_t> > hop2_send(ws);
			int has_local_hop2 = 0;
			for (size_t u : unique_expand_locals)
			{
				tess.GetNeighbors(u, nb1);
				for (size_t v : nb1)
				{
					if (tess.IsPointOutsideBox(v) || v < n_org)
						continue;
					if (v >= mesh_size || ghost_owner_rank[v] < 0)
					{
						dup_err = 1;
						continue;
					}
					if (hop2_ghost_slot[v] == kInvalid)
					{
						size_t const pr = static_cast<size_t>(ghost_owner_rank[v]);
						hop2_ghost_slot[v] = hop2_send[pr].size();
						hop2_send[pr].push_back(ghost_pos_in_peer[v]);
						has_local_hop2 = 1;
					}
				}
			}

			int h2_flags[2] = {dup_err, has_local_hop2};
			MPI_Allreduce(MPI_IN_PLACE, h2_flags, 2, MPI_INT, MPI_MAX, comm);
			if (h2_flags[0] != 0)
				throw std::runtime_error(
					"GetKOrderNeighbors found inconsistent MPI duplicate-point metadata");

			std::vector<std::vector<size_t> > hop2_resolved(ws);
			if (h2_flags[1] != 0)
			{
				std::vector<std::vector<size_t> > hop2_q_recv =
					MPI_Exchange_all_to_all_sparse(hop2_send, comm);
				int h2_dup_err = 0;
				std::vector<std::vector<size_t> > hop2_ans_send(ws);
				for (size_t s = 0; s < ws; ++s)
				{
					if (hop2_q_recv[s].empty())
						continue;
					hop2_ans_send[s].resize(hop2_q_recv[s].size(), kInvalid);
					for (size_t k = 0; k < hop2_q_recv[s].size(); ++k)
						hop2_ans_send[s][k] =
							resolveRemoteGhost(static_cast<int>(s), hop2_q_recv[s][k], h2_dup_err);
				}
				MPI_Allreduce(MPI_IN_PLACE, &h2_dup_err, 1, MPI_INT, MPI_MAX, comm);
				if (h2_dup_err != 0)
					throw std::runtime_error(
						"GetKOrderNeighbors found inconsistent MPI duplicate-point metadata");
				hop2_resolved = MPI_Exchange_all_to_all_sparse(hop2_ans_send, comm);
			}

			// Exchange 3: send flat POD replies back to querying ranks.
			struct Hop2ReplyPair
			{
				std::int64_t rank;
				size_t index;
			};
			std::vector<std::vector<Hop2ReplyPair> > reply3_send(ws);
			for (size_t s = 0; s < ws; ++s)
			{
				if (q1_recv[s].empty())
					continue;
				size_t const ne = expand_locals[s].size();
				size_t const ni = id_locals[s].size();
				reply3_send[s].reserve(ne * 18 + ni);
				for (size_t k = 0; k < ne; ++k)
				{
					size_t const u = expand_locals[s][k];
					reply3_send[s].push_back({static_cast<std::int64_t>(rank), u});
					tess.GetNeighbors(u, nb1);
					size_t const cnt_pos = reply3_send[s].size();
					reply3_send[s].push_back({0, 0});
					size_t cnt = 0;
					for (size_t v : nb1)
					{
						if (tess.IsPointOutsideBox(v))
							continue;
						if (v < n_org)
						{
							reply3_send[s].push_back({static_cast<std::int64_t>(rank), v});
							++cnt;
						}
						else
						{
							int const owner = ghost_owner_rank[v];
							size_t const remote_idx =
								hop2_resolved[static_cast<size_t>(owner)][hop2_ghost_slot[v]];
							reply3_send[s].push_back({static_cast<std::int64_t>(owner), remote_idx});
							++cnt;
						}
					}
					reply3_send[s][cnt_pos].index = cnt;
				}
				for (size_t k = 0; k < ni; ++k)
					reply3_send[s].push_back({static_cast<std::int64_t>(rank), id_locals[s][k]});
			}

			std::vector<std::vector<Hop2ReplyPair> > reply3_recv =
				MPI_Exchange_all_to_all_sparse(reply3_send, comm);

			// Index unpacked replies per peer.
			std::vector<std::vector<size_t> > exp_self(ws);
			std::vector<std::vector<std::pair<size_t, size_t> > > exp_nb_slice(ws);
			std::vector<std::vector<size_t> > id_self(ws);
			int reply_err = 0;
			for (size_t r = 0; r < ws; ++r)
			{
				size_t const ne = expand_pos_by_peer[r].size();
				size_t const ni = id_pos_by_peer[r].size();
				if (ne + ni == 0)
					continue;
				exp_self[r].resize(ne, kInvalid);
				exp_nb_slice[r].resize(ne, std::make_pair(size_t(0), size_t(0)));
				id_self[r].resize(ni, kInvalid);
				size_t cursor = 0;
				size_t const rlen = reply3_recv[r].size();
				for (size_t k = 0; k < ne; ++k)
				{
					if (2 > rlen - cursor)
					{
						reply_err = 1;
						break;
					}
					exp_self[r][k] = reply3_recv[r][cursor++].index;
					size_t const cnt = reply3_recv[r][cursor++].index;
					if (cnt > rlen - cursor)
					{
						reply_err = 1;
						break;
					}
					exp_nb_slice[r][k] = std::make_pair(cursor, cursor + cnt);
					cursor += cnt;
				}
				for (size_t k = 0; k < ni && reply_err == 0; ++k)
				{
					if (cursor >= rlen)
					{
						reply_err = 1;
						break;
					}
					id_self[r][k] = reply3_recv[r][cursor++].index;
				}
				if (cursor != rlen)
					reply_err = 1;
			}
			MPI_Allreduce(MPI_IN_PLACE, &reply_err, 1, MPI_INT, MPI_MAX, comm);
			if (reply_err != 0)
				throw std::runtime_error(
					"GetKOrderNeighbors received an invalid MPI response index");

			for (auto const& pair : need_expand)
			{
				size_t const qi = pair.first;
				size_t const g = pair.second;
				int const owner = ghost_owner_rank[g];
				size_t const pr = static_cast<size_t>(owner);
				size_t const slot = ghost_expand_slot[g];
				std::vector<RemotePoint>& out = per_point_neighbors[qi];
				out.emplace_back(owner, exp_self[pr][slot], 1);
				auto const slice = exp_nb_slice[pr][slot];
				for (size_t pos = slice.first; pos < slice.second; ++pos)
					out.emplace_back(static_cast<rank_t>(reply3_recv[pr][pos].rank),
						reply3_recv[pr][pos].index, 2);
			}
			for (auto const& pair : need_id_only)
			{
				size_t const qi = pair.first;
				size_t const g = pair.second;
				int const owner = ghost_owner_rank[g];
				size_t const pr = static_cast<size_t>(owner);
				size_t const idx = (ghost_expand_slot[g] != kInvalid)
					? exp_self[pr][ghost_expand_slot[g]]
					: id_self[pr][ghost_id_slot[g]];
				per_point_neighbors[qi].emplace_back(owner, idx, 2);
			}
		}

		PointsToNeighborsMap result;
		result.reserve(n_q);
		auto sortByRankIdxDist = [](RemotePoint const& a, RemotePoint const& b)
		{
			if (a.rank != b.rank)
				return a.rank < b.rank;
			if (a.indexOnRank != b.indexOnRank)
				return a.indexOnRank < b.indexOnRank;
			return a.distance < b.distance;
		};
		for (size_t qi = 0; qi < n_q; ++qi)
		{
			std::vector<RemotePoint>& pts = per_point_neighbors[qi];
			std::sort(pts.begin(), pts.end(), sortByRankIdxDist);
			pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
			result.emplace(unique_points[qi],
				NeighborsList(boost::container::ordered_unique_range, pts.begin(), pts.end()));
		}
		return result;
	}
#endif

		const std::vector<Plane> &CachedPolyPlanes(Tessellation3D const& tess, size_t cell_index,
			std::unordered_map<size_t, std::vector<Plane> > &cache)
		{
			auto it = cache.find(cell_index);
			if(it != cache.end())
			{
				return it->second;
			}
			auto inserted = cache.emplace(cell_index, std::vector<Plane>());
			CreatePolyPlanes(tess, cell_index, inserted.first->second);
			return inserted.first->second;
		}

		const ClipBounds &CachedPolyBounds(Tessellation3D const& tess, size_t cell_index,
			std::unordered_map<size_t, ClipBounds> &cache)
		{
			auto it = cache.find(cell_index);
			if(it != cache.end())
			{
				return it->second;
			}
			auto inserted = cache.emplace(cell_index, CreatePolyBounds(tess, cell_index));
			return inserted.first->second;
		}

		// Bit-identical to CreatePolyFaces(tess, cell_index, poly) while
		// reusing per-face vertex vector capacities across repeated calls.
		void FillPolyFacesReuse(Tessellation3D const& tess, size_t cell_index, std::vector<Face> &poly)
		{
			auto const& face_indices = tess.GetCellFaces(cell_index);
			size_t const n_faces = face_indices.size();
			poly.resize(n_faces);
			auto const& face_points = tess.GetFacePoints();
			for (size_t i = 0; i < n_faces; ++i)
			{
				point_vec const& points = tess.GetPointsInFace(face_indices[i]);
				size_t const n_pts = points.size();
				auto &verts = poly[i].vertices;
				verts.resize(n_pts);
				for (size_t j = 0; j < n_pts; ++j)
					verts[j] = face_points[points[j]];
			}
		}

		// Compact flat snapshot of pre-AMR cell geometry. Replaces tess.clone()
		// (~1.5 GB and ~300k allocations, plus holding a shared_ptr reference to
		// DistributedOctTree during BuildParallel) with a stencil-compact flat
		// CSR snapshot (0 B on idle ranks, ~1-3 MB on active AMR ranks) that
		// reproduces CreatePolyFaces/Planes/Bounds and GetNeighbors bit-for-bit.
		class OldGeometrySnapshot
		{
		public:
			explicit OldGeometrySnapshot(Tessellation3D const& tess,
				std::vector<unsigned char> const* stencil_mask = nullptr)
				: n_org_(tess.GetPointNo()),
				  empty_stencil_(false)
			{
				if (n_org_ == 0)
				{
					empty_stencil_ = true;
					return;
				}

				size_t stencil_count = n_org_;
				bool use_stencil = false;
				if (stencil_mask != nullptr && stencil_mask->size() == n_org_)
				{
					stencil_count = 0;
					for (size_t i = 0; i < n_org_; ++i)
						if ((*stencil_mask)[i] != 0)
							++stencil_count;
					if (stencil_count == 0)
					{
						empty_stencil_ = true;
						return;
					}
					std::vector<std::pair<size_t, size_t> > const& all_face_neighbors =
						tess.GetAllFaceNeighbors();
					std::vector<Vector3D> const& all_face_points = tess.GetFacePoints();
					if (n_org_ >= 4096 &&
						stencil_count * 20 < n_org_ * 17 &&
						all_face_neighbors.size() < static_cast<size_t>(std::numeric_limits<uint32_t>::max()) &&
						all_face_points.size() < static_cast<size_t>(std::numeric_limits<uint32_t>::max()))
					{
						use_stencil = true;
					}
				}

				mesh_points_ = tess.getMeshPoints();
				if (!use_stencil)
				{
					volumes_.resize(n_org_);
					cell_cm_.resize(n_org_);
					face_points_ = tess.GetFacePoints();
					face_neighbors_ = tess.GetAllFaceNeighbors();
					cell_face_offsets_.assign(n_org_ + 1, 0);
					face_pt_offsets_.assign(face_neighbors_.size() + 1, 0);

					size_t total_cell_faces = 0;
					for (size_t i = 0; i < n_org_; ++i)
					{
						volumes_[i] = tess.GetVolume(i);
						cell_cm_[i] = tess.GetCellCM(i);
						total_cell_faces += tess.GetCellFaces(i).size();
						cell_face_offsets_[i + 1] = total_cell_faces;
					}
					cell_faces_.resize(total_cell_faces);
					for (size_t i = 0; i < n_org_; ++i)
					{
						face_vec const& faces = tess.GetCellFaces(i);
						std::copy(faces.begin(), faces.end(),
							cell_faces_.begin() + static_cast<std::ptrdiff_t>(cell_face_offsets_[i]));
					}
					size_t const n_faces = face_neighbors_.size();
					size_t total_face_pts = 0;
					for (size_t f = 0; f < n_faces; ++f)
					{
						total_face_pts += tess.GetPointsInFace(f).size();
						face_pt_offsets_[f + 1] = total_face_pts;
					}
					face_pts_.resize(total_face_pts);
					for (size_t f = 0; f < n_faces; ++f)
					{
						point_vec const& pts = tess.GetPointsInFace(f);
						std::copy(pts.begin(), pts.end(),
							face_pts_.begin() + static_cast<std::ptrdiff_t>(face_pt_offsets_[f]));
					}
					return;
				}

				std::vector<std::pair<size_t, size_t> > const& all_face_neighbors =
					tess.GetAllFaceNeighbors();
				std::vector<Vector3D> const& all_face_points = tess.GetFacePoints();

				cell_to_slot_.assign(n_org_, kInvalidSlot);
				volumes_.resize(stencil_count);
				cell_cm_.resize(stencil_count);
				cell_face_offsets_.assign(stencil_count + 1, 0);

				constexpr uint32_t kInvalid32 = std::numeric_limits<uint32_t>::max();
				std::vector<uint32_t> orig_face_to_local(all_face_neighbors.size(), kInvalid32);
				std::vector<uint32_t> orig_pt_to_local(all_face_points.size(), kInvalid32);

				cell_faces_.reserve(stencil_count * 16);
				face_neighbors_.reserve(stencil_count * 10);
				face_pt_offsets_.reserve(stencil_count * 10 + 1);
				face_pt_offsets_.push_back(0);
				face_pts_.reserve(stencil_count * 50);
				face_points_.reserve(stencil_count * 12);

				size_t slot = 0;
				for (size_t i = 0; i < n_org_; ++i)
				{
					if ((*stencil_mask)[i] == 0)
						continue;
					cell_to_slot_[i] = slot;
					volumes_[slot] = tess.GetVolume(i);
					cell_cm_[slot] = tess.GetCellCM(i);
					face_vec const& faces = tess.GetCellFaces(i);
					for (size_t orig_f : faces)
					{
						uint32_t local_f = orig_face_to_local[orig_f];
						if (local_f == kInvalid32)
						{
							local_f = static_cast<uint32_t>(face_neighbors_.size());
							orig_face_to_local[orig_f] = local_f;
							face_neighbors_.push_back(all_face_neighbors[orig_f]);
							point_vec const& pts = tess.GetPointsInFace(orig_f);
							for (size_t orig_pt : pts)
							{
								uint32_t local_pt = orig_pt_to_local[orig_pt];
								if (local_pt == kInvalid32)
								{
									local_pt = static_cast<uint32_t>(face_points_.size());
									orig_pt_to_local[orig_pt] = local_pt;
									face_points_.push_back(all_face_points[orig_pt]);
								}
								face_pts_.push_back(static_cast<size_t>(local_pt));
							}
							face_pt_offsets_.push_back(face_pts_.size());
						}
						cell_faces_.push_back(static_cast<size_t>(local_f));
					}
					++slot;
					cell_face_offsets_[slot] = cell_faces_.size();
				}
			}

			size_t GetPointNo() const { return n_org_; }
			bool IsPartial() const
			{
				return empty_stencil_ ? (n_org_ > 0) : !cell_to_slot_.empty();
			}
			bool HasCell(size_t i) const
			{
				if (i >= n_org_ || empty_stencil_)
					return false;
				return cell_to_slot_.empty() || cell_to_slot_[i] != kInvalidSlot;
			}
			double GetVolume(size_t i) const { return volumes_[slotFor(i)]; }
			Vector3D const& GetCellCM(size_t i) const { return cell_cm_[slotFor(i)]; }
			Vector3D const& GetMeshPoint(size_t i) const { return mesh_points_[i]; }

			void GetNeighbors(size_t i, std::vector<size_t>& res) const
			{
				size_t const slot = slotFor(i);
				size_t const begin = cell_face_offsets_[slot];
				size_t const end = cell_face_offsets_[slot + 1];
				res.resize(end - begin);
				for (size_t k = begin; k < end; ++k)
				{
					std::pair<size_t, size_t> const& nb = face_neighbors_[cell_faces_[k]];
					res[k - begin] = (nb.first == i) ? nb.second : nb.first;
				}
			}

			void CreatePolyFaces(size_t cell_index, std::vector<Face>& poly) const
			{
				size_t const slot = slotFor(cell_index);
				size_t const begin = cell_face_offsets_[slot];
				size_t const end = cell_face_offsets_[slot + 1];
				size_t const n_faces = end - begin;
				poly.resize(n_faces);
				for (size_t k = 0; k < n_faces; ++k)
				{
					size_t const f = cell_faces_[begin + k];
					size_t const pbegin = face_pt_offsets_[f];
					size_t const pend = face_pt_offsets_[f + 1];
					auto &verts = poly[k].vertices;
					verts.resize(pend - pbegin);
					for (size_t p = pbegin; p < pend; ++p)
						verts[p - pbegin] = face_points_[face_pts_[p]];
				}
			}

			ClipBounds CreatePolyBounds(size_t cell_index) const
			{
				ClipBounds bounds;
				size_t const slot = slotFor(cell_index);
				size_t const begin = cell_face_offsets_[slot];
				size_t const end = cell_face_offsets_[slot + 1];
				for (size_t k = begin; k < end; ++k)
				{
					size_t const f = cell_faces_[k];
					size_t const pbegin = face_pt_offsets_[f];
					size_t const pend = face_pt_offsets_[f + 1];
					for (size_t p = pbegin; p < pend; ++p)
					{
						Vector3D const& pt = face_points_[face_pts_[p]];
						if (!bounds.valid)
						{
							bounds.lower = pt;
							bounds.upper = pt;
							bounds.valid = true;
						}
						else
						{
							bounds.lower.x = std::min(bounds.lower.x, pt.x);
							bounds.lower.y = std::min(bounds.lower.y, pt.y);
							bounds.lower.z = std::min(bounds.lower.z, pt.z);
							bounds.upper.x = std::max(bounds.upper.x, pt.x);
							bounds.upper.y = std::max(bounds.upper.y, pt.y);
							bounds.upper.z = std::max(bounds.upper.z, pt.z);
						}
					}
				}
				return bounds;
			}

			void CreatePolyPlanes(size_t cell_index, std::vector<Plane>& planes) const
			{
				size_t const slot = slotFor(cell_index);
				size_t const begin = cell_face_offsets_[slot];
				size_t const end = cell_face_offsets_[slot + 1];
				size_t const n_faces = end - begin;
				planes.clear();
				planes.resize(n_faces);
				Face face;
				for (size_t k = 0; k < n_faces; ++k)
				{
					size_t const f = cell_faces_[begin + k];
					size_t const pbegin = face_pt_offsets_[f];
					size_t const pend = face_pt_offsets_[f + 1];
					for (size_t p = pbegin; p < pend; ++p)
						face.vertices.push_back(face_points_[face_pts_[p]]);
					Vector3D const fcm = faceCenter(face);
					face.vertices.clear();
					planes[k].point = fcm;
					std::pair<size_t, size_t> const& nb = face_neighbors_[f];
					size_t const other = (nb.first == cell_index) ? nb.second : nb.first;
					Vector3D const delta = mesh_points_[cell_index] - mesh_points_[other];
					planes[k].normal = normalize(delta);
				}
			}

		private:
			static constexpr size_t kInvalidSlot = std::numeric_limits<size_t>::max();
			size_t slotFor(size_t i) const
			{
				return cell_to_slot_.empty() ? i : cell_to_slot_[i];
			}

			size_t n_org_;
			bool empty_stencil_;
			std::vector<size_t> cell_to_slot_;
			std::vector<double> volumes_;
			std::vector<Vector3D> cell_cm_;
			std::vector<Vector3D> mesh_points_;
			std::vector<Vector3D> face_points_;
			std::vector<std::pair<size_t, size_t> > face_neighbors_;
			std::vector<size_t> cell_face_offsets_;
			std::vector<size_t> cell_faces_;
			std::vector<size_t> face_pt_offsets_;
			std::vector<size_t> face_pts_;
		};

		const std::vector<Plane> &CachedOldPolyPlanes(OldGeometrySnapshot const& old_geom, size_t cell_index,
			std::unordered_map<size_t, std::vector<Plane> > &cache)
		{
			auto it = cache.find(cell_index);
			if (it != cache.end())
				return it->second;
			auto inserted = cache.emplace(cell_index, std::vector<Plane>());
			old_geom.CreatePolyPlanes(cell_index, inserted.first->second);
			return inserted.first->second;
		}

		const ClipBounds &CachedOldPolyBounds(OldGeometrySnapshot const& old_geom, size_t cell_index,
			std::unordered_map<size_t, ClipBounds> &cache)
		{
			auto it = cache.find(cell_index);
			if (it != cache.end())
				return it->second;
			auto inserted = cache.emplace(cell_index, old_geom.CreatePolyBounds(cell_index));
			return inserted.first->second;
		}

		// Indexed view over either full-mesh slopes or subset-built slopes.
		class SlopeLookup
		{
		public:
			SlopeLookup(std::vector<Slope3D> const& slopes, std::vector<size_t> const* cell_to_sub)
				: slopes_(&slopes), cell_to_sub_(cell_to_sub), zero_slope_()
			{}

			Slope3D const& operator[](size_t cell_index) const
			{
				if (cell_to_sub_ == nullptr)
					return (*slopes_)[cell_index];
				if (cell_index < cell_to_sub_->size())
				{
					size_t const sub = (*cell_to_sub_)[cell_index];
					if (sub < slopes_->size())
						return (*slopes_)[sub];
				}
				return zero_slope_;
			}

		private:
			std::vector<Slope3D> const* slopes_;
			std::vector<size_t> const* cell_to_sub_;
			Slope3D zero_slope_;
		};

		// Lightweight read-only Tessellation3D adapter exposing only the AMR
		// slope-stencil cells and their immediate neighbors to LinearGauss3D::BuildSlopes.
		// Produces bit-exact slopes on the subset while avoiding 90%+ of cell
		// slope evaluations and the full ghost-slope MPI exchange.
		class SubsetSlopeTessellation final : public Tessellation3D
		{
		public:
			SubsetSlopeTessellation(
				Tessellation3D const& base,
				std::vector<size_t> const& needed_cells,
				std::vector<ComputationalCell3D> const& cells,
				std::vector<ComputationalCell3D>& sub_cells)
				: base_(base),
				  n_org_(needed_cells.size()),
				  build_generation_(nextGeneration()),
				  cell_faces_(n_org_),
				  volumes_(n_org_),
				  widths_(n_org_)
			{
				static constexpr size_t kInvalid = std::numeric_limits<size_t>::max();
				size_t const base_total = base.GetTotalPointNumber();
				std::unordered_map<size_t, size_t> point_map;
				point_map.reserve(n_org_ * 4 + 16);
				for (size_t i = 0; i < n_org_; ++i)
					point_map.emplace(needed_cells[i], i);

				std::vector<size_t> valid_neighbors;
				std::vector<size_t> mirror_neighbors;
				std::unordered_map<size_t, size_t> face_map;
				face_map.reserve(n_org_ * 12 + 16);
				std::vector<size_t> orig_faces;
				std::vector<std::pair<size_t, size_t> > raw_face_neighbors;

				for (size_t i = 0; i < n_org_; ++i)
				{
					size_t const orig_c = needed_cells[i];
					volumes_[i] = base.GetVolume(orig_c);
					widths_[i] = base.GetWidth(orig_c);
					face_vec const& faces = base.GetCellFaces(orig_c);
					cell_faces_[i].reserve(faces.size());
					for (size_t orig_f : faces)
					{
						auto fit = face_map.find(orig_f);
						size_t sub_f = 0;
						if (fit == face_map.end())
						{
							sub_f = orig_faces.size();
							face_map.emplace(orig_f, sub_f);
							orig_faces.push_back(orig_f);
							std::pair<size_t, size_t> const& nb = base.GetFaceNeighbors(orig_f);
							raw_face_neighbors.push_back(nb);
							size_t const endpoints[2] = {nb.first, nb.second};
							for (size_t p : endpoints)
							{
								if (point_map.find(p) == point_map.end())
								{
									point_map.emplace(p, kInvalid);
									if (p < cells.size())
										valid_neighbors.push_back(p);
									else if (p < base_total)
										mirror_neighbors.push_back(p);
								}
							}
						}
						else
						{
							sub_f = fit->second;
						}
						cell_faces_[i].push_back(sub_f);
					}
				}

				size_t const n_valid_total = n_org_ + valid_neighbors.size();
				size_t const n_total = n_valid_total + mirror_neighbors.size();
				std::vector<size_t> orig_points;
				orig_points.reserve(n_total);
				orig_points.insert(orig_points.end(), needed_cells.begin(), needed_cells.end());
				orig_points.insert(orig_points.end(), valid_neighbors.begin(), valid_neighbors.end());
				orig_points.insert(orig_points.end(), mirror_neighbors.begin(), mirror_neighbors.end());
				for (size_t p = n_org_; p < n_total; ++p)
					point_map[orig_points[p]] = p;

				mesh_points_.resize(n_total);
				cell_cm_.resize(n_total);
				outside_box_.resize(n_total);
				for (size_t p = 0; p < n_total; ++p)
				{
					size_t const orig_p = orig_points[p];
					mesh_points_[p] = base.GetMeshPoint(orig_p);
					cell_cm_[p] = base.GetCellCM(orig_p);
					outside_box_[p] = base.IsPointOutsideBox(orig_p) ? 1 : 0;
				}

				sub_cells.resize(n_valid_total);
				for (size_t p = 0; p < n_valid_total; ++p)
					sub_cells[p] = cells[orig_points[p]];

				size_t const n_faces = orig_faces.size();
				face_neighbors_.resize(n_faces);
				face_cm_.resize(n_faces);
				face_area_.resize(n_faces);
				boundary_face_.resize(n_faces);
				for (size_t f = 0; f < n_faces; ++f)
				{
					size_t const orig_f = orig_faces[f];
					face_neighbors_[f].first = point_map.at(raw_face_neighbors[f].first);
					face_neighbors_[f].second = point_map.at(raw_face_neighbors[f].second);
					face_cm_[f] = base.FaceCM(orig_f);
					face_area_[f] = base.GetArea(orig_f);
					boundary_face_[f] = base.BoundaryFace(orig_f) ? 1 : 0;
				}

				indices_in_all_.reserve(n_org_);
				for (size_t i = 0; i < n_org_; ++i)
					indices_in_all_.emplace_hint(indices_in_all_.end(), i, i);
			}

			size_t GetPointNo() const override { return n_org_; }
			size_t GetAllPointsNo() const override { return n_org_; }
			size_t& GetPointNo() override { return n_org_; }
			size_t GetTotalPointNumber() const override { return mesh_points_.size(); }
			size_t GetTotalFacesNumber() const override { return face_neighbors_.size(); }
			Vector3D const& GetMeshPoint(size_t index) const override { return mesh_points_[index]; }
			double GetArea(size_t index) const override { return face_area_[index]; }
			vector<double>& GetAllArea() override { return face_area_; }
			Vector3D const& GetCellCM(size_t index) const override { return cell_cm_[index]; }
			double GetWidth(size_t index) const override { return widths_[index]; }
			double GetVolume(size_t index) const override { return volumes_[index]; }
			face_vec const& GetCellFaces(size_t index) const override { return cell_faces_[index]; }
			vector<face_vec>& GetAllCellFaces() override { return cell_faces_; }
			vector<face_vec> const& GetAllCellFaces() const override { return cell_faces_; }
			vector<Vector3D>& accessMeshPoints() override { return mesh_points_; }
			const vector<Vector3D>& getMeshPoints() const override { return mesh_points_; }
			const Tessellation3D::AllPointsMap& GetIndicesInAllPoints() const override { return indices_in_all_; }
			size_t GetInputIndexForAllPoint(size_t allPointIndex) const override { return allPointIndex; }
			const std::vector<Vector3D>& getAllPoints() const override { return mesh_points_; }
			std::vector<Vector3D>& getAllPoints() override { return mesh_points_; }
			bool BoundaryFace(size_t index) const override { return boundary_face_[index] != 0; }
			bool IsPointOutsideBox(size_t index) const override { return outside_box_[index] != 0; }
			bool IsPointOutsideBox(const Vector3D& point) const override { return base_.IsPointOutsideBox(point); }
			bool HasPeriodic() const override { return false; }
			const std::pair<size_t, size_t>& GetFaceNeighbors(size_t face_index) const override { return face_neighbors_[face_index]; }
			std::vector<std::pair<size_t, size_t> >& GetAllFaceNeighbors() override { return face_neighbors_; }
			const std::vector<std::pair<size_t, size_t> >& GetAllFaceNeighbors() const override { return face_neighbors_; }
			vector<Vector3D>& GetAllFaceCM() override { return face_cm_; }
			const Vector3D& FaceCM(size_t index) const override { return face_cm_[index]; }
			std::pair<Vector3D, Vector3D> GetBoxCoordinates() const override { return base_.GetBoxCoordinates(); }
			const std::vector<Face>& GetBoxFaces() const override { return base_.GetBoxFaces(); }
			std::vector<Face> GetBoxFaces() override { return base_.GetBoxFaces(); }
			size_t GetBuildGeneration() const override { return build_generation_; }
			vector<Vector3D>& GetAllCM() override { return cell_cm_; }
			vector<Vector3D> GetAllCM() const override { return cell_cm_; }
			vector<double>& GetAllVolumes() override { return volumes_; }
			vector<double> GetAllVolumes() const override { return volumes_; }
			bool IsGhostPoint(size_t index) const override { return index >= n_org_; }
			Vector3D Normal(size_t faceindex) const override
			{
				return mesh_points_[face_neighbors_[faceindex].second] - mesh_points_[face_neighbors_[faceindex].first];
			}
			vector<size_t> GetNeighbors(size_t index) const override
			{
				vector<size_t> res;
				GetNeighbors(index, res);
				return res;
			}
			void GetNeighbors(size_t index, vector<size_t>& res) const override
			{
				res.resize(cell_faces_[index].size());
				for (size_t k = 0; k < cell_faces_[index].size(); ++k)
				{
					std::pair<size_t, size_t> const& nb = face_neighbors_[cell_faces_[index][k]];
					res[k] = (nb.first == index) ? nb.second : nb.first;
				}
			}
#ifdef RICH_MPI
			vector<vector<size_t> >& GetDuplicatedPoints() override { return empty_vv_; }
			vector<vector<size_t> > const& GetDuplicatedPoints() const override { return empty_vv_; }
			vector<vector<size_t> > const& GetDuplicatedAllPointIndices() const override { return empty_vv_; }
			vector<int> GetDuplicatedProcs() const override { return vector<int>(); }
			vector<int> GetSentProcs() const override { return vector<int>(); }
			vector<vector<size_t> > const& GetSentPoints() const override { return empty_vv_; }
			vector<size_t> const& GetSelfIndex() const override { return empty_v_; }
			vector<int>& GetSentProcs() override { return empty_int_; }
			vector<vector<size_t> >& GetSentPoints() override { return empty_vv_; }
			vector<size_t>& GetSelfIndex() override { return empty_v_; }
			vector<vector<size_t> > const& GetGhostIndeces() const override { return empty_vv_; }
			vector<vector<size_t> >& GetGhostIndeces() override { return empty_vv_; }
			bool PointInMyDomain(const Vector3D& point) const override { return base_.PointInMyDomain(point); }
			int GetOwner(const Vector3D& point) const override { return base_.GetOwner(point); }
			void SetImbalanceTolerance(double) override { unsupported(); }
			void SetLoadBalancer(std::shared_ptr<LoadBalancer<Vector3D> >) override { unsupported(); }
			void PresetLoadBalancer(std::shared_ptr<LoadBalancer<Vector3D> >) override { unsupported(); }
			void Rebalance(const std::vector<double>&) override { unsupported(); }
			bool ShouldRebalance(const std::vector<double>&) const override { return false; }
			bool ShouldRebalance() const override { return false; }
			std::shared_ptr<LoadBalancer<Vector3D> > GetLoadBalancer() override { unsupported(); return nullptr; }
			const std::shared_ptr<LoadBalancer<Vector3D> > GetLoadBalancer() const override { return base_.GetLoadBalancer(); }
			void BuildPartiallyParallel(const std::vector<Vector3D>&, const std::vector<double>&, const std::vector<size_t>&, bool, bool) override { unsupported(); }
			bool DidRebalance() const override { return false; }
			const std::vector<double>& GetPointsBuildWeights() const override { return base_.GetPointsBuildWeights(); }
			const std::shared_ptr<EnvironmentAgent<Vector3D> > GetEnvironmentAgent() const override { return base_.GetEnvironmentAgent(); }
			void PreparePoints(const std::vector<Vector3D>&, const std::vector<size_t>&) override { unsupported(); }
#endif
			void BuildPartially(const std::vector<Vector3D>&, const std::vector<size_t>&) override { unsupported(); }
			size_t GetContainingCell(const Vector3D&) const override { unsupported(); return 0; }
			vector<Vector3D>& GetFacePoints() override { unsupported(); return empty_pts_; }
			vector<Vector3D> const& GetFacePoints() const override { return base_.GetFacePoints(); }
			point_vec const& GetPointsInFace(size_t) const override { unsupported(); return empty_pv_; }
			vector<point_vec>& GetAllPointsInFace() override { unsupported(); return empty_vpv_; }
			vector<point_vec> const& GetAllPointsInFace() const override { unsupported(); return empty_vpv_; }
			Tessellation3D* clone() const override { unsupported(); return nullptr; }
			bool NearBoundary(size_t index) const override
			{
				for (size_t f : cell_faces_[index])
					if (boundary_face_[f] != 0)
						return true;
				return false;
			}
			bool IsPointInCell(const Vector3D&, size_t, bool) const override { unsupported(); return false; }
			void GetNeighborNeighbors(vector<size_t>&, size_t) const override { unsupported(); }
			Vector3D CalcFaceVelocity(size_t, Vector3D const&, Vector3D const&) const override { unsupported(); return Vector3D(); }
			void BuildNoBox(vector<Vector3D> const&, vector<vector<Vector3D> > const&, vector<size_t>) override { unsupported(); }
			void output(std::string const&) const override { unsupported(); }
			void SetBox(Vector3D const&, Vector3D const&) override { unsupported(); }
			std::vector<Face>& ModifyBoxFaces() override { unsupported(); return empty_faces_; }

		private:
			static size_t nextGeneration()
			{
				static std::atomic<size_t> counter(1);
				return counter.fetch_add(1, std::memory_order_relaxed);
			}

			[[noreturn]] static void unsupported()
			{
				throw UniversalError("SubsetSlopeTessellation: unsupported method called");
			}

			Tessellation3D const& base_;
			size_t n_org_;
			size_t build_generation_;
			std::vector<face_vec> cell_faces_;
			std::vector<double> volumes_;
			std::vector<double> widths_;
			std::vector<Vector3D> mesh_points_;
			std::vector<Vector3D> cell_cm_;
			std::vector<unsigned char> outside_box_;
			std::vector<std::pair<size_t, size_t> > face_neighbors_;
			std::vector<Vector3D> face_cm_;
			std::vector<double> face_area_;
			std::vector<unsigned char> boundary_face_;
			Tessellation3D::AllPointsMap indices_in_all_;
			std::vector<Vector3D> empty_pts_;
			point_vec empty_pv_;
			std::vector<point_vec> empty_vpv_;
			std::vector<Face> empty_faces_;
#ifdef RICH_MPI
			std::vector<std::vector<size_t> > empty_vv_;
			std::vector<size_t> empty_v_;
			std::vector<int> empty_int_;
#endif
		};

		double ClipBoundsScale(ClipBounds const& bounds)
		{
			if (!bounds.valid)
				return 1.0;
			return std::max(1.0, fastabs(bounds.upper - bounds.lower));
		}

		bool ClipBoundsDisjoint(ClipBounds const& a, ClipBounds const& b)
		{
			if (!a.valid || !b.valid)
				return false;
			const double tol = 1e-12 * std::max(ClipBoundsScale(a), ClipBoundsScale(b));
			return a.upper.x < b.lower.x - tol || b.upper.x < a.lower.x - tol ||
				a.upper.y < b.lower.y - tol || b.upper.y < a.lower.y - tol ||
				a.upper.z < b.lower.z - tol || b.upper.z < a.lower.z - tol;
		}

	void RemoveRefineNeighborRemove(Tessellation3D const& tess, std::vector<size_t> const& remove,
		PointsToNeighborsMap const& removal_targets, std::vector<size_t> &refine,
		std::vector<Vector3D> &refine_direction)
	{
		const size_t Nrefine = refine.size();
#ifdef RICH_MPI
		unsigned long long counts[2] = {
			static_cast<unsigned long long>(remove.size()),
			static_cast<unsigned long long>(refine.size())};
		MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
		if (counts[0] == 0 || counts[1] == 0)
			return;

		int rank = 0;
		int world_size = 1;
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
		MPI_Comm_size(MPI_COMM_WORLD, &world_size);
		std::vector<std::vector<size_t> > blocked_by_rank(static_cast<size_t>(world_size));
		for (size_t source : remove)
		{
			auto found = removal_targets.find(source);
			if (found == removal_targets.end())
				throw UniversalError("Missing refine/removal conflict targets");
			for (const RemotePoint &target : found->second)
				blocked_by_rank[static_cast<size_t>(target.rank)].push_back(target.indexOnRank);
		}
		std::vector<size_t> own_blocked;
		own_blocked.swap(blocked_by_rank[static_cast<size_t>(rank)]);
		for (std::vector<size_t> &rank_targets : blocked_by_rank)
		{
			if (rank_targets.size() > 1)
			{
				std::sort(rank_targets.begin(), rank_targets.end());
				rank_targets.erase(std::unique(rank_targets.begin(), rank_targets.end()), rank_targets.end());
			}
		}
		blocked_by_rank = MPI_Exchange_all_to_all_sparse(blocked_by_rank, MPI_COMM_WORLD);
		blocked_by_rank[static_cast<size_t>(rank)].swap(own_blocked);
		std::vector<char> blocked(tess.GetPointNo(), 0);
		for (const std::vector<size_t> &from_rank : blocked_by_rank)
			for (size_t target : from_rank)
				if (target < blocked.size())
					blocked[target] = 1;
#else
		if (remove.empty() || refine.empty())
			return;
		std::vector<char> blocked(tess.GetPointNo(), 0);
		for (size_t source : remove)
		{
			auto found = removal_targets.find(source);
			if (found == removal_targets.end())
				throw UniversalError("Missing refine/removal conflict targets");
			for (const RemotePoint &target : found->second)
				if (target.index < blocked.size())
					blocked[target.index] = 1;
		}
#endif

		vector<size_t> newrefine;
		newrefine.reserve(Nrefine);
		std::vector<Vector3D> new_direction;
		new_direction.reserve(Nrefine);
		for (size_t i = 0; i < Nrefine; ++i)
		{
			if (refine[i] < blocked.size() && !blocked[refine[i]])
			{
				newrefine.push_back(refine[i]);
				if (!refine_direction.empty())
					new_direction.push_back(refine_direction[i]);
			}
		}
		refine = newrefine;
		refine_direction = new_direction;
	}

	std::pair<vector<size_t>, vector<double> > GreedyRemoveCandidates(
		vector<double> const& merits, vector<size_t> const& candidates,
		Tessellation3D const& tess, vector<ComputationalCell3D> const& cells)
	{
		if (merits.size() != candidates.size())
			throw UniversalError("Merits and Candidates don't have same size in GreedyRemoveCandidates");
#ifndef RICH_MPI
		size_t N = candidates.size();
		vector<size_t> all_candidates = candidates;
		vector<double> all_merits = merits;
		vector<size_t> all_ids;
		all_ids.reserve(N);
		for (size_t candidate : candidates)
			all_ids.push_back(cells[candidate].ID);

		size_t Nall = all_candidates.size();
		std::unordered_set<size_t> candidate_set(all_candidates.begin(), all_candidates.end());
		std::unordered_map<size_t, vector<size_t> > candidate_adj;
		vector<size_t> neigh;
		for (size_t k = 0; k < Nall; ++k)
		{
			size_t cell = all_candidates[k];
			tess.GetNeighbors(cell, neigh);
			for (size_t j = 0; j < neigh.size(); ++j)
			{
				if (candidate_set.count(neigh[j]))
				{
					candidate_adj[cell].push_back(neigh[j]);
					if (neigh[j] != cell)
						candidate_adj[neigh[j]].push_back(cell);
				}
			}
		}

		vector<size_t> order(Nall);
		for (size_t i = 0; i < Nall; ++i)
			order[i] = i;
		std::sort(order.begin(), order.end(), [&](size_t a, size_t b)
		{
			if (all_merits[a] != all_merits[b])
				return all_merits[a] > all_merits[b];
			return all_ids[a] < all_ids[b];
		});

		std::unordered_set<size_t> excluded;
		vector<size_t> result_names;
		vector<double> result_merits;
		result_names.reserve(N);
		result_merits.reserve(N);
		for (size_t k = 0; k < Nall; ++k)
		{
			size_t idx = order[k];
			size_t cell = all_candidates[idx];
			if (excluded.count(cell))
				continue;
			result_names.push_back(cell);
			result_merits.push_back(all_merits[idx]);
			std::unordered_map<size_t, vector<size_t> >::const_iterator adj_it = candidate_adj.find(cell);
			if (adj_it != candidate_adj.end())
			{
				for (size_t j = 0; j < adj_it->second.size(); ++j)
					excluded.insert(adj_it->second[j]);
			}
		}

		vector<size_t> sort_idx = sort_index(result_names);
		result_names = VectorValues(result_names, sort_idx);
		result_merits = VectorValues(result_merits, sort_idx);
		return std::pair<vector<size_t>, vector<double> >(result_names, result_merits);
#else
		size_t const N = candidates.size();
		vector<size_t> AllCandidates = candidates;
		vector<double> AllMerits = merits;
		vector<size_t> AllIds;
		AllIds.reserve(N);
		for(size_t Candidate : candidates)
			AllIds.push_back(cells[Candidate].ID);

		size_t const Norg = tess.GetPointNo();
		vector<vector<size_t> > DuplicatedIndices = tess.GetDuplicatedPoints();
		vector<vector<size_t> > SortIndices(DuplicatedIndices.size());
		for(size_t Peer = 0; Peer < DuplicatedIndices.size(); ++Peer) {
			sort_index(DuplicatedIndices[Peer], SortIndices[Peer]);
			std::sort(DuplicatedIndices[Peer].begin(), DuplicatedIndices[Peer].end());
		}
		size_t const Peers = DuplicatedIndices.size();
		vector<vector<size_t> > Indices(Peers);
		vector<vector<double> > MeritSend(Peers);
		vector<vector<size_t> > IdSend(Peers);
		vector<vector<size_t> > LocalCellsSent(Peers);
		vector<size_t> Neighbors;
		for(size_t i = 0; i < N; ++i) {
			tess.GetNeighbors(candidates[i], Neighbors);
			bool HasGhost = false;
			for(size_t Neighbor : Neighbors) {
				if(Neighbor >= Norg) {
					HasGhost = true;
					break;
				}
			}
			if(!HasGhost)
				continue;
			for(size_t Peer = 0; Peer < Peers; ++Peer) {
				vector<size_t>::const_iterator Found = binary_find(DuplicatedIndices[Peer].begin(),
					DuplicatedIndices[Peer].end(), candidates[i]);
				if(Found != DuplicatedIndices[Peer].end()) {
					Indices[Peer].push_back(SortIndices[Peer][static_cast<size_t>(Found -
						DuplicatedIndices[Peer].begin())]);
					MeritSend[Peer].push_back(merits[i]);
					IdSend[Peer].push_back(cells[candidates[i]].ID);
					LocalCellsSent[Peer].push_back(candidates[i]);
				}
			}
		}
		vector<vector<size_t> > AdjSend(Peers);
		vector<size_t> BatchOf;
		for(size_t Peer = 0; Peer < Peers; ++Peer) {
			size_t const M = LocalCellsSent[Peer].size();
			if(M < 2)
				continue;
			for(size_t m = 0; m < M; ++m) {
				size_t const Cell = LocalCellsSent[Peer][m];
				if(Cell >= BatchOf.size())
					BatchOf.resize(Cell + 1, std::numeric_limits<size_t>::max());
				BatchOf[Cell] = m;
			}
			for(size_t m = 0; m < M; ++m) {
				tess.GetNeighbors(LocalCellsSent[Peer][m], Neighbors);
				for(size_t Neighbor : Neighbors) {
					if(Neighbor < BatchOf.size() && BatchOf[Neighbor] != std::numeric_limits<size_t>::max() &&
					   BatchOf[Neighbor] > m) {
						AdjSend[Peer].push_back(m);
						AdjSend[Peer].push_back(BatchOf[Neighbor]);
					}
				}
			}
			for(size_t m = 0; m < M; ++m)
				BatchOf[LocalCellsSent[Peer][m]] = std::numeric_limits<size_t>::max();
		}
		std::vector<int> const& DupProcs = tess.GetDuplicatedProcs();
		Indices = MPI_exchange_data(DupProcs, Indices);
		MeritSend = MPI_exchange_data(DupProcs, MeritSend);
		IdSend = MPI_exchange_data(DupProcs, IdSend);
		AdjSend = MPI_exchange_data(DupProcs, AdjSend);
		for(size_t Peer = 0; Peer < Peers; ++Peer) {
			if(!Indices[Peer].empty()) {
				Indices[Peer] = VectorValues(tess.GetGhostIndeces()[Peer], Indices[Peer]);
				AllCandidates.insert(AllCandidates.end(), Indices[Peer].begin(), Indices[Peer].end());
				AllMerits.insert(AllMerits.end(), MeritSend[Peer].begin(), MeritSend[Peer].end());
				AllIds.insert(AllIds.end(), IdSend[Peer].begin(), IdSend[Peer].end());
			}
		}

		size_t const Nall = AllCandidates.size();
		size_t FlagSize = 0;
		for(size_t Cell : AllCandidates)
			FlagSize = std::max(FlagSize, Cell + 1);
		vector<char> IsCandidate(FlagSize, 0);
		for(size_t Cell : AllCandidates)
			IsCandidate[Cell] = 1;
		vector<size_t> EdgeFrom;
		vector<size_t> EdgeTo;
		for(size_t k = 0; k < Nall; ++k) {
			size_t const Cell = AllCandidates[k];
			if(Cell >= Norg)
				continue;
			tess.GetNeighbors(Cell, Neighbors);
			for(size_t Neighbor : Neighbors) {
				if(Neighbor >= FlagSize || IsCandidate[Neighbor] == 0)
					continue;
				EdgeFrom.push_back(Cell);
				EdgeTo.push_back(Neighbor);
				if(Neighbor != Cell) {
					EdgeFrom.push_back(Neighbor);
					EdgeTo.push_back(Cell);
				}
			}
		}
		for(size_t Peer = 0; Peer < Peers; ++Peer) {
			for(size_t p = 0; p + 1 < AdjSend[Peer].size(); p += 2) {
				size_t const GhostA = Indices[Peer][AdjSend[Peer][p]];
				size_t const GhostB = Indices[Peer][AdjSend[Peer][p + 1]];
				EdgeFrom.push_back(GhostA);
				EdgeTo.push_back(GhostB);
				EdgeFrom.push_back(GhostB);
				EdgeTo.push_back(GhostA);
			}
		}
		vector<size_t> AdjOffsets(FlagSize + 1, 0);
		for(size_t From : EdgeFrom)
			++AdjOffsets[From + 1];
		for(size_t Cell = 0; Cell < FlagSize; ++Cell)
			AdjOffsets[Cell + 1] += AdjOffsets[Cell];
		vector<size_t> Adjacent(EdgeTo.size());
		{
			vector<size_t> Fill(AdjOffsets.begin(), AdjOffsets.end() - 1);
			for(size_t Edge = 0; Edge < EdgeFrom.size(); ++Edge)
				Adjacent[Fill[EdgeFrom[Edge]]++] = EdgeTo[Edge];
		}

		vector<size_t> Order(Nall);
		for(size_t i = 0; i < Nall; ++i)
			Order[i] = i;
		std::sort(Order.begin(), Order.end(), [&](size_t a, size_t b) {
			if(AllMerits[a] != AllMerits[b])
				return AllMerits[a] > AllMerits[b];
			return AllIds[a] < AllIds[b];
		});
		vector<char> Excluded(FlagSize, 0);
		vector<size_t> ResultNames;
		vector<double> ResultMerits;
		ResultNames.reserve(N);
		ResultMerits.reserve(N);
		for(size_t k = 0; k < Nall; ++k) {
			size_t const Index = Order[k];
			size_t const Cell = AllCandidates[Index];
			if(Excluded[Cell] != 0)
				continue;
			if(Cell < Norg) {
				ResultNames.push_back(Cell);
				ResultMerits.push_back(AllMerits[Index]);
			}
			for(size_t Edge = AdjOffsets[Cell]; Edge < AdjOffsets[Cell + 1]; ++Edge)
				Excluded[Adjacent[Edge]] = 1;
		}
		vector<size_t> SortIndex = sort_index(ResultNames);
		ResultNames = VectorValues(ResultNames, SortIndex);
		ResultMerits = VectorValues(ResultMerits, SortIndex);
		return std::pair<vector<size_t>, vector<double> >(ResultNames, ResultMerits);
#endif
	}

	bool HigherRemovalPriority(double merit_a, size_t id_a, double merit_b, size_t id_b)
	{
		return merit_a > merit_b || (merit_a == merit_b && id_a < id_b);
	}

	struct PairProposal
	{
		size_t anchor_id;
		int candidate_rank;
		size_t candidate_index;
		size_t candidate_id;
		double merit;
	};

	struct PairGrant
	{
		size_t candidate_index;
		size_t candidate_id;
		double merit;
	};

	std::pair<vector<size_t>, vector<double> > AddNeighborRemovalPartners(
		std::pair<vector<size_t>, vector<double> > const& anchors,
		vector<size_t> const& candidates, vector<double> const& merits,
		Tessellation3D const& tess, vector<ComputationalCell3D> const& cells)
	{
		const size_t norg = tess.GetPointNo();
		std::vector<char> anchor_flags(norg, 0);
		std::unordered_set<size_t> anchor_ids;
		for (size_t cell : anchors.first)
		{
			anchor_flags[cell] = 1;
			anchor_ids.insert(cells[cell].ID);
		}

		int rank = 0;
		int world_size = 1;
#ifdef RICH_MPI
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
		MPI_Comm_size(MPI_COMM_WORLD, &world_size);
		// Points that are not MPI ghosts (rigid-wall mirrors) would otherwise
		// take the first entry's value, i.e. become anchors whenever local cell
		// 0 is one.
		const char no_anchor = 0;
		MPI_exchange_data(tess, anchor_flags, true, 1, &no_anchor);
		std::vector<int> ghost_owner(tess.getMeshPoints().size(), -1);
		{
			std::vector<int> const dup_procs = tess.GetDuplicatedProcs();
			std::vector<std::vector<size_t> > const& ghost_indices = tess.GetGhostIndeces();
			for (size_t peer = 0; peer < dup_procs.size() && peer < ghost_indices.size(); ++peer)
				for (size_t ghost : ghost_indices[peer])
					if (ghost < ghost_owner.size())
						ghost_owner[ghost] = dup_procs[peer];
		}
#endif

		std::vector<std::vector<PairProposal> > proposals(static_cast<size_t>(world_size));
		std::vector<size_t> neigh;
		for (size_t i = 0; i < candidates.size(); ++i)
		{
			const size_t candidate = candidates[i];
			if (anchor_flags[candidate])
				continue;
			tess.GetNeighbors(candidate, neigh);
			size_t anchor_neighbor = std::numeric_limits<size_t>::max();
			size_t anchor_count = 0;
			for (size_t neighbor : neigh)
			{
				// A rigid-wall mirror is not a cell: never an anchor, and it has
				// no owner (GetOwner of a point outside the box throws).
				if (neighbor >= norg && tess.IsPointOutsideBox(neighbor))
					continue;
				if (neighbor < anchor_flags.size() && anchor_flags[neighbor])
				{
					anchor_neighbor = neighbor;
					++anchor_count;
				}
			}
			// A partner may attach to exactly one anchor. This is what bounds
			// every connected simultaneous-removal component to a pair.
			if (anchor_count != 1)
				continue;

#ifdef RICH_MPI
			int anchor_owner = rank;
			if (anchor_neighbor >= norg)
			{
				if (anchor_neighbor < ghost_owner.size() && ghost_owner[anchor_neighbor] >= 0)
					anchor_owner = ghost_owner[anchor_neighbor];
				else
					anchor_owner = tess.GetOwner(tess.GetMeshPoint(anchor_neighbor));
			}
#else
			const int anchor_owner = rank;
#endif
			PairProposal proposal;
			proposal.anchor_id = cells[anchor_neighbor].ID;
			proposal.candidate_rank = rank;
			proposal.candidate_index = candidate;
			proposal.candidate_id = cells[candidate].ID;
			proposal.merit = merits[i];
			proposals[static_cast<size_t>(anchor_owner)].push_back(proposal);
		}

#ifdef RICH_MPI
		{
			std::vector<PairProposal> own_proposals;
			own_proposals.swap(proposals[static_cast<size_t>(rank)]);
			proposals = MPI_Exchange_all_to_all_sparse(proposals, MPI_COMM_WORLD);
			proposals[static_cast<size_t>(rank)].swap(own_proposals);
		}
#endif

		std::unordered_map<size_t, PairProposal> best_for_anchor;
		for (const std::vector<PairProposal> &from_rank : proposals)
		{
			for (const PairProposal &proposal : from_rank)
			{
				if (!anchor_ids.count(proposal.anchor_id))
					continue;
				auto found = best_for_anchor.find(proposal.anchor_id);
				if (found == best_for_anchor.end() ||
					HigherRemovalPriority(proposal.merit, proposal.candidate_id,
						found->second.merit, found->second.candidate_id))
					best_for_anchor[proposal.anchor_id] = proposal;
			}
		}

		std::vector<std::vector<PairGrant> > grants(static_cast<size_t>(world_size));
		for (const auto &item : best_for_anchor)
		{
			const PairProposal &proposal = item.second;
			PairGrant grant;
			grant.candidate_index = proposal.candidate_index;
			grant.candidate_id = proposal.candidate_id;
			grant.merit = proposal.merit;
			grants[static_cast<size_t>(proposal.candidate_rank)].push_back(grant);
		}

#ifdef RICH_MPI
		{
			std::vector<PairGrant> own_grants;
			own_grants.swap(grants[static_cast<size_t>(rank)]);
			grants = MPI_Exchange_all_to_all_sparse(grants, MPI_COMM_WORLD);
			grants[static_cast<size_t>(rank)].swap(own_grants);
		}
#endif

		vector<size_t> partner_candidates;
		vector<double> partner_merits;
		for (const std::vector<PairGrant> &from_rank : grants)
		{
			for (const PairGrant &grant : from_rank)
			{
				if (grant.candidate_index < norg &&
					cells[grant.candidate_index].ID == grant.candidate_id)
				{
					partner_candidates.push_back(grant.candidate_index);
					partner_merits.push_back(grant.merit);
				}
			}
		}

		// Independently thin the granted partners. Two partners that touch
		// would otherwise connect two anchor pairs into a larger component.
		std::pair<vector<size_t>, vector<double> > partners =
			GreedyRemoveCandidates(partner_merits, partner_candidates, tess, cells);

		vector<size_t> result_names = anchors.first;
		vector<double> result_merits = anchors.second;
		result_names.insert(result_names.end(), partners.first.begin(), partners.first.end());
		result_merits.insert(result_merits.end(), partners.second.begin(), partners.second.end());
		vector<size_t> sort_idx = sort_index(result_names);
		result_names = VectorValues(result_names, sort_idx);
		result_merits = VectorValues(result_merits, sort_idx);
		return std::make_pair(result_names, result_merits);
	}

	struct RemovalVolumeClaim
	{
		size_t target_index;
		int source_rank;
		size_t source_index;
		size_t source_id;
		double source_volume;
		double source_merit;
	};

	struct RemovalVolumeVeto
	{
		size_t source_index;
		size_t source_id;
	};

    std::pair<vector<size_t>, vector<double> > EnforceRemovalVolumeGrowthLimit(
        std::pair<vector<size_t>, vector<double> > const& Proposed, Tessellation3D const& tess,
        vector<ComputationalCell3D> const& cells, PointsToNeighborsMap& TargetMap) {
        TargetMap.clear();
#ifndef RICH_MPI
        if(Proposed.first.empty())
            return Proposed;

        std::unordered_map<size_t, double> merit_by_index;
        for(size_t i = 0; i < Proposed.first.size(); ++i)
            merit_by_index[Proposed.first[i]] = Proposed.second[i];

        const size_t norg_serial = tess.GetPointNo();
        bool const has_periodic_serial = tess.HasPeriodic();
        auto resolve_serial_neighbor = [&](size_t other) -> size_t {
            if(other < norg_serial)
                return other;
            if(has_periodic_serial && tess.IsPeriodicImage(other)) {
                size_t const physical = tess.ResolvePeriodicImageIndex(other);
                if(physical < norg_serial)
                    return physical;
            }
            return std::numeric_limits<size_t>::max();
        };
        std::vector<char> selected(norg_serial, 0);
        for(size_t source : Proposed.first)
            selected[source] = 1;

        std::vector<double> pair_ext_cond(norg_serial, 0.0);
        std::vector<size_t> added_selected;
        while(true) {
            for(size_t source : Proposed.first) {
                if(!selected[source])
                    continue;
                double ext_cond = 0.0;
                const face_vec& faces = tess.GetCellFaces(source);
                for(size_t face : faces) {
                    const std::pair<size_t, size_t>& neighbors = tess.GetFaceNeighbors(face);
                    const size_t other = neighbors.first == source ? neighbors.second : neighbors.first;
                    const size_t physical = resolve_serial_neighbor(other);
                    if(physical >= norg_serial || physical == source)
                        continue;
                    if(!selected[physical]) {
                        const double g = RemovalFaceConductance(tess, face, source, other);
                        if(g > 0.0)
                            ext_cond += g;
                    }
                }
                pair_ext_cond[source] = ext_cond;
            }

            std::map<size_t, std::vector<RemovalVolumeClaim> > claims_by_target;
            for(size_t source : Proposed.first) {
                if(!selected[source])
                    continue;
                double comp_vol = tess.GetVolume(source);
                double comp_cond = pair_ext_cond[source];
                const face_vec& faces = tess.GetCellFaces(source);
                added_selected.clear();
                for(size_t face : faces) {
                    const std::pair<size_t, size_t>& neighbors = tess.GetFaceNeighbors(face);
                    const size_t other = neighbors.first == source ? neighbors.second : neighbors.first;
                    const size_t physical = resolve_serial_neighbor(other);
                    if(physical >= norg_serial || physical == source)
                        continue;
                    if(selected[physical] &&
                       std::find(added_selected.begin(), added_selected.end(), physical) == added_selected.end()) {
                        added_selected.push_back(physical);
                        comp_vol += tess.GetVolume(physical);
                        comp_cond += pair_ext_cond[physical];
                    }
                }
                for(size_t face : faces) {
                    const std::pair<size_t, size_t>& neighbors = tess.GetFaceNeighbors(face);
                    const size_t other = neighbors.first == source ? neighbors.second : neighbors.first;
                    const size_t physical = resolve_serial_neighbor(other);
                    if(physical >= norg_serial || physical == source || selected[physical])
                        continue;
                    const double g = RemovalFaceConductance(tess, face, source, other);
                    const double claimed = WeightedRemovalClaim(comp_vol, g, comp_cond);
                    if(!(claimed > 0.0))
                        continue;
                    RemovalVolumeClaim claim;
                    claim.target_index = physical;
                    claim.source_rank = 0;
                    claim.source_index = source;
                    claim.source_id = cells[source].ID;
                    claim.source_volume = claimed;
                    claim.source_merit = merit_by_index[source];
                    claims_by_target[physical].push_back(claim);
                }
            }

            std::vector<RemovalVolumeVeto> vetoes;
            for(auto& target_claims : claims_by_target) {
                const size_t target = target_claims.first;
                if(target >= norg_serial || selected[target])
                    continue;
                double claimed_volume = 0.0;
                for(const RemovalVolumeClaim& claim : target_claims.second)
                    claimed_volume += claim.source_volume;
                const double headroom = (removal_volume_growth_limit - 1.0) * tess.GetVolume(target);
                if(claimed_volume <= headroom * (1.0 + 1e-12))
                    continue;
                std::sort(target_claims.second.begin(), target_claims.second.end(),
                    [](const RemovalVolumeClaim& a, const RemovalVolumeClaim& b) {
                        if(a.source_merit != b.source_merit)
                            return a.source_merit < b.source_merit;
                        return a.source_id > b.source_id;
                    });
                for(const RemovalVolumeClaim& claim : target_claims.second) {
                    if(claimed_volume <= headroom * (1.0 + 1e-12))
                        break;
                    RemovalVolumeVeto veto;
                    veto.source_index = claim.source_index;
                    veto.source_id = claim.source_id;
                    vetoes.push_back(veto);
                    claimed_volume -= claim.source_volume;
                }
            }

            int removed_local = 0;
            for(const RemovalVolumeVeto& veto : vetoes) {
                if(veto.source_index < selected.size() && selected[veto.source_index] &&
                   cells[veto.source_index].ID == veto.source_id) {
                    selected[veto.source_index] = 0;
                    ++removed_local;
                }
            }
            if(removed_local == 0)
                break;
        }

        vector<size_t> result_names;
        vector<double> result_merits;
        for(size_t i = 0; i < Proposed.first.size(); ++i) {
            if(selected[Proposed.first[i]]) {
                result_names.push_back(Proposed.first[i]);
                result_merits.push_back(Proposed.second[i]);
            }
        }
        if(!result_names.empty()) {
            TargetMap = GetKOrderNeighbors(tess, result_names, removal_target_order, true);
            for(size_t source : result_names)
                if(TargetMap.find(source) == TargetMap.end())
                    throw UniversalError("Missing retained removal target map");
        }
        return std::make_pair(result_names, result_merits);
#else
        int Rank = 0;
        int WorldSize = 1;
        MPI_Comm_rank(MPI_COMM_WORLD, &Rank);
        MPI_Comm_size(MPI_COMM_WORLD, &WorldSize);
        int ProposedGlobal = static_cast<int>(Proposed.first.size());
        MPI_Allreduce(MPI_IN_PLACE, &ProposedGlobal, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        if(ProposedGlobal == 0)
            return Proposed;
        size_t const Count = Proposed.first.size();
        size_t const Norg = tess.GetPointNo();
        size_t const None = std::numeric_limits<size_t>::max();
        int NameError = 0;
        std::vector<int> const& DupProcs = tess.GetDuplicatedProcs();
        std::vector<std::vector<size_t> > const& GhostIndices = tess.GetGhostIndeces();
        std::vector<std::vector<size_t> > const& DupPoints = tess.GetDuplicatedPoints();
        if(DupProcs.size() != GhostIndices.size())
            NameError = 1;
        std::unordered_map<size_t, std::pair<size_t, size_t> > GhostLookup;
        {
            size_t GhostCount = 0;
            for(std::vector<size_t> const& PeerGhosts : GhostIndices)
                GhostCount += PeerGhosts.size();
            GhostLookup.reserve(GhostCount);
        }
        for(size_t Peer = 0; Peer < GhostIndices.size(); ++Peer)
            for(size_t Position = 0; Position < GhostIndices[Peer].size(); ++Position)
                if(!GhostLookup.emplace(GhostIndices[Peer][Position], std::make_pair(Peer, Position)).second)
                    NameError = 1;
        std::unordered_map<size_t, size_t> InputToLocal;
        InputToLocal.reserve(Norg);
        for(auto const& Mapping : tess.GetIndicesInAllPoints())
            if(Mapping.first < Norg)
                InputToLocal.emplace(Mapping.second, Mapping.first);
        size_t const AllPointCount = tess.getAllPoints().size();
        std::vector<std::vector<size_t> > OwnerLocalOut(static_cast<size_t>(WorldSize));
        std::vector<char> Assigned(static_cast<size_t>(WorldSize), 0);
        for(size_t Peer = 0; Peer < DupProcs.size() && Peer < DupPoints.size(); ++Peer) {
            int const PeerRank = DupProcs[Peer];
            if(PeerRank < 0 || PeerRank >= WorldSize || PeerRank == Rank || Assigned[static_cast<size_t>(PeerRank)] != 0)
                continue;
            Assigned[static_cast<size_t>(PeerRank)] = 1;
            std::vector<size_t>& Out = OwnerLocalOut[static_cast<size_t>(PeerRank)];
            Out.reserve(DupPoints[Peer].size());
            for(size_t Compact : DupPoints[Peer]) {
                size_t Local = None;
                if(Compact < AllPointCount) {
                    auto const Found = InputToLocal.find(tess.GetInputIndexForAllPoint(Compact));
                    if(Found != InputToLocal.end())
                        Local = Found->second;
                }
                Out.push_back(Local);
            }
        }
        std::vector<std::vector<size_t> > const OwnerLocalIn = MPI_Exchange_all_to_all_sparse(OwnerLocalOut, MPI_COMM_WORLD);
        bool const HasPeriodicMpi = tess.HasPeriodic();
        auto Name = [&](size_t Point, std::pair<int, size_t>& Result) -> bool {
            if(Point < Norg) {
                Result = std::make_pair(Rank, Point);
                return true;
            }
            auto const Found = GhostLookup.find(Point);
            if(Found == GhostLookup.end()) {
                if(HasPeriodicMpi && tess.IsPeriodicImage(Point)) {
                    size_t const Resolved = tess.ResolvePeriodicImageIndex(Point);
                    if(Resolved < Norg) {
                        Result = std::make_pair(Rank, Resolved);
                        return true;
                    }
                }
                return false;
            }
            if(Found->second.first >= DupProcs.size())
                return false;
            size_t const Peer = Found->second.first;
            int const Owner = DupProcs[Peer];
            size_t const Position = Found->second.second;
            if(Owner < 0 || Owner >= WorldSize)
                return false;
            if(Owner == Rank) {
                if(Peer < DupPoints.size() && Position < DupPoints[Peer].size()) {
                    size_t const Compact = DupPoints[Peer][Position];
                    if(Compact < AllPointCount) {
                        auto const LocalFound = InputToLocal.find(tess.GetInputIndexForAllPoint(Compact));
                        if(LocalFound != InputToLocal.end()) {
                            Result = std::make_pair(Rank, LocalFound->second);
                            return true;
                        }
                    }
                }
                if(HasPeriodicMpi && tess.IsPeriodicImage(Point)) {
                    size_t const Resolved = tess.ResolvePeriodicImageIndex(Point);
                    if(Resolved < Norg) {
                        Result = std::make_pair(Rank, Resolved);
                        return true;
                    }
                }
                return false;
            }
            std::vector<size_t> const& Resolved = OwnerLocalIn[static_cast<size_t>(Owner)];
            if(Position >= Resolved.size() || Resolved[Position] == None)
                return false;
            Result = std::make_pair(Owner, Resolved[Position]);
            return true;
        };

        vector<double> Volumes(Norg, 0.0);
        for(size_t idx = 0; idx < Norg; ++idx)
            Volumes[idx] = tess.GetVolume(idx);
        double const ZeroDouble = 0.0;
        MPI_exchange_data(tess, Volumes, true, 1, &ZeroDouble);

        vector<double> SourceMerit(Proposed.second.begin(), Proposed.second.begin() +
            static_cast<std::ptrdiff_t>(std::min(Count, Proposed.second.size())));
        SourceMerit.resize(Count, 0.0);
        {
            std::unordered_map<size_t, double> LastMerit;
            bool Duplicates = false;
            for(size_t i = 0; i + 1 < Count && !Duplicates; ++i)
                Duplicates = Proposed.first[i] >= Proposed.first[i + 1];
            if(Duplicates) {
                for(size_t i = 0; i < Count; ++i)
                    LastMerit[Proposed.first[i]] = Proposed.second[i];
                for(size_t i = 0; i < Count; ++i)
                    SourceMerit[i] = LastMerit[Proposed.first[i]];
            }
        }
        std::vector<char> Selected(Norg, 0);
        for(size_t Source : Proposed.first)
            Selected[Source] = 1;
        std::vector<size_t> TargetCount(Norg + 1, 0);
        std::vector<RemovalVolumeClaim const*> ByTarget;
        std::vector<RemovalVolumeClaim> TargetClaims;
        std::vector<char> SelectedSync;
        std::vector<double> PairExtCond;
        std::vector<std::pair<int, size_t> > AddedSelectedMpi;
        char const NotSelected = 0;
        while(true) {
            SelectedSync.assign(Selected.begin(), Selected.end());
            MPI_exchange_data(tess, SelectedSync, true, 1, &NotSelected);
            auto ResolveMpiNeighborData = [&](size_t Other) -> size_t {
                if(Other < Norg)
                    return Other;
                if(tess.IsPointOutsideBox(Other)) {
                    if(!(HasPeriodicMpi && tess.IsPeriodicImage(Other)))
                        return None;
                    if(Other < SelectedSync.size() && GhostLookup.find(Other) != GhostLookup.end())
                        return Other;
                    size_t const Resolved = tess.ResolvePeriodicImageIndex(Other);
                    return Resolved < Norg ? Resolved : None;
                }
                return Other < SelectedSync.size() ? Other : None;
            };

            PairExtCond.assign(Norg, 0.0);
            for(size_t i = 0; i < Count; ++i) {
                size_t const Source = Proposed.first[i];
                if(!Selected[Source])
                    continue;
                double ExtCond = 0.0;
                face_vec const& Faces = tess.GetCellFaces(Source);
                for(size_t Face : Faces) {
                    std::pair<size_t, size_t> const& Neighbors = tess.GetFaceNeighbors(Face);
                    size_t const Other = Neighbors.first == Source ? Neighbors.second : Neighbors.first;
                    size_t const DataIdx = ResolveMpiNeighborData(Other);
                    if(DataIdx == None || DataIdx >= SelectedSync.size())
                        continue;
                    if(HasPeriodicMpi && Other >= Norg) {
                        std::pair<int, size_t> NamedCheck;
                        if(Name(Other, NamedCheck) && NamedCheck.first == Rank && NamedCheck.second == Source)
                            continue;
                    }
                    if(!SelectedSync[DataIdx]) {
                        double const G = RemovalFaceConductance(tess, Face, Source, Other);
                        if(G > 0.0)
                            ExtCond += G;
                    }
                }
                PairExtCond[Source] = ExtCond;
            }
            MPI_exchange_data(tess, PairExtCond, true, 1, &ZeroDouble);

            // Emit face-conductance-weighted claims only to 1-hop surviving face neighbors
            // (restoring commit 169d6261's WeightedRemovalClaim with O(ghosts) scaling).
            std::vector<std::vector<RemovalVolumeClaim> > Claims(static_cast<size_t>(WorldSize));
            for(size_t i = 0; i < Count; ++i) {
                size_t const Source = Proposed.first[i];
                if(!Selected[Source])
                    continue;
                double CompVol = Volumes[Source];
                double CompCond = PairExtCond[Source];
                face_vec const& Faces = tess.GetCellFaces(Source);
                if(HasPeriodicMpi)
                    AddedSelectedMpi.clear();
                for(size_t Face : Faces) {
                    std::pair<size_t, size_t> const& Neighbors = tess.GetFaceNeighbors(Face);
                    size_t const Other = Neighbors.first == Source ? Neighbors.second : Neighbors.first;
                    size_t const DataIdx = ResolveMpiNeighborData(Other);
                    if(DataIdx == None || DataIdx >= SelectedSync.size() ||
                       DataIdx >= Volumes.size() || DataIdx >= PairExtCond.size())
                        continue;
                    if(SelectedSync[DataIdx]) {
                        if(HasPeriodicMpi) {
                            std::pair<int, size_t> NamedSel;
                            if(!Name(Other, NamedSel)) {
                                NameError = 1;
                                continue;
                            }
                            if(NamedSel.first == Rank && NamedSel.second == Source)
                                continue;
                            if(std::find(AddedSelectedMpi.begin(), AddedSelectedMpi.end(), NamedSel) != AddedSelectedMpi.end())
                                continue;
                            AddedSelectedMpi.push_back(NamedSel);
                        }
                        CompVol += Volumes[DataIdx];
                        CompCond += PairExtCond[DataIdx];
                    }
                }
                for(size_t Face : Faces) {
                    std::pair<size_t, size_t> const& Neighbors = tess.GetFaceNeighbors(Face);
                    size_t const Other = Neighbors.first == Source ? Neighbors.second : Neighbors.first;
                    size_t const DataIdx = ResolveMpiNeighborData(Other);
                    if(DataIdx == None || DataIdx >= SelectedSync.size() || SelectedSync[DataIdx])
                        continue;
                    std::pair<int, size_t> Named;
                    if(!Name(Other, Named)) {
                        NameError = 1;
                        continue;
                    }
                    if(Named.first == Rank && Named.second == Source)
                        continue;
                    double const G = RemovalFaceConductance(tess, Face, Source, Other);
                    double const Claimed = WeightedRemovalClaim(CompVol, G, CompCond);
                    if(!(Claimed > 0.0))
                        continue;
                    RemovalVolumeClaim Claim;
                    Claim.target_index = Named.second;
                    Claim.source_rank = Rank;
                    Claim.source_index = Source;
                    Claim.source_id = cells[Source].ID;
                    Claim.source_volume = Claimed;
                    Claim.source_merit = SourceMerit[i];
                    Claims[static_cast<size_t>(Named.first)].push_back(Claim);
                }
            }
            int GlobalNameError = NameError;
            MPI_Allreduce(MPI_IN_PLACE, &GlobalNameError, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            if(GlobalNameError != 0)
                throw std::runtime_error(
                    "AMR3D::EnforceRemovalVolumeGrowthLimit: inconsistent MPI ghost metadata");
            std::vector<RemovalVolumeClaim> OwnClaims;
            OwnClaims.swap(Claims[static_cast<size_t>(Rank)]);
            Claims = MPI_Exchange_all_to_all_sparse(Claims, MPI_COMM_WORLD);
            Claims[static_cast<size_t>(Rank)].swap(OwnClaims);

            std::fill(TargetCount.begin(), TargetCount.end(), 0);
            for(std::vector<RemovalVolumeClaim> const& FromRank : Claims)
                for(RemovalVolumeClaim const& Claim : FromRank)
                    if(Claim.target_index < Norg)
                        ++TargetCount[Claim.target_index + 1];
            for(size_t Target = 0; Target < Norg; ++Target)
                TargetCount[Target + 1] += TargetCount[Target];
            ByTarget.assign(TargetCount[Norg], nullptr);
            {
                std::vector<size_t> Fill(TargetCount.begin(), TargetCount.end() - 1);
                for(std::vector<RemovalVolumeClaim> const& FromRank : Claims)
                    for(RemovalVolumeClaim const& Claim : FromRank)
                        if(Claim.target_index < Norg)
                            ByTarget[Fill[Claim.target_index]++] = &Claim;
            }

            std::vector<std::vector<RemovalVolumeVeto> > Vetoes(static_cast<size_t>(WorldSize));
            for(size_t Target = 0; Target < Norg; ++Target) {
                size_t const Begin = TargetCount[Target];
                size_t const End = TargetCount[Target + 1];
                if(Begin == End || Selected[Target])
                    continue;
                double ClaimedVolume = 0.0;
                for(size_t Entry = Begin; Entry < End; ++Entry)
                    ClaimedVolume += ByTarget[Entry]->source_volume;
                double const Headroom = (removal_volume_growth_limit - 1.0) * tess.GetVolume(Target);
                if(ClaimedVolume <= Headroom * (1.0 + 1e-12))
                    continue;
                TargetClaims.clear();
                for(size_t Entry = Begin; Entry < End; ++Entry)
                    TargetClaims.push_back(*ByTarget[Entry]);
                std::sort(TargetClaims.begin(), TargetClaims.end(),
                    [](const RemovalVolumeClaim &a, const RemovalVolumeClaim &b) {
                        if(a.source_merit != b.source_merit)
                            return a.source_merit < b.source_merit;
                        return a.source_id > b.source_id;
                    });
                for(RemovalVolumeClaim const& Claim : TargetClaims) {
                    if(ClaimedVolume <= Headroom * (1.0 + 1e-12))
                        break;
                    RemovalVolumeVeto Veto;
                    Veto.source_index = Claim.source_index;
                    Veto.source_id = Claim.source_id;
                    Vetoes[static_cast<size_t>(Claim.source_rank)].push_back(Veto);
                    ClaimedVolume -= Claim.source_volume;
                }
            }
            std::vector<RemovalVolumeVeto> OwnVetoes;
            OwnVetoes.swap(Vetoes[static_cast<size_t>(Rank)]);
            Vetoes = MPI_Exchange_all_to_all_sparse(Vetoes, MPI_COMM_WORLD);
            Vetoes[static_cast<size_t>(Rank)].swap(OwnVetoes);

            int RemovedLocal = 0;
            for(std::vector<RemovalVolumeVeto> const& FromRank : Vetoes) {
                for(RemovalVolumeVeto const& Veto : FromRank) {
                    if(Veto.source_index < Selected.size() && Selected[Veto.source_index] &&
                       cells[Veto.source_index].ID == Veto.source_id) {
                        Selected[Veto.source_index] = 0;
                        ++RemovedLocal;
                    }
                }
            }
            int RemovedGlobal = RemovedLocal;
            MPI_Allreduce(MPI_IN_PLACE, &RemovedGlobal, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            if(RemovedGlobal == 0)
                break;
        }

        vector<size_t> ResultNames;
        vector<double> ResultMerits;
        for(size_t i = 0; i < Count; ++i) {
            if(Selected[Proposed.first[i]]) {
                ResultNames.push_back(Proposed.first[i]);
                ResultMerits.push_back(Proposed.second[i]);
            }
        }
        // Collective: every rank calls it, with an empty list where nothing is retained.
        static_assert(removal_target_order == 2,
            "GetTwoHopNeighborsFast assumes removal_target_order == 2");
        TargetMap = GetTwoHopNeighborsFast(tess, ResultNames, MPI_COMM_WORLD);
        for(size_t Source : ResultNames)
            if(TargetMap.find(Source) == TargetMap.end())
                throw UniversalError("Missing retained removal target map");
        return std::make_pair(ResultNames, ResultMerits);
#endif
    }

    // The removal selection: greedy anchors, at most one partner per anchor, then the volume-growth limit over the
    // two-hop targets.  Collective.
    std::pair<vector<size_t>, vector<double> > SelectRemovals(
        std::pair<vector<size_t>, vector<double> > const& Candidates, Tessellation3D const& tess,
        vector<ComputationalCell3D> const& cells, PointsToNeighborsMap& Targets) {
        std::pair<vector<size_t>, vector<double> > const Anchors =
            GreedyRemoveCandidates(Candidates.second, Candidates.first, tess, cells);
        std::pair<vector<size_t>, vector<double> > const Proposed =
            AddNeighborRemovalPartners(Anchors, Candidates.first, Candidates.second, tess, cells);
        return EnforceRemovalVolumeGrowthLimit(Proposed, tess, cells, Targets);
    }

	std::vector<Vector3D> GetNewPoints(Tessellation3D const& tess, std::pair<vector<size_t>,
		vector<Vector3D> > &ToRefine, bool absolute_positions)
	{
#ifdef RICH_MPI
		int rank = 0;
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
		std::vector<size_t> bad_indeces;
		std::vector<size_t> neigh;
		size_t Nrefine = ToRefine.first.size();
		std::vector<Vector3D> res;
		res.reserve(Nrefine);
		if (absolute_positions)
		{
			// The refinement scheme supplied the new mesh points explicitly.
			if (ToRefine.second.size() != Nrefine)
			{
				UniversalError eo("AMR3D: absolute refine positions require one position per refined cell");
				eo.addEntry("cells to refine", static_cast<double>(Nrefine));
				eo.addEntry("positions", static_cast<double>(ToRefine.second.size()));
				throw eo;
			}
			res = ToRefine.second;
		}
		// Do we have a prefred direction?
		else if (!ToRefine.second.empty())
		{
			for (size_t i = 0; i < Nrefine; ++i)
			{
				double R = tess.GetWidth(ToRefine.first[i]);
				Vector3D newpoint = tess.GetMeshPoint(ToRefine.first[i]) + 0.25*R*ToRefine.second[i] / fastabs(ToRefine.second[i]);
				res.push_back(newpoint);
			}
		}
		else
		{
			// Find direction by opposite to closest point
			for (size_t i = 0; i < Nrefine; ++i)
			{
				// Find closest neighbor
				Vector3D point = tess.GetMeshPoint(ToRefine.first[i]);
				tess.GetNeighbors(ToRefine.first[i], neigh);
				double min_dist2 = ScalarProd(point - tess.GetMeshPoint(neigh[0]), point - tess.GetMeshPoint(neigh[0]));
				size_t index = 0;
				for (size_t j = 1; j < neigh.size(); ++j)
				{
					double temp = ScalarProd(point - tess.GetMeshPoint(neigh[j]), point - tess.GetMeshPoint(neigh[j]));
					if (temp < min_dist2)
					{
						index = j;
						min_dist2 = temp;
					}
				}
				// Make new point
				Vector3D n_split = (point - tess.GetMeshPoint(neigh[index]));
				n_split = normalize(n_split);
				res.push_back(point + 0.25*tess.GetWidth(ToRefine.first[i])*n_split);
			}
		}
		// Make sure point is inside domian
		std::pair<Vector3D, Vector3D> bb = tess.GetBoxCoordinates();
		for (size_t i = 0; i < Nrefine; ++i)
		{
			if (res[i].x > bb.second.x || res[i].x<bb.first.x || res[i].y>bb.second.y || res[i].y<bb.first.y
				|| res[i].z>bb.second.z || res[i].z < bb.first.z)
			{
				bad_indeces.push_back(i);
				continue;
			}
#ifdef RICH_MPI
			if (!tess.PointInMyDomain(res[i]))
			{
				// std::cout<<"Adding bad point "<<res[i]<<" index "<<i<<std::endl;
				bad_indeces.push_back(i);
				continue;
			}
#endif
		}
		if (!bad_indeces.empty())
		{
			RemoveVector(res, bad_indeces);
			RemoveVector(ToRefine.first, bad_indeces);
		}
		return res;
	}

#ifdef RICH_MPI
	void AppendPackedPolyhedron(const std::vector<Face> &poly, std::vector<double> &out)
	{
		out.push_back(static_cast<double>(poly.size()));
		for (const Face &f : poly)
		{
			out.push_back(static_cast<double>(f.vertices.size()));
			for (const Vector3D &v : f.vertices)
			{
				out.push_back(v.x);
				out.push_back(v.y);
				out.push_back(v.z);
			}
		}
	}

	void PackPolyhedron(const std::vector<Face> &poly, std::vector<double> &out)
	{
		out.clear();
		AppendPackedPolyhedron(poly, out);
	}

	void UnpackPolyhedron(const double *data, size_t &offset, std::vector<Face> &poly)
	{
		size_t nfaces = static_cast<size_t>(data[offset++]);
		poly.resize(nfaces);
		for (size_t i = 0; i < nfaces; ++i)
		{
			size_t nverts = static_cast<size_t>(data[offset++]);
			poly[i].vertices.resize(nverts);
			for (size_t j = 0; j < nverts; ++j)
			{
				poly[i].vertices[j].x = data[offset++];
				poly[i].vertices[j].y = data[offset++];
				poly[i].vertices[j].z = data[offset++];
			}
		}
	}

	ClipBounds ComputeBoundsFromPackedPolyhedron(const double *data, size_t data_size)
	{
		ClipBounds bounds;
		if (data_size == 0)
			return bounds;
		size_t offset = 0;
		size_t const nfaces = static_cast<size_t>(data[offset++]);
		for (size_t i = 0; i < nfaces && offset < data_size; ++i)
		{
			size_t const nverts = static_cast<size_t>(data[offset++]);
			if (nverts > (data_size - offset) / 3)
				break;
			for (size_t j = 0; j < nverts; ++j)
			{
				double const x = data[offset++];
				double const y = data[offset++];
				double const z = data[offset++];
				bounds.lower.x = std::min(bounds.lower.x, x);
				bounds.lower.y = std::min(bounds.lower.y, y);
				bounds.lower.z = std::min(bounds.lower.z, z);
				bounds.upper.x = std::max(bounds.upper.x, x);
				bounds.upper.y = std::max(bounds.upper.y, y);
				bounds.upper.z = std::max(bounds.upper.z, z);
				bounds.valid = true;
			}
		}
		return bounds;
	}

	void AppendPackedPlanes(const std::vector<Plane> &planes, std::vector<double> &out)
	{
		out.push_back(static_cast<double>(planes.size()));
		for (const Plane &p : planes)
		{
			out.push_back(p.normal.x);
			out.push_back(p.normal.y);
			out.push_back(p.normal.z);
			out.push_back(p.point.x);
			out.push_back(p.point.y);
			out.push_back(p.point.z);
		}
	}

	void PackPlanes(const std::vector<Plane> &planes, std::vector<double> &out)
	{
		out.clear();
		AppendPackedPlanes(planes, out);
	}

	void UnpackPlanes(const double *data, size_t &offset, std::vector<Plane> &planes)
	{
		size_t nplanes = static_cast<size_t>(data[offset++]);
		planes.resize(nplanes);
		for (size_t i = 0; i < nplanes; ++i)
		{
			planes[i].normal.x = data[offset++];
			planes[i].normal.y = data[offset++];
			planes[i].normal.z = data[offset++];
			planes[i].point.x = data[offset++];
			planes[i].point.y = data[offset++];
			planes[i].point.z = data[offset++];
		}
	}

	void PackBounds(const ClipBounds &b, std::vector<double> &out)
	{
		out.push_back(b.lower.x); out.push_back(b.lower.y); out.push_back(b.lower.z);
		out.push_back(b.upper.x); out.push_back(b.upper.y); out.push_back(b.upper.z);
		out.push_back(b.valid ? 1.0 : 0.0);
	}

	void UnpackBounds(const double *data, size_t &offset, ClipBounds &b)
	{
		b.lower.x = data[offset++]; b.lower.y = data[offset++]; b.lower.z = data[offset++];
		b.upper.x = data[offset++]; b.upper.y = data[offset++]; b.upper.z = data[offset++];
		b.valid = data[offset++] > 0.5;
	}

	struct ClipResultEntry
	{
		size_t task_id;
		double dv;
		Vector3D clip_CM;
	};

	// Zero-pack local / on-demand remote clip distributor.
	// Preserves exact fair_share offloading (> fair_share) and bit-identical
	// ClipResultEntry ordering ([0, sent_start), [sent_end, local_task_count),
	// then result_recv by rank), while skipping all pack/unpack for tasks that
	// stay local and overlapping local+remote clip execution in a single wave
	// before the result return exchange.
	template <typename PackTaskFn, typename ComputeLocalFn>
	void DistributeAndComputeClipsDirect(
		size_t local_task_count,
		const std::vector<double> &org_volumes,
		PackTaskFn &&pack_task_fn,
		ComputeLocalFn &&compute_local_fn,
		std::vector<ClipResultEntry> &results,
		MPI_Comm comm)
	{
		int myrank = 0, world_size = 1;
		MPI_Comm_rank(comm, &myrank);
		MPI_Comm_size(comm, &world_size);
		size_t const ws = static_cast<size_t>(world_size);

		std::vector<unsigned long long> task_counts(ws, 0);
		unsigned long long my_count = static_cast<unsigned long long>(local_task_count);
		MPI_Allgather(&my_count, 1, MPI_UNSIGNED_LONG_LONG, task_counts.data(), 1, MPI_UNSIGNED_LONG_LONG, comm);

		unsigned long long total_tasks = 0;
		for (size_t i = 0; i < ws; ++i)
			total_tasks += task_counts[i];

		results.clear();
		if (total_tasks == 0)
			return;

		size_t const fair_share = static_cast<size_t>((total_tasks + ws - 1) / ws);

		struct RankExcess { int rank; size_t excess; };
		struct RankDeficit { int rank; size_t deficit; };
		std::vector<RankExcess> overloaded;
		std::vector<RankDeficit> underloaded;
		for (int i = 0; i < world_size; ++i)
		{
			size_t const cnt = static_cast<size_t>(task_counts[static_cast<size_t>(i)]);
			if (cnt > fair_share)
				overloaded.push_back({i, cnt - fair_share});
			else if (cnt < fair_share)
				underloaded.push_back({i, fair_share - cnt});
		}

		ClipWorkspace clip_workspace;

		if (overloaded.empty() || underloaded.empty())
		{
			for (size_t t = 0; t < local_task_count; ++t)
				compute_local_fn(t, clip_workspace, results);
			return;
		}

		struct Assignment { int target_rank; size_t count; };
		std::vector<Assignment> my_assignments;
		size_t my_send_count = 0;
		{
			size_t u_idx = 0;
			size_t u_remaining = underloaded[0].deficit;

			for (size_t o = 0; o < overloaded.size(); ++o)
			{
				size_t to_distribute = overloaded[o].excess;
				size_t distributed_so_far = 0;
				while (to_distribute > 0 && u_idx < underloaded.size())
				{
					size_t const chunk = std::min(to_distribute, u_remaining);
					if (overloaded[o].rank == myrank)
						my_assignments.push_back({underloaded[u_idx].rank, chunk});
					to_distribute -= chunk;
					distributed_so_far += chunk;
					u_remaining -= chunk;
					if (u_remaining == 0)
					{
						++u_idx;
						if (u_idx < underloaded.size())
							u_remaining = underloaded[u_idx].deficit;
					}
				}
				if (overloaded[o].rank == myrank)
					my_send_count = distributed_so_far;
			}
		}

		size_t const sent_start = my_send_count > 0 ? fair_share : local_task_count;
		size_t const sent_end = sent_start + my_send_count;

		std::vector<std::vector<double>> send_data(ws);
		if (!my_assignments.empty())
		{
			size_t sent = 0;
			for (const Assignment &a : my_assignments)
			{
				size_t const tr = static_cast<size_t>(a.target_rank);
				send_data[tr].reserve(send_data[tr].size() + a.count * 384);
				for (size_t k = 0; k < a.count; ++k)
				{
					size_t const task_idx = sent_start + sent;
					send_data[tr].push_back(static_cast<double>(task_idx));
					send_data[tr].push_back(org_volumes[task_idx]);
					pack_task_fn(task_idx, send_data[tr]);
					++sent;
				}
			}
		}

		std::vector<std::vector<double>> recv_data = MPI_Exchange_all_to_all_sparse(send_data, comm);
		{
			std::vector<std::vector<double>>().swap(send_data);
		}

		// Compute received remote clips AND retained local clips in the same
		// parallel wave before the return exchange so overloaded and underloaded
		// ranks each perform <= fair_share clips concurrently.
		std::vector<std::vector<double>> result_send(ws);
		std::vector<Face> poly;
		std::vector<Plane> planes;
		for (size_t r = 0; r < ws; ++r)
		{
			if (recv_data[r].empty())
				continue;
			size_t offset = 0;
			while (offset < recv_data[r].size())
			{
				size_t const remote_task_id = static_cast<size_t>(recv_data[r][offset++]);
				double const ov = recv_data[r][offset++];
				UnpackPolyhedron(recv_data[r].data(), offset, poly);
				UnpackPlanes(recv_data[r].data(), offset, planes);
				ClipBounds source_bounds, target_bounds;
				UnpackBounds(recv_data[r].data(), offset, source_bounds);
				UnpackBounds(recv_data[r].data(), offset, target_bounds);

				auto [dv, clip_vol, clip_CM] = clipCells(poly, planes, clip_workspace, &source_bounds, &target_bounds);
				if (dv > ov * 1e-10)
				{
					result_send[r].push_back(static_cast<double>(remote_task_id));
					result_send[r].push_back(dv);
					result_send[r].push_back(clip_CM.x);
					result_send[r].push_back(clip_CM.y);
					result_send[r].push_back(clip_CM.z);
				}
			}
		}
		{
			std::vector<std::vector<double>>().swap(recv_data);
		}

		for (size_t t = 0; t < sent_start; ++t)
			compute_local_fn(t, clip_workspace, results);
		for (size_t t = sent_end; t < local_task_count; ++t)
			compute_local_fn(t, clip_workspace, results);

		std::vector<std::vector<double>> result_recv = MPI_Exchange_all_to_all_sparse(result_send, comm);

		for (size_t r = 0; r < ws; ++r)
		{
			size_t offset = 0;
			while (offset + 5 <= result_recv[r].size())
			{
				ClipResultEntry e;
				e.task_id = static_cast<size_t>(result_recv[r][offset++]);
				e.dv = result_recv[r][offset++];
				e.clip_CM.x = result_recv[r][offset++];
				e.clip_CM.y = result_recv[r][offset++];
				e.clip_CM.z = result_recv[r][offset++];
				results.push_back(e);
			}
		}
	}

	void DistributeAndComputeClips(
		const std::vector<double> &packed_tasks,
		size_t local_task_count,
		const std::vector<double> &org_volumes,
		std::vector<ClipResultEntry> &results,
		MPI_Comm comm)
	{
		std::vector<size_t> task_offsets(local_task_count);
		size_t task_offset = 0;
		for (size_t t = 0; t < local_task_count; ++t)
		{
			task_offsets[t] = task_offset;
			size_t const nfaces = static_cast<size_t>(packed_tasks[task_offset++]);
			for (size_t f = 0; f < nfaces; ++f)
			{
				size_t const nverts = static_cast<size_t>(packed_tasks[task_offset++]);
				task_offset += nverts * 3;
			}
			size_t const nplanes = static_cast<size_t>(packed_tasks[task_offset++]);
			task_offset += nplanes * 6;
			task_offset += 14; // source bounds + target bounds
		}

		std::vector<Face> poly;
		std::vector<Plane> planes;
		auto pack_task = [&](size_t t, std::vector<double> &out)
		{
			size_t const start = task_offsets[t];
			size_t const end = (t + 1 < local_task_count) ? task_offsets[t + 1] : packed_tasks.size();
			out.insert(out.end(), packed_tasks.begin() + static_cast<std::ptrdiff_t>(start),
				packed_tasks.begin() + static_cast<std::ptrdiff_t>(end));
		};
		auto compute_local = [&](size_t t, ClipWorkspace &clip_workspace, std::vector<ClipResultEntry> &out)
		{
			size_t offset = task_offsets[t];
			UnpackPolyhedron(packed_tasks.data(), offset, poly);
			UnpackPlanes(packed_tasks.data(), offset, planes);
			ClipBounds source_bounds, target_bounds;
			UnpackBounds(packed_tasks.data(), offset, source_bounds);
			UnpackBounds(packed_tasks.data(), offset, target_bounds);
			auto [dv, clip_vol, clip_CM] = clipCells(poly, planes, clip_workspace, &source_bounds, &target_bounds);
			if (dv > org_volumes[t] * 1e-10)
			{
				ClipResultEntry e;
				e.task_id = t;
				e.dv = dv;
				e.clip_CM = clip_CM;
				out.push_back(e);
			}
		};
		DistributeAndComputeClipsDirect(local_task_count, org_volumes, pack_task, compute_local, results, comm);
	}
#endif // RICH_MPI

#ifdef RICH_MPI
	void SendRecvMPIFullRemove(Tessellation3D const& tess, vector<size_t> const& toremove, vector<vector<size_t> >
		&nghost_index, vector<vector<vector<size_t> > > &duplicated_index, vector<vector<vector<Vector3D> > > &planes,
		vector<vector<vector<double>>> &planes_d, SpatialReconstruction3D &interp)
	{
		vector<size_t> temp;
		size_t Nprocs = tess.GetDuplicatedProcs().size();
		nghost_index.clear();
		nghost_index.resize(Nprocs);
		duplicated_index.clear();
		duplicated_index.resize(Nprocs);
		planes_d.clear();
		planes_d.resize(Nprocs);
		planes.clear();
		planes.resize(Nprocs);
		vector<vector<size_t> > duplicated_points = tess.GetDuplicatedPoints();
		vector<vector<size_t> > ghost_points = tess.GetGhostIndeces();
		vector<vector<size_t> > sort_indeces(Nprocs), sort_indecesg(Nprocs);
		for (size_t i = 0; i < Nprocs; ++i)
		{
			sort_index(duplicated_points[i], sort_indeces[i]);
			sort(duplicated_points[i].begin(), duplicated_points[i].end());
			sort_index(ghost_points[i], sort_indecesg[i]);
			sort(ghost_points[i].begin(), ghost_points[i].end());
		}

		size_t nremove = toremove.size();
		size_t Norg = tess.GetPointNo();
		vector<Plane> r_planes;
		vector<vector<size_t> > ghosts(Nprocs);
		vector<Vector3D> v_plane;
		vector<double> d_plane;
		for (size_t i = 0; i < nremove; ++i)
		{
			for (auto &g : ghosts) g.clear();
			tess.GetNeighbors(toremove[i], temp);
			size_t Nneigh = temp.size();
			bool added = false;
			for (size_t j = 0; j < Nneigh; ++j)
			{
				if (temp[j] >= Norg)
				{
					for (size_t k = 0; k < Nprocs; ++k)
					{
						vector<size_t>::const_iterator it = binary_find(ghost_points[k].begin(),
							ghost_points[k].end(), temp[j]);
						if (it != ghost_points[k].end())
						{
							ghosts[k].push_back(sort_indecesg[k][static_cast<size_t>(it - ghost_points[k].begin())]);
							added = true;
						}
					}
				}
			}
			if (added)
			{
				CreatePolyPlanes(tess, toremove[i], r_planes);
				size_t nplanes = r_planes.size();
				v_plane.resize(nplanes);
				d_plane.resize(nplanes);
				for (size_t j = 0; j < nplanes; ++j)
				{
					d_plane[j] = ScalarProd(r_planes[j].normal, r_planes[j].point);
					v_plane[j].x = r_planes[j].normal.x;
					v_plane[j].y = r_planes[j].normal.y;
					v_plane[j].z = r_planes[j].normal.z;
				}
				for (size_t k = 0; k < Nprocs; ++k)
					if (!ghosts[k].empty())
					{
						duplicated_index[k].push_back(ghosts[k]);
						nghost_index[k].push_back(sort_indeces[k][static_cast<size_t>(binary_find(duplicated_points[k].begin(),
							duplicated_points[k].end(), toremove[i]) - duplicated_points[k].begin())]);
                        planes[k].push_back(v_plane);
                        planes_d[k].push_back(d_plane);
					}
			}
		}
		// send/recv the data
		const std::vector<int> &amr_dupProcs2 = tess.GetDuplicatedProcs();
		nghost_index = MPI_exchange_data(amr_dupProcs2, nghost_index);
		duplicated_index = MPI_exchange_data(tess, duplicated_index);
		planes = MPI_exchange_data(amr_dupProcs2, planes);
		planes_d = MPI_exchange_data(tess, planes_d);
		// convert the data
		for (size_t i = 0; i < Nprocs; ++i)
		{
			size_t size = nghost_index[i].size();
			assert(duplicated_index[i].size() == size);
			for (size_t j = 0; j < size; ++j)
			{
				nghost_index[i][j] = tess.GetGhostIndeces()[i].at(nghost_index[i][j]);
				size_t size2 = duplicated_index[i][j].size();
				for (size_t k = 0; k < size2; ++k)
					duplicated_index[i][j][k] = tess.GetDuplicatedPoints()[i].at(duplicated_index[i][j][k]);
			}
		}
	}

	void SendRecvMPIRefine(Tessellation3D const& tess,
		std::vector<size_t> const& refined_points,
		std::vector<size_t> const& ToRefine_for_send,
		PointsToNeighborsMap const& k_neighbors,
		std::vector<std::vector<std::vector<size_t> > > &neigh_index, std::vector<std::vector<double> > &planes,
		std::vector<std::vector<size_t> > &n_planes, std::vector<std::vector<size_t> > &changed_byouter)
	{
		int myrank = 0, world_size = 1;
		MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
		MPI_Comm_size(MPI_COMM_WORLD, &world_size);
		size_t ws = static_cast<size_t>(world_size);

		assert(refined_points.size() == ToRefine_for_send.size());

		// Initialize world-rank-indexed structures (indexed by MPI rank, not duplicatedprocs index)
		neigh_index.clear();
		neigh_index.resize(ws);
		planes.clear();
		planes.resize(ws);
		n_planes.clear();
		n_planes.resize(ws);
		changed_byouter.clear();
		changed_byouter.resize(ws);

		vector<Plane> r_planes;
		boost::container::flat_map<int, std::vector<size_t> > rank_to_indices;

		for (size_t i = 0; i < refined_points.size(); ++i)
		{
			size_t old_cell = ToRefine_for_send[i];
			auto it = k_neighbors.find(old_cell);
			if (it == k_neighbors.end())
				continue;

			// Get the polyhedra planes and bounding box of the new refined cell
			r_planes.clear();
			CreatePolyPlanes(tess, refined_points[i], r_planes);
			const ClipBounds refined_bounds = CreatePolyBounds(tess, refined_points[i]);
			

			// Group remote neighbors by rank
			rank_to_indices.clear();
			for (const RemotePoint& rp : it->second)
			{
				if (rp.rank != myrank)
					rank_to_indices[rp.rank].push_back(rp.indexOnRank);
			}

			// Pack data for each remote rank
			for (auto& kv : rank_to_indices)
			{
				int target_rank = kv.first;
				auto& indices = kv.second;
				size_t tr = static_cast<size_t>(target_rank);

				changed_byouter[tr].push_back(refined_points[i]);
				neigh_index[tr].push_back(indices);
				PackBounds(refined_bounds, planes[tr]);
				size_t nplanes = r_planes.size();
				for (size_t j = 0; j < nplanes; ++j)
				{
					planes[tr].push_back(ScalarProd(r_planes[j].normal, r_planes[j].point));
					planes[tr].push_back(r_planes[j].normal.x);
					planes[tr].push_back(r_planes[j].normal.y);
					planes[tr].push_back(r_planes[j].normal.z);
				}
				n_planes[tr].push_back(nplanes);
			}
		}
		// Exchange using MPI_Exchange_all_to_all_sparse (supports arbitrary 2-hop ranks without dense MPI_Alltoallv)
		neigh_index = MPI_Exchange_all_to_all_sparse(neigh_index, MPI_COMM_WORLD);
		planes = MPI_Exchange_all_to_all_sparse(planes, MPI_COMM_WORLD);
		n_planes = MPI_Exchange_all_to_all_sparse(n_planes, MPI_COMM_WORLD);
		// No post-exchange index conversion needed: indices from GetKOrderNeighbors
		// are already local cell indices on the receiving rank
	}	
#endif

	void LocalRemove(Tessellation3D const& oldtess, std::vector<size_t> const& ToRemove, AMRExtensiveUpdater3D const& eu,
			 std::vector<ComputationalCell3D> const& cells, EquationOfState const& eos,
		Tessellation3D const& tess, std::vector<Conserved3D> &extensives,SpatialReconstruction3D &interp)
	{
		std::vector<size_t> neigh,temp2;
		point_vec temp;
		std::vector<std::vector<int> > i_temp;
			size_t NRemove = ToRemove.size();
			size_t Norg = oldtess.GetPointNo();
			std::vector<Face> poly;
			ClipWorkspace clip_workspace;
			std::unordered_map<size_t, std::vector<Plane> > plane_cache;
			std::unordered_map<size_t, ClipBounds> bounds_cache;
			for (size_t i = 0; i < NRemove; ++i)
			{
			oldtess.GetNeighbors(ToRemove[i], neigh);
			double org_volume = oldtess.GetVolume(ToRemove[i]);
			size_t Nneigh = neigh.size();
			// Get old poly
				try
				{
					CreatePolyFaces(oldtess, ToRemove[i], poly);
					ClipBounds source_bounds = computeBounds(poly);
					for (size_t j = 0; j < Nneigh; ++j)
					{
					if (neigh[j] >= Norg)
						continue;
					
					size_t index_remove = static_cast<size_t>(std::lower_bound(ToRemove.begin(), ToRemove.end(), neigh[j])
						- ToRemove.begin());
					size_t target_index = neigh[j] - index_remove;
					const ClipBounds target_bounds = CachedPolyBounds(tess, target_index, bounds_cache);
					const std::vector<Plane> &target_planes = CachedPolyPlanes(tess, target_index, plane_cache);
				auto [dv, clip_vol, clip_CM] = clipCells(poly, target_planes, clip_workspace, &source_bounds, &target_bounds);
#ifdef RICH_DEBUG
					try
					{
#endif
						if(dv > org_volume * 1e-10)
						{
                            Conserved3D toadd = eu.ConvertPrimitveToExtensive3D(cells[ToRemove[i]], eos, dv, interp.GetSlopes()[ToRemove[i]],
                            oldtess.GetCellCM(ToRemove[i]), clip_CM);
							if(cells[ToRemove[i]].ID == -1)
							{
                                std::cout << "To add local remove" << toadd << std::endl;
                                std::cout << "volume " << dv << " org volume " << oldtess.GetVolume(ToRemove[i]) << std::endl;
							}
								extensives[target_index] += toadd;
								if(extensives[target_index].mass < 0)
								{
									// todo: print message
								}
						}
#ifdef RICH_DEBUG
					}
					catch (UniversalError &eo)
					{
						eo.addEntry("Error in LocalRemove", 0);
						eo.addEntry("Volume", dv.second[0]);
						eo.addEntry("Current remove", ToRemove[i]);
						eo.addEntry("Current remove ID", cells[ToRemove[i]].ID);
						eo.addEntry("New mass", extensives[neigh[j] - index_remove].mass);
						eo.addEntry("Remove index", i);
						eo.addEntry("neigh index",j);
						eo.addEntry("neigh", neigh[j]);
						eo.addEntry("index_remove", index_remove);
						throw;
					}
#endif

				}
			}
			catch(UniversalError &eo)
			{
				eo.addEntry("ID", cells[ToRemove[i]].ID);
				throw eo;
			}
			}
		}

#ifdef RICH_MPI
	void DistributedLocalRemove(Tessellation3D const& oldtess, std::vector<size_t> const& ToRemove,
		AMRExtensiveUpdater3D const& eu, std::vector<ComputationalCell3D> const& cells,
		EquationOfState const& eos, Tessellation3D const& tess,
		std::vector<Conserved3D> &extensives, SpatialReconstruction3D &interp)
	{
		size_t NRemove = ToRemove.size();
		size_t Norg = oldtess.GetPointNo();

		struct RemoveTaskInfo
		{
			size_t remove_idx;
			size_t target_index;
		};
		std::vector<RemoveTaskInfo> task_info;
		std::vector<double> packed_tasks;
		std::vector<double> org_volumes;

		std::vector<Face> poly;
		std::vector<size_t> neigh;
		std::vector<Plane> target_planes;
		std::vector<double> poly_packed, planes_packed;

		for (size_t i = 0; i < NRemove; ++i)
		{
			oldtess.GetNeighbors(ToRemove[i], neigh);
			double org_volume = oldtess.GetVolume(ToRemove[i]);
			CreatePolyFaces(oldtess, ToRemove[i], poly);
			ClipBounds source_bounds = computeBounds(poly);
			PackPolyhedron(poly, poly_packed);

			for (size_t j = 0; j < neigh.size(); ++j)
			{
				if (neigh[j] >= Norg)
					continue;
				size_t index_remove = static_cast<size_t>(std::lower_bound(ToRemove.begin(), ToRemove.end(), neigh[j])
					- ToRemove.begin());
				size_t target_index = neigh[j] - index_remove;

				CreatePolyPlanes(tess, target_index, target_planes);
				ClipBounds target_bounds = CreatePolyBounds(tess, target_index);
				PackPlanes(target_planes, planes_packed);

				packed_tasks.insert(packed_tasks.end(), poly_packed.begin(), poly_packed.end());
				packed_tasks.insert(packed_tasks.end(), planes_packed.begin(), planes_packed.end());
				PackBounds(source_bounds, packed_tasks);
				PackBounds(target_bounds, packed_tasks);

				org_volumes.push_back(org_volume);
				RemoveTaskInfo ti;
				ti.remove_idx = i;
				ti.target_index = target_index;
				task_info.push_back(ti);
			}
		}

		std::vector<ClipResultEntry> results;
		DistributeAndComputeClips(packed_tasks, task_info.size(), org_volumes, results, MPI_COMM_WORLD);

		for (const ClipResultEntry &e : results)
		{
			size_t ri = task_info[e.task_id].remove_idx;
			size_t target_index = task_info[e.task_id].target_index;
			Conserved3D toadd = eu.ConvertPrimitveToExtensive3D(cells[ToRemove[ri]], eos, e.dv,
				interp.GetSlopes()[ToRemove[ri]], oldtess.GetCellCM(ToRemove[ri]), e.clip_CM);
			extensives[target_index] += toadd;
		}
	}

	void DistributedMPIRemove(Tessellation3D const& oldtess, Tessellation3D const& tess,
		std::vector<size_t> const& ToRemove, AMRExtensiveUpdater3D const& eu,
		EquationOfState const& eos, std::vector<ComputationalCell3D> const& cells,
		std::vector<Conserved3D> &extensives, SpatialReconstruction3D &interp)
	{
		vector<vector<size_t> > nghost_index;
		vector<vector<vector<size_t> > > duplicate_index;
		vector<vector<vector<Vector3D> > > planes_v;
		vector<vector<vector<double> > > planes_d;
		SendRecvMPIFullRemove(oldtess, ToRemove, nghost_index, duplicate_index, planes_v, planes_d, interp);

		size_t Nproc = nghost_index.size();

		struct MpiRemoveTaskInfo
		{
			size_t proc_idx;
			size_t entry_idx;
			size_t local_cell_idx;
			size_t target_index;
		};
		std::vector<MpiRemoveTaskInfo> task_info;
		std::vector<double> packed_tasks;
		std::vector<double> org_volumes;
		std::vector<Plane> planes;
		std::vector<Face> poly;
		std::vector<double> poly_packed, planes_packed;

		for (size_t i = 0; i < Nproc; ++i)
		{
			for (size_t j = 0; j < duplicate_index[i].size(); ++j)
			{
				size_t Nplane = planes_v[i].at(j).size();
				planes.resize(Nplane);
				for (size_t k = 0; k < Nplane; ++k)
				{
					planes[k].normal = planes_v[i][j].at(k);
					if (std::abs(planes[k].normal.x) > 0.1)
						planes[k].point = Vector3D(planes_d[i][j][k] / planes[k].normal.x, 0.0, 0.0);
					else if (std::abs(planes[k].normal.y) > 0.1)
						planes[k].point = Vector3D(0.0, planes_d[i][j][k] / planes[k].normal.y, 0.0);
					else
						planes[k].point = Vector3D(0.0, 0.0, planes_d[i][j][k] / planes[k].normal.z);
				}
				PackPlanes(planes, planes_packed);

				for (size_t k = 0; k < duplicate_index[i][j].size(); ++k)
				{
					size_t index_remove = static_cast<size_t>(std::lower_bound(ToRemove.begin(), ToRemove.end(),
						duplicate_index[i][j].at(k)) - ToRemove.begin());
					size_t target_cell = duplicate_index[i][j][k] - index_remove;

					CreatePolyFaces(tess, target_cell, poly);
					ClipBounds source_bounds = computeBounds(poly);
					double org_volume = tess.GetVolume(target_cell);
					PackPolyhedron(poly, poly_packed);

					packed_tasks.insert(packed_tasks.end(), poly_packed.begin(), poly_packed.end());
					packed_tasks.insert(packed_tasks.end(), planes_packed.begin(), planes_packed.end());
					PackBounds(source_bounds, packed_tasks);
					ClipBounds dummy_target;
					PackBounds(dummy_target, packed_tasks);

					org_volumes.push_back(org_volume);
					MpiRemoveTaskInfo ti;
					ti.proc_idx = i;
					ti.entry_idx = j;
					ti.local_cell_idx = k;
					ti.target_index = target_cell;
					task_info.push_back(ti);
				}
			}
		}

		std::vector<ClipResultEntry> results;
		DistributeAndComputeClips(packed_tasks, task_info.size(), org_volumes, results, MPI_COMM_WORLD);

		for (const ClipResultEntry &e : results)
		{
			size_t pi = task_info[e.task_id].proc_idx;
			size_t ej = task_info[e.task_id].entry_idx;
			size_t target_cell = task_info[e.task_id].target_index;
			Conserved3D toadd = eu.ConvertPrimitveToExtensive3D(cells[nghost_index[pi][ej]], eos, e.dv,
				interp.GetSlopes()[nghost_index[pi][ej]], oldtess.GetCellCM(nghost_index[pi][ej]), e.clip_CM);
			extensives[target_cell] += toadd;
		}
	}
#endif

#ifdef RICH_MPI
	void MPIRemove(Tessellation3D const& oldtess, Tessellation3D const& tess, std::vector<size_t> const& ToRemove,
		AMRExtensiveUpdater3D const& eu, EquationOfState const& eos,
		std::vector<ComputationalCell3D> const& cells, std::vector<Conserved3D> &extensives,SpatialReconstruction3D &interp)
	{
		vector<vector<size_t> > nghost_index;
		vector<vector<vector<size_t> > > duplicate_index;
		vector<vector < vector<Vector3D> > > planes_v;
		vector<vector < vector<double> > > planes_d;
		std::vector<size_t>  temp2;
		point_vec temp;
		std::vector<std::vector<int> > i_temp;
		SendRecvMPIFullRemove(oldtess, ToRemove, nghost_index, duplicate_index, planes_v, planes_d, interp);
			size_t Nproc = nghost_index.size();
			std::vector<Plane> planes;
			std::vector<Face> poly;
			ClipWorkspace clip_workspace;
			for (size_t i = 0; i < Nproc; ++i)
		{
			size_t NremoveMPI = duplicate_index[i].size();
			for (size_t j = 0; j < NremoveMPI; ++j)
			{
				// build planes for outer point
				size_t Nplane = planes_v[i].at(j).size();
				planes.resize(Nplane);
				for (size_t k = 0; k < Nplane; ++k)
				{
					planes[k].normal = planes_v[i][j].at(k);
					if(std::abs(planes[k].normal.x) > 0.1)
					{
						planes[k].point = Vector3D(planes_d[i][j][k] / planes[k].normal.x, 0.0, 0.0);
					}
					else
					{
						if(std::abs(planes[k].normal.y) > 0.1)
						{
							planes[k].point = Vector3D(0.0, planes_d[i][j][k] / planes[k].normal.y, 0.0);
						}
						else
						{
							planes[k].point = Vector3D(0.0, 0.0, planes_d[i][j][k] / planes[k].normal.z);
						}
					}
				}
				size_t NChangeLocal = duplicate_index[i][j].size();
				for (size_t k = 0; k < NChangeLocal; ++k)
				{
					size_t index_remove = static_cast<size_t>(std::lower_bound(ToRemove.begin(), ToRemove.end(),
						duplicate_index[i][j].at(k)) - ToRemove.begin());
					try
						{
						CreatePolyFaces(tess, duplicate_index[i][j][k] - index_remove, poly);
						ClipBounds source_bounds = computeBounds(poly);
						double org_volume = tess.GetVolume(duplicate_index[i][j][k] - index_remove);
						{
						auto [dv, clip_vol, clip_CM] = clipCells(poly, planes, clip_workspace, &source_bounds);
						try
							{
								if(dv > org_volume * 1e-10)
								{
                                    Conserved3D toadd = eu.ConvertPrimitveToExtensive3D(cells[nghost_index[i][j]], eos, dv, interp.GetSlopes()[nghost_index[i][j]], oldtess.GetCellCM(nghost_index[i][j]),
                                                    clip_CM);
									extensives[duplicate_index[i][j][k] - index_remove] += toadd;
								}
							}
							catch(UniversalError &eo)
							{
								eo.addEntry("Error in MPIRemove", 0);
								eo.addEntry("Volume", dv);
								eo.addEntry("Current remove", nghost_index[i][j]);
								eo.addEntry("Current remove ID", cells[nghost_index[i][j]].ID);
								eo.addEntry("New mass", extensives[duplicate_index[i][j][k] - index_remove].mass);
								eo.addEntry("Remove index i", i);
								eo.addEntry("Remove index j", j);
								eo.addEntry("Remove index k", k);
								eo.addEntry("neigh index", j);
								eo.addEntry("duplicate_index[i][j][k] - index_remove", duplicate_index[i][j][k] - index_remove);
								eo.addEntry("index_remove", index_remove);
								throw;
							}
						}
					}
					catch(UniversalError &eo)
					{
						eo.addEntry("Error in MPIRemove", 0);
						eo.addEntry("Current remove", nghost_index[i][j]);
						eo.addEntry("Current remove ID", cells[nghost_index[i][j]].ID);
					}
					}
				}
			}
		}
#endif

#ifdef RICH_MPI
	class RemovalSourcePacket
	{
	public:
		size_t source_index;
		size_t source_id;
		double source_volume;
		ComputationalCell3D cell;
		Slope3D slope;
		Vector3D source_cm;
		std::vector<double> SourcePolyhedron;
		std::vector<size_t> target_old_indices;

		RemovalSourcePacket(void): source_index(0), source_id(0), source_volume(0) {}

		size_t dump(Serializer *serializer) const
		{
			size_t bytes = 0;
			bytes += serializer->insert(source_index);
			bytes += serializer->insert(source_id);
			bytes += serializer->insert(source_volume);
			bytes += serializer->insert(cell);
			bytes += serializer->insert(slope);
			bytes += serializer->insert(source_cm);
			bytes += serializer->insert(SourcePolyhedron);
			bytes += serializer->insert(target_old_indices);
			return bytes;
		}

		size_t load(const Serializer *serializer, size_t offset)
		{
			size_t bytes = 0;
			bytes += serializer->extract(source_index, offset + bytes);
			bytes += serializer->extract(source_id, offset + bytes);
			bytes += serializer->extract(source_volume, offset + bytes);
			bytes += serializer->extract(cell, offset + bytes);
			bytes += serializer->extract(slope, offset + bytes);
			bytes += serializer->extract(source_cm, offset + bytes);
			bytes += serializer->extract(SourcePolyhedron, offset + bytes);
			bytes += serializer->extract(target_old_indices, offset + bytes);
			return bytes;
		}
	};

	struct RemovalOverlapReturn
	{
		size_t source_index;
		size_t source_id;
		double volume;
		double moment_x;
		double moment_y;
		double moment_z;
	};

	struct RemovalOverlapCorrection
	{
		size_t source_index;
		size_t source_id;
		double volume_scale;
		double center_shift_x;
		double center_shift_y;
		double center_shift_z;
	};
#endif

	void ShiftPolyhedron(std::vector<Face> &Polyhedron, Vector3D const& Shift)
	{
		for (Face &CurrentFace : Polyhedron)
			for (Vector3D &Vertex : CurrentFace.vertices)
				Vertex += Shift;
	}

	// The faces of a cell carry their own copies of the vertices they share, and the copies differ by round-off of the
	// absolute coordinates (1.7e-15 at x ~ 2.65, a wedge cell at the axis). After the shift to the source frame the clip's
	// tolerances follow the small local coordinates, keep the copies apart, and lost a cap face of the clip (removal remap 5%
	// short, 2026-10-23). Weld them in the absolute frame first.
	void WeldSourcePolyhedron(std::vector<Face> &Polyhedron)
	{
		double Magnitude = 0;
		for (const Face &CurrentFace : Polyhedron)
			for (const Vector3D &Vertex : CurrentFace.vertices)
				Magnitude = std::max({Magnitude, std::abs(Vertex.x), std::abs(Vertex.y), std::abs(Vertex.z)});
		WeldPolyhedronVertices(Polyhedron, 64 * std::numeric_limits<double>::epsilon() * Magnitude);
	}

	void CanonicalizePolyhedron(std::vector<Face> &Polyhedron)
	{
		for (Face &CurrentFace : Polyhedron)
			CurrentFace = ConvexHullFace(CurrentFace);
		Polyhedron.erase(std::remove_if(Polyhedron.begin(), Polyhedron.end(),
			[](const Face &CurrentFace) { return CurrentFace.vertices.size() < 3; }), Polyhedron.end());
	}

	void CreateSourceLocalVoronoiPlanes(Tessellation3D const& Tess, size_t CellIndex,
		Vector3D const& Origin, std::vector<Plane> &Planes)
	{
		const auto &FaceIndices = Tess.GetCellFaces(CellIndex);
		Planes.resize(FaceIndices.size());
		const Vector3D CellPoint = Tess.GetMeshPoint(CellIndex) - Origin;
		for (size_t Index = 0; Index < FaceIndices.size(); ++Index)
		{
			const std::pair<size_t, size_t> Neighbors = Tess.GetFaceNeighbors(FaceIndices[Index]);
			const size_t OtherIndex = Neighbors.first == CellIndex ? Neighbors.second : Neighbors.first;
			const Vector3D OtherPoint = Tess.GetMeshPoint(OtherIndex) - Origin;
			const Vector3D Delta = CellPoint - OtherPoint;
			if (!(fastabs(Delta) > std::numeric_limits<double>::min()))
				throw UniversalError("Degenerate Voronoi generator pair in removal remap");
			Planes[Index].normal = normalize(Delta);
			Planes[Index].point = 0.5 * (CellPoint + OtherPoint);
		}
	}

	void ShiftBounds(ClipBounds &Bounds, Vector3D const& Shift)
	{
		if (!Bounds.valid)
			return;
		Bounds.lower += Shift;
		Bounds.upper += Shift;
	}

	void LocalRemoveWithTargets(OldGeometrySnapshot const& oldtess, Tessellation3D const& tess,
		std::vector<size_t> const& ToRemove, PointsToNeighborsMap const& target_map,
		AMRExtensiveUpdater3D const& eu, std::vector<ComputationalCell3D> const& cells,
		EquationOfState const& eos, std::vector<Conserved3D> &extensives,
		SlopeLookup const& slopes, double partition_limit, IndividualAMRChangeSet &changes,
		std::vector<unsigned char> &dirty_extensive)
	{
		struct LocalRemovalContribution
		{
			size_t target;
			size_t recipient_cell_id;
			double volume;
			Vector3D center;
		};
		std::vector<Face> SourcePolyhedron;
		std::vector<Plane> TargetPlanes;
		std::vector<LocalRemovalContribution> PendingContributions;
		std::unordered_map<size_t, ClipBounds> TargetBoundsCache;
		ClipWorkspace Workspace;
		for (size_t Source : ToRemove)
		{
			// Clip the old source polyhedron by each rebuilt target in source-local
			// coordinates. The inverse orientation loses faces in distorted targets,
			// while global coordinates inflate CleanFace's ULP-based tolerance.
			const Vector3D SourceCenter = oldtess.GetCellCM(Source);
			const Vector3D ToLocal = -1.0 * SourceCenter;
			oldtess.CreatePolyFaces(Source, SourcePolyhedron);
			WeldSourcePolyhedron(SourcePolyhedron);
			ShiftPolyhedron(SourcePolyhedron, ToLocal);
			CanonicalizePolyhedron(SourcePolyhedron);
			const ClipBounds SourceBounds = computeBounds(SourcePolyhedron);
			const double SourceVolume = oldtess.GetVolume(Source);
			const double SourceGeometryVolume = computeVolume(SourcePolyhedron);
			double OverlapSum = 0.0;
			Vector3D OverlapMoment(0, 0, 0);
			PendingContributions.clear();
			auto MapIt = target_map.find(Source);
			if (MapIt == target_map.end())
				throw UniversalError("Missing two-hop removal target map");
			for (const RemotePoint &RemoteTarget : MapIt->second)
			{
#ifdef RICH_MPI
				if (RemoteTarget.rank != 0)
					continue;
				const size_t OldTarget = RemoteTarget.indexOnRank;
#else
				const size_t OldTarget = RemoteTarget.index;
#endif
				if (OldTarget >= oldtess.GetPointNo() ||
					std::binary_search(ToRemove.begin(), ToRemove.end(), OldTarget))
					continue;
				const size_t RemovedBefore = static_cast<size_t>(
					std::lower_bound(ToRemove.begin(), ToRemove.end(), OldTarget) - ToRemove.begin());
				const size_t Target = OldTarget - RemovedBefore;
				ClipBounds TargetBounds = CachedPolyBounds(tess, Target, TargetBoundsCache);
				ShiftBounds(TargetBounds, ToLocal);
				if (ClipBoundsDisjoint(SourceBounds, TargetBounds))
					continue;
				CreateSourceLocalVoronoiPlanes(tess, Target, SourceCenter, TargetPlanes);
				auto [Volume, ClippedVolume, Center] = clipCells(
					SourcePolyhedron, TargetPlanes, Workspace, &SourceBounds, &TargetBounds);
				if (Volume <= 0)
					continue;
				OverlapSum += Volume;
				OverlapMoment += Volume * Center;
				PendingContributions.push_back({Target, cells[OldTarget].ID, Volume, Center});
			}
			const bool PositiveVolumes =
				std::isfinite(SourceVolume) && SourceVolume > 0 &&
				std::isfinite(SourceGeometryVolume) && SourceGeometryVolume > 0 &&
				std::isfinite(OverlapSum) && OverlapSum > 0;
			const bool GeometryExceeded = !PositiveVolumes ||
				std::abs(SourceGeometryVolume - SourceVolume) >
					removal_source_geometry_consistency_limit * SourceVolume;
			const bool PartitionExceeded = !PositiveVolumes ||
				std::abs(OverlapSum - SourceGeometryVolume) >
					partition_limit * SourceGeometryVolume;
			if (GeometryExceeded || PartitionExceeded)
			{
				UniversalError Error("Removal remap geometry exceeds conservative correction limit");
				Error.addEntry("Source index", Source);
				Error.addEntry("Source ID", cells[Source].ID);
				Error.addEntry("Source volume", SourceVolume);
				Error.addEntry("Source geometry volume", SourceGeometryVolume);
				Error.addEntry("Clipped volume", OverlapSum);
				if (PositiveVolumes &&
					(SourceVolume >= 1.0 || std::abs(SourceGeometryVolume - SourceVolume) <=
						0.5 * std::numeric_limits<double>::max() * SourceVolume))
					Error.addEntry("Source geometry relative error",
						std::abs(SourceGeometryVolume - SourceVolume) / SourceVolume);
				if (PositiveVolumes &&
					(SourceGeometryVolume >= 1.0 || std::abs(OverlapSum - SourceGeometryVolume) <=
						0.5 * std::numeric_limits<double>::max() * SourceGeometryVolume))
					Error.addEntry("Partition relative error",
						std::abs(OverlapSum - SourceGeometryVolume) / SourceGeometryVolume);
				throw Error;
			}
			const double VolumeScale = SourceVolume / OverlapSum;
			const Vector3D CenterShift = -1.0 * OverlapMoment / OverlapSum;
			for (const LocalRemovalContribution &Pending : PendingContributions)
			{
				const double CorrectedVolume = Pending.volume * VolumeScale;
				const Vector3D CorrectedCenter = Pending.center + CenterShift;
				if (CorrectedVolume > 0)
					changes.merge_targets.push_back({cells[Source].ID, Pending.recipient_cell_id, 0});
				Conserved3D ToAdd = eu.ConvertPrimitveToExtensive3D(cells[Source], eos, CorrectedVolume,
					slopes[Source], SourceCenter, CorrectedCenter + SourceCenter);
				extensives[Pending.target] += ToAdd;
				if (Pending.target < dirty_extensive.size())
					dirty_extensive[Pending.target] = 1;
			}
		}
	}

#ifdef RICH_MPI
	void MPIRemoveWithTargets(OldGeometrySnapshot const& oldtess, Tessellation3D const& tess,
		std::vector<size_t> const& ToRemove, PointsToNeighborsMap const& target_map,
		AMRExtensiveUpdater3D const& eu, std::vector<ComputationalCell3D> const& cells,
		EquationOfState const& eos, std::vector<Conserved3D> &extensives,
		SlopeLookup const& slopes, bool distribute_clips, double partition_limit,
		IndividualAMRChangeSet &changes, std::vector<unsigned char> &dirty_extensive)
	{
		int rank = 0;
		int world_size = 1;
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
		MPI_Comm_size(MPI_COMM_WORLD, &world_size);
		std::vector<std::vector<RemovalSourcePacket> > packets(static_cast<size_t>(world_size));
		std::vector<std::vector<Face> > own_source_polys;
		std::vector<ClipBounds> own_source_bounds;
		own_source_polys.reserve(ToRemove.size());
		own_source_bounds.reserve(ToRemove.size());
		std::unordered_map<size_t, double> source_geometry_volumes;
		source_geometry_volumes.reserve(ToRemove.size());

		boost::container::flat_map<int, std::vector<size_t> > targets_by_rank;
		std::vector<Face> SourcePolyhedron;
		std::vector<double> PackedSourcePolyhedron;
		for (size_t source : ToRemove)
		{
			auto map_it = target_map.find(source);
			if (map_it == target_map.end())
				throw UniversalError("Missing MPI two-hop removal target map");
			targets_by_rank.clear();
			bool has_remote_target = false;
			for (const RemotePoint &target : map_it->second)
			{
				if (target.rank != rank)
					has_remote_target = true;
				targets_by_rank[target.rank].push_back(target.indexOnRank);
			}

			const Vector3D SourceCenter = oldtess.GetCellCM(source);
			oldtess.CreatePolyFaces(source, SourcePolyhedron);
			WeldSourcePolyhedron(SourcePolyhedron);
			ShiftPolyhedron(SourcePolyhedron, -1.0 * SourceCenter);
			CanonicalizePolyhedron(SourcePolyhedron);
			source_geometry_volumes[source] = computeVolume(SourcePolyhedron);
			if (has_remote_target)
				PackPolyhedron(SourcePolyhedron, PackedSourcePolyhedron);
			for (auto &rank_targets : targets_by_rank)
			{
				std::sort(rank_targets.second.begin(), rank_targets.second.end());
				rank_targets.second.erase(std::unique(rank_targets.second.begin(), rank_targets.second.end()),
					rank_targets.second.end());
				RemovalSourcePacket packet;
				packet.source_index = source;
				packet.source_id = cells[source].ID;
				packet.source_volume = oldtess.GetVolume(source);
				packet.cell = cells[source];
				packet.slope = slopes[source];
				packet.source_cm = SourceCenter;
				if (rank_targets.first == rank)
				{
					own_source_bounds.push_back(computeBounds(SourcePolyhedron));
					own_source_polys.push_back(std::move(SourcePolyhedron));
				}
				else
				{
					packet.SourcePolyhedron = PackedSourcePolyhedron;
				}
				packet.target_old_indices = std::move(rank_targets.second);
				packets[static_cast<size_t>(rank_targets.first)].push_back(std::move(packet));
			}
		}

		{
			std::vector<RemovalSourcePacket> own_packets;
			own_packets.swap(packets[static_cast<size_t>(rank)]);
			packets = MPI_Exchange_all_to_all_sparse(packets, MPI_COMM_WORLD);
			packets[static_cast<size_t>(rank)].swap(own_packets);
		}
		std::vector<std::vector<double> > overlap_sums(static_cast<size_t>(world_size));
		std::vector<std::vector<Vector3D> > overlap_moments(static_cast<size_t>(world_size));
		for (int source_rank = 0; source_rank < world_size; ++source_rank)
		{
			overlap_sums[static_cast<size_t>(source_rank)].resize(
				packets[static_cast<size_t>(source_rank)].size(), 0.0);
			overlap_moments[static_cast<size_t>(source_rank)].resize(
				packets[static_cast<size_t>(source_rank)].size(), Vector3D(0, 0, 0));
		}

		struct PendingRemovalContribution
		{
			int source_rank;
			size_t packet_index;
			size_t target_index;
			size_t recipient_cell_id;
			double volume;
			Vector3D center;
		};
		std::vector<PendingRemovalContribution> pending_contributions;
		std::unordered_map<size_t, ClipBounds> target_bounds_cache;
		if (!ToRemove.empty())
			target_bounds_cache.reserve(std::min(tess.GetPointNo(), ToRemove.size() * 24 + 16));
		size_t const n_old_points = oldtess.GetPointNo();

		if (distribute_clips)
		{
			struct RemovalPacketMeta
			{
				int source_rank;
				size_t packet_index;
				ClipBounds source_bounds;
			};
			struct RemovalClipTask
			{
				size_t packet_meta_idx;
				size_t target_index;
				size_t recipient_cell_id;
				ClipBounds target_bounds;
			};
			std::vector<RemovalPacketMeta> packet_meta;
			std::vector<RemovalClipTask> task_info;
			std::vector<double> source_volumes;
			constexpr size_t kInvalidMeta = std::numeric_limits<size_t>::max();
			for (int source_rank = 0; source_rank < world_size; ++source_rank)
			{
				const auto &rank_packets = packets[static_cast<size_t>(source_rank)];
				for (size_t packet_index = 0; packet_index < rank_packets.size(); ++packet_index)
				{
					const RemovalSourcePacket &packet = rank_packets[packet_index];
					const ClipBounds SourceBounds = (source_rank == rank)
						? own_source_bounds[packet_index]
						: ComputeBoundsFromPackedPolyhedron(
							packet.SourcePolyhedron.data(), packet.SourcePolyhedron.size());
					const Vector3D ToLocal = -1.0 * packet.source_cm;
					size_t meta_idx = kInvalidMeta;
					for (size_t old_target : packet.target_old_indices)
					{
						if (old_target >= n_old_points)
							continue;
						auto const lb = std::lower_bound(ToRemove.begin(), ToRemove.end(), old_target);
						if (lb != ToRemove.end() && *lb == old_target)
							continue;
						const size_t removed_before = static_cast<size_t>(lb - ToRemove.begin());
						const size_t target = old_target - removed_before;
						ClipBounds TargetBounds = CachedPolyBounds(tess, target, target_bounds_cache);
						ShiftBounds(TargetBounds, ToLocal);
						if (ClipBoundsDisjoint(SourceBounds, TargetBounds))
							continue;
						if (meta_idx == kInvalidMeta)
						{
							meta_idx = packet_meta.size();
							packet_meta.push_back({source_rank, packet_index, SourceBounds});
						}
						source_volumes.push_back(packet.source_volume);
						task_info.push_back({
							meta_idx, target, cells[old_target].ID, TargetBounds});
					}
				}
			}

			std::vector<Plane> TargetPlanes;
			size_t pack_cached_own_meta = kInvalidMeta;
			std::vector<double> pack_own_poly_buf;
			auto pack_task = [&](size_t t, std::vector<double> &out)
			{
				const RemovalClipTask &task = task_info[t];
				const RemovalPacketMeta &meta = packet_meta[task.packet_meta_idx];
				const RemovalSourcePacket &packet =
					packets[static_cast<size_t>(meta.source_rank)][meta.packet_index];
				if (meta.source_rank == rank)
				{
					if (task.packet_meta_idx != pack_cached_own_meta)
					{
						PackPolyhedron(own_source_polys[meta.packet_index], pack_own_poly_buf);
						pack_cached_own_meta = task.packet_meta_idx;
					}
					out.insert(out.end(), pack_own_poly_buf.begin(), pack_own_poly_buf.end());
				}
				else
				{
					out.insert(out.end(), packet.SourcePolyhedron.begin(), packet.SourcePolyhedron.end());
				}
				CreateSourceLocalVoronoiPlanes(tess, task.target_index, packet.source_cm, TargetPlanes);
				AppendPackedPlanes(TargetPlanes, out);
				PackBounds(meta.source_bounds, out);
				PackBounds(task.target_bounds, out);
			};

			size_t local_cached_remote_meta = kInvalidMeta;
			std::vector<Face> local_remote_poly;
			auto compute_local = [&](size_t t, ClipWorkspace &clip_workspace, std::vector<ClipResultEntry> &out)
			{
				const RemovalClipTask &task = task_info[t];
				const RemovalPacketMeta &meta = packet_meta[task.packet_meta_idx];
				const RemovalSourcePacket &packet =
					packets[static_cast<size_t>(meta.source_rank)][meta.packet_index];
				const std::vector<Face> *source_poly_ptr = nullptr;
				if (meta.source_rank == rank)
				{
					source_poly_ptr = &own_source_polys[meta.packet_index];
				}
				else
				{
					if (task.packet_meta_idx != local_cached_remote_meta)
					{
						size_t source_offset = 0;
						UnpackPolyhedron(packet.SourcePolyhedron.data(), source_offset, local_remote_poly);
						local_cached_remote_meta = task.packet_meta_idx;
					}
					source_poly_ptr = &local_remote_poly;
				}
				CreateSourceLocalVoronoiPlanes(tess, task.target_index, packet.source_cm, TargetPlanes);
				auto [dv, clip_vol, clip_CM] = clipCells(
					*source_poly_ptr, TargetPlanes, clip_workspace, &meta.source_bounds, &task.target_bounds);
				if (dv > source_volumes[t] * 1e-10)
				{
					ClipResultEntry e;
					e.task_id = t;
					e.dv = dv;
					e.clip_CM = clip_CM;
					out.push_back(e);
				}
			};

			std::vector<ClipResultEntry> results;
			DistributeAndComputeClipsDirect(task_info.size(), source_volumes,
				pack_task, compute_local, results, MPI_COMM_WORLD);
			for (const ClipResultEntry &entry : results)
			{
				const RemovalClipTask &task = task_info[entry.task_id];
				const RemovalPacketMeta &meta = packet_meta[task.packet_meta_idx];
				if (entry.dv <= 0)
					continue;
				overlap_sums[static_cast<size_t>(meta.source_rank)][meta.packet_index] += entry.dv;
				overlap_moments[static_cast<size_t>(meta.source_rank)][meta.packet_index] +=
					entry.dv * entry.clip_CM;
				pending_contributions.push_back(
					{meta.source_rank, meta.packet_index, task.target_index, task.recipient_cell_id, entry.dv, entry.clip_CM});
			}
		}
		else
		{
			std::vector<Face> RemoteSourcePolyhedron;
			std::vector<Plane> TargetPlanes;
			ClipWorkspace Workspace;
			for (int source_rank = 0; source_rank < world_size; ++source_rank)
			{
				const auto &rank_packets = packets[static_cast<size_t>(source_rank)];
				for (size_t packet_index = 0; packet_index < rank_packets.size(); ++packet_index)
				{
					const RemovalSourcePacket &packet = rank_packets[packet_index];
					const std::vector<Face> *SourcePolyPtr = nullptr;
					ClipBounds SourceBounds;
					if (source_rank == rank)
					{
						SourcePolyPtr = &own_source_polys[packet_index];
						SourceBounds = own_source_bounds[packet_index];
					}
					else
					{
						size_t SourceOffset = 0;
						UnpackPolyhedron(packet.SourcePolyhedron.data(), SourceOffset, RemoteSourcePolyhedron);
						SourcePolyPtr = &RemoteSourcePolyhedron;
						SourceBounds = computeBounds(RemoteSourcePolyhedron);
					}
					const Vector3D ToLocal = -1.0 * packet.source_cm;
					for (size_t old_target : packet.target_old_indices)
					{
						if (old_target >= n_old_points)
							continue;
						auto const lb = std::lower_bound(ToRemove.begin(), ToRemove.end(), old_target);
						if (lb != ToRemove.end() && *lb == old_target)
							continue;
						const size_t removed_before = static_cast<size_t>(lb - ToRemove.begin());
						const size_t target = old_target - removed_before;
						ClipBounds TargetBounds = CachedPolyBounds(tess, target, target_bounds_cache);
						ShiftBounds(TargetBounds, ToLocal);
						if (ClipBoundsDisjoint(SourceBounds, TargetBounds))
							continue;
						CreateSourceLocalVoronoiPlanes(tess, target, packet.source_cm, TargetPlanes);
						auto [dv, clip_volume, clip_cm] = clipCells(
							*SourcePolyPtr, TargetPlanes, Workspace, &SourceBounds, &TargetBounds);
						if (dv <= 0)
							continue;
						overlap_sums[static_cast<size_t>(source_rank)][packet_index] += dv;
						overlap_moments[static_cast<size_t>(source_rank)][packet_index] += dv * clip_cm;
						pending_contributions.push_back(
							{source_rank, packet_index, target, cells[old_target].ID, dv, clip_cm});
					}
				}
			}
		}

		std::vector<std::vector<RemovalOverlapReturn> > returns(static_cast<size_t>(world_size));
		for (int source_rank = 0; source_rank < world_size; ++source_rank)
		{
			const auto &rank_packets = packets[static_cast<size_t>(source_rank)];
			for (size_t packet_index = 0; packet_index < rank_packets.size(); ++packet_index)
			{
				RemovalOverlapReturn result;
				result.source_index = rank_packets[packet_index].source_index;
				result.source_id = rank_packets[packet_index].source_id;
				result.volume = overlap_sums[static_cast<size_t>(source_rank)][packet_index];
				const Vector3D &Moment = overlap_moments[static_cast<size_t>(source_rank)][packet_index];
				result.moment_x = Moment.x;
				result.moment_y = Moment.y;
				result.moment_z = Moment.z;
				returns[static_cast<size_t>(source_rank)].push_back(result);
			}
		}

		{
			std::vector<RemovalOverlapReturn> own_returns;
			own_returns.swap(returns[static_cast<size_t>(rank)]);
			returns = MPI_Exchange_all_to_all_sparse(returns, MPI_COMM_WORLD);
			returns[static_cast<size_t>(rank)].swap(own_returns);
		}
		std::unordered_map<size_t, double> overlap_by_source;
		std::unordered_map<size_t, Vector3D> moment_by_source;
		overlap_by_source.reserve(ToRemove.size());
		moment_by_source.reserve(ToRemove.size());
		for (const std::vector<RemovalOverlapReturn> &from_rank : returns)
			for (const RemovalOverlapReturn &result : from_rank)
			{
				if (result.source_index >= oldtess.GetPointNo() ||
					cells[result.source_index].ID != result.source_id)
					throw UniversalError("Invalid MPI removal overlap return");
				overlap_by_source[result.source_index] += result.volume;
				moment_by_source[result.source_index] += Vector3D(
					result.moment_x, result.moment_y, result.moment_z);
			}

		std::unordered_map<size_t, double> scale_by_source;
		std::unordered_map<size_t, Vector3D> shift_by_source;
		scale_by_source.reserve(ToRemove.size());
		shift_by_source.reserve(ToRemove.size());
		for (size_t source : ToRemove)
		{
			const double source_volume = oldtess.GetVolume(source);
			const double source_geometry_volume = source_geometry_volumes[source];
			const double overlap_sum = overlap_by_source[source];
			const bool positive_volumes =
				std::isfinite(source_volume) && source_volume > 0 &&
				std::isfinite(source_geometry_volume) && source_geometry_volume > 0 &&
				std::isfinite(overlap_sum) && overlap_sum > 0;
			const bool geometry_exceeded = !positive_volumes ||
				std::abs(source_geometry_volume - source_volume) >
					removal_source_geometry_consistency_limit * source_volume;
			const bool partition_exceeded = !positive_volumes ||
				std::abs(overlap_sum - source_geometry_volume) >
					partition_limit * source_geometry_volume;
			if (geometry_exceeded || partition_exceeded)
			{
				UniversalError eo("MPI removal remap geometry exceeds conservative correction limit");
				eo.addEntry("Rank", rank);
				eo.addEntry("Source index", source);
				eo.addEntry("Source ID", cells[source].ID);
				eo.addEntry("Source CM x", oldtess.GetCellCM(source).x);
				eo.addEntry("Source CM y", oldtess.GetCellCM(source).y);
				eo.addEntry("Source CM z", oldtess.GetCellCM(source).z);
				eo.addEntry("Source volume", source_volume);
				eo.addEntry("Source geometry volume", source_geometry_volume);
				eo.addEntry("Clipped volume", overlap_sum);
				if (positive_volumes &&
					(source_volume >= 1.0 || std::abs(source_geometry_volume - source_volume) <=
						0.5 * std::numeric_limits<double>::max() * source_volume))
					eo.addEntry("Source geometry relative error",
						std::abs(source_geometry_volume - source_volume) / source_volume);
				if (positive_volumes &&
					(source_geometry_volume >= 1.0 || std::abs(overlap_sum - source_geometry_volume) <=
						0.5 * std::numeric_limits<double>::max() * source_geometry_volume))
					eo.addEntry("Partition relative error",
						std::abs(overlap_sum - source_geometry_volume) / source_geometry_volume);
				throw eo;
			}
			scale_by_source[source] = source_volume / overlap_sum;
			shift_by_source[source] = -1.0 * moment_by_source[source] / overlap_sum;
		}

		std::vector<std::vector<RemovalOverlapCorrection> > corrections(static_cast<size_t>(world_size));
		for (int target_rank = 0; target_rank < world_size; ++target_rank)
		{
			for (const RemovalOverlapReturn &result : returns[static_cast<size_t>(target_rank)])
			{
				const Vector3D &Shift = shift_by_source[result.source_index];
				RemovalOverlapCorrection Correction;
				Correction.source_index = result.source_index;
				Correction.source_id = result.source_id;
				Correction.volume_scale = scale_by_source[result.source_index];
				Correction.center_shift_x = Shift.x;
				Correction.center_shift_y = Shift.y;
				Correction.center_shift_z = Shift.z;
				corrections[static_cast<size_t>(target_rank)].push_back(Correction);
			}
		}

		{
			std::vector<RemovalOverlapCorrection> own_corrections;
			own_corrections.swap(corrections[static_cast<size_t>(rank)]);
			corrections = MPI_Exchange_all_to_all_sparse(corrections, MPI_COMM_WORLD);
			corrections[static_cast<size_t>(rank)].swap(own_corrections);
		}
		std::vector<std::unordered_map<size_t, RemovalOverlapCorrection> > correction_by_source_rank(
			static_cast<size_t>(world_size));
		for (int source_rank = 0; source_rank < world_size; ++source_rank)
			for (const RemovalOverlapCorrection &Correction : corrections[static_cast<size_t>(source_rank)])
				correction_by_source_rank[static_cast<size_t>(source_rank)][Correction.source_id] = Correction;

		for (const PendingRemovalContribution &Pending : pending_contributions)
		{
			const RemovalSourcePacket &Packet =
				packets[static_cast<size_t>(Pending.source_rank)][Pending.packet_index];
			auto Found = correction_by_source_rank[static_cast<size_t>(Pending.source_rank)].find(Packet.source_id);
			if (Found == correction_by_source_rank[static_cast<size_t>(Pending.source_rank)].end() ||
				Found->second.source_index != Packet.source_index)
				throw UniversalError("Missing MPI removal overlap correction");
			const RemovalOverlapCorrection &Correction = Found->second;
			const double CorrectedVolume = Pending.volume * Correction.volume_scale;
			const Vector3D CorrectedCenter = Pending.center + Vector3D(
				Correction.center_shift_x, Correction.center_shift_y, Correction.center_shift_z);
			if (CorrectedVolume > 0)
				changes.merge_targets.push_back({Packet.source_id, Pending.recipient_cell_id, Pending.source_rank});
			Conserved3D ToAdd = eu.ConvertPrimitveToExtensive3D(Packet.cell, eos, CorrectedVolume,
				Packet.slope, Packet.source_cm, CorrectedCenter + Packet.source_cm);
			extensives[Pending.target_index] += ToAdd;
			if (Pending.target_index < dirty_extensive.size())
				dirty_extensive[Pending.target_index] = 1;
		}
	}
#endif

	void LocalRefine(OldGeometrySnapshot const& oldtess, Tessellation3D const& tess, std::vector<size_t> const& ToRefine,
		std::vector<ComputationalCell3D> const& cells, EquationOfState const& eos, AMRExtensiveUpdater3D const&eu,
		std::vector<Conserved3D> &extensives, SlopeLookup const& slopes,
		std::vector<unsigned char> &dirty_extensive,
		bool &missing_old_cell,
		std::vector<std::pair<size_t, Conserved3D> > *undo_saved)
	{
		size_t Nrefine = ToRefine.size();
		std::vector<size_t> neigh, temp2;
		point_vec temp;
		std::vector<std::vector<int> > i_temp;
		boost::container::flat_set<size_t> checked;
		std::stack<size_t> tocheck;
			size_t Norg = tess.GetPointNo() - ToRefine.size();
			size_t Norg2 = oldtess.GetPointNo();
			std::vector<Face> polyhedron;
			ClipWorkspace clip_workspace;
			std::unordered_map<size_t, std::vector<Plane> > plane_cache;
			std::unordered_map<size_t, ClipBounds> bounds_cache;
			for (size_t i = 0; i < Nrefine && !missing_old_cell; ++i)
			{
			checked.clear();
				// Get new cell poly
				FillPolyFacesReuse(tess, Norg + i, polyhedron);
				ClipBounds source_bounds = computeBounds(polyhedron);
				double org_volume = tess.GetVolume(Norg + i);
			bool print = false;
			if(print)
			{
				std::cout << "New poly is " << polyhedron << std::endl;
			}
			double new_volume = tess.GetVolume(Norg + i);
			double total_dv = 0, total_dv2 = 0;
			// Get neigh to check
			if (!oldtess.HasCell(ToRefine[i]))
			{
				missing_old_cell = true;
				break;
			}
			oldtess.GetNeighbors(ToRefine[i], neigh);
			size_t Nneigh = neigh.size();
			for (size_t j = 0; j < Nneigh; ++j)
				tocheck.push(neigh[j]);
			tocheck.push(ToRefine[i]);
			while (!tocheck.empty())
			{
				size_t cur_check = tocheck.top();
				tocheck.pop();
				// did we check this cell yet?
				if (checked.count(cur_check) == 1)
					continue;
				else // keep track of visted cells
					checked.insert(cur_check);
				if (cur_check >= Norg2)
					continue;
				if (!oldtess.HasCell(cur_check))
				{
					missing_old_cell = true;
					while (!tocheck.empty())
						tocheck.pop();
					break;
				}
				const ClipBounds &target_bounds = CachedOldPolyBounds(oldtess, cur_check, bounds_cache);
				if (ClipBoundsDisjoint(source_bounds, target_bounds))
					continue;
				const std::vector<Plane> &target_planes = CachedOldPolyPlanes(oldtess, cur_check, plane_cache);
			auto [dv, clip_vol, clip_CM] = clipCells(polyhedron, target_planes, clip_workspace, &source_bounds, &target_bounds, nullptr, cells[cur_check].ID == -1);
			if(cells[cur_check].ID == -1)
				{
					std::cout << "Clipping cell " << cur_check << " ID " << cells[cur_check].ID << " dv " << dv << " init volume " << oldtess.GetVolume(cur_check) << " refine index " << ToRefine[i] << std::endl;
				}
				if(dv > org_volume * 1e-10)
				{
					total_dv += dv;
					// Remove extensive from neigh cell and add to new cell
					// Remove extensive from neigh cell and add to new cell
#ifdef RICH_DEBUG
					try
					{
#endif
                        Conserved3D toadd = eu.ConvertPrimitveToExtensive3D(cells[cur_check], eos, dv, slopes[cur_check],
                            oldtess.GetCellCM(cur_check), clip_CM);
						if (undo_saved != nullptr && dirty_extensive[cur_check] == 0)
							undo_saved->emplace_back(cur_check, extensives[cur_check]);
						extensives[cur_check] -= toadd;
						dirty_extensive[cur_check] = 1;
						//extensives[Norg2 + i].tracers.resize(toadd.tracers.size());
						extensives[Norg2 + i] += toadd;
						oldtess.GetNeighbors(cur_check, neigh);
						Nneigh = neigh.size();
						for (size_t j = 0; j < Nneigh; ++j)
							tocheck.push(neigh[j]);
#ifdef RICH_DEBUG
					}
					catch (UniversalError &eo)
					{
						eo.addEntry("Error in LocalRefine", 0);
						eo.addEntry("Volume", dv);
						eo.addEntry("Current check", cur_check);
						eo.addEntry("Current check ID",cells[cur_check].ID);
						eo.addEntry("Old mass", extensives[cur_check].mass);
						eo.addEntry("Old density", cells[cur_check].density);
						eo.addEntry("New mass", extensives[Norg + i].mass);
						eo.addEntry("Refine index", i);
						eo.addEntry("Norg", Norg2);
						throw;
					}
			#endif
		}
	}
			if(!missing_old_cell && total_dv < std::numeric_limits<double>::min() * 100)
			{
				if (undo_saved != nullptr && dirty_extensive[ToRefine[i]] == 0)
					undo_saved->emplace_back(ToRefine[i], extensives[ToRefine[i]]);
				extensives[Norg2 + i] = eu.ConvertPrimitveToExtensive3D(cells[ToRefine[i]], eos, tess.GetVolume(Norg + i), Slope3D(), 
					Vector3D(), Vector3D());
				extensives[ToRefine[i]] -= extensives[Norg2 + i];
				dirty_extensive[ToRefine[i]] = 1;
				std::cout << "Warning no good poly localrefine loc "<<oldtess.GetMeshPoint(ToRefine[i])<<" volume "<<oldtess.GetVolume(ToRefine[i])<<" old ID "<<cells[ToRefine[i]].ID<<std::endl;
			}
			}
		}

#ifdef RICH_MPI
	void DistributedLocalRefine(OldGeometrySnapshot const& oldtess, Tessellation3D const& tess,
		std::vector<size_t> const& ToRefine, std::vector<ComputationalCell3D> const& cells,
		EquationOfState const& eos, AMRExtensiveUpdater3D const& eu,
		std::vector<Conserved3D> &extensives, SlopeLookup const& slopes,
		std::vector<unsigned char> &dirty_extensive,
		bool &missing_old_cell,
		std::vector<std::pair<size_t, Conserved3D> > *undo_saved)
	{
		size_t Nrefine = ToRefine.size();
		size_t Norg = tess.GetPointNo() - Nrefine;
		size_t Norg2 = oldtess.GetPointNo();

		struct TaskInfo
		{
			size_t refine_idx;
			size_t old_cell;
		};
		std::vector<TaskInfo> task_info;
		std::vector<double> org_volumes;
		std::vector<ClipBounds> source_bounds_list(Nrefine);
		// Per refined cell: track which old cells were already checked (the 1-ring)
		std::vector<boost::container::flat_set<size_t> > checked(Nrefine);

		std::vector<Face> polyhedron;
		std::vector<size_t> neigh;
		std::unordered_map<size_t, std::vector<Plane> > plane_cache;
		std::unordered_map<size_t, ClipBounds> bounds_cache;
		if (Nrefine > 0)
		{
			size_t const cache_reserve = std::min(Norg2, Nrefine * 16 + 16);
			plane_cache.reserve(cache_reserve);
			bounds_cache.reserve(cache_reserve);
		}

		for (size_t i = 0; i < Nrefine; ++i)
		{
			const ClipBounds source_bounds = CreatePolyBounds(tess, Norg + i);
			source_bounds_list[i] = source_bounds;
			double const org_volume = tess.GetVolume(Norg + i);

			if (!oldtess.HasCell(ToRefine[i]))
			{
				missing_old_cell = true;
				continue;
			}
			auto &ring = checked[i];
			ring.insert(ToRefine[i]);
			oldtess.GetNeighbors(ToRefine[i], neigh);
			for (size_t j = 0; j < neigh.size(); ++j)
				if (neigh[j] < Norg2)
					ring.insert(neigh[j]);

			for (size_t old_cell : ring)
			{
				if (old_cell >= Norg2)
					continue;
				if (!oldtess.HasCell(old_cell))
				{
					missing_old_cell = true;
					continue;
				}
				const ClipBounds &target_bounds = CachedOldPolyBounds(oldtess, old_cell, bounds_cache);
				if (ClipBoundsDisjoint(source_bounds, target_bounds))
					continue;
				org_volumes.push_back(org_volume);
				task_info.push_back({i, old_cell});
			}
		}

		constexpr size_t kInvalidRefine = std::numeric_limits<size_t>::max();
		size_t cached_poly_ri = kInvalidRefine;
		size_t pack_cached_ri = kInvalidRefine;
		std::vector<double> pack_poly_buf;
		auto pack_task = [&](size_t t, std::vector<double> &out)
		{
			const TaskInfo &ti = task_info[t];
			if (ti.refine_idx != pack_cached_ri)
			{
				if (ti.refine_idx != cached_poly_ri)
				{
					FillPolyFacesReuse(tess, Norg + ti.refine_idx, polyhedron);
					cached_poly_ri = ti.refine_idx;
				}
				PackPolyhedron(polyhedron, pack_poly_buf);
				pack_cached_ri = ti.refine_idx;
			}
			const ClipBounds &source_bounds = source_bounds_list[ti.refine_idx];
			const ClipBounds &target_bounds = CachedOldPolyBounds(oldtess, ti.old_cell, bounds_cache);
			const std::vector<Plane> &target_planes = CachedOldPolyPlanes(oldtess, ti.old_cell, plane_cache);
			out.insert(out.end(), pack_poly_buf.begin(), pack_poly_buf.end());
			AppendPackedPlanes(target_planes, out);
			PackBounds(source_bounds, out);
			PackBounds(target_bounds, out);
		};
		auto compute_local = [&](size_t t, ClipWorkspace &clip_workspace, std::vector<ClipResultEntry> &out)
		{
			const TaskInfo &ti = task_info[t];
			if (ti.refine_idx != cached_poly_ri)
			{
				FillPolyFacesReuse(tess, Norg + ti.refine_idx, polyhedron);
				cached_poly_ri = ti.refine_idx;
			}
			const ClipBounds &source_bounds = source_bounds_list[ti.refine_idx];
			const ClipBounds &target_bounds = CachedOldPolyBounds(oldtess, ti.old_cell, bounds_cache);
			const std::vector<Plane> &target_planes = CachedOldPolyPlanes(oldtess, ti.old_cell, plane_cache);
			auto [dv, clip_vol, clip_CM] = clipCells(
				polyhedron, target_planes, clip_workspace, &source_bounds, &target_bounds);
			if (dv > org_volumes[t] * 1e-10)
			{
				ClipResultEntry e;
				e.task_id = t;
				e.dv = dv;
				e.clip_CM = clip_CM;
				out.push_back(e);
			}
		};

		std::vector<ClipResultEntry> results;
		DistributeAndComputeClipsDirect(task_info.size(), org_volumes, pack_task, compute_local, results, MPI_COMM_WORLD);

		std::vector<double> total_dv(Nrefine, 0.0);
		std::vector<std::stack<size_t> > tocheck(Nrefine);

		for (const ClipResultEntry &e : results)
		{
			size_t ri = task_info[e.task_id].refine_idx;
			size_t old_cell = task_info[e.task_id].old_cell;
			total_dv[ri] += e.dv;
			Conserved3D toadd = eu.ConvertPrimitveToExtensive3D(cells[old_cell], eos, e.dv,
				slopes[old_cell], oldtess.GetCellCM(old_cell), e.clip_CM);
			if (undo_saved != nullptr && dirty_extensive[old_cell] == 0)
				undo_saved->emplace_back(old_cell, extensives[old_cell]);
			extensives[old_cell] -= toadd;
			dirty_extensive[old_cell] = 1;
			extensives[Norg2 + ri] += toadd;
			// Seed expansion from this cell's neighbors
			oldtess.GetNeighbors(old_cell, neigh);
			for (size_t j = 0; j < neigh.size(); ++j)
				if (!checked[ri].count(neigh[j]))
					tocheck[ri].push(neigh[j]);
		}

		// Local flood-fill beyond the 1-ring for each refined cell
		ClipWorkspace clip_workspace;
		for (size_t i = 0; i < Nrefine && !missing_old_cell; ++i)
		{
			if (tocheck[i].empty())
				continue;
			double org_volume = tess.GetVolume(Norg + i);
			FillPolyFacesReuse(tess, Norg + i, polyhedron);
			const ClipBounds &source_bounds = source_bounds_list[i];

			while (!tocheck[i].empty())
			{
				size_t cur_check = tocheck[i].top();
				tocheck[i].pop();
				if (checked[i].count(cur_check))
					continue;
				checked[i].insert(cur_check);
				if (cur_check >= Norg2)
					continue;
				if (!oldtess.HasCell(cur_check))
				{
					missing_old_cell = true;
					while (!tocheck[i].empty())
						tocheck[i].pop();
					break;
				}

				const ClipBounds &target_bounds = CachedOldPolyBounds(oldtess, cur_check, bounds_cache);
				if (ClipBoundsDisjoint(source_bounds, target_bounds))
					continue;
				const std::vector<Plane> &cur_planes = CachedOldPolyPlanes(oldtess, cur_check, plane_cache);
				auto [dv, clip_vol, clip_CM] = clipCells(polyhedron, cur_planes, clip_workspace,
					&source_bounds, &target_bounds, nullptr, false);

				if (dv > org_volume * 1e-10)
				{
					total_dv[i] += dv;
					Conserved3D toadd = eu.ConvertPrimitveToExtensive3D(cells[cur_check], eos, dv,
						slopes[cur_check], oldtess.GetCellCM(cur_check), clip_CM);
					if (undo_saved != nullptr && dirty_extensive[cur_check] == 0)
						undo_saved->emplace_back(cur_check, extensives[cur_check]);
					extensives[cur_check] -= toadd;
					dirty_extensive[cur_check] = 1;
					extensives[Norg2 + i] += toadd;
					oldtess.GetNeighbors(cur_check, neigh);
					for (size_t j = 0; j < neigh.size(); ++j)
						tocheck[i].push(neigh[j]);
				}
			}
		}

		if (!missing_old_cell)
		{
			for (size_t i = 0; i < Nrefine; ++i)
			{
				if (total_dv[i] < std::numeric_limits<double>::min() * 100)
				{
					if (undo_saved != nullptr && dirty_extensive[ToRefine[i]] == 0)
						undo_saved->emplace_back(ToRefine[i], extensives[ToRefine[i]]);
					extensives[Norg2 + i] = eu.ConvertPrimitveToExtensive3D(cells[ToRefine[i]], eos,
						tess.GetVolume(Norg + i), Slope3D(), Vector3D(), Vector3D());
					extensives[ToRefine[i]] -= extensives[Norg2 + i];
					dirty_extensive[ToRefine[i]] = 1;
					std::cout << "Warning no good poly localrefine loc " << oldtess.GetMeshPoint(ToRefine[i])
						<< " volume " << oldtess.GetVolume(ToRefine[i]) << " old ID " << cells[ToRefine[i]].ID << std::endl;
				}
			}
		}
	}

	void DistributedMPIRefine(OldGeometrySnapshot const& oldtess, Tessellation3D const& tess,
		std::vector<size_t> const& ToRefine,
		std::vector<size_t> const& boundary_refine_indices,
		PointsToNeighborsMap const& k2_neighbors,
		AMRExtensiveUpdater3D const& eu,
		EquationOfState const& eos, std::vector<ComputationalCell3D> const& cells,
		std::vector<Conserved3D> &extensives, SlopeLookup const& slopes,
		std::vector<unsigned char> &dirty_extensive,
		bool &missing_old_cell,
		std::vector<std::pair<size_t, Conserved3D> > *undo_saved)
	{
		int myrank = 0, world_size = 1;
		MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
		MPI_Comm_size(MPI_COMM_WORLD, &world_size);
		size_t ws = static_cast<size_t>(world_size);

		size_t Nrefine = ToRefine.size();

		std::vector<size_t> refined_points, ToRefine_for_send;
		for (size_t idx : boundary_refine_indices)
		{
			auto it = k2_neighbors.find(ToRefine[idx]);
			if (it != k2_neighbors.end())
			{
				bool has_remote = false;
				for (const RemotePoint& rp : it->second)
					if (rp.rank != myrank) { has_remote = true; break; }
				if (has_remote)
				{
					refined_points.push_back(tess.GetPointNo() - Nrefine + idx);
					ToRefine_for_send.push_back(ToRefine[idx]);
				}
			}
		}

		std::vector<std::vector<size_t> > n_planes;
		std::vector<std::vector<std::vector<size_t> > > neigh_index;
		std::vector<std::vector<double> > planes_flat;
		std::vector<std::vector<size_t> > changed_byouter;
		SendRecvMPIRefine(tess, refined_points, ToRefine_for_send, k2_neighbors,
			neigh_index, planes_flat, n_planes, changed_byouter);

		struct MpiRefineEntryMeta
		{
			size_t rank_idx;
			size_t entry_idx;
			size_t plane_data_offset;
			ClipBounds target_bounds;
		};
		struct MpiRefineTaskInfo
		{
			size_t meta_idx;
			size_t local_cell;
		};
		std::vector<MpiRefineEntryMeta> entry_meta;
		std::vector<MpiRefineTaskInfo> task_info;
		std::vector<double> org_volumes;
		std::vector<std::vector<Conserved3D> > extensive_tosend(ws);
		std::unordered_map<size_t, ClipBounds> bounds_cache;
		constexpr size_t kInvalidMeta = std::numeric_limits<size_t>::max();

		for (size_t i = 0; i < ws; ++i)
		{
			extensive_tosend[i].resize(neigh_index[i].size());
			size_t counter = 0;
			for (size_t j = 0; j < neigh_index[i].size(); ++j)
			{
				ClipBounds target_bounds;
				UnpackBounds(planes_flat[i].data(), counter, target_bounds);
				const size_t plane_data_offset = counter;
				counter += 4 * n_planes[i][j];
				size_t meta_idx = kInvalidMeta;

				for (size_t ki = 0; ki < neigh_index[i][j].size(); ++ki)
				{
					size_t local_cell = neigh_index[i][j][ki];
					if (local_cell >= oldtess.GetPointNo()) continue;
					if (!oldtess.HasCell(local_cell))
					{
						missing_old_cell = true;
						continue;
					}
					const ClipBounds &source_bounds = CachedOldPolyBounds(oldtess, local_cell, bounds_cache);
					if (ClipBoundsDisjoint(source_bounds, target_bounds))
						continue;
					if (meta_idx == kInvalidMeta)
					{
						meta_idx = entry_meta.size();
						entry_meta.push_back({i, j, plane_data_offset, target_bounds});
					}
					org_volumes.push_back(oldtess.GetVolume(local_cell));
					task_info.push_back({meta_idx, local_cell});
				}
			}
		}

		auto decode_entry_planes = [&](size_t meta_idx, std::vector<Plane> &r_planes)
		{
			const MpiRefineEntryMeta &meta = entry_meta[meta_idx];
			size_t const ri = meta.rank_idx;
			size_t const ej = meta.entry_idx;
			size_t const np = n_planes[ri][ej];
			r_planes.resize(np);
			size_t p_off = meta.plane_data_offset;
			for (size_t k = 0; k < np; ++k)
			{
				r_planes[k].normal.x = planes_flat[ri][p_off + 1];
				r_planes[k].normal.y = planes_flat[ri][p_off + 2];
				r_planes[k].normal.z = planes_flat[ri].at(p_off + 3);
				if (std::abs(r_planes[k].normal.x) > 0.1)
					r_planes[k].point = Vector3D(planes_flat[ri][p_off] / r_planes[k].normal.x, 0.0, 0.0);
				else if (std::abs(r_planes[k].normal.y) > 0.1)
					r_planes[k].point = Vector3D(0.0, planes_flat[ri][p_off] / r_planes[k].normal.y, 0.0);
				else
					r_planes[k].point = Vector3D(0.0, 0.0, planes_flat[ri][p_off] / r_planes[k].normal.z);
				p_off += 4;
			}
		};

		std::vector<Face> polyhedron;
		std::vector<Plane> cached_planes;
		size_t cached_planes_meta = kInvalidMeta;
		size_t pack_cached_meta = kInvalidMeta;
		std::vector<double> pack_planes_buf;
		auto pack_task = [&](size_t t, std::vector<double> &out)
		{
			const MpiRefineTaskInfo &ti = task_info[t];
			const MpiRefineEntryMeta &meta = entry_meta[ti.meta_idx];
			if (ti.meta_idx != pack_cached_meta)
			{
				if (ti.meta_idx != cached_planes_meta)
				{
					decode_entry_planes(ti.meta_idx, cached_planes);
					cached_planes_meta = ti.meta_idx;
				}
				PackPlanes(cached_planes, pack_planes_buf);
				pack_cached_meta = ti.meta_idx;
			}
			const ClipBounds &source_bounds = CachedOldPolyBounds(oldtess, ti.local_cell, bounds_cache);
			oldtess.CreatePolyFaces(ti.local_cell, polyhedron);
			AppendPackedPolyhedron(polyhedron, out);
			out.insert(out.end(), pack_planes_buf.begin(), pack_planes_buf.end());
			PackBounds(source_bounds, out);
			PackBounds(meta.target_bounds, out);
		};
		auto compute_local = [&](size_t t, ClipWorkspace &clip_workspace, std::vector<ClipResultEntry> &out)
		{
			const MpiRefineTaskInfo &ti = task_info[t];
			const MpiRefineEntryMeta &meta = entry_meta[ti.meta_idx];
			if (ti.meta_idx != cached_planes_meta)
			{
				decode_entry_planes(ti.meta_idx, cached_planes);
				cached_planes_meta = ti.meta_idx;
			}
			const ClipBounds &source_bounds = CachedOldPolyBounds(oldtess, ti.local_cell, bounds_cache);
			oldtess.CreatePolyFaces(ti.local_cell, polyhedron);
			auto [dv, clip_vol, clip_CM] = clipCells(
				polyhedron, cached_planes, clip_workspace, &source_bounds, &meta.target_bounds);
			if (dv > org_volumes[t] * 1e-10)
			{
				ClipResultEntry e;
				e.task_id = t;
				e.dv = dv;
				e.clip_CM = clip_CM;
				out.push_back(e);
			}
		};

		std::vector<ClipResultEntry> results;
		DistributeAndComputeClipsDirect(task_info.size(), org_volumes, pack_task, compute_local, results, MPI_COMM_WORLD);

		for (const ClipResultEntry &e : results)
		{
			const MpiRefineTaskInfo &ti = task_info[e.task_id];
			const MpiRefineEntryMeta &meta = entry_meta[ti.meta_idx];
			size_t ri = meta.rank_idx;
			size_t ej = meta.entry_idx;
			size_t local_cell = ti.local_cell;
			Conserved3D toadd = eu.ConvertPrimitveToExtensive3D(cells[local_cell], eos, e.dv,
				slopes[local_cell], oldtess.GetCellCM(local_cell), e.clip_CM);
			if (undo_saved != nullptr && dirty_extensive[local_cell] == 0)
				undo_saved->emplace_back(local_cell, extensives[local_cell]);
			extensives[local_cell] -= toadd;
			dirty_extensive[local_cell] = 1;
			extensive_tosend[ri][ej] += toadd;
		}

		extensive_tosend = MPI_Exchange_all_to_all_sparse(extensive_tosend, MPI_COMM_WORLD);
		size_t Nremove = oldtess.GetPointNo() + Nrefine - tess.GetPointNo();
		for (size_t i = 0; i < ws; ++i)
			for (size_t j = 0; j < extensive_tosend[i].size(); ++j)
				extensives[changed_byouter[i][j] + Nremove] += extensive_tosend[i][j];
	}
#endif

	#ifdef RICH_MPI
	void MPIRefine(OldGeometrySnapshot const& oldtess, Tessellation3D const& tess, std::vector<size_t> const& ToRefine,
		std::vector<size_t> const& boundary_refine_indices,
		PointsToNeighborsMap const& k2_neighbors,
		AMRExtensiveUpdater3D const& eu, EquationOfState const& eos, 
		std::vector<ComputationalCell3D> const& cells, std::vector<Conserved3D> &extensives,
		SlopeLookup const& slopes, std::vector<unsigned char> &dirty_extensive,
		bool &missing_old_cell,
		std::vector<std::pair<size_t, Conserved3D> > *undo_saved)
	{
		int myrank = 0, world_size = 1;
		MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
		MPI_Comm_size(MPI_COMM_WORLD, &world_size);
		size_t ws = static_cast<size_t>(world_size);

		std::vector<size_t> temp, temp2;
		point_vec ptemp;
		size_t Nrefine = ToRefine.size();

		std::vector<size_t> refined_points;
		std::vector<size_t> ToRefine_for_send;
		for (size_t idx : boundary_refine_indices)
		{
			auto it = k2_neighbors.find(ToRefine[idx]);
			if (it != k2_neighbors.end())
			{
				bool has_remote = false;
				for (const RemotePoint& rp : it->second)
				{
					if (rp.rank != myrank)
					{
						has_remote = true;
						break;
					}
				}
				if (has_remote)
				{
					refined_points.push_back(tess.GetPointNo() - Nrefine + idx);
					ToRefine_for_send.push_back(ToRefine[idx]);
				}
			}
		}

		std::vector<std::vector<size_t> > n_planes;
		std::vector<std::vector<std::vector<size_t> > > neigh_index;
		std::vector < std::vector<double> > planes;
		std::vector<std::vector<size_t> > changed_byouter;
		SendRecvMPIRefine(tess, refined_points, ToRefine_for_send, k2_neighbors,
			neigh_index, planes, n_planes, changed_byouter);

		// Step 5: Find the intersections
		std::vector<Plane> r_planes;
		std::vector<std::vector<int> > i_temp;
		boost::container::flat_set<size_t> checked;
		std::stack<size_t> tocheck;
		std::vector<std::vector<Conserved3D> > extensive_tosend(ws);
		int rank = 0;
			MPI_Comm_rank(MPI_COMM_WORLD, &rank);
			std::vector<Face> polyhedron;
			ClipWorkspace clip_workspace;
			std::unordered_map<size_t, ClipBounds> bounds_cache;
			for (size_t i = 0; i < ws; ++i)
				extensive_tosend[i].resize(neigh_index[i].size());
			for (size_t i = 0; i < ws && !missing_old_cell; ++i)
		{
			size_t counter = 0;
			for (size_t j = 0; j < neigh_index[i].size() && !missing_old_cell; ++j)
			{
				checked.clear();
				ClipBounds target_bounds;
				UnpackBounds(planes[i].data(), counter, target_bounds);
				const size_t plane_data_offset = counter;
				counter += 4 * n_planes[i][j];
				bool planes_built = false;
				// Check for intersections
				for (size_t k = 0; k < neigh_index[i][j].size(); ++k)
					tocheck.push(neigh_index[i][j][k]);
				while (!tocheck.empty())
				{
					size_t cur_check = tocheck.top();
					tocheck.pop();
					// did we check this cell yet?
					if (checked.count(cur_check) == 1)
						continue;
					else // keep track of visted cells
						checked.insert(cur_check);
					if (cur_check >= oldtess.GetPointNo())
						continue;
					if (!oldtess.HasCell(cur_check))
					{
						missing_old_cell = true;
						while (!tocheck.empty())
							tocheck.pop();
						break;
					}
					const ClipBounds &source_bounds = CachedOldPolyBounds(oldtess, cur_check, bounds_cache);
					if (ClipBoundsDisjoint(source_bounds, target_bounds))
						continue;
					if (!planes_built)
					{
						r_planes.resize(n_planes[i][j]);
						size_t p_off = plane_data_offset;
						for (size_t k = 0; k < n_planes[i][j]; ++k)
						{
							r_planes[k].normal.x = planes[i][p_off + 1];
							r_planes[k].normal.y = planes[i][p_off + 2];
							r_planes[k].normal.z = planes[i].at(p_off + 3);
							if(std::abs(r_planes[k].normal.x) > 0.1)
							{
								r_planes[k].point = Vector3D(planes[i][p_off] / r_planes[k].normal.x, 0.0, 0.0);
							}
							else
							{
								if(std::abs(r_planes[k].normal.y) > 0.1)
								{
									r_planes[k].point = Vector3D(0.0, planes[i][p_off] / r_planes[k].normal.y, 0.0);
								}
								else
								{
									r_planes[k].point = Vector3D(0.0, 0.0, planes[i][p_off] / r_planes[k].normal.z);
								}
							}
							p_off += 4;
						}
						planes_built = true;
					}
					oldtess.CreatePolyFaces(cur_check, polyhedron);
					double org_volume = oldtess.GetVolume(cur_check);
				auto [dv, clip_vol, clip_CM] = clipCells(polyhedron, r_planes, clip_workspace, &source_bounds, &target_bounds);

				if(dv > org_volume * 1e-10)
					{
							// add and remove the extensive
#ifdef RICH_DEBUG
						try
						{
#endif
						Conserved3D toadd = eu.ConvertPrimitveToExtensive3D(cells[cur_check], eos, dv, slopes[cur_check],
							oldtess.GetCellCM(cur_check), clip_CM);
							if (undo_saved != nullptr && dirty_extensive[cur_check] == 0)
								undo_saved->emplace_back(cur_check, extensives[cur_check]);
							extensives[cur_check] -= toadd;
							dirty_extensive[cur_check] = 1;
							extensive_tosend[i][j] += toadd;
							oldtess.GetNeighbors(cur_check, temp);
							size_t Nneigh = temp.size();
							for (size_t k = 0; k < Nneigh; ++k)
								tocheck.push(temp[k]);
#ifdef RICH_DEBUG
						}
						catch (UniversalError &eo)
						{
							eo.addEntry("Error in MPIRefine", 0);
							eo.addEntry("Volume", dv);
							eo.addEntry("Current check", cur_check);
							eo.addEntry("Current check ID", cells[cur_check].ID);
							eo.addEntry("Old mass", extensives[cur_check].mass);
							eo.addEntry("Old density", cells[cur_check].density);
							eo.addEntry("Refine index i", i);
							eo.addEntry("Refine index j", j);
							throw;
						}
#endif
					}
				}
			}
		}
		extensive_tosend = MPI_Exchange_all_to_all_sparse(extensive_tosend, MPI_COMM_WORLD);
		size_t Nremove = oldtess.GetPointNo() + Nrefine - tess.GetPointNo();
			for (size_t i = 0; i < ws; ++i)
			{
				for (size_t j = 0; j < extensive_tosend[i].size(); ++j)
					extensives[changed_byouter[i][j] + Nremove] += extensive_tosend[i][j];
			}
		}
#endif

    // After the refine remap and before the removals: a cell that gave the new cells more than it held (slope extrapolation
    // over most of its volume, or clips that took more volume than it has) has negative mass here. Reports the first one on
    // this rank with what tells the two apart: the volume it lost in the new mesh against the mass it lost.
    void CheckRefineRemap(OldGeometrySnapshot const& OldTess, Tessellation3D const& Tess, std::vector<size_t> const& ToRefine,
        std::vector<size_t> const& ToRemove, std::vector<ComputationalCell3D> const& Cells, std::vector<Conserved3D> const& Extensives)
    {
        size_t const NOld = OldTess.GetPointNo();
        size_t const NSurvivors = Tess.GetPointNo() - ToRefine.size();
        std::vector<size_t> Neighbors;
        for (size_t i = 0; i < NOld + ToRefine.size(); ++i) {
            if (Extensives[i].mass >= 0)
                continue;
            bool const IsNew = i >= NOld;
            size_t const Old = IsNew ? ToRefine[i - NOld] : i;   // a new cell is reported with its parent
            bool const Removed = !IsNew && std::binary_search(ToRemove.begin(), ToRemove.end(), Old);
            UniversalError Error("AMR3D: negative mass after the refine remap");
            Error.addEntry("Rank-local index", static_cast<double>(i));
            Error.addEntry("Is a new cell (then the rest is its parent)", IsNew ? 1 : 0);
            Error.addEntry("ID", static_cast<double>(Cells[Old].ID));
            if (OldTess.HasCell(Old)) {
                Vector3D const Cm = OldTess.GetCellCM(Old);
                Error.addEntry("Old CM x", Cm.x);
                Error.addEntry("Old CM y", Cm.y);
                Error.addEntry("Old CM z", Cm.z);
                Error.addEntry("Old volume", OldTess.GetVolume(Old));
                Error.addEntry("Old density", Cells[Old].density);
                Error.addEntry("Old mass", Cells[Old].density * OldTess.GetVolume(Old));
            } else {
                Error.addEntry("Old density", Cells[Old].density);
            }
            Error.addEntry("Mass after refine", Extensives[i].mass);
            Error.addEntry("Is refined itself", std::binary_search(ToRefine.begin(), ToRefine.end(), Old) ? 1 : 0);
            Error.addEntry("Is removed", Removed ? 1 : 0);
            if (IsNew)
                Error.addEntry("New volume", Tess.GetVolume(NSurvivors + i - NOld));
            else if (!Removed) {
                size_t const RemovedBefore = static_cast<size_t>(std::lower_bound(ToRemove.begin(), ToRemove.end(), Old) - ToRemove.begin());
                Error.addEntry("New volume", Tess.GetVolume(Old - RemovedBefore));
            }
            size_t RefinedNeighbors = 0, RemovedNeighbors = 0;
            Neighbors.clear();
            if (OldTess.HasCell(Old)) {
                OldTess.GetNeighbors(Old, Neighbors);
                for (size_t const Neighbor : Neighbors) {
                    RefinedNeighbors += std::binary_search(ToRefine.begin(), ToRefine.end(), Neighbor) ? 1 : 0;
                    RemovedNeighbors += std::binary_search(ToRemove.begin(), ToRemove.end(), Neighbor) ? 1 : 0;
                }
            }
            Error.addEntry("Neighbors", static_cast<double>(Neighbors.size()));
            Error.addEntry("Refined neighbors", static_cast<double>(RefinedNeighbors));
            Error.addEntry("Removed neighbors", static_cast<double>(RemovedNeighbors));
            throw Error;
        }
    }
}

AMRCellUpdater3D::AMRCellUpdater3D(void) = default;

AMRCellUpdater3D::~AMRCellUpdater3D(void) = default;

AMRCellUpdater3D::AMRCellUpdater3D(const AMRCellUpdater3D&) = default;

AMRCellUpdater3D& AMRCellUpdater3D::operator=(const AMRCellUpdater3D&) = default;

AMRExtensiveUpdater3D::AMRExtensiveUpdater3D(const AMRExtensiveUpdater3D&) = default;

AMRExtensiveUpdater3D& AMRExtensiveUpdater3D::operator=
(const AMRExtensiveUpdater3D&) = default;

AMRExtensiveUpdater3D::AMRExtensiveUpdater3D(void) = default;

AMRExtensiveUpdater3D::~AMRExtensiveUpdater3D(void) = default;

Conserved3D SimpleAMRExtensiveUpdater3D::ConvertPrimitveToExtensive3D(const ComputationalCell3D& cell, const EquationOfState& eos,
	double volume, Slope3D const& slope, Vector3D const& CMold, Vector3D const& CMnew) const
{
	Conserved3D res;
	Vector3D diff(CMnew);
	diff -= CMold;
	
	ComputationalCell3D cell_temp(cell);
	ComputationalCellAddMult(cell_temp, slope.xderivative, diff.x);
	ComputationalCellAddMult(cell_temp, slope.yderivative, diff.y);
	ComputationalCellAddMult(cell_temp, slope.zderivative, diff.z);
	const double mass = volume * cell_temp.density;
	res.mass = mass;
	res.momentum = mass * cell.velocity + volume * cell.density * (cell_temp.velocity - cell.velocity);
	res.internal_energy = cell_temp.internal_energy * mass;
	res.energy = res.internal_energy + 0.5 * mass * ScalarProd(cell.velocity, cell.velocity) + volume * cell.density * ScalarProd(cell.velocity, cell_temp.velocity - cell.velocity);
	res.Erad = mass * cell_temp.Erad;
	res.Erad_dt = cell.Erad_dt * mass;
	res.Erad_dt_dt = cell.Erad_dt_dt * mass;
	size_t N = cell_temp.tracers.size();
	//res.tracers.resize(N);
	for (size_t i = 0; i < N; ++i)
		res.tracers[i] = cell_temp.tracers[i] * mass;
	for(size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
		res.Eg[g] = cell_temp.Eg[g] * mass;
	return res;
}

Conserved3D SimpleAMRExtensiveUpdaterSR3D::ConvertPrimitveToExtensive3D(const ComputationalCell3D& cell, const EquationOfState& eos,
	double volume, Slope3D const& slope, Vector3D const& CMold, Vector3D const& CMnew) const
{
	Conserved3D res;
	Vector3D diff(CMnew);
	diff -= CMold;
	ComputationalCell3D cell_temp(cell);
	ComputationalCellAddMult(cell_temp, slope.xderivative, diff.x);
	ComputationalCellAddMult(cell_temp, slope.yderivative, diff.y);
	ComputationalCellAddMult(cell_temp, slope.zderivative, diff.z);
	cell_temp.internal_energy = eos.dp2e(cell_temp.density, cell_temp.pressure, cell_temp.tracers, ComputationalCell3D::tracerNames);
	double gamma = 1.0 / std::sqrt(1 - ScalarProd(cell_temp.velocity, cell_temp.velocity));
	const double mass = volume * cell_temp.density*gamma;
	res.mass = mass;
	size_t N = cell_temp.tracers.size();
	//res.tracers.resize(N);
	for (size_t i = 0; i < N; ++i)
		res.tracers[i] = cell_temp.tracers[i] * mass;
	double enthalpy = cell_temp.internal_energy;
	if (fastabs(cell_temp.velocity) < 1e-5)
		res.energy = (gamma*enthalpy + 0.5*ScalarProd(cell_temp.velocity, cell_temp.velocity))* mass - cell_temp.pressure*volume;
	else
		res.energy = (gamma*enthalpy + (gamma - 1))* mass - cell_temp.pressure*volume;
	res.momentum = mass * cell_temp.velocity *gamma*(enthalpy + 1);
	return res;
}

SimpleAMRCellUpdater3D::SimpleAMRCellUpdater3D(const vector<string>& toskip) :toskip_(toskip) {}

ComputationalCell3D SimpleAMRCellUpdater3D::ConvertExtensiveToPrimitve3D(Conserved3D& extensive, const EquationOfState& eos,
	double volume, ComputationalCell3D const& old_cell) const
{
	for (size_t i = 0; i < toskip_.size(); ++i)
	{
	  if (*safe_retrieve(old_cell.stickers.begin(), ComputationalCell3D::stickerNames.begin(), ComputationalCell3D::stickerNames.end(), toskip_[i]))
			return old_cell;
	}

	ComputationalCell3D res;
	const double vol_inv = 1.0 / volume;
	res.density = extensive.mass*vol_inv;
	res.velocity = extensive.momentum / extensive.mass;
	res.ID  = old_cell.ID;
	size_t N = extensive.tracers.size();
	for (size_t i = 0; i < N; ++i)
		res.tracers[i] = extensive.tracers[i] / extensive.mass;
	res.stickers = old_cell.stickers;
	auto entropy_it = binary_find(ComputationalCell3D::tracerNames.begin(), ComputationalCell3D::tracerNames.end(), "Entropy");
	try
	{
		if(entropy_it != ComputationalCell3D::tracerNames.end())
		{
			size_t const entropy_index = static_cast<size_t>(entropy_it - ComputationalCell3D::tracerNames.begin());
			double new_energy = std::max(extensive.internal_energy / extensive.mass, eos.dp2e(res.density, eos.sd2p(res.tracers[entropy_index], res.density)));
			res.internal_energy = new_energy;
			extensive.internal_energy = new_energy * extensive.mass;
			extensive.energy = extensive.internal_energy + 0.5 * ScalarProd(res.velocity, res.velocity) * extensive.mass;
			res.pressure = eos.de2p(res.density, res.internal_energy);
			res.tracers[entropy_index] = eos.dp2s(res.density, res.pressure, res.tracers, ComputationalCell3D::tracerNames);
			extensive.tracers[entropy_index] = res.tracers[entropy_index] * extensive.mass;
		}
		else
		{
			extensive.internal_energy = extensive.energy - 0.5 * ScalarProd(extensive.momentum, extensive.momentum) / extensive.mass;
			res.internal_energy = extensive.internal_energy / extensive.mass;
			res.pressure = eos.de2p(res.density, res.internal_energy);
		}
	}
	catch (UniversalError &eo)
	{
		eo.addEntry("Density", res.density);
		eo.addEntry("Vx", res.velocity.x);
		eo.addEntry("Vy", res.velocity.y);
		eo.addEntry("Vz", res.velocity.z);
		eo.addEntry("ID", static_cast<double>(res.ID));
		eo.addEntry("internal energy", extensive.internal_energy / extensive.mass);
		eo.addEntry("Volume", 1.0 / vol_inv);
		throw;
	}
	res.Erad = extensive.Erad / extensive.mass;
	res.temperature = eos.de2T(res.density, res.internal_energy);
	for(size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
		res.Eg[g] = extensive.Eg[g] / extensive.mass;
	res.Erad_dt = extensive.Erad_dt / extensive.mass;
	res.Erad_dt_dt = extensive.Erad_dt_dt / extensive.mass;
	return res;
}

SimpleAMRCellUpdaterSR3D::SimpleAMRCellUpdaterSR3D(double G, const vector<string>& toskip) : G_(G), toskip_(toskip) {}

ComputationalCell3D SimpleAMRCellUpdaterSR3D::ConvertExtensiveToPrimitve3D(Conserved3D& extensive, const EquationOfState& /*eos*/,
	double volume, ComputationalCell3D const& old_cell) const
{
	for (size_t i = 0; i < toskip_.size(); ++i)
	  if (*safe_retrieve(old_cell.stickers.begin(), ComputationalCell3D::stickerNames.begin(), ComputationalCell3D::stickerNames.end(), toskip_[i]))
			return old_cell;
		//if (safe_retrieve(old_cell.stickers, tracerstickernames.sticker_names, toskip_[i]))
			//return old_cell;

	double v = 0; // TODO: GetVelocity(extensive, G_) — undefined, needs implementation
	volume = 1.0 / volume;
	ComputationalCell3D res;
	if (res.density < 0)
		throw UniversalError("Negative density in SimpleAMRCellUpdaterSR");
	res.velocity = (fastabs(extensive.momentum)*1e8 < extensive.mass) ? extensive.momentum / extensive.mass : v * extensive.momentum / abs(extensive.momentum);
	double gamma_1 = std::sqrt(1 - ScalarProd(res.velocity, res.velocity));
	res.density = extensive.mass *gamma_1*volume;
	res.stickers = old_cell.stickers;
	//	size_t N = extensive.tracers.size();
//	res.tracers.resize(N);
	for (size_t i = 0; i < extensive.tracers.size(); ++i)
		res.tracers[i] = extensive.tracers[i] / extensive.mass;
	if (fastabs(res.velocity) < 1e-5)
		res.pressure = (G_ - 1)*((extensive.energy - ScalarProd(extensive.momentum, res.velocity))*volume
			+ (0.5*ScalarProd(res.velocity, res.velocity))*res.density);
	else
		res.pressure = (G_ - 1)*(extensive.energy*volume - ScalarProd(extensive.momentum, res.velocity)*volume
			+ (1.0 / gamma_1 - 1)*res.density);
	return res;
}

SimpleAMRExtensiveUpdater3D::SimpleAMRExtensiveUpdater3D(void) {}

CellsToRemove3D::~CellsToRemove3D(void) {}

CellsToRefine3D::~CellsToRefine3D(void) {}

AMR3D::AMR3D(EquationOfState const& eos, 
	     CellsToRefine3D const& refine,
	     CellsToRemove3D const& remove,
	     SpatialReconstruction3D &interp,
	     AMRCellUpdater3D* cu,
	     AMRExtensiveUpdater3D* eu,
	     bool distribute_clips,
	     bool absolute_refine_positions):
  eos_(eos), 
  refine_(refine), 
  remove_(remove),
  scu_(SimpleAMRCellUpdater3D()),
  seu_(SimpleAMRExtensiveUpdater3D()), 
  interp_(interp), 
  cu_(cu), 
  eu_(eu),
  distribute_clips_(distribute_clips),
  absolute_refine_positions_(absolute_refine_positions),
  removal_partition_limit_(removal_partition_correction_limit)
{
	ReleaseAMRLivenessToken(this);
	if (!cu)
		cu_ = &scu_;
	if (!eu)
		eu_ = &seu_;
}


void AMR3D::operator() (Simulation &sim)
{
	if(GetTimeIntegrationMode(sim) == TimeIntegrationMode::Individual)
	{
		IndividualStep::IndividualAMRCallback immediate_cb =
			[this, &sim](IndividualStepContext const& context)
			{
				return this->ApplyIndividual(sim, context);
			};
		if(!ApplySynchronizedIndividualAMR(sim, immediate_cb))
		{
			last_change_set_ = IndividualAMRChangeSet();
			std::shared_ptr<std::atomic<bool> > alive_token =
				AcquireAMRLivenessToken(this);
			IndividualStep::IndividualAMRCallback deferred_cb =
				[this, &sim, alive_token = std::move(alive_token)](
					IndividualStepContext const& context)
				{
					int alive = alive_token->load(std::memory_order_acquire) ? 1 : 0;
#ifdef RICH_MPI
					MPI_Allreduce(MPI_IN_PLACE, &alive, 1, MPI_INT, MPI_MIN,
						MPI_COMM_WORLD);
#endif
					if(alive == 0)
						return IndividualAMRChangeSet();
					return this->ApplyIndividual(sim, context);
				};
			RequestIndividualAMR(sim, std::move(deferred_cb));
		}
		return;
	}
	std::uint64_t const local_cells_before = static_cast<std::uint64_t>(
		sim.getTessellation().GetPointNo());
	last_change_set_ = Apply(sim, nullptr, nullptr);
	ReportRuntimeAMREvent(
		"global", sim.GetCycle(), sim.GetTime(), local_cells_before,
		static_cast<std::uint64_t>(last_change_set_.child_parent_ids.size()),
		static_cast<std::uint64_t>(last_change_set_.removed_cell_ids.size()),
		static_cast<std::uint64_t>(sim.getTessellation().GetPointNo()));
}

IndividualAMRChangeSet AMR3D::ApplyIndividual(
    Simulation &sim,
    IndividualStepContext const& context)
{
    // The AMR mesh is built from the committed generators; gravity_source_points
    // are cell centroids (building from centroids would relax slow generators
    // without fluxes).  The simulation leaves context.generator_points empty
    // lazily and ApplyIndividual rebuilds them only when an AMR pass actually
    // runs; callers that supply committed generators directly are also accepted.
    std::vector<Vector3D> LazyPoints;
    std::vector<Vector3D> const* Generators = &context.generator_points;
    int Flags[2] = {context.generator_points.size() < sim.getCells().size() ? 1 : 0,
        context.generator_points.empty() ? 0 : 1};
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, Flags, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
    if(Flags[1] == 0) {
        IndividualStep const* const individual = FindIndividualStep(sim);
        if(individual == nullptr)
            throw UniversalError("AMR3D::ApplyIndividual: the simulation has no IndividualStep");
        LazyPoints = individual->CommittedGeneratorPoints();
        Generators = &LazyPoints;
    }
    else if(Flags[0] != 0)
        throw UniversalError("AMR3D::ApplyIndividual: the context carries no committed generator positions");
    IndividualAMRChangeSet result = Apply(sim, &context.active_indices, Generators);
    // The stored copy leaves out the captured adjacency (one record per owned cell).
    vector<IndividualAMRChangeSet::AdjacencyEntry> adjacency;
    adjacency.swap(result.adjacency);
    last_change_set_ = result;
    result.adjacency.swap(adjacency);
    return result;
}

IndividualAMRChangeSet AMR3D::Apply(
	Simulation &sim,
	vector<size_t> const* active_indices,
	vector<Vector3D> const* canonical_points)
{
	using AmrClock = std::chrono::steady_clock;
	auto amrElapsed = [](AmrClock::time_point const& t0) -> double {
		return std::chrono::duration<double>(AmrClock::now() - t0).count();
	};
	AmrClock::time_point const t_amr_start = AmrClock::now();
	AmrClock::time_point t_stage = t_amr_start;
	double stage_sec[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}; // pre, select, k2, slopes, snapshot, build, refine, remove, update
	int rank = 0;
#ifdef RICH_MPI
	int ws = 0;
	MPI_Comm_size(MPI_COMM_WORLD, &ws);
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
	Tessellation3D &tess = sim.getTessellation();
	MeshBuildTiming mesh_build_timing;
	std::vector<ComputationalCell3D> &cells = sim.getCells();
	std::vector<Conserved3D> &extensives = sim.getExtensives();
	EquationOfState const& eos = eos_;
	double time = sim.GetTime();
	vector<unsigned char> active_mask;
	if(active_indices != nullptr)
	{
		active_mask.assign(cells.size(), 0);
		for(size_t index : *active_indices)
		{
			if(index >= cells.size())
				throw UniversalError("AMR3D::ApplyIndividual: active index is out of range");
			active_mask[index] = 1;
		}

		bool identity_mesh = tess.GetPointNo() == cells.size();
		auto const& current_map = tess.GetIndicesInAllPoints();
		for(size_t i = 0; identity_mesh && i < cells.size(); ++i)
		{
			auto const mapped = current_map.find(i);
			identity_mesh = mapped != current_map.end() && mapped->second == i;
		}
#ifdef RICH_MPI
		// The build below is collective, so every rank must take the same
		// branch: a rank whose partial target covered all its owned cells has
		// an identity mesh while the others do not.
		int identity_flag = identity_mesh ? 1 : 0;
		MPI_Allreduce(MPI_IN_PLACE, &identity_flag, 1, MPI_INT, MPI_LAND,
			MPI_COMM_WORLD);
		identity_mesh = identity_flag != 0;
#endif
		if(!identity_mesh)
		{
			vector<Vector3D> all_points;
			if(canonical_points != nullptr &&
			   canonical_points->size() >= cells.size())
				all_points.assign(canonical_points->begin(),
				                  canonical_points->begin() + cells.size());
			else
				all_points = tess.getAllPoints();
			if(all_points.size() < cells.size())
				throw UniversalError("AMR3D::ApplyIndividual: partial mesh lost canonical generators");
			all_points.resize(cells.size());
			{
				MeshBuildTimer mesh_build_timer(mesh_build_timing);
				++mesh_build_timing.full_builds;
		#ifdef RICH_MPI
				tess.BuildParallel(all_points, true /* no rebalance */, true /* no exchange */);
		#else
				tess.Build(all_points);
		#endif
			}
		}
	#ifdef RICH_MPI
		// The mesh above is canonical and full.  Use the normal full-mesh ghost
		// exchange here: partial-build duplicate maps can be empty on ranks with
		// no active targets, while AMR still needs their current primitive data.
		MPI_exchange_data(tess, cells, true);
		active_mask.resize(cells.size(), 0);
	#endif
	}
	stage_sec[0] = amrElapsed(t_stage);
	t_stage = AmrClock::now();
	// Get remove list
	std::pair<vector<size_t>, vector<double> > ToRemove = remove_.ToRemove(tess, cells, time);
	if(active_indices != nullptr)
	{
		vector<size_t> filtered_cells;
		vector<double> filtered_merit;
		filtered_cells.reserve(ToRemove.first.size());
		filtered_merit.reserve(ToRemove.second.size());
		if(ToRemove.first.size() != ToRemove.second.size())
			throw UniversalError("AMR removal candidates and merits have different sizes");
		for(size_t i = 0; i < ToRemove.first.size(); ++i)
		{
			size_t const index = ToRemove.first[i];
			if(index >= active_mask.size())
				throw UniversalError("AMR removal candidate is out of range");
			if(active_mask[index] != 0)
			{
				filtered_cells.push_back(index);
				filtered_merit.push_back(ToRemove.second[i]);
			}
		}
		ToRemove.first.swap(filtered_cells);
		ToRemove.second.swap(filtered_merit);
	}
	// sort
	vector<size_t> indeces = sort_index(ToRemove.first);
	ToRemove.second = VectorValues(ToRemove.second, indeces);
	ToRemove.first = VectorValues(ToRemove.first, indeces);
	// Form an MPI-consistent independent anchor set, allow one neighboring
	// partner per anchor, then conservatively enforce V_new <= 3 V_old for
	// every possible surviving target in the old two-hop graph.
	// The limiter retains the accepted sources' two-hop topology. Reuse it for
	// refinement conflicts and conservative remapping instead of discovering
	// the same MPI neighborhoods two more times.
	PointsToNeighborsMap removal_targets;
	ToRemove = SelectRemovals(ToRemove, tess, cells, removal_targets);
	// Get points to refine
	std::pair<vector<size_t>, std::vector<Vector3D> > ToRefine = refine_.ToRefine(tess, cells, time);
	if(active_indices != nullptr)
	{
		vector<size_t> filtered_cells;
		vector<Vector3D> filtered_directions;
		filtered_cells.reserve(ToRefine.first.size());
		if(!ToRefine.second.empty())
		{
			if(ToRefine.second.size() != ToRefine.first.size())
				throw UniversalError("AMR refinement candidates and directions have different sizes");
			filtered_directions.reserve(ToRefine.second.size());
		}
		for(size_t i = 0; i < ToRefine.first.size(); ++i)
		{
			size_t const index = ToRefine.first[i];
			if(index >= active_mask.size())
				throw UniversalError("AMR refinement candidate is out of range");
			if(active_mask[index] != 0)
			{
				filtered_cells.push_back(index);
				if(!ToRefine.second.empty())
					filtered_directions.push_back(ToRefine.second[i]);
			}
		}
		ToRefine.first.swap(filtered_cells);
		ToRefine.second.swap(filtered_directions);
	}
	sort_index(ToRefine.first, indeces);
	sort(ToRefine.first.begin(), ToRefine.first.end());
	if (!ToRefine.second.empty())
		ToRefine.second = VectorValues(ToRefine.second, indeces);
	// remove neighboring refine/remove
	RemoveRefineNeighborRemove(tess, ToRemove.first, removal_targets,
		ToRefine.first, ToRefine.second);
	IndividualAMRChangeSet changes;
	changes.removed_cell_ids.reserve(ToRemove.first.size());
	for(size_t index : ToRemove.first)
		changes.removed_cell_ids.push_back(cells.at(index).ID);

	// Do we need to rebuild tess ?
	int nAMR[2];
	nAMR[0] = static_cast<int>(ToRemove.first.size());
	nAMR[1] = static_cast<int>(ToRefine.first.size());
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, nAMR, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
	if ((nAMR[0] + nAMR[1]) == 0)
	{
	#ifdef RICH_MPI
		if(active_indices != nullptr)
		{
			cells.resize(tess.GetPointNo());
			extensives.resize(tess.GetPointNo());
		}
	#endif
		changes.mesh_build_timing = mesh_build_timing;
		return changes;
	}
	if(rank == 0)
		std::cout<<"Removing "<<nAMR[0]<<" cells and refining "<<nAMR[1]<<" cells."<<std::endl;

	size_t Norg = tess.GetPointNo();
	// Get new points from refine first because GetNewPoints removes any
	// out-of-domain split candidates from ToRefine.first, which must happen
	// before recording refined_parent_ids, boundary_refine_indices, k2
	// neighborhoods, or subset slopes.
	std::vector<Vector3D> new_points = GetNewPoints(tess, ToRefine, absolute_refine_positions_);
	vector<size_t> refined_parent_ids;
	refined_parent_ids.reserve(ToRefine.first.size());
	for(size_t index : ToRefine.first)
		refined_parent_ids.push_back(cells.at(index).ID);
	stage_sec[1] = amrElapsed(t_stage);
	t_stage = AmrClock::now();
#ifdef RICH_MPI
	// Discover 2-hop MPI refinement neighborhoods on the pre-AMR tessellation
	// before BuildParallel so we both avoid tess.clone() and know every local
	// cell whose slope a remote rank's refinement remap may read.
	std::vector<size_t> boundary_refine_indices;
	{
		std::vector<size_t> temp_neigh, neigh_neigh;
		for (size_t i = 0; i < ToRefine.first.size(); ++i)
		{
			tess.GetNeighbors(ToRefine.first[i], temp_neigh);
			bool has_ghost_k2 = false;
			for (size_t j = 0; j < temp_neigh.size(); ++j)
			{
				if (temp_neigh[j] >= Norg && !tess.IsPointOutsideBox(temp_neigh[j]))
				{
					has_ghost_k2 = true;
					break;
				}
				if (temp_neigh[j] < Norg)
				{
					tess.GetNeighbors(temp_neigh[j], neigh_neigh);
					for (size_t k = 0; k < neigh_neigh.size(); ++k)
					{
						if (neigh_neigh[k] >= Norg && !tess.IsPointOutsideBox(neigh_neigh[k]))
						{
							has_ghost_k2 = true;
							break;
						}
					}
					if (has_ghost_k2)
						break;
				}
			}
			if (has_ghost_k2)
				boundary_refine_indices.push_back(i);
		}
	}
	std::vector<size_t> boundary_refine_cells;
	boundary_refine_cells.reserve(boundary_refine_indices.size());
	for (size_t idx : boundary_refine_indices)
		boundary_refine_cells.push_back(ToRefine.first[idx]);
	PointsToNeighborsMap refine_k2_neighbors =
		GetTwoHopNeighborsFast(tess, boundary_refine_cells, MPI_COMM_WORLD);
#endif

	// Build 2-hop AMR stencil mask for SubsetSlopeTessellation and collect
	// frontiers to build the 3-hop snap_mask for OldGeometrySnapshot:
	//   1 = ToRemove (0-hop)
	//   2 = ToRefine (0/1/2-hop) U remote/boomerang refine k2 targets (0/1-hop)
	//   3 = (snap_mask only) 3-hop of ToRefine (+ 2-hop of k2 targets if !distribute_clips_)
	std::vector<unsigned char> stencil_mask(Norg, 0);
	std::vector<size_t> ring2_frontier;
#ifdef RICH_MPI
	std::vector<size_t> k2_ring1_frontier;
#endif
	{
		for (size_t s : ToRemove.first)
			if (s < Norg)
				stencil_mask[s] = 1;
		std::vector<size_t> refine_ring1;
		std::vector<size_t> temp_neigh;
		for (size_t r : ToRefine.first)
		{
			if (r < Norg)
				stencil_mask[r] = 2;
			tess.GetNeighbors(r, temp_neigh);
			for (size_t nb : temp_neigh)
			{
				if (nb < Norg && stencil_mask[nb] != 2)
				{
					stencil_mask[nb] = 2;
					refine_ring1.push_back(nb);
				}
			}
		}
		for (size_t r1 : refine_ring1)
		{
			tess.GetNeighbors(r1, temp_neigh);
			for (size_t nb : temp_neigh)
			{
				if (nb < Norg && stencil_mask[nb] != 2)
				{
					stencil_mask[nb] = 2;
					ring2_frontier.push_back(nb);
				}
			}
		}
#ifdef RICH_MPI
		std::vector<std::vector<size_t> > send_k2_targets(static_cast<size_t>(ws));
		for (auto const& kv : refine_k2_neighbors)
		{
			for (RemotePoint const& rp : kv.second)
			{
				if (rp.rank != rank)
					send_k2_targets[static_cast<size_t>(rp.rank)].push_back(rp.indexOnRank);
				else if (rp.indexOnRank < Norg)
				{
					stencil_mask[rp.indexOnRank] = 2;
					tess.GetNeighbors(rp.indexOnRank, temp_neigh);
					for (size_t nb : temp_neigh)
					{
						if (nb < Norg && stencil_mask[nb] != 2)
						{
							stencil_mask[nb] = 2;
							if (!distribute_clips_)
								k2_ring1_frontier.push_back(nb);
						}
					}
				}
			}
		}
		for (auto& vec : send_k2_targets)
		{
			std::sort(vec.begin(), vec.end());
			vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
		}
		std::vector<std::pair<rank_t, std::vector<size_t> > > recv_k2_targets =
			MPI_Exchange_sparse_by_rank(send_k2_targets, MPI_COMM_WORLD);
		for (auto const& kv : recv_k2_targets)
		{
			for (size_t c : kv.second)
			{
				if (c >= Norg)
					continue;
				stencil_mask[c] = 2;
				tess.GetNeighbors(c, temp_neigh);
				for (size_t nb : temp_neigh)
				{
					if (nb < Norg && stencil_mask[nb] != 2)
					{
						stencil_mask[nb] = 2;
						if (!distribute_clips_)
							k2_ring1_frontier.push_back(nb);
					}
				}
			}
		}
#endif
	}
	stage_sec[2] = amrElapsed(t_stage);
	t_stage = AmrClock::now();

	// Expand snap_mask by one extra hop from ring2_frontier (and k2_ring1_frontier
	// when !distribute_clips_) so BOTH SubsetSlopeTessellation and OldGeometrySnapshot
	// share the exact same 3-hop mask and 3-hop cells never silently get zero slopes.
	std::vector<unsigned char> snap_mask;
	if (!absolute_refine_positions_)
	{
		snap_mask = stencil_mask;
		std::vector<size_t> temp_neigh;
		for (size_t r2 : ring2_frontier)
		{
			tess.GetNeighbors(r2, temp_neigh);
			for (size_t nb : temp_neigh)
				if (nb < Norg && snap_mask[nb] == 0)
					snap_mask[nb] = 3;
		}
#ifdef RICH_MPI
		if (!distribute_clips_)
		{
			for (size_t k1 : k2_ring1_frontier)
			{
				tess.GetNeighbors(k1, temp_neigh);
				for (size_t nb : temp_neigh)
					if (nb < Norg && snap_mask[nb] == 0)
						snap_mask[nb] = 3;
			}
		}
#endif
	}

	// Build slopes only on the AMR-affected 3-hop stencil (snap_mask != 0)
	// when exact LinearGauss3D with a built-in safe Ghost3D and no limiter
	// face skip is in use on a non-periodic mesh without absolute refine
	// positions; fall back to full BuildSlopes otherwise.
	auto const isBuiltInSafeGhost = [](Ghost3D const& ghost) -> bool
	{
		std::type_info const& ti = typeid(ghost);
		return ti == typeid(RigidWallGenerator3D) ||
		       ti == typeid(FreeFlowGenerator3D) ||
		       ti == typeid(ConstantPrimitiveGenerator3D);
	};
	LinearGauss3D const* const linear_gauss =
		(typeid(interp_) == typeid(LinearGauss3D))
			? static_cast<LinearGauss3D const*>(&interp_)
			: nullptr;
	std::vector<size_t> cell_to_sub_slope;
	bool use_subset_slopes =
		!tess.HasPeriodic() &&
		!absolute_refine_positions_ &&
		linear_gauss != nullptr &&
		!linear_gauss->HasLimiterFaceSkip() &&
		isBuiltInSafeGhost(linear_gauss->GetGhost());
	if (use_subset_slopes)
	{
		std::vector<size_t> needed_cells;
		needed_cells.reserve(ToRemove.first.size() + ToRefine.first.size() * 24 + 16);
		cell_to_sub_slope.assign(Norg, std::numeric_limits<size_t>::max());
		for (size_t c = 0; c < Norg; ++c)
		{
			if (snap_mask[c] != 0)
			{
				cell_to_sub_slope[c] = needed_cells.size();
				needed_cells.push_back(c);
			}
		}
		std::vector<ComputationalCell3D> sub_cells;
		SubsetSlopeTessellation sub_tess(tess, needed_cells, cells, sub_cells);
		interp_.BuildSlopes(sub_tess, sub_cells, time);
	}
	else
	{
		interp_.BuildSlopes(tess, cells, time);
	}
	SlopeLookup slopes(interp_.GetSlopes(),
		use_subset_slopes ? &cell_to_sub_slope : nullptr);
	stage_sec[3] = amrElapsed(t_stage);
	t_stage = AmrClock::now();

	std::vector<double> old_volumes;
	if (active_indices != nullptr)
	{
		old_volumes.resize(Norg);
		for (size_t i = 0; i < Norg; ++i)
			old_volumes[i] = tess.GetVolume(i);
	}
	std::vector<unsigned char> dirty_extensive(Norg, 0);

	// Capture compact 3-hop stencil-only pre-AMR cell geometry instead of
	// tess.clone() (~1.5 GB and keeping DistributedOctTree shared_ptr refcount > 1).
	// If any refine flood-fill reaches a 4+-hop owned cell missing from the
	// partial snapshot, detect it collectively, roll back touched extensives
	// bit-exactly, rebuild a full snapshot (and full slopes if subset-built),
	// and retry so conservation is always 100% exact on stretched meshes.
	{
		OldGeometrySnapshot old_geom(tess,
			absolute_refine_positions_ ? nullptr : &snap_mask);
		int any_partial = old_geom.IsPartial() ? 1 : 0;
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, &any_partial, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
		// Build new tess
		vector<Vector3D> new_mesh = tess.getMeshPoints();
		new_mesh.resize(Norg);
		vector<Vector3D> old_owned_points;
		if (any_partial != 0)
			old_owned_points = new_mesh;
		RemoveVector(new_mesh, ToRemove.first);
		new_mesh.insert(new_mesh.end(), new_points.begin(), new_points.end());
#ifdef RICH_MPI
		std::vector<size_t> mask(Norg);
		std::iota(mask.begin(), mask.end(), 0);
		RemoveVector(mask, ToRemove.first);
		mask.insert(mask.end(), ToRefine.first.begin(), ToRefine.first.end());
		tess.PreparePoints(new_mesh, mask);
		stage_sec[4] = amrElapsed(t_stage);
		t_stage = AmrClock::now();
		{
			MeshBuildTimer mesh_build_timer(mesh_build_timing);
			++mesh_build_timing.full_builds;
			tess.BuildParallel(new_mesh, true /* no rebalance */, true /* no exchange */);
		}
#else // RICH_MPI
		stage_sec[4] = amrElapsed(t_stage);
		t_stage = AmrClock::now();
		{
			MeshBuildTimer mesh_build_timer(mesh_build_timing);
			++mesh_build_timing.full_builds;
			tess.Build(new_mesh);
		}
#endif
		stage_sec[5] = amrElapsed(t_stage);
		t_stage = AmrClock::now();
		// Fix extensives for refine
		extensives.resize(old_geom.GetPointNo() + ToRefine.first.size());
		bool missing_old_cell = false;
		std::vector<std::pair<size_t, Conserved3D> > undo_saved;
		auto *undo_ptr = (any_partial != 0) ? &undo_saved : nullptr;
#ifdef RICH_MPI
		if (distribute_clips_)
		{
			DistributedLocalRefine(old_geom, tess, ToRefine.first, cells, eos, *eu_, extensives, slopes, dirty_extensive, missing_old_cell, undo_ptr);
			DistributedMPIRefine(old_geom, tess, ToRefine.first, boundary_refine_indices,
				refine_k2_neighbors, *eu_, eos, cells, extensives, slopes, dirty_extensive, missing_old_cell, undo_ptr);
		}
		else
		{
			LocalRefine(old_geom, tess, ToRefine.first, cells, eos, *eu_, extensives, slopes, dirty_extensive, missing_old_cell, undo_ptr);
			MPIRefine(old_geom, tess, ToRefine.first, boundary_refine_indices,
				refine_k2_neighbors, *eu_, eos, cells, extensives, slopes, dirty_extensive, missing_old_cell, undo_ptr);
		}
#else
		LocalRefine(old_geom, tess, ToRefine.first, cells, eos, *eu_, extensives, slopes, dirty_extensive, missing_old_cell, undo_ptr);
#endif
		int retry_full_snapshot = missing_old_cell ? 1 : 0;
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, &retry_full_snapshot, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
		if (retry_full_snapshot != 0)
		{
			for (auto const& saved : undo_saved)
				extensives[saved.first] = saved.second;
			extensives.resize(Norg);
			dirty_extensive.assign(Norg, 0);
			{
				MeshBuildTimer mesh_build_timer(mesh_build_timing);
				++mesh_build_timing.full_builds;
#ifdef RICH_MPI
				tess.BuildParallel(old_owned_points, true /* no rebalance */, true /* no exchange */);
#else
				tess.Build(old_owned_points);
#endif
			}
			if (use_subset_slopes)
			{
#ifdef RICH_MPI
				cells.resize(Norg);
				MPI_exchange_data(tess, cells, true);
#endif
				interp_.BuildSlopes(tess, cells, time);
				use_subset_slopes = false;
			}
			old_geom = OldGeometrySnapshot(tess, nullptr);
			{
				MeshBuildTimer mesh_build_timer(mesh_build_timing);
				++mesh_build_timing.full_builds;
#ifdef RICH_MPI
				tess.PreparePoints(new_mesh, mask);
				tess.BuildParallel(new_mesh, true /* no rebalance */, true /* no exchange */);
#else
				tess.Build(new_mesh);
#endif
			}
			slopes = SlopeLookup(interp_.GetSlopes(), nullptr);
			extensives.resize(old_geom.GetPointNo() + ToRefine.first.size());
			bool retry_missing = false;
#ifdef RICH_MPI
			if (distribute_clips_)
			{
				DistributedLocalRefine(old_geom, tess, ToRefine.first, cells, eos, *eu_, extensives, slopes, dirty_extensive, retry_missing, nullptr);
				DistributedMPIRefine(old_geom, tess, ToRefine.first, boundary_refine_indices,
					refine_k2_neighbors, *eu_, eos, cells, extensives, slopes, dirty_extensive, retry_missing, nullptr);
			}
			else
			{
				LocalRefine(old_geom, tess, ToRefine.first, cells, eos, *eu_, extensives, slopes, dirty_extensive, retry_missing, nullptr);
				MPIRefine(old_geom, tess, ToRefine.first, boundary_refine_indices,
					refine_k2_neighbors, *eu_, eos, cells, extensives, slopes, dirty_extensive, retry_missing, nullptr);
			}
#else
			LocalRefine(old_geom, tess, ToRefine.first, cells, eos, *eu_, extensives, slopes, dirty_extensive, retry_missing, nullptr);
#endif
			int retry_missing_global = retry_missing ? 1 : 0;
#ifdef RICH_MPI
			MPI_Allreduce(MPI_IN_PLACE, &retry_missing_global, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
			if (retry_missing_global != 0)
				throw UniversalError("AMR3D: missing owned cell in full pre-AMR geometry snapshot");
		}
		CheckRefineRemap(old_geom, tess, ToRefine.first, ToRemove.first, cells, extensives);
		stage_sec[6] = amrElapsed(t_stage);
		t_stage = AmrClock::now();
		// Remove from extensive the remove cells
		RemoveVector(extensives, ToRemove.first);
		RemoveVector(dirty_extensive, ToRemove.first);
		if (active_indices != nullptr)
			RemoveVector(old_volumes, ToRemove.first);
		// Add removed extensives to every geometrically overlapping survivor from
		// the saved two-hop target map. This supports adjacent removals while
		// retaining a single Voronoi rebuild.
#ifdef RICH_MPI
		MPIRemoveWithTargets(old_geom, tess, ToRemove.first, removal_targets,
			*eu_, cells, eos_, extensives, slopes, distribute_clips_, removal_partition_limit_, changes, dirty_extensive);
#else
		LocalRemoveWithTargets(old_geom, tess, ToRemove.first, removal_targets,
			*eu_, cells, eos_, extensives, slopes, removal_partition_limit_, changes, dirty_extensive);
#endif
		stage_sec[7] = amrElapsed(t_stage);
		t_stage = AmrClock::now();
	}
	// Recalc cells
	RemoveVector(cells, ToRemove.first);
	if(active_indices != nullptr)
	{
		active_mask.resize(Norg, 0);
		RemoveVector(active_mask, ToRemove.first);
	}
	size_t NorgNew = tess.GetPointNo();
	size_t const NSurvivors = Norg - ToRemove.first.size();
	cells.resize(NorgNew);
	std::vector<unsigned char> survivor_updated;
	if (active_indices != nullptr)
		survivor_updated.assign(NSurvivors, 0);
	bool const allow_eos_skip =
		typeid(*cu_) == typeid(SimpleAMRCellUpdater3D) ||
		typeid(*cu_) == typeid(SimpleAMRCellUpdaterSR3D);
	for (size_t i = 0; i < NSurvivors; ++i)
	{
		try
		{
			if (active_indices == nullptr)
			{
				cells[i] = cu_->ConvertExtensiveToPrimitve3D(extensives[i], eos,
					tess.GetVolume(i), cells[i]);
			}
			else if (active_mask[i] != 0)
			{
				double const old_vol = old_volumes[i];
				double const new_vol = tess.GetVolume(i);
				bool const vol_changed =
					!(old_vol > 0.0 && new_vol > 0.0 &&
					  std::isfinite(old_vol) && std::isfinite(new_vol) &&
					  std::abs(new_vol - old_vol) <= 1e-13 * old_vol);
				if (!allow_eos_skip || dirty_extensive[i] != 0 || vol_changed)
				{
					cells[i] = cu_->ConvertExtensiveToPrimitve3D(extensives[i], eos,
						new_vol, cells[i]);
					survivor_updated[i] = 1;
				}
			}
		}
		catch (UniversalError & eo)
		{
			eo.addEntry("First loop", static_cast<double>(i));
			eo.addEntry("Norg", static_cast<double>(Norg));
			eo.addEntry("CM x", tess.GetCellCM(i).x);
			eo.addEntry("CM y", tess.GetCellCM(i).y);
			eo.addEntry("CM z", tess.GetCellCM(i).z);
			eo.addEntry("New volume", tess.GetVolume(i));
			throw;
		}
	}

	// Get index for ID
	size_t Nrefine = ToRefine.first.size();
	size_t Nstart = sim.GetMaxID() + 1;
#ifdef RICH_MPI
	std::vector<size_t> nrecv(static_cast<size_t>(ws), 0);
	MPI_Allgather(&Nrefine, 1, MPI_UNSIGNED_LONG_LONG, &nrecv[0], 1, MPI_UNSIGNED_LONG_LONG, MPI_COMM_WORLD);
	for (size_t i = 0; i < static_cast<size_t>(rank); ++i)
		Nstart += nrecv[i];
#endif
	// Add new refined cells	
	for (size_t i = 0; i< ToRefine.first.size(); ++i)
	{
		size_t index_remove = static_cast<size_t>(std::lower_bound(ToRemove.first.begin(), ToRemove.first.end(),
			ToRefine.first[i]) - ToRemove.first.begin());
		try
		{
			cells[NSurvivors + i] = cu_->ConvertExtensiveToPrimitve3D(extensives[NSurvivors + i],
				eos, tess.GetVolume(NSurvivors + i),
				cells[ToRefine.first[i] - index_remove]);
			// Add new ID
			cells[NSurvivors + i].ID = Nstart + i;
			changes.child_parent_ids.push_back(
				std::make_pair(Nstart + i, refined_parent_ids.at(i)));
		}
		catch (UniversalError & eo)
		{
			eo.addEntry("Second loop", static_cast<double>(i));
			eo.addEntry("Norg", static_cast<double>(Norg));
			eo.addEntry("Nrefine", static_cast<double>(ToRefine.first.size()));
			throw;
		}
	}
	// Recalc entropy if needed
	size_t entropy_index = static_cast<size_t>(std::find(ComputationalCell3D::tracerNames.begin(), ComputationalCell3D::tracerNames.end(), std::string("Entropy")) - ComputationalCell3D::tracerNames.begin());
	if (entropy_index < ComputationalCell3D::tracerNames.size())
	{
		size_t Nentropy = cells.size();
		for (size_t i = 0; i < Nentropy; ++i)
		{
			if(active_indices != nullptr &&
			   i < NSurvivors &&
			   survivor_updated[i] == 0)
				continue;
		  cells[i].tracers[entropy_index] = eos.dp2s(cells[i].density, cells[i].pressure, cells[i].tracers, ComputationalCell3D::tracerNames);
			extensives[i].tracers[entropy_index] = cells[i].tracers[entropy_index] * extensives[i].mass;
		}
	}
	size_t & MaxID = sim.GetMaxID();
#ifdef RICH_MPI
	if(active_indices != nullptr)
	{
		// ITS trims ghost cells immediately after CaptureAMRAdjacency, so
		// exchange only 8-byte stable cell IDs instead of ~240 B primitives.
		std::vector<size_t> cell_ids(tess.GetPointNo());
		for (size_t i = 0; i < cell_ids.size(); ++i)
			cell_ids[i] = cells[i].ID;
		MPI_exchange_data(tess, cell_ids, true);
		CaptureAMRAdjacency(tess, cell_ids, NSurvivors + Nrefine, rank, changes);
		cells.resize(tess.GetPointNo());
		extensives.resize(tess.GetPointNo());
	}
	else
	{
		// Global AMR keeps ghost primitives populated on return.
		MPI_exchange_data(tess, cells, true);
	}
	sim.resetExchangeChains();
	// Update Max ID
	for (size_t i = 0; i < static_cast<size_t>(ws); ++i)
		MaxID += nrecv[i];
#else
	MaxID += Nrefine;
#endif
	stage_sec[8] = amrElapsed(t_stage);
	double total_sec = amrElapsed(t_amr_start);
	static bool const amr_stage_timing_enabled = []()
	{
		char const* const val = std::getenv("RICH_AMR_STAGE_TIMING");
		int local = (val != nullptr && val[0] != '\0' &&
		             std::strcmp(val, "0") != 0 &&
		             std::strcmp(val, "false") != 0 &&
		             std::strcmp(val, "off") != 0 &&
		             std::strcmp(val, "no") != 0) ? 1 : 0;
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, &local, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
		return local != 0;
	}();
	if (amr_stage_timing_enabled)
	{
#ifdef RICH_MPI
		double max_stage_sec[10] = {
			stage_sec[0], stage_sec[1], stage_sec[2], stage_sec[3], stage_sec[4],
			stage_sec[5], stage_sec[6], stage_sec[7], stage_sec[8], total_sec};
		double reduced_stage_sec[10] = {};
		MPI_Reduce(max_stage_sec, reduced_stage_sec, 10, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
		if (rank == 0)
		{
			std::cout << "AMR_STAGE_TIMING pre=" << reduced_stage_sec[0]
				<< " select=" << reduced_stage_sec[1]
				<< " k2=" << reduced_stage_sec[2]
				<< " slopes=" << reduced_stage_sec[3]
				<< " snapshot=" << reduced_stage_sec[4]
				<< " build=" << reduced_stage_sec[5]
				<< " refine=" << reduced_stage_sec[6]
				<< " remove=" << reduced_stage_sec[7]
				<< " update=" << reduced_stage_sec[8]
				<< " total=" << reduced_stage_sec[9] << std::endl;
		}
#else
		std::cout << "AMR_STAGE_TIMING pre=" << stage_sec[0]
			<< " select=" << stage_sec[1]
			<< " k2=" << stage_sec[2]
			<< " slopes=" << stage_sec[3]
			<< " snapshot=" << stage_sec[4]
			<< " build=" << stage_sec[5]
			<< " refine=" << stage_sec[6]
			<< " remove=" << stage_sec[7]
			<< " update=" << stage_sec[8]
			<< " total=" << total_sec << std::endl;
#endif
	}
	changes.mesh_build_timing = mesh_build_timing;
	return changes;
}

AMR3D::~AMR3D(void)
{
	ReleaseAMRLivenessToken(this);
}
