/*! \file MassTransferTracker.cpp
 *  \brief Implementation of MassTransferTracker: committed moving-face mass-transfer
 *         tracking, Genel et al. (2013) Monte Carlo mass-sampling tracers, transactional
 *         staging, sparse conservative matrix ledger with transposed back-propagation,
 *         AMR split/merge & density-floor hooks, and deterministic binary checkpoints.
 */

#include "MassTransferTracker.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

#ifdef RICH_MPI
#include "../../mpi/mpi_commands.hpp"
#endif

namespace
{

constexpr std::array<char, 8> kLocalCheckpointMagic = {'R', 'I', 'C', 'H', 'M', 'T', '0', '1'};
constexpr std::array<char, 8> kArchiveCheckpointMagic = {'R', 'I', 'C', 'H', 'M', 'A', '0', '1'};
constexpr std::uint32_t kCheckpointVersion = 1u;

inline std::uint64_t SplitMix64(std::uint64_t x) noexcept
{
	x += 0x9e3779b97f4a7c15ULL;
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
	x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
	return x ^ (x >> 31);
}

inline std::uint64_t Fnv1a64(std::uint8_t const* data, std::size_t len) noexcept
{
	std::uint64_t hash = 14695981039346656037ULL;
	for(std::size_t i = 0; i < len; ++i)
	{
		hash ^= static_cast<std::uint64_t>(data[i]);
		hash *= 1099511628211ULL;
	}
	return hash;
}

class BinaryWriter
{
public:
	std::vector<std::uint8_t> bytes;

	void writeRaw(void const* src, std::size_t n)
	{
		if(n == 0)
			return;
		std::size_t const old_size = bytes.size();
		bytes.resize(old_size + n);
		std::memcpy(bytes.data() + old_size, src, n);
	}

	template <typename T>
	void writePod(T const& val)
	{
		static_assert(std::is_trivially_copyable_v<T>, "BinaryWriter requires trivially copyable T");
		writeRaw(&val, sizeof(T));
	}

	void writeBool(bool v)
	{
		std::uint8_t const b = v ? 1u : 0u;
		writePod(b);
	}

	void writeVec3(Vector3D const& v)
	{
		writePod(v.x);
		writePod(v.y);
		writePod(v.z);
	}

	void writeTracer(MassTracer const& t)
	{
		writePod(t.tracer_id);
		writePod(t.parent_cell_id);
		writePod(t.host_cell_id);
		writePod(t.mass);
		writePod(t.fate_class);
		writePod(t.status);
		writePod(t.exit_boundary_tag);
		writePod(t.hop_count);
		writePod(t.exit_time);
		writeVec3(t.exit_position);
	}

	void writeTransferEntry(MassTransferEntry const& e)
	{
		writePod(e.donor_cell_id);
		writePod(e.receiver_cell_id);
		writePod(e.mass);
		std::int32_t const dr = static_cast<std::int32_t>(e.donor_owner_rank);
		std::int32_t const rr = static_cast<std::int32_t>(e.receiver_owner_rank);
		writePod(dr);
		writePod(rr);
		writePod(e.kind);
		writePod(e.boundary_tag);
		writeVec3(e.face_centroid);
	}
};

class BinaryReader
{
public:
	BinaryReader(std::uint8_t const* data, std::size_t len)
		: data_(data), len_(len), pos_(0) {}

	void readRaw(void* dst, std::size_t n)
	{
		if(n > len_ - pos_)
			throw std::runtime_error("MassTransferTracker checkpoint truncated");
		if(n > 0)
			std::memcpy(dst, data_ + pos_, n);
		pos_ += n;
	}

	template <typename T>
	T readPod()
	{
		static_assert(std::is_trivially_copyable_v<T>, "BinaryReader requires trivially copyable T");
		T val{};
		readRaw(&val, sizeof(T));
		return val;
	}

	bool readBool()
	{
		std::uint8_t const b = readPod<std::uint8_t>();
		return b != 0u;
	}

	Vector3D readVec3()
	{
		double const x = readPod<double>();
		double const y = readPod<double>();
		double const z = readPod<double>();
		return Vector3D(x, y, z);
	}

	MassTracer readTracer()
	{
		MassTracer t;
		t.tracer_id = readPod<std::uint64_t>();
		t.parent_cell_id = readPod<std::uint64_t>();
		t.host_cell_id = readPod<std::uint64_t>();
		t.mass = readPod<double>();
		t.fate_class = readPod<std::uint8_t>();
		t.status = readPod<std::uint8_t>();
		t.exit_boundary_tag = readPod<std::uint16_t>();
		t.hop_count = readPod<std::uint32_t>();
		t.exit_time = readPod<double>();
		t.exit_position = readVec3();
		return t;
	}

	MassTransferEntry readTransferEntry()
	{
		MassTransferEntry e;
		e.donor_cell_id = readPod<std::uint64_t>();
		e.receiver_cell_id = readPod<std::uint64_t>();
		e.mass = readPod<double>();
		e.donor_owner_rank = static_cast<int>(readPod<std::int32_t>());
		e.receiver_owner_rank = static_cast<int>(readPod<std::int32_t>());
		e.kind = readPod<std::uint8_t>();
		e.boundary_tag = readPod<std::uint16_t>();
		e.face_centroid = readVec3();
		return e;
	}

	std::size_t remaining() const noexcept { return len_ - pos_; }

private:
	std::uint8_t const* data_;
	std::size_t len_;
	std::size_t pos_;
};

struct CellCountPacket
{
	std::uint64_t cell_id = 0;
	std::uint64_t count = 0;

	std::size_t dump(Serializer* serializer) const
	{
		std::size_t bytes = 0;
		bytes += serializer->insert(cell_id);
		bytes += serializer->insert(count);
		return bytes;
	}

	std::size_t load(const Serializer* serializer, std::size_t byte_offset)
	{
		std::size_t bytes = 0;
		bytes += serializer->extract(cell_id, byte_offset + bytes);
		bytes += serializer->extract(count, byte_offset + bytes);
		return bytes;
	}
};

struct CellDoublePacket
{
	std::uint64_t cell_id = 0;
	double value = 0.0;

	std::size_t dump(Serializer* serializer) const
	{
		std::size_t bytes = 0;
		bytes += serializer->insert(cell_id);
		bytes += serializer->insert(value);
		return bytes;
	}

	std::size_t load(const Serializer* serializer, std::size_t byte_offset)
	{
		std::size_t bytes = 0;
		bytes += serializer->extract(cell_id, byte_offset + bytes);
		bytes += serializer->extract(value, byte_offset + bytes);
		return bytes;
	}
};

struct DeltaMassPacket
{
	std::uint64_t target_id = 0;
	std::uint64_t source_id = 0;
	double delta = 0.0;

	std::size_t dump(Serializer* serializer) const
	{
		std::size_t bytes = 0;
		bytes += serializer->insert(target_id);
		bytes += serializer->insert(source_id);
		bytes += serializer->insert(delta);
		return bytes;
	}

	std::size_t load(const Serializer* serializer, std::size_t byte_offset)
	{
		std::size_t bytes = 0;
		bytes += serializer->extract(target_id, byte_offset + bytes);
		bytes += serializer->extract(source_id, byte_offset + bytes);
		bytes += serializer->extract(delta, byte_offset + bytes);
		return bytes;
	}
};

#ifdef RICH_MPI
struct CellOwnerPacket
{
	std::uint64_t cell_id = 0;
	std::int32_t owner_rank = -1;

	std::size_t dump(Serializer* serializer) const
	{
		std::size_t bytes = 0;
		bytes += serializer->insert(cell_id);
		bytes += serializer->insert(owner_rank);
		return bytes;
	}

	std::size_t load(const Serializer* serializer, std::size_t byte_offset)
	{
		std::size_t bytes = 0;
		bytes += serializer->extract(cell_id, byte_offset + bytes);
		bytes += serializer->extract(owner_rank, byte_offset + bytes);
		return bytes;
	}
};
#endif

struct ParentAggPacket
{
	std::uint64_t parent_cell_id = 0;
	double tracer_mass = 0.0;
	double weighted_terminal = 0.0;
	std::uint64_t tracer_count = 0;

	std::size_t dump(Serializer* serializer) const
	{
		std::size_t bytes = 0;
		bytes += serializer->insert(parent_cell_id);
		bytes += serializer->insert(tracer_mass);
		bytes += serializer->insert(weighted_terminal);
		bytes += serializer->insert(tracer_count);
		return bytes;
	}

	std::size_t load(const Serializer* serializer, std::size_t byte_offset)
	{
		std::size_t bytes = 0;
		bytes += serializer->extract(parent_cell_id, byte_offset + bytes);
		bytes += serializer->extract(tracer_mass, byte_offset + bytes);
		bytes += serializer->extract(weighted_terminal, byte_offset + bytes);
		bytes += serializer->extract(tracer_count, byte_offset + bytes);
		return bytes;
	}
};

struct IdOnlyPacket
{
	std::uint64_t cell_id = 0;

	std::size_t dump(Serializer* serializer) const
	{
		return serializer->insert(cell_id);
	}

	std::size_t load(const Serializer* serializer, std::size_t byte_offset)
	{
		return serializer->extract(cell_id, byte_offset);
	}
};

void GetMpiRankAndSize(int& rank, int& size)
{
	rank = 0;
	size = 1;
#ifdef RICH_MPI
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif
}

template <typename T>
std::vector<T> AllgatherSerializedVector(std::vector<T> const& local_items)
{
#ifdef RICH_MPI
	int nprocs = 1;
	MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
	if(nprocs <= 1)
		return local_items;

	Serializer send_buf;
	std::size_t const send_bytes_sz = send_buf.insert_all(local_items);
	if(send_bytes_sz > static_cast<std::size_t>(std::numeric_limits<int>::max()))
		throw std::overflow_error("MassTransferTracker MPI allgather payload exceeds INT_MAX");
	int const send_bytes = static_cast<int>(send_bytes_sz);

	std::vector<int> recv_counts(static_cast<std::size_t>(nprocs), 0);
	MPI_Allgather(&send_bytes, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, MPI_COMM_WORLD);

	std::vector<int> displs(static_cast<std::size_t>(nprocs), 0);
	std::size_t total_bytes = 0;
	for(int r = 0; r < nprocs; ++r)
	{
		std::size_t const ur = static_cast<std::size_t>(r);
		displs[ur] = static_cast<int>(total_bytes);
		total_bytes += static_cast<std::size_t>(recv_counts[ur]);
		if(total_bytes > static_cast<std::size_t>(std::numeric_limits<int>::max()))
			throw std::overflow_error("MassTransferTracker MPI allgather total exceeds INT_MAX");
	}
	if(total_bytes == 0)
		return {};

	Serializer recv_buf;
	recv_buf.resize(total_bytes);
	char dummy_send = 0;
	char const* send_ptr = (send_bytes > 0) ? send_buf.getData() : &dummy_send;
	MPI_Allgatherv(
		send_ptr, send_bytes, MPI_BYTE,
		recv_buf.getData(), recv_counts.data(), displs.data(), MPI_BYTE,
		MPI_COMM_WORLD);

	std::vector<T> result;
	for(int r = 0; r < nprocs; ++r)
	{
		std::size_t const ur = static_cast<std::size_t>(r);
		if(recv_counts[ur] == 0)
			continue;
		std::vector<T> chunk;
		recv_buf.extract(chunk, static_cast<std::size_t>(displs[ur]), static_cast<std::size_t>(recv_counts[ur]));
		result.insert(result.end(), chunk.begin(), chunk.end());
	}
	return result;
#else
	return local_items;
#endif
}

std::unordered_map<std::uint64_t, double> MergeGlobalCellMap(
	std::unordered_map<std::uint64_t, double> const& local_map)
{
	std::vector<CellDoublePacket> local_packets;
	local_packets.reserve(local_map.size());
	for(auto const& kv : local_map)
		local_packets.push_back(CellDoublePacket{kv.first, kv.second});
	std::sort(local_packets.begin(), local_packets.end(),
		[](CellDoublePacket const& a, CellDoublePacket const& b)
		{
			return a.cell_id < b.cell_id;
		});

	std::vector<CellDoublePacket> all_packets = AllgatherSerializedVector(local_packets);
	std::unordered_map<std::uint64_t, double> merged;
	merged.reserve(all_packets.size());
	for(CellDoublePacket const& pkt : all_packets)
		merged[pkt.cell_id] = pkt.value;
	return merged;
}

bool TransferCanonicalLess(MassTransferEntry const& a, MassTransferEntry const& b) noexcept
{
	return std::tie(a.donor_cell_id, a.kind, a.receiver_cell_id, a.boundary_tag) <
		std::tie(b.donor_cell_id, b.kind, b.receiver_cell_id, b.boundary_tag);
}

bool TransferSameKey(MassTransferEntry const& a, MassTransferEntry const& b) noexcept
{
	return a.donor_cell_id == b.donor_cell_id &&
		a.kind == b.kind &&
		a.receiver_cell_id == b.receiver_cell_id &&
		a.boundary_tag == b.boundary_tag;
}

} // namespace

char const* MassFateClassName(MassFateClass fate_class) noexcept
{
	switch(fate_class)
	{
		case MassFateClass::Cap: return "fate_cap";
		case MassFateClass::Esc: return "fate_esc";
		case MassFateClass::Inj: return "fate_inj";
		case MassFateClass::Int: return "fate_int";
		case MassFateClass::Ret: return "fate_ret";
		case MassFateClass::Unk:
		case MassFateClass::Count:
		default:
			return "fate_unk";
	}
}

MassFateClass MassFateClassFromName(std::string const& name) noexcept
{
	if(name == "fate_cap") return MassFateClass::Cap;
	if(name == "fate_esc") return MassFateClass::Esc;
	if(name == "fate_inj") return MassFateClass::Inj;
	if(name == "fate_int") return MassFateClass::Int;
	if(name == "fate_ret") return MassFateClass::Ret;
	return MassFateClass::Unk;
}

std::size_t MassTracer::dump(Serializer* serializer) const
{
	std::size_t bytes = 0;
	bytes += serializer->insert(tracer_id);
	bytes += serializer->insert(parent_cell_id);
	bytes += serializer->insert(host_cell_id);
	bytes += serializer->insert(mass);
	bytes += serializer->insert(fate_class);
	bytes += serializer->insert(status);
	bytes += serializer->insert(exit_boundary_tag);
	bytes += serializer->insert(hop_count);
	bytes += serializer->insert(exit_time);
	bytes += serializer->insert(exit_position.x);
	bytes += serializer->insert(exit_position.y);
	bytes += serializer->insert(exit_position.z);
	return bytes;
}

std::size_t MassTracer::load(const Serializer* serializer, std::size_t byte_offset)
{
	std::size_t bytes = 0;
	bytes += serializer->extract(tracer_id, byte_offset + bytes);
	bytes += serializer->extract(parent_cell_id, byte_offset + bytes);
	bytes += serializer->extract(host_cell_id, byte_offset + bytes);
	bytes += serializer->extract(mass, byte_offset + bytes);
	bytes += serializer->extract(fate_class, byte_offset + bytes);
	bytes += serializer->extract(status, byte_offset + bytes);
	bytes += serializer->extract(exit_boundary_tag, byte_offset + bytes);
	bytes += serializer->extract(hop_count, byte_offset + bytes);
	bytes += serializer->extract(exit_time, byte_offset + bytes);
	bytes += serializer->extract(exit_position.x, byte_offset + bytes);
	bytes += serializer->extract(exit_position.y, byte_offset + bytes);
	bytes += serializer->extract(exit_position.z, byte_offset + bytes);
	return bytes;
}

std::size_t MassTransferEntry::dump(Serializer* serializer) const
{
	std::size_t bytes = 0;
	bytes += serializer->insert(donor_cell_id);
	bytes += serializer->insert(receiver_cell_id);
	bytes += serializer->insert(mass);
	std::int32_t const dr = static_cast<std::int32_t>(donor_owner_rank);
	std::int32_t const rr = static_cast<std::int32_t>(receiver_owner_rank);
	bytes += serializer->insert(dr);
	bytes += serializer->insert(rr);
	bytes += serializer->insert(kind);
	bytes += serializer->insert(boundary_tag);
	bytes += serializer->insert(face_centroid.x);
	bytes += serializer->insert(face_centroid.y);
	bytes += serializer->insert(face_centroid.z);
	return bytes;
}

std::size_t MassTransferEntry::load(const Serializer* serializer, std::size_t byte_offset)
{
	std::size_t bytes = 0;
	bytes += serializer->extract(donor_cell_id, byte_offset + bytes);
	bytes += serializer->extract(receiver_cell_id, byte_offset + bytes);
	bytes += serializer->extract(mass, byte_offset + bytes);
	std::int32_t dr = -1;
	std::int32_t rr = -1;
	bytes += serializer->extract(dr, byte_offset + bytes);
	bytes += serializer->extract(rr, byte_offset + bytes);
	donor_owner_rank = static_cast<int>(dr);
	receiver_owner_rank = static_cast<int>(rr);
	bytes += serializer->extract(kind, byte_offset + bytes);
	bytes += serializer->extract(boundary_tag, byte_offset + bytes);
	bytes += serializer->extract(face_centroid.x, byte_offset + bytes);
	bytes += serializer->extract(face_centroid.y, byte_offset + bytes);
	bytes += serializer->extract(face_centroid.z, byte_offset + bytes);
	return bytes;
}

MassTransferTracker::MassTransferTracker(std::uint64_t rng_seed)
	: rng_seed_(rng_seed) {}

double MassTransferTracker::DeterministicUniform01(
	std::uint64_t seed,
	std::uint64_t step_id,
	std::uint64_t substep_id,
	std::uint64_t tracer_id,
	std::uint64_t draw_id) noexcept
{
	std::uint64_t h = SplitMix64(seed ^ 0x243f6a8885a308d3ULL);
	h = SplitMix64(h ^ (step_id + 0x9e3779b97f4a7c15ULL));
	h = SplitMix64(h ^ (substep_id * 0xbf58476d1ce4e5b9ULL + 0x13198a2e03707344ULL));
	h = SplitMix64(h ^ (tracer_id * 0x94d049bb133111ebULL + 0xa4093822299f31d0ULL));
	h = SplitMix64(h ^ (draw_id * 0x517cc1b727220a95ULL + 0x082efa98ec4e6c89ULL));
	constexpr double kInvTwoPow53 = 1.0 / 9007199254740992.0;
	return static_cast<double>(h >> 11) * kInvTwoPow53;
}

std::uint16_t MassTransferTracker::ComputeBoundaryTag(Vector3D const& outward_vec) noexcept
{
	double const ax = std::abs(outward_vec.x);
	double const ay = std::abs(outward_vec.y);
	double const az = std::abs(outward_vec.z);
	if(ax >= ay && ax >= az)
		return outward_vec.x < 0.0 ? 0u : 1u;
	if(ay >= az)
		return outward_vec.y < 0.0 ? 2u : 3u;
	return outward_vec.z < 0.0 ? 4u : 5u;
}

void MassTransferTracker::clear()
{
	next_step_id_ = 0;
	next_floor_tracer_seq_ = 0;
	stats_ = MassTransferStats{};
	tracers_.clear();
	exited_tracers_.clear();
	floor_mass_by_cell_.clear();
	committed_steps_.clear();
	in_transaction_ = false;
	staged_substeps_.clear();
	rollback_count_ = 0;
}

void MassTransferTracker::seedTracersUniformPerCell(
	Tessellation3D const& tess,
	std::vector<ComputationalCell3D> const& cells,
	std::vector<Conserved3D> const& extensives,
	std::size_t tracers_per_cell,
	std::function<MassFateClass(std::size_t, ComputationalCell3D const&, std::size_t)> const& classifier)
{
	if(tracers_per_cell == 0)
		return;
	std::size_t const n_owned = std::min(tess.GetPointNo(), std::min(cells.size(), extensives.size()));

	// Build globally rank-invariant tracer ID offsets sorted by stable cell ID.
	std::vector<CellCountPacket> local_counts;
	local_counts.reserve(n_owned);
	for(std::size_t i = 0; i < n_owned; ++i)
	{
		if(extensives[i].mass > 0.0 && std::isfinite(extensives[i].mass))
			local_counts.push_back(CellCountPacket{
				static_cast<std::uint64_t>(cells[i].ID),
				static_cast<std::uint64_t>(tracers_per_cell)});
	}

	std::vector<CellCountPacket> global_counts = AllgatherSerializedVector(local_counts);
	std::sort(global_counts.begin(), global_counts.end(),
		[](CellCountPacket const& a, CellCountPacket const& b)
		{
			return a.cell_id < b.cell_id;
		});

	std::unordered_map<std::uint64_t, std::uint64_t> base_id_by_cell;
	base_id_by_cell.reserve(global_counts.size());
	std::uint64_t running_id = 0;
	for(CellCountPacket const& pkt : global_counts)
	{
		base_id_by_cell[pkt.cell_id] = running_id;
		running_id += pkt.count;
	}

	tracers_.clear();
	exited_tracers_.clear();
	tracers_.reserve(n_owned * tracers_per_cell);

	for(std::size_t i = 0; i < n_owned; ++i)
	{
		double const m_cell = extensives[i].mass;
		if(!(m_cell > 0.0) || !std::isfinite(m_cell))
			continue;
		std::uint64_t const cid = static_cast<std::uint64_t>(cells[i].ID);
		std::uint64_t const base_tid = base_id_by_cell[cid];
		double const m_tr = m_cell / static_cast<double>(tracers_per_cell);
		for(std::size_t k = 0; k < tracers_per_cell; ++k)
		{
			MassTracer tr;
			tr.tracer_id = base_tid + static_cast<std::uint64_t>(k);
			tr.parent_cell_id = cid;
			tr.host_cell_id = cid;
			tr.mass = m_tr;
			MassFateClass const fc = classifier ? classifier(i, cells[i], k) : MassFateClass::Unk;
			tr.fate_class = static_cast<std::uint8_t>(fc);
			tr.status = static_cast<std::uint8_t>(MassTracerStatus::Active);
			tracers_.push_back(tr);
		}
	}
	canonicalizeTracerStorage();
}

void MassTransferTracker::seedTracersByMass(
	Tessellation3D const& tess,
	std::vector<ComputationalCell3D> const& cells,
	std::vector<Conserved3D> const& extensives,
	double target_tracer_mass,
	std::size_t min_per_cell,
	std::function<MassFateClass(std::size_t, ComputationalCell3D const&, std::size_t)> const& classifier)
{
	if(!(target_tracer_mass > 0.0) || !std::isfinite(target_tracer_mass))
		throw std::invalid_argument("MassTransferTracker::seedTracersByMass requires positive finite target_tracer_mass");

	std::size_t const n_owned = std::min(tess.GetPointNo(), std::min(cells.size(), extensives.size()));
	std::vector<std::size_t> cell_counts(n_owned, 0);
	std::vector<CellCountPacket> local_counts;
	local_counts.reserve(n_owned);

	for(std::size_t i = 0; i < n_owned; ++i)
	{
		double const m_cell = extensives[i].mass;
		if(!(m_cell > 0.0) || !std::isfinite(m_cell))
			continue;
		double const approx = std::round(m_cell / target_tracer_mass);
		std::size_t const cnt = std::max(min_per_cell,
			static_cast<std::size_t>(approx > 1.0 ? approx : 1.0));
		cell_counts[i] = cnt;
		local_counts.push_back(CellCountPacket{
			static_cast<std::uint64_t>(cells[i].ID),
			static_cast<std::uint64_t>(cnt)});
	}

	std::vector<CellCountPacket> global_counts = AllgatherSerializedVector(local_counts);
	std::sort(global_counts.begin(), global_counts.end(),
		[](CellCountPacket const& a, CellCountPacket const& b)
		{
			return a.cell_id < b.cell_id;
		});

	std::unordered_map<std::uint64_t, std::uint64_t> base_id_by_cell;
	base_id_by_cell.reserve(global_counts.size());
	std::uint64_t running_id = 0;
	for(CellCountPacket const& pkt : global_counts)
	{
		base_id_by_cell[pkt.cell_id] = running_id;
		running_id += pkt.count;
	}

	tracers_.clear();
	exited_tracers_.clear();
	for(std::size_t i = 0; i < n_owned; ++i)
	{
		std::size_t const cnt = cell_counts[i];
		if(cnt == 0)
			continue;
		std::uint64_t const cid = static_cast<std::uint64_t>(cells[i].ID);
		std::uint64_t const base_tid = base_id_by_cell[cid];
		double const m_tr = extensives[i].mass / static_cast<double>(cnt);
		for(std::size_t k = 0; k < cnt; ++k)
		{
			MassTracer tr;
			tr.tracer_id = base_tid + static_cast<std::uint64_t>(k);
			tr.parent_cell_id = cid;
			tr.host_cell_id = cid;
			tr.mass = m_tr;
			MassFateClass const fc = classifier ? classifier(i, cells[i], k) : MassFateClass::Unk;
			tr.fate_class = static_cast<std::uint8_t>(fc);
			tr.status = static_cast<std::uint8_t>(MassTracerStatus::Active);
			tracers_.push_back(tr);
		}
	}
	canonicalizeTracerStorage();
}

void MassTransferTracker::seedTracersFromFateFractions(
	Tessellation3D const& tess,
	std::vector<ComputationalCell3D> const& cells,
	std::vector<Conserved3D> const& extensives,
	std::size_t tracers_per_cell,
	std::array<std::size_t, kFateCount> const& fate_tracer_indices)
{
	auto const classifier = [&fate_tracer_indices, tracers_per_cell](
		std::size_t /*cell_idx*/, ComputationalCell3D const& cell, std::size_t local_k) -> MassFateClass
	{
		std::array<double, kFateCount> weights{};
		double sum_w = 0.0;
		for(std::size_t c = 0; c < kFateCount; ++c)
		{
			std::size_t const idx = fate_tracer_indices[c];
			double const val = (idx < MAX_TRACERS && std::isfinite(cell.tracers[idx]) && cell.tracers[idx] > 0.0)
				? cell.tracers[idx]
				: 0.0;
			weights[c] = val;
			sum_w += val;
		}
		if(!(sum_w > 0.0))
			return MassFateClass::Unk;

		// Deterministic stratified quantile assignment matching cell fate fractions
		double const q = (static_cast<double>(local_k) + 0.5) / static_cast<double>(tracers_per_cell);
		double cdf = 0.0;
		for(std::size_t c = 0; c < kFateCount; ++c)
		{
			cdf += weights[c] / sum_w;
			if(q <= cdf || c + 1 == kFateCount)
				return static_cast<MassFateClass>(c);
		}
		return MassFateClass::Unk;
	};
	seedTracersUniformPerCell(tess, cells, extensives, tracers_per_cell, classifier);
}

void MassTransferTracker::addTracer(MassTracer const& tracer)
{
	if(tracer.status == static_cast<std::uint8_t>(MassTracerStatus::ExitedBoundary))
		exited_tracers_.push_back(tracer);
	else
		tracers_.push_back(tracer);
}

void MassTransferTracker::beginTransaction()
{
	if(in_transaction_)
		throw std::logic_error("MassTransferTracker::beginTransaction called while a transaction is already active");
	staged_substeps_.clear();
	in_transaction_ = true;
}

void MassTransferTracker::rollbackTransaction()
{
	staged_substeps_.clear();
	in_transaction_ = false;
	++rollback_count_;
}

void MassTransferTracker::commitTransaction(double time, double dt)
{
	commitTransactionWithStepId(next_step_id_, time, dt);
}

void MassTransferTracker::commitTransactionWithStepId(std::uint64_t step_id, double /*time*/, double /*dt*/)
{
	std::uint64_t local_count = static_cast<std::uint64_t>(staged_substeps_.size());
	std::uint64_t global_max_substeps = local_count;
	int local_has_weighted = 0;
	for(StagedSubstep const& sub : staged_substeps_)
	{
		if(sub.kind == MassTransferStepKind::Hydro && sub.stage_weight != 1.0)
		{
			local_has_weighted = 1;
			break;
		}
	}
	int global_has_weighted = local_has_weighted;
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &global_max_substeps, 1, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &global_has_weighted, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif

	bool const carry_effective_mass = (global_has_weighted != 0) && (global_max_substeps > 1ULL);
	std::unordered_map<std::uint64_t, double> effective_masses;

	StagedSubstep empty_hydro;
	empty_hydro.kind = MassTransferStepKind::Hydro;
	StagedSubstep empty_split;
	empty_split.kind = MassTransferStepKind::AMRSplit;
	StagedSubstep empty_merge;
	empty_merge.kind = MassTransferStepKind::AMRMerge;
	StagedSubstep empty_floor;
	empty_floor.kind = MassTransferStepKind::DensityFloor;

	std::uint64_t committed_substep_idx = 0;
	for(std::uint64_t s = 0; s < global_max_substeps; ++s)
	{
		unsigned local_mask = 0u;
		if(s < staged_substeps_.size())
			local_mask = 1u << static_cast<unsigned>(staged_substeps_[static_cast<std::size_t>(s)].kind);
		unsigned global_mask = local_mask;
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, &global_mask, 1, MPI_UNSIGNED, MPI_BOR, MPI_COMM_WORLD);
#endif

		if((global_mask & (1u << static_cast<unsigned>(MassTransferStepKind::Hydro))) != 0u)
		{
			bool const has_local = (s < staged_substeps_.size() &&
				staged_substeps_[static_cast<std::size_t>(s)].kind == MassTransferStepKind::Hydro);
			applyHydroSubstep(
				has_local ? staged_substeps_[static_cast<std::size_t>(s)] : empty_hydro,
				step_id, committed_substep_idx++, effective_masses, carry_effective_mass);
		}
		if((global_mask & (1u << static_cast<unsigned>(MassTransferStepKind::AMRSplit))) != 0u)
		{
			bool const has_local = (s < staged_substeps_.size() &&
				staged_substeps_[static_cast<std::size_t>(s)].kind == MassTransferStepKind::AMRSplit);
			applyAMRSplitSubstep(
				has_local ? staged_substeps_[static_cast<std::size_t>(s)] : empty_split,
				step_id, committed_substep_idx++, effective_masses);
		}
		if((global_mask & (1u << static_cast<unsigned>(MassTransferStepKind::AMRMerge))) != 0u)
		{
			bool const has_local = (s < staged_substeps_.size() &&
				staged_substeps_[static_cast<std::size_t>(s)].kind == MassTransferStepKind::AMRMerge);
			applyAMRMergeSubstep(
				has_local ? staged_substeps_[static_cast<std::size_t>(s)] : empty_merge,
				step_id, committed_substep_idx++, effective_masses);
		}
		if((global_mask & (1u << static_cast<unsigned>(MassTransferStepKind::DensityFloor))) != 0u)
		{
			bool const has_local = (s < staged_substeps_.size() &&
				staged_substeps_[static_cast<std::size_t>(s)].kind == MassTransferStepKind::DensityFloor);
			applyDensityFloorSubstep(
				has_local ? staged_substeps_[static_cast<std::size_t>(s)] : empty_floor,
				step_id, committed_substep_idx++, effective_masses);
		}
	}

	staged_substeps_.clear();
	in_transaction_ = false;
	++stats_.committed_transactions;
	next_step_id_ = step_id + 1ULL;
}

void MassTransferTracker::recordHydroSubstep(
	double time,
	double dt,
	double stage_weight,
	std::vector<std::pair<std::uint64_t, double>> pre_cell_masses,
	std::vector<MassTransferEntry> transfers)
{
	if(!enabled_)
		return;

	StagedSubstep sub;
	sub.kind = MassTransferStepKind::Hydro;
	sub.time = time;
	sub.dt = dt;
	sub.stage_weight = stage_weight;
	sub.pre_cell_masses = std::move(pre_cell_masses);
	sub.transfers = std::move(transfers);

	if(in_transaction_)
	{
		staged_substeps_.push_back(std::move(sub));
		return;
	}

	staged_substeps_.push_back(std::move(sub));
	if(auto_commit_)
		commitTransaction(time, dt);
}

void MassTransferTracker::recordAMRSplit(std::vector<AMRSplitEvent> const& events, double time)
{
	if(!enabled_)
		return;

	StagedSubstep sub;
	sub.kind = MassTransferStepKind::AMRSplit;
	sub.time = time;
	sub.splits = events;

	if(in_transaction_)
	{
		staged_substeps_.push_back(std::move(sub));
		return;
	}

	staged_substeps_.push_back(std::move(sub));
	if(auto_commit_)
		commitTransaction(time, 0.0);
}

void MassTransferTracker::recordAMRSplit(AMRSplitEvent const& event, double time)
{
	std::vector<AMRSplitEvent> single{event};
	recordAMRSplit(single, time);
}

void MassTransferTracker::recordAMRMerge(std::vector<AMRMergeEvent> const& events, double time)
{
	if(!enabled_)
		return;

	StagedSubstep sub;
	sub.kind = MassTransferStepKind::AMRMerge;
	sub.time = time;
	sub.merges = events;

	if(in_transaction_)
	{
		staged_substeps_.push_back(std::move(sub));
		return;
	}

	staged_substeps_.push_back(std::move(sub));
	if(auto_commit_)
		commitTransaction(time, 0.0);
}

void MassTransferTracker::recordAMRMerge(AMRMergeEvent const& event, double time)
{
	std::vector<AMRMergeEvent> single{event};
	recordAMRMerge(single, time);
}

void MassTransferTracker::recordDensityFloor(std::vector<DensityFloorEvent> const& events, double time)
{
	if(!enabled_)
		return;

	StagedSubstep sub;
	sub.kind = MassTransferStepKind::DensityFloor;
	sub.time = time;
	sub.floors = events;

	if(in_transaction_)
	{
		staged_substeps_.push_back(std::move(sub));
		return;
	}

	staged_substeps_.push_back(std::move(sub));
	if(auto_commit_)
		commitTransaction(time, 0.0);
}

void MassTransferTracker::recordDensityFloor(DensityFloorEvent const& event, double time)
{
	std::vector<DensityFloorEvent> single{event};
	recordDensityFloor(single, time);
}

void MassTransferTracker::reconcileTracerOwnersFromSubstep(
	std::vector<std::pair<std::uint64_t, double>> const& pre_cell_masses,
	std::unordered_map<std::uint64_t, double>& effective_masses,
	bool carry_effective_mass)
{
#ifdef RICH_MPI
	int my_rank = 0;
	int nprocs = 1;
	MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
	MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
	if(nprocs <= 1)
		return;

	std::unordered_set<std::uint64_t> local_owned;
	local_owned.reserve(pre_cell_masses.size());
	for(auto const& kv : pre_cell_masses)
		local_owned.insert(kv.first);

	std::uint64_t local_missing = 0;
	for(MassTracer const& tr : tracers_)
	{
		if(tr.status != static_cast<std::uint8_t>(MassTracerStatus::Active))
			continue;
		if(local_owned.find(tr.host_cell_id) == local_owned.end())
			++local_missing;
	}
	if(carry_effective_mass)
	{
		for(auto const& kv : effective_masses)
		{
			if(local_owned.find(kv.first) == local_owned.end())
				++local_missing;
		}
	}

	std::uint64_t counts[2] = {local_missing, static_cast<std::uint64_t>(pre_cell_masses.size())};
	MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
	if(counts[0] == 0ULL || counts[1] == 0ULL)
		return;

	std::unordered_map<std::uint64_t, int> remote_owner;
	if(counts[0] <= counts[1])
	{
		// Fewer missing-host entries than active cells (e.g., Global moving-mesh):
		// query only missing cell IDs and answer from local_owned.
		std::vector<std::uint64_t> missing_ids;
		missing_ids.reserve(static_cast<std::size_t>(local_missing));
		for(MassTracer const& tr : tracers_)
		{
			if(tr.status != static_cast<std::uint8_t>(MassTracerStatus::Active))
				continue;
			if(local_owned.find(tr.host_cell_id) == local_owned.end())
				missing_ids.push_back(tr.host_cell_id);
		}
		if(carry_effective_mass)
		{
			for(auto const& kv : effective_masses)
			{
				if(local_owned.find(kv.first) == local_owned.end())
					missing_ids.push_back(kv.first);
			}
		}
		std::sort(missing_ids.begin(), missing_ids.end());
		missing_ids.erase(std::unique(missing_ids.begin(), missing_ids.end()), missing_ids.end());

		std::vector<IdOnlyPacket> local_queries;
		local_queries.reserve(missing_ids.size());
		for(std::uint64_t id : missing_ids)
			local_queries.push_back(IdOnlyPacket{id});
		std::vector<IdOnlyPacket> all_queries = AllgatherSerializedVector(local_queries);

		std::vector<std::uint64_t> unique_queries;
		unique_queries.reserve(all_queries.size());
		for(IdOnlyPacket const& q : all_queries)
			unique_queries.push_back(q.cell_id);
		std::sort(unique_queries.begin(), unique_queries.end());
		unique_queries.erase(std::unique(unique_queries.begin(), unique_queries.end()), unique_queries.end());

		std::vector<CellOwnerPacket> local_answers;
		for(std::uint64_t qid : unique_queries)
		{
			if(local_owned.find(qid) != local_owned.end())
				local_answers.push_back(CellOwnerPacket{qid, static_cast<std::int32_t>(my_rank)});
		}
		std::vector<CellOwnerPacket> all_answers = AllgatherSerializedVector(local_answers);
		if(all_answers.empty())
			return;

		remote_owner.reserve(all_answers.size());
		for(CellOwnerPacket const& ans : all_answers)
			remote_owner[ans.cell_id] = static_cast<int>(ans.owner_rank);
	}
	else
	{
		// Fewer active/touched cells than sleeping tracer hosts (e.g., partial ITS event):
		// announce only active pre_cell_masses owners in a single Allgather.
		std::vector<CellOwnerPacket> local_owners;
		local_owners.reserve(pre_cell_masses.size());
		for(auto const& kv : pre_cell_masses)
			local_owners.push_back(CellOwnerPacket{kv.first, static_cast<std::int32_t>(my_rank)});
		std::vector<CellOwnerPacket> all_owners = AllgatherSerializedVector(local_owners);
		remote_owner.reserve(all_owners.size());
		for(CellOwnerPacket const& pkt : all_owners)
		{
			if(static_cast<int>(pkt.owner_rank) != my_rank)
				remote_owner[pkt.cell_id] = static_cast<int>(pkt.owner_rank);
		}
	}

	int any_migrate = 0;
	for(MassTracer const& tr : tracers_)
	{
		if(tr.status != static_cast<std::uint8_t>(MassTracerStatus::Active) ||
			local_owned.find(tr.host_cell_id) != local_owned.end())
			continue;
		auto const it = remote_owner.find(tr.host_cell_id);
		if(it != remote_owner.end() && it->second >= 0 && it->second < nprocs && it->second != my_rank)
		{
			any_migrate = 1;
			break;
		}
	}
	if(!any_migrate && carry_effective_mass)
	{
		for(auto const& kv : effective_masses)
		{
			if(local_owned.find(kv.first) != local_owned.end())
				continue;
			auto const it = remote_owner.find(kv.first);
			if(it != remote_owner.end() && it->second >= 0 && it->second < nprocs && it->second != my_rank)
			{
				any_migrate = 1;
				break;
			}
		}
	}
	MPI_Allreduce(MPI_IN_PLACE, &any_migrate, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
	if(any_migrate == 0)
		return;

	std::vector<MassTracer> retained;
	retained.reserve(tracers_.size());
	std::vector<std::vector<MassTracer>> outgoing_tracers(static_cast<std::size_t>(nprocs));
	for(MassTracer const& tr : tracers_)
	{
		if(tr.status != static_cast<std::uint8_t>(MassTracerStatus::Active) ||
			local_owned.find(tr.host_cell_id) != local_owned.end())
		{
			retained.push_back(tr);
			continue;
		}
		auto const it = remote_owner.find(tr.host_cell_id);
		if(it != remote_owner.end() && it->second >= 0 && it->second < nprocs && it->second != my_rank)
		{
			outgoing_tracers[static_cast<std::size_t>(it->second)].push_back(tr);
			++stats_.mpi_migrated_tracers;
		}
		else
		{
			retained.push_back(tr);
		}
	}
	tracers_.swap(retained);
	std::vector<std::vector<MassTracer>> incoming_tracers =
		MPI_Exchange_all_to_all(outgoing_tracers, MPI_COMM_WORLD);
	for(auto const& bucket : incoming_tracers)
		tracers_.insert(tracers_.end(), bucket.begin(), bucket.end());
	canonicalizeTracerStorage();

	if(carry_effective_mass)
	{
		std::vector<std::vector<CellDoublePacket>> outgoing_eff(static_cast<std::size_t>(nprocs));
		for(auto it = effective_masses.begin(); it != effective_masses.end(); )
		{
			if(local_owned.find(it->first) != local_owned.end())
			{
				++it;
				continue;
			}
			auto const owner_it = remote_owner.find(it->first);
			if(owner_it != remote_owner.end() && owner_it->second >= 0 &&
				owner_it->second < nprocs && owner_it->second != my_rank)
			{
				outgoing_eff[static_cast<std::size_t>(owner_it->second)].push_back(
					CellDoublePacket{it->first, it->second});
				it = effective_masses.erase(it);
			}
			else
			{
				++it;
			}
		}
		std::vector<std::vector<CellDoublePacket>> incoming_eff =
			MPI_Exchange_all_to_all(outgoing_eff, MPI_COMM_WORLD);
		for(auto const& bucket : incoming_eff)
			for(CellDoublePacket const& pkt : bucket)
				effective_masses[pkt.cell_id] = pkt.value;
	}
#else
	(void)pre_cell_masses;
	(void)effective_masses;
	(void)carry_effective_mass;
#endif
}

void MassTransferTracker::applyHydroSubstep(
	StagedSubstep const& substep,
	std::uint64_t step_id,
	std::uint64_t substep_index,
	std::unordered_map<std::uint64_t, double>& effective_masses,
	bool carry_effective_mass)
{
	int my_rank = 0;
	int nprocs = 1;
	GetMpiRankAndSize(my_rank, nprocs);
	(void)nprocs;

	// Reconcile tracers & carried effective masses if moving-mesh UpdateTessellation or Rebalance
	// migrated cells across MPI ranks before this substep (fast-paths on Eulerian with 1 Allreduce).
	reconcileTracerOwnersFromSubstep(substep.pre_cell_masses, effective_masses, carry_effective_mass);

	// Resolve donor pre-step masses (using carried effective mass for multi-stage weighted RK steps).
	std::unordered_map<std::uint64_t, double> pre_mass_map;
	pre_mass_map.reserve(substep.pre_cell_masses.size());
	for(auto const& kv : substep.pre_cell_masses)
	{
		double m = kv.second;
		if(carry_effective_mass)
		{
			auto it = effective_masses.find(kv.first);
			if(it != effective_masses.end())
				m = it->second;
		}
		pre_mass_map[kv.first] = m;
	}

	// Canonicalize and merge transfers by (donor_id, kind, receiver_id, boundary_tag).
	std::vector<MassTransferEntry> canonical_transfers;
	canonical_transfers.reserve(substep.transfers.size());
	for(MassTransferEntry const& raw : substep.transfers)
	{
		if(!(raw.mass > 0.0) || !std::isfinite(raw.mass))
			continue;
		canonical_transfers.push_back(raw);
	}
	std::sort(canonical_transfers.begin(), canonical_transfers.end(), TransferCanonicalLess);

	std::vector<MassTransferEntry> merged_transfers;
	merged_transfers.reserve(canonical_transfers.size());
	for(MassTransferEntry const& entry : canonical_transfers)
	{
		if(!merged_transfers.empty() && TransferSameKey(merged_transfers.back(), entry))
		{
			merged_transfers.back().mass += entry.mass;
		}
		else
		{
			merged_transfers.push_back(entry);
		}
	}

	// Build outgoing ranges per donor cell (interior + boundary outflow) and accumulate mass stats.
	struct OutgoingSpan
	{
		std::size_t begin = 0;
		std::size_t end = 0;
		double total_out = 0.0;
	};
	std::unordered_map<std::uint64_t, OutgoingSpan> donor_spans;
	std::vector<MassTransferEntry const*> outgoing_list;
	outgoing_list.reserve(merged_transfers.size());

	// Track local inflows/outflows for post-step effective mass & matrix ledger.
	std::unordered_map<std::uint64_t, double> local_inflow;
	std::unordered_map<std::uint64_t, double> local_outflow;
#ifdef RICH_MPI
	std::vector<std::vector<CellDoublePacket>> remote_inflows(static_cast<std::size_t>(nprocs));
#endif

	for(MassTransferEntry const& entry : merged_transfers)
	{
		auto const kind = static_cast<MassTransferKind>(entry.kind);
		if(kind == MassTransferKind::InteriorFace)
		{
			stats_.total_interior_mass_transferred += entry.mass;
			outgoing_list.push_back(&entry);
			local_outflow[entry.donor_cell_id] += entry.mass;
			if(entry.receiver_owner_rank < 0 || entry.receiver_owner_rank == my_rank)
			{
				local_inflow[entry.receiver_cell_id] += entry.mass;
			}
#ifdef RICH_MPI
			else if(entry.receiver_owner_rank < nprocs)
			{
				remote_inflows[static_cast<std::size_t>(entry.receiver_owner_rank)].push_back(
					CellDoublePacket{entry.receiver_cell_id, entry.mass});
			}
#endif
		}
		else if(kind == MassTransferKind::BoundaryOutflow)
		{
			stats_.total_boundary_outflow_mass += entry.mass;
			outgoing_list.push_back(&entry);
			local_outflow[entry.donor_cell_id] += entry.mass;
		}
		else if(kind == MassTransferKind::BoundaryInflow)
		{
			stats_.total_boundary_inflow_mass += entry.mass;
			local_inflow[entry.receiver_cell_id] += entry.mass;
		}
	}

	// Sort outgoing_list by (donor_cell_id, is_boundary_out, receiver_cell_id, boundary_tag)
	// so every donor's CDF is 100% rank-invariant.
	std::sort(outgoing_list.begin(), outgoing_list.end(),
		[](MassTransferEntry const* a, MassTransferEntry const* b)
		{
			bool const a_bnd = (a->kind == static_cast<std::uint8_t>(MassTransferKind::BoundaryOutflow));
			bool const b_bnd = (b->kind == static_cast<std::uint8_t>(MassTransferKind::BoundaryOutflow));
			return std::tie(a->donor_cell_id, a_bnd, a->receiver_cell_id, a->boundary_tag) <
				std::tie(b->donor_cell_id, b_bnd, b->receiver_cell_id, b->boundary_tag);
		});

	for(std::size_t idx = 0; idx < outgoing_list.size(); )
	{
		std::uint64_t const donor_id = outgoing_list[idx]->donor_cell_id;
		std::size_t end = idx;
		double total_out = 0.0;
		while(end < outgoing_list.size() && outgoing_list[end]->donor_cell_id == donor_id)
		{
			total_out += outgoing_list[end]->mass;
			++end;
		}
		donor_spans[donor_id] = OutgoingSpan{idx, end, total_out};
		auto const pm_it = pre_mass_map.find(donor_id);
		if(pm_it != pre_mass_map.end() && pm_it->second > 0.0 && total_out > pm_it->second)
			++stats_.capped_donor_events;
		idx = end;
	}

	// Probabilistic Monte Carlo tracer face jumps (Genel et al. 2013 multinomial sampling).
	std::vector<MassTracer> retained_tracers;
	retained_tracers.reserve(tracers_.size());
#ifdef RICH_MPI
	std::vector<std::vector<MassTracer>> outgoing_tracers(static_cast<std::size_t>(nprocs));
#endif

	for(MassTracer& tr : tracers_)
	{
		if(tr.status != static_cast<std::uint8_t>(MassTracerStatus::Active))
		{
			exited_tracers_.push_back(tr);
			continue;
		}
		auto const span_it = donor_spans.find(tr.host_cell_id);
		if(span_it == donor_spans.end() || !(span_it->second.total_out > 0.0))
		{
			retained_tracers.push_back(tr);
			continue;
		}

		OutgoingSpan const& span = span_it->second;
		auto const pm_it = pre_mass_map.find(tr.host_cell_id);
		double const m_pre = (pm_it != pre_mass_map.end() && pm_it->second > 0.0) ? pm_it->second : 0.0;
		bool const capped = !(m_pre > 0.0) || (span.total_out > m_pre);
		double const m_denom = capped ? span.total_out : m_pre;

		double const u = DeterministicUniform01(rng_seed_, step_id, substep_index, tr.tracer_id, 0ULL);
		double const threshold = u * m_denom;

		if(!capped && threshold >= span.total_out)
		{
			retained_tracers.push_back(tr);
			continue;
		}

		// Select target outgoing face in canonical order.
		MassTransferEntry const* chosen = outgoing_list[span.end - 1];
		double cum = 0.0;
		for(std::size_t k = span.begin; k < span.end; ++k)
		{
			cum += outgoing_list[k]->mass;
			if(threshold < cum)
			{
				chosen = outgoing_list[k];
				break;
			}
		}

		++tr.hop_count;
		if(chosen->kind == static_cast<std::uint8_t>(MassTransferKind::BoundaryOutflow))
		{
			tr.status = static_cast<std::uint8_t>(MassTracerStatus::ExitedBoundary);
			tr.exit_boundary_tag = chosen->boundary_tag;
			tr.exit_time = substep.time + substep.dt;
			tr.exit_position = chosen->face_centroid;
			exited_tracers_.push_back(tr);
			++stats_.boundary_exit_tracer_count;
			stats_.boundary_exit_tracer_mass += tr.mass;
		}
		else
		{
			tr.host_cell_id = chosen->receiver_cell_id;
			int const dst_rank = (chosen->receiver_owner_rank >= 0) ? chosen->receiver_owner_rank : my_rank;
			if(dst_rank == my_rank)
			{
				retained_tracers.push_back(tr);
				++stats_.local_face_hops;
			}
#ifdef RICH_MPI
			else if(dst_rank >= 0 && dst_rank < nprocs)
			{
				outgoing_tracers[static_cast<std::size_t>(dst_rank)].push_back(tr);
				++stats_.mpi_migrated_tracers;
			}
#endif
			else
			{
				retained_tracers.push_back(tr);
			}
		}
	}

	tracers_.swap(retained_tracers);

#ifdef RICH_MPI
	if(nprocs > 1)
	{
		std::vector<std::vector<MassTracer>> incoming_tracers =
			MPI_Exchange_all_to_all(outgoing_tracers, MPI_COMM_WORLD);
		for(auto const& bucket : incoming_tracers)
			tracers_.insert(tracers_.end(), bucket.begin(), bucket.end());
	}
#endif
	canonicalizeTracerStorage();

	// Exchange remote inflows when carrying effective mass or recording the sparse matrix ledger.
	if(carry_effective_mass || record_matrix_ledger_)
	{
#ifdef RICH_MPI
		if(nprocs > 1)
		{
			std::vector<std::vector<CellDoublePacket>> incoming_inflows =
				MPI_Exchange_all_to_all(remote_inflows, MPI_COMM_WORLD);
			for(auto const& bucket : incoming_inflows)
				for(CellDoublePacket const& pkt : bucket)
					local_inflow[pkt.cell_id] += pkt.value;
		}
#endif
		// Compute conservative post-step effective mass for every locally known cell.
		std::vector<std::pair<std::uint64_t, double>> sorted_pre;
		sorted_pre.reserve(pre_mass_map.size());
		for(auto const& kv : pre_mass_map)
			sorted_pre.emplace_back(kv.first, kv.second);
		std::sort(sorted_pre.begin(), sorted_pre.end(),
			[](auto const& a, auto const& b) { return a.first < b.first; });

		std::vector<std::pair<std::uint64_t, double>> sorted_post;
		sorted_post.reserve(sorted_pre.size());
		for(auto const& kv : sorted_pre)
		{
			std::uint64_t const cid = kv.first;
			double const m_pre = kv.second;
			double const out_m = (local_outflow.count(cid) != 0) ? local_outflow[cid] : 0.0;
			double const in_m = (local_inflow.count(cid) != 0) ? local_inflow[cid] : 0.0;
			double const m_post = std::max(0.0, m_pre - out_m + in_m);
			sorted_post.emplace_back(cid, m_post);
			if(carry_effective_mass)
				effective_masses[cid] = m_post;
		}

		if(record_matrix_ledger_)
		{
			CommittedStepMatrix mat;
			mat.step_id = step_id;
			mat.substep_index = substep_index;
			mat.kind = static_cast<std::uint8_t>(MassTransferStepKind::Hydro);
			mat.time = substep.time;
			mat.dt = substep.dt;
			mat.stage_weight = substep.stage_weight;
			mat.pre_cell_masses = std::move(sorted_pre);
			mat.post_cell_masses = std::move(sorted_post);
			mat.transfers = std::move(merged_transfers);
			committed_steps_.push_back(std::move(mat));
		}
	}

	++stats_.committed_hydro_substeps;
}

void MassTransferTracker::applyAMRSplitSubstep(
	StagedSubstep const& substep,
	std::uint64_t step_id,
	std::uint64_t substep_index,
	std::unordered_map<std::uint64_t, double>& effective_masses)
{
	int my_rank = 0;
	int nprocs = 1;
	GetMpiRankAndSize(my_rank, nprocs);
	(void)nprocs;

	struct NormalizedSplit
	{
		std::uint64_t parent_id = 0;
		double total_mass = 0.0;
		std::vector<AMRSplitChild> children;
	};
	std::unordered_map<std::uint64_t, NormalizedSplit> split_map;
	split_map.reserve(substep.splits.size());

	CommittedStepMatrix mat;
	mat.step_id = step_id;
	mat.substep_index = substep_index;
	mat.kind = static_cast<std::uint8_t>(MassTransferStepKind::AMRSplit);
	mat.time = substep.time;
	mat.dt = 0.0;
	mat.stage_weight = 1.0;

	for(AMRSplitEvent const& ev : substep.splits)
	{
		if(ev.children.empty())
			continue;
		NormalizedSplit norm;
		norm.parent_id = ev.parent_cell_id;
		norm.children = ev.children;
		std::sort(norm.children.begin(), norm.children.end(),
			[](AMRSplitChild const& a, AMRSplitChild const& b)
			{
				return a.child_cell_id < b.child_cell_id;
			});
		double sum_child = 0.0;
		for(AMRSplitChild const& ch : norm.children)
		{
			if(ch.child_mass > 0.0 && std::isfinite(ch.child_mass))
				sum_child += ch.child_mass;
		}
		if(!(sum_child > 0.0))
			continue;
		norm.total_mass = sum_child;

		if(record_matrix_ledger_)
		{
			double const m_parent = (ev.parent_mass > 0.0 && std::isfinite(ev.parent_mass))
				? ev.parent_mass
				: sum_child;
			mat.pre_cell_masses.emplace_back(ev.parent_cell_id, m_parent);
			for(AMRSplitChild const& ch : norm.children)
			{
				if(!(ch.child_mass > 0.0))
					continue;
				mat.post_cell_masses.emplace_back(ch.child_cell_id, ch.child_mass);
				MassTransferEntry e;
				e.donor_cell_id = ev.parent_cell_id;
				e.receiver_cell_id = ch.child_cell_id;
				e.mass = ch.child_mass;
				e.donor_owner_rank = my_rank;
				e.receiver_owner_rank = (ch.child_owner_rank >= 0) ? ch.child_owner_rank : my_rank;
				e.kind = static_cast<std::uint8_t>(MassTransferKind::AMRSplit);
				mat.transfers.push_back(e);
			}
		}

		effective_masses.erase(ev.parent_cell_id);
		for(AMRSplitChild const& ch : norm.children)
			effective_masses[ch.child_cell_id] = ch.child_mass;

		split_map[ev.parent_cell_id] = std::move(norm);
		++stats_.committed_amr_splits;
	}

	std::vector<MassTracer> retained;
	retained.reserve(tracers_.size());
#ifdef RICH_MPI
	std::vector<std::vector<MassTracer>> outgoing(static_cast<std::size_t>(nprocs));
#endif

	for(MassTracer& tr : tracers_)
	{
		if(tr.status != static_cast<std::uint8_t>(MassTracerStatus::Active))
		{
			exited_tracers_.push_back(tr);
			continue;
		}
		auto const it = split_map.find(tr.host_cell_id);
		if(it == split_map.end())
		{
			retained.push_back(tr);
			continue;
		}
		NormalizedSplit const& norm = it->second;
		double const u = DeterministicUniform01(rng_seed_, step_id, substep_index, tr.tracer_id, 1ULL);
		double const target = u * norm.total_mass;
		AMRSplitChild const* chosen = &norm.children.back();
		double cum = 0.0;
		for(AMRSplitChild const& ch : norm.children)
		{
			if(!(ch.child_mass > 0.0))
				continue;
			cum += ch.child_mass;
			if(target < cum)
			{
				chosen = &ch;
				break;
			}
		}
		tr.host_cell_id = chosen->child_cell_id;
		++tr.hop_count;
		int const dst_rank = (chosen->child_owner_rank >= 0) ? chosen->child_owner_rank : my_rank;
		if(dst_rank == my_rank)
		{
			retained.push_back(tr);
		}
#ifdef RICH_MPI
		else if(dst_rank >= 0 && dst_rank < nprocs)
		{
			outgoing[static_cast<std::size_t>(dst_rank)].push_back(tr);
			++stats_.mpi_migrated_tracers;
		}
#endif
		else
		{
			retained.push_back(tr);
		}
	}

	tracers_.swap(retained);
#ifdef RICH_MPI
	if(nprocs > 1)
	{
		std::vector<std::vector<MassTracer>> incoming =
			MPI_Exchange_all_to_all(outgoing, MPI_COMM_WORLD);
		for(auto const& bucket : incoming)
			tracers_.insert(tracers_.end(), bucket.begin(), bucket.end());
	}
#endif
	canonicalizeTracerStorage();

	if(record_matrix_ledger_)
	{
		std::sort(mat.pre_cell_masses.begin(), mat.pre_cell_masses.end(),
			[](auto const& a, auto const& b) { return a.first < b.first; });
		std::sort(mat.post_cell_masses.begin(), mat.post_cell_masses.end(),
			[](auto const& a, auto const& b) { return a.first < b.first; });
		std::sort(mat.transfers.begin(), mat.transfers.end(), TransferCanonicalLess);
		committed_steps_.push_back(std::move(mat));
	}
}

void MassTransferTracker::applyAMRMergeSubstep(
	StagedSubstep const& substep,
	std::uint64_t step_id,
	std::uint64_t substep_index,
	std::unordered_map<std::uint64_t, double>& effective_masses)
{
	int my_rank = 0;
	int nprocs = 1;
	GetMpiRankAndSize(my_rank, nprocs);
	(void)nprocs;

	struct NormalizedMerge
	{
		std::uint64_t removed_id = 0;
		double total_mass = 0.0;
		std::vector<AMRMergeNeighbor> neighbors;
	};
	std::unordered_map<std::uint64_t, NormalizedMerge> merge_map;
	merge_map.reserve(substep.merges.size());

	CommittedStepMatrix mat;
	mat.step_id = step_id;
	mat.substep_index = substep_index;
	mat.kind = static_cast<std::uint8_t>(MassTransferStepKind::AMRMerge);
	mat.time = substep.time;
	mat.dt = 0.0;
	mat.stage_weight = 1.0;

	for(AMRMergeEvent const& ev : substep.merges)
	{
		if(ev.neighbors.empty())
			continue;
		NormalizedMerge norm;
		norm.removed_id = ev.removed_cell_id;
		norm.neighbors = ev.neighbors;
		std::sort(norm.neighbors.begin(), norm.neighbors.end(),
			[](AMRMergeNeighbor const& a, AMRMergeNeighbor const& b)
			{
				return a.neighbor_cell_id < b.neighbor_cell_id;
			});
		double sum_recv = 0.0;
		for(AMRMergeNeighbor const& nb : norm.neighbors)
		{
			if(nb.received_mass > 0.0 && std::isfinite(nb.received_mass))
				sum_recv += nb.received_mass;
		}
		if(!(sum_recv > 0.0))
			continue;
		norm.total_mass = sum_recv;

		if(record_matrix_ledger_)
		{
			double const m_rem = (ev.removed_mass > 0.0 && std::isfinite(ev.removed_mass))
				? ev.removed_mass
				: sum_recv;
			mat.pre_cell_masses.emplace_back(ev.removed_cell_id, m_rem);
			for(AMRMergeNeighbor const& nb : norm.neighbors)
			{
				if(!(nb.received_mass > 0.0))
					continue;
				MassTransferEntry e;
				e.donor_cell_id = ev.removed_cell_id;
				e.receiver_cell_id = nb.neighbor_cell_id;
				e.mass = nb.received_mass;
				e.donor_owner_rank = my_rank;
				e.receiver_owner_rank = (nb.neighbor_owner_rank >= 0) ? nb.neighbor_owner_rank : my_rank;
				e.kind = static_cast<std::uint8_t>(MassTransferKind::AMRMerge);
				mat.transfers.push_back(e);
			}
		}

		effective_masses.erase(ev.removed_cell_id);
		for(AMRMergeNeighbor const& nb : norm.neighbors)
		{
			auto eff_it = effective_masses.find(nb.neighbor_cell_id);
			if(eff_it != effective_masses.end())
				eff_it->second += nb.received_mass;
		}

		merge_map[ev.removed_cell_id] = std::move(norm);
		++stats_.committed_amr_merges;
	}

	std::vector<MassTracer> retained;
	retained.reserve(tracers_.size());
#ifdef RICH_MPI
	std::vector<std::vector<MassTracer>> outgoing(static_cast<std::size_t>(nprocs));
#endif

	for(MassTracer& tr : tracers_)
	{
		if(tr.status != static_cast<std::uint8_t>(MassTracerStatus::Active))
		{
			exited_tracers_.push_back(tr);
			continue;
		}
		auto const it = merge_map.find(tr.host_cell_id);
		if(it == merge_map.end())
		{
			retained.push_back(tr);
			continue;
		}
		NormalizedMerge const& norm = it->second;
		double const u = DeterministicUniform01(rng_seed_, step_id, substep_index, tr.tracer_id, 2ULL);
		double const target = u * norm.total_mass;
		AMRMergeNeighbor const* chosen = &norm.neighbors.back();
		double cum = 0.0;
		for(AMRMergeNeighbor const& nb : norm.neighbors)
		{
			if(!(nb.received_mass > 0.0))
				continue;
			cum += nb.received_mass;
			if(target < cum)
			{
				chosen = &nb;
				break;
			}
		}
		tr.host_cell_id = chosen->neighbor_cell_id;
		++tr.hop_count;
		int const dst_rank = (chosen->neighbor_owner_rank >= 0) ? chosen->neighbor_owner_rank : my_rank;
		if(dst_rank == my_rank)
		{
			retained.push_back(tr);
		}
#ifdef RICH_MPI
		else if(dst_rank >= 0 && dst_rank < nprocs)
		{
			outgoing[static_cast<std::size_t>(dst_rank)].push_back(tr);
			++stats_.mpi_migrated_tracers;
		}
#endif
		else
		{
			retained.push_back(tr);
		}
	}

	tracers_.swap(retained);
#ifdef RICH_MPI
	if(nprocs > 1)
	{
		std::vector<std::vector<MassTracer>> incoming =
			MPI_Exchange_all_to_all(outgoing, MPI_COMM_WORLD);
		for(auto const& bucket : incoming)
			tracers_.insert(tracers_.end(), bucket.begin(), bucket.end());
	}
#endif
	canonicalizeTracerStorage();

	if(record_matrix_ledger_)
	{
		std::sort(mat.pre_cell_masses.begin(), mat.pre_cell_masses.end(),
			[](auto const& a, auto const& b) { return a.first < b.first; });
		std::sort(mat.transfers.begin(), mat.transfers.end(), TransferCanonicalLess);
		committed_steps_.push_back(std::move(mat));
	}
}

void MassTransferTracker::applyDensityFloorSubstep(
	StagedSubstep const& substep,
	std::uint64_t step_id,
	std::uint64_t substep_index,
	std::unordered_map<std::uint64_t, double>& effective_masses)
{
	int my_rank = 0;
	int nprocs = 1;
	GetMpiRankAndSize(my_rank, nprocs);
	(void)nprocs;

	CommittedStepMatrix mat;
	mat.step_id = step_id;
	mat.substep_index = substep_index;
	mat.kind = static_cast<std::uint8_t>(MassTransferStepKind::DensityFloor);
	mat.time = substep.time;
	mat.dt = 0.0;
	mat.stage_weight = 1.0;

	// Sort local floor events by cell_id for deterministic ID generation & ledger ordering.
	std::vector<DensityFloorEvent> sorted_floors = substep.floors;
	std::sort(sorted_floors.begin(), sorted_floors.end(),
		[](DensityFloorEvent const& a, DensityFloorEvent const& b)
		{
			return a.cell_id < b.cell_id;
		});

	for(DensityFloorEvent const& ev : sorted_floors)
	{
		if(!(ev.added_mass > 0.0) || !std::isfinite(ev.added_mass))
			continue;

		stats_.total_floor_mass_added += ev.added_mass;
		++stats_.committed_floor_events;

		if(ev.spawn_unknown_tracers && floor_tracer_target_mass_ > 0.0 && std::isfinite(floor_tracer_target_mass_))
		{
			double const approx = std::round(ev.added_mass / floor_tracer_target_mass_);
			std::size_t const n_spawn = static_cast<std::size_t>(approx > 1.0 ? approx : 1.0);
			double const m_each = ev.added_mass / static_cast<double>(n_spawn);
			for(std::size_t k = 0; k < n_spawn; ++k)
			{
				MassTracer tr;
				tr.tracer_id = 0x8000000000000000ULL ^
					SplitMix64((step_id << 20) ^ (ev.cell_id * 0x9e3779b97f4a7c15ULL) ^ (++next_floor_tracer_seq_));
				tr.parent_cell_id = kFloorSourceCellId;
				tr.host_cell_id = ev.cell_id;
				tr.mass = m_each;
				tr.fate_class = static_cast<std::uint8_t>(MassFateClass::Unk);
				tr.status = static_cast<std::uint8_t>(MassTracerStatus::Active);
				tracers_.push_back(tr);
			}
		}
		else
		{
			floor_mass_by_cell_[ev.cell_id] += ev.added_mass;
		}

		auto eff_it = effective_masses.find(ev.cell_id);
		if(eff_it != effective_masses.end())
			eff_it->second += ev.added_mass;

		if(record_matrix_ledger_)
		{
			mat.pre_cell_masses.emplace_back(ev.cell_id, ev.pre_mass);
			mat.post_cell_masses.emplace_back(ev.cell_id, ev.pre_mass + ev.added_mass);
			MassTransferEntry e;
			e.donor_cell_id = kFloorSourceCellId;
			e.receiver_cell_id = ev.cell_id;
			e.mass = ev.added_mass;
			e.donor_owner_rank = -1;
			e.receiver_owner_rank = my_rank;
			e.kind = static_cast<std::uint8_t>(MassTransferKind::DensityFloor);
			mat.transfers.push_back(e);
		}
	}

	canonicalizeTracerStorage();
	if(record_matrix_ledger_)
	{
		std::sort(mat.pre_cell_masses.begin(), mat.pre_cell_masses.end(),
			[](auto const& a, auto const& b) { return a.first < b.first; });
		std::sort(mat.post_cell_masses.begin(), mat.post_cell_masses.end(),
			[](auto const& a, auto const& b) { return a.first < b.first; });
		std::sort(mat.transfers.begin(), mat.transfers.end(), TransferCanonicalLess);
		committed_steps_.push_back(std::move(mat));
	}
}

void MassTransferTracker::syncTracerOwnership(
	Tessellation3D const& tess,
	std::vector<ComputationalCell3D> const& cells)
{
#ifdef RICH_MPI
	int my_rank = 0;
	int nprocs = 1;
	MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
	MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
	if(nprocs <= 1)
		return;

	std::size_t const n_owned = std::min(tess.GetPointNo(), cells.size());
	std::unordered_map<std::uint64_t, int> local_owned;
	local_owned.reserve(n_owned);
	for(std::size_t i = 0; i < n_owned; ++i)
		local_owned[static_cast<std::uint64_t>(cells[i].ID)] = my_rank;

	std::vector<std::uint64_t> missing_ids;
	for(MassTracer const& tr : tracers_)
	{
		if(tr.status != static_cast<std::uint8_t>(MassTracerStatus::Active))
			continue;
		if(local_owned.find(tr.host_cell_id) == local_owned.end())
			missing_ids.push_back(tr.host_cell_id);
	}
	std::sort(missing_ids.begin(), missing_ids.end());
	missing_ids.erase(std::unique(missing_ids.begin(), missing_ids.end()), missing_ids.end());

	std::uint64_t local_missing = static_cast<std::uint64_t>(missing_ids.size());
	std::uint64_t global_missing = local_missing;
	MPI_Allreduce(MPI_IN_PLACE, &global_missing, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
	if(global_missing == 0ULL)
		return;

	// Allgather missing cell IDs; each rank announces ownership for any requested ID it owns.
	std::vector<IdOnlyPacket> local_queries;
	local_queries.reserve(missing_ids.size());
	for(std::uint64_t id : missing_ids)
		local_queries.push_back(IdOnlyPacket{id});
	std::vector<IdOnlyPacket> all_queries = AllgatherSerializedVector(local_queries);

	std::vector<std::uint64_t> unique_queries;
	unique_queries.reserve(all_queries.size());
	for(IdOnlyPacket const& q : all_queries)
		unique_queries.push_back(q.cell_id);
	std::sort(unique_queries.begin(), unique_queries.end());
	unique_queries.erase(std::unique(unique_queries.begin(), unique_queries.end()), unique_queries.end());

	std::vector<CellOwnerPacket> local_answers;
	for(std::uint64_t qid : unique_queries)
	{
		if(local_owned.find(qid) != local_owned.end())
			local_answers.push_back(CellOwnerPacket{qid, static_cast<std::int32_t>(my_rank)});
	}
	std::vector<CellOwnerPacket> all_answers = AllgatherSerializedVector(local_answers);

	std::unordered_map<std::uint64_t, int> remote_owner;
	remote_owner.reserve(all_answers.size());
	for(CellOwnerPacket const& ans : all_answers)
		remote_owner[ans.cell_id] = static_cast<int>(ans.owner_rank);

	std::vector<MassTracer> retained;
	retained.reserve(tracers_.size());
	std::vector<std::vector<MassTracer>> outgoing(static_cast<std::size_t>(nprocs));
	for(MassTracer const& tr : tracers_)
	{
		if(tr.status != static_cast<std::uint8_t>(MassTracerStatus::Active) ||
			local_owned.find(tr.host_cell_id) != local_owned.end())
		{
			retained.push_back(tr);
			continue;
		}
		auto const it = remote_owner.find(tr.host_cell_id);
		if(it != remote_owner.end() && it->second >= 0 && it->second < nprocs && it->second != my_rank)
		{
			outgoing[static_cast<std::size_t>(it->second)].push_back(tr);
			++stats_.mpi_migrated_tracers;
		}
		else
		{
			retained.push_back(tr);
		}
	}

	tracers_.swap(retained);
	std::vector<std::vector<MassTracer>> incoming =
		MPI_Exchange_all_to_all(outgoing, MPI_COMM_WORLD);
	for(auto const& bucket : incoming)
		tracers_.insert(tracers_.end(), bucket.begin(), bucket.end());
	canonicalizeTracerStorage();
#else
	(void)tess;
	(void)cells;
#endif
}

std::unordered_map<std::uint64_t, double> MassTransferTracker::propagateBackward(
	std::unordered_map<std::uint64_t, double> const& terminal_cell_values,
	double boundary_value) const
{
	std::unordered_map<std::uint64_t, double> cur = MergeGlobalCellMap(terminal_cell_values);

	for(std::size_t rev = committed_steps_.size(); rev > 0; --rev)
	{
		CommittedStepMatrix const& step = committed_steps_[rev - 1];
		auto const kind = static_cast<MassTransferStepKind>(step.kind);

		if(kind == MassTransferStepKind::DensityFloor)
		{
			// Pre-existing mass stays in the same cell; floor mass is an external source.
			continue;
		}

		std::unordered_map<std::uint64_t, double> pre_mass_map;
		pre_mass_map.reserve(step.pre_cell_masses.size());
		for(auto const& kv : step.pre_cell_masses)
			pre_mass_map[kv.first] = kv.second;

		// Group local donor-owned outgoing transfers by donor_cell_id.
		std::map<std::uint64_t, std::vector<MassTransferEntry const*>> by_donor;
		for(MassTransferEntry const& e : step.transfers)
		{
			auto const tk = static_cast<MassTransferKind>(e.kind);
			if(tk == MassTransferKind::BoundaryInflow || tk == MassTransferKind::DensityFloor)
				continue;
			if(!(e.mass > 0.0))
				continue;
			by_donor[e.donor_cell_id].push_back(&e);
		}

		std::vector<CellDoublePacket> local_updates;
		std::vector<IdOnlyPacket> local_removals;
		local_updates.reserve(by_donor.size());

		if(kind == MassTransferStepKind::Hydro)
		{
			for(auto const& kv : by_donor)
			{
				std::uint64_t const donor_id = kv.first;
				auto const& entries = kv.second;
				double sum_out = 0.0;
				for(MassTransferEntry const* ep : entries)
					sum_out += ep->mass;
				if(!(sum_out > 0.0))
					continue;
				auto const pm_it = pre_mass_map.find(donor_id);
				double const m_pre = (pm_it != pre_mass_map.end() && pm_it->second > 0.0) ? pm_it->second : 0.0;
				bool const capped = !(m_pre > 0.0) || (sum_out > m_pre);
				double const m_denom = capped ? sum_out : m_pre;
				double const m_stay = capped ? 0.0 : (m_pre - sum_out);

				double const cur_donor = (cur.count(donor_id) != 0) ? cur[donor_id] : 0.0;
				double num = m_stay * cur_donor;
				for(MassTransferEntry const* ep : entries)
				{
					if(ep->kind == static_cast<std::uint8_t>(MassTransferKind::BoundaryOutflow))
					{
						num += ep->mass * boundary_value;
					}
					else
					{
						double const recv_val = (cur.count(ep->receiver_cell_id) != 0) ? cur[ep->receiver_cell_id] : 0.0;
						num += ep->mass * recv_val;
					}
				}
				local_updates.push_back(CellDoublePacket{donor_id, num / m_denom});
			}
		}
		else if(kind == MassTransferStepKind::AMRSplit)
		{
			for(auto const& kv : by_donor)
			{
				std::uint64_t const parent_id = kv.first;
				double sum_child = 0.0;
				double num = 0.0;
				for(MassTransferEntry const* ep : kv.second)
				{
					sum_child += ep->mass;
					double const child_val = (cur.count(ep->receiver_cell_id) != 0) ? cur[ep->receiver_cell_id] : 0.0;
					num += ep->mass * child_val;
					if(ep->receiver_cell_id != parent_id)
						local_removals.push_back(IdOnlyPacket{ep->receiver_cell_id});
				}
				if(sum_child > 0.0)
					local_updates.push_back(CellDoublePacket{parent_id, num / sum_child});
			}
		}
		else if(kind == MassTransferStepKind::AMRMerge)
		{
			for(auto const& kv : by_donor)
			{
				std::uint64_t const removed_id = kv.first;
				double sum_recv = 0.0;
				double num = 0.0;
				for(MassTransferEntry const* ep : kv.second)
				{
					sum_recv += ep->mass;
					double const nb_val = (cur.count(ep->receiver_cell_id) != 0) ? cur[ep->receiver_cell_id] : 0.0;
					num += ep->mass * nb_val;
				}
				if(sum_recv > 0.0)
					local_updates.push_back(CellDoublePacket{removed_id, num / sum_recv});
			}
		}

		std::vector<IdOnlyPacket> all_removals = AllgatherSerializedVector(local_removals);
		std::vector<CellDoublePacket> all_updates = AllgatherSerializedVector(local_updates);

		for(IdOnlyPacket const& rem : all_removals)
			cur.erase(rem.cell_id);
		for(CellDoublePacket const& upd : all_updates)
			cur[upd.cell_id] = upd.value;
	}

	return cur;
}

std::unordered_map<std::uint64_t, double> MassTransferTracker::propagateForwardExtensive(
	std::unordered_map<std::uint64_t, double> const& initial_cell_class_masses,
	double boundary_inflow_fraction,
	double floor_fraction,
	double* boundary_outflow_mass_out) const
{
	std::unordered_map<std::uint64_t, double> cur = MergeGlobalCellMap(initial_cell_class_masses);
	double total_bnd_out = 0.0;

	for(CommittedStepMatrix const& step : committed_steps_)
	{
		auto const kind = static_cast<MassTransferStepKind>(step.kind);

		std::unordered_map<std::uint64_t, double> pre_mass_map;
		pre_mass_map.reserve(step.pre_cell_masses.size());
		for(auto const& kv : step.pre_cell_masses)
			pre_mass_map[kv.first] = kv.second;

		std::vector<DeltaMassPacket> local_deltas;
		std::vector<IdOnlyPacket> local_removals;
		double local_bnd_out = 0.0;

		if(kind == MassTransferStepKind::Hydro)
		{
			std::map<std::uint64_t, std::vector<MassTransferEntry const*>> by_donor;
			for(MassTransferEntry const& e : step.transfers)
			{
				if(!(e.mass > 0.0))
					continue;
				auto const tk = static_cast<MassTransferKind>(e.kind);
				if(tk == MassTransferKind::BoundaryInflow)
				{
					local_deltas.push_back(DeltaMassPacket{
						e.receiver_cell_id, kBoundaryCellId, e.mass * boundary_inflow_fraction});
				}
				else if(tk == MassTransferKind::DensityFloor)
				{
					local_deltas.push_back(DeltaMassPacket{
						e.receiver_cell_id, kFloorSourceCellId, e.mass * floor_fraction});
				}
				else
				{
					by_donor[e.donor_cell_id].push_back(&e);
				}
			}

			for(auto const& kv : by_donor)
			{
				std::uint64_t const donor_id = kv.first;
				double sum_out = 0.0;
				for(MassTransferEntry const* ep : kv.second)
					sum_out += ep->mass;
				if(!(sum_out > 0.0))
					continue;
				auto const pm_it = pre_mass_map.find(donor_id);
				double const m_pre = (pm_it != pre_mass_map.end() && pm_it->second > 0.0) ? pm_it->second : 0.0;
				bool const capped = !(m_pre > 0.0) || (sum_out > m_pre);
				double const m_denom = capped ? sum_out : m_pre;

				double const m_donor_class = (cur.count(donor_id) != 0) ? cur[donor_id] : 0.0;
				double const coeff = m_donor_class / m_denom;

				local_deltas.push_back(DeltaMassPacket{donor_id, donor_id, -sum_out * coeff});
				for(MassTransferEntry const* ep : kv.second)
				{
					double const dm = ep->mass * coeff;
					if(ep->kind == static_cast<std::uint8_t>(MassTransferKind::BoundaryOutflow))
						local_bnd_out += dm;
					else
						local_deltas.push_back(DeltaMassPacket{ep->receiver_cell_id, donor_id, dm});
				}
			}
		}
		else if(kind == MassTransferStepKind::AMRSplit)
		{
			std::map<std::uint64_t, std::vector<MassTransferEntry const*>> by_parent;
			for(MassTransferEntry const& e : step.transfers)
				if(e.mass > 0.0)
					by_parent[e.donor_cell_id].push_back(&e);

			for(auto const& kv : by_parent)
			{
				std::uint64_t const parent_id = kv.first;
				double sum_child = 0.0;
				for(MassTransferEntry const* ep : kv.second)
					sum_child += ep->mass;
				if(!(sum_child > 0.0))
					continue;
				double const m_parent_class = (cur.count(parent_id) != 0) ? cur[parent_id] : 0.0;
				local_removals.push_back(IdOnlyPacket{parent_id});
				for(MassTransferEntry const* ep : kv.second)
				{
					local_deltas.push_back(DeltaMassPacket{
						ep->receiver_cell_id, parent_id, m_parent_class * (ep->mass / sum_child)});
				}
			}
		}
		else if(kind == MassTransferStepKind::AMRMerge)
		{
			std::map<std::uint64_t, std::vector<MassTransferEntry const*>> by_removed;
			for(MassTransferEntry const& e : step.transfers)
				if(e.mass > 0.0)
					by_removed[e.donor_cell_id].push_back(&e);

			for(auto const& kv : by_removed)
			{
				std::uint64_t const removed_id = kv.first;
				double sum_recv = 0.0;
				for(MassTransferEntry const* ep : kv.second)
					sum_recv += ep->mass;
				if(!(sum_recv > 0.0))
					continue;
				double const m_removed_class = (cur.count(removed_id) != 0) ? cur[removed_id] : 0.0;
				local_removals.push_back(IdOnlyPacket{removed_id});
				for(MassTransferEntry const* ep : kv.second)
				{
					local_deltas.push_back(DeltaMassPacket{
						ep->receiver_cell_id, removed_id, m_removed_class * (ep->mass / sum_recv)});
				}
			}
		}
		else if(kind == MassTransferStepKind::DensityFloor)
		{
			for(MassTransferEntry const& e : step.transfers)
			{
				if(e.mass > 0.0)
				{
					local_deltas.push_back(DeltaMassPacket{
						e.receiver_cell_id, kFloorSourceCellId, e.mass * floor_fraction});
				}
			}
		}

		std::vector<IdOnlyPacket> all_removals = AllgatherSerializedVector(local_removals);
		std::vector<DeltaMassPacket> all_deltas = AllgatherSerializedVector(local_deltas);

		// Deterministic sort by (target_id, source_id) guarantees np=1 vs np=4 reduction parity.
		std::sort(all_deltas.begin(), all_deltas.end(),
			[](DeltaMassPacket const& a, DeltaMassPacket const& b)
			{
				return std::tie(a.target_id, a.source_id) < std::tie(b.target_id, b.source_id);
			});

		for(IdOnlyPacket const& rem : all_removals)
			cur.erase(rem.cell_id);
		for(DeltaMassPacket const& d : all_deltas)
			cur[d.target_id] += d.delta;

		double step_bnd_out = local_bnd_out;
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, &step_bnd_out, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
		total_bnd_out += step_bnd_out;
	}

	if(boundary_outflow_mass_out != nullptr)
		*boundary_outflow_mass_out = total_bnd_out;
	return cur;
}

std::unordered_map<std::uint64_t, double> MassTransferTracker::propagateForwardIntensive(
	std::unordered_map<std::uint64_t, double> const& initial_cell_fractions,
	std::unordered_map<std::uint64_t, double> const& initial_cell_total_masses,
	double boundary_inflow_fraction,
	double floor_fraction) const
{
	std::unordered_map<std::uint64_t, double> init_frac = MergeGlobalCellMap(initial_cell_fractions);
	std::unordered_map<std::uint64_t, double> init_tot = MergeGlobalCellMap(initial_cell_total_masses);

	std::unordered_map<std::uint64_t, double> init_class_mass;
	init_class_mass.reserve(init_tot.size());
	for(auto const& kv : init_tot)
	{
		double const y = (init_frac.count(kv.first) != 0) ? init_frac[kv.first] : 0.0;
		init_class_mass[kv.first] = kv.second * y;
	}

	std::unordered_map<std::uint64_t, double> const final_class_mass =
		propagateForwardExtensive(init_class_mass, boundary_inflow_fraction, floor_fraction, nullptr);
	std::unordered_map<std::uint64_t, double> const final_total_mass =
		propagateForwardExtensive(init_tot, 1.0, 1.0, nullptr);

	std::unordered_map<std::uint64_t, double> final_frac;
	final_frac.reserve(final_total_mass.size());
	for(auto const& kv : final_total_mass)
	{
		double const m_tot = kv.second;
		double const m_cls = (final_class_mass.count(kv.first) != 0) ? final_class_mass.at(kv.first) : 0.0;
		final_frac[kv.first] = (m_tot > 0.0) ? (m_cls / m_tot) : 0.0;
	}
	return final_frac;
}

SubCellMixingMetrics MassTransferTracker::computeSubCellMixingMetrics(
	std::unordered_map<std::uint64_t, double> const& initial_cell_masses,
	std::unordered_map<std::uint64_t, double> const& terminal_cell_values,
	double boundary_value,
	double mixed_threshold) const
{
	std::unordered_map<std::uint64_t, double> const global_init_mass =
		MergeGlobalCellMap(initial_cell_masses);
	std::unordered_map<std::uint64_t, double> const global_term_vals =
		MergeGlobalCellMap(terminal_cell_values);
	std::unordered_map<std::uint64_t, double> const exact_back =
		propagateBackward(global_term_vals, boundary_value);

	// Aggregate local tracers (both active and exited) by their fork-time parent_cell_id.
	struct LocalParentAgg
	{
		double tracer_mass = 0.0;
		double weighted_terminal = 0.0;
		std::uint64_t count = 0;
	};
	std::unordered_map<std::uint64_t, LocalParentAgg> local_agg;

	for(MassTracer const& tr : tracers_)
	{
		if(tr.parent_cell_id == kFloorSourceCellId)
			continue;
		double const tv = (global_term_vals.count(tr.host_cell_id) != 0)
			? global_term_vals.at(tr.host_cell_id)
			: 0.0;
		LocalParentAgg& slot = local_agg[tr.parent_cell_id];
		slot.tracer_mass += tr.mass;
		slot.weighted_terminal += tr.mass * tv;
		++slot.count;
	}
	for(MassTracer const& tr : exited_tracers_)
	{
		if(tr.parent_cell_id == kFloorSourceCellId)
			continue;
		LocalParentAgg& slot = local_agg[tr.parent_cell_id];
		slot.tracer_mass += tr.mass;
		slot.weighted_terminal += tr.mass * boundary_value;
		++slot.count;
	}

	std::vector<ParentAggPacket> local_pkts;
	local_pkts.reserve(local_agg.size());
	for(auto const& kv : local_agg)
	{
		local_pkts.push_back(ParentAggPacket{
			kv.first, kv.second.tracer_mass, kv.second.weighted_terminal, kv.second.count});
	}
	std::sort(local_pkts.begin(), local_pkts.end(),
		[](ParentAggPacket const& a, ParentAggPacket const& b)
		{
			return a.parent_cell_id < b.parent_cell_id;
		});

	std::vector<ParentAggPacket> all_pkts = AllgatherSerializedVector(local_pkts);
	std::unordered_map<std::uint64_t, LocalParentAgg> global_agg;
	for(ParentAggPacket const& pkt : all_pkts)
	{
		LocalParentAgg& slot = global_agg[pkt.parent_cell_id];
		slot.tracer_mass += pkt.tracer_mass;
		slot.weighted_terminal += pkt.weighted_terminal;
		slot.count += pkt.tracer_count;
	}

	// Deterministic reduction over initial cells sorted by cell_id.
	std::vector<std::pair<std::uint64_t, double>> sorted_init(
		global_init_mass.begin(), global_init_mass.end());
	std::sort(sorted_init.begin(), sorted_init.end(),
		[](auto const& a, auto const& b) { return a.first < b.first; });

	SubCellMixingMetrics metrics;
	double sum_m = 0.0;
	double sum_mat = 0.0;
	double sum_mc = 0.0;
	double sum_abs_diff = 0.0;
	double sum_sq_diff = 0.0;
	double sum_expected_var = 0.0;
	double sum_mix_var = 0.0;
	double sum_mix_ent = 0.0;
	double sum_mixed_mass = 0.0;

	constexpr double kInvLn2 = 1.44269504088896340736;
	for(auto const& kv : sorted_init)
	{
		std::uint64_t const cid = kv.first;
		double const m = kv.second;
		if(!(m > 0.0))
			continue;
		double const f_mat = (exact_back.count(cid) != 0) ? exact_back.at(cid) : 0.0;
		double f_mc = 0.0;
		std::uint64_t n_tr = 0;
		auto const ag_it = global_agg.find(cid);
		if(ag_it != global_agg.end() && ag_it->second.tracer_mass > 0.0)
		{
			f_mc = ag_it->second.weighted_terminal / ag_it->second.tracer_mass;
			n_tr = ag_it->second.count;
		}

		sum_m += m;
		sum_mat += m * f_mat;
		sum_mc += m * f_mc;
		double const diff = f_mc - f_mat;
		sum_abs_diff += m * std::abs(diff);
		sum_sq_diff += m * diff * diff;

		double const f_clamped = std::clamp(f_mat, 0.0, 1.0);
		double const var_i = f_clamped * (1.0 - f_clamped);
		sum_mix_var += m * var_i;
		if(n_tr > 0)
			sum_expected_var += m * (var_i / static_cast<double>(n_tr));
		if(f_clamped > 1e-15 && f_clamped < 1.0 - 1e-15)
		{
			double const h_bits = -(f_clamped * std::log(f_clamped) +
				(1.0 - f_clamped) * std::log(1.0 - f_clamped)) * kInvLn2;
			sum_mix_ent += m * h_bits;
		}
		if(f_clamped > mixed_threshold && f_clamped < 1.0 - mixed_threshold)
			sum_mixed_mass += m;
	}

	metrics.total_initial_mass = sum_m;
	if(sum_m > 0.0)
	{
		metrics.matrix_weighted_mean = sum_mat / sum_m;
		metrics.mc_weighted_mean = sum_mc / sum_m;
		metrics.mean_abs_diff = sum_abs_diff / sum_m;
		metrics.rms_cell_diff = std::sqrt(sum_sq_diff / sum_m);
		metrics.expected_binomial_rms = std::sqrt(sum_expected_var / sum_m);
		metrics.mixing_variance = sum_mix_var / sum_m;
		metrics.mixing_entropy_bits = sum_mix_ent / sum_m;
		metrics.mixed_mass_fraction = sum_mixed_mass / sum_m;
	}
	return metrics;
}

MassBudgetSummary MassTransferTracker::computeGlobalMassBudget() const
{
	struct NeumaierSum
	{
		double sum = 0.0;
		double comp = 0.0;
		void add(double x) noexcept
		{
			double const t = sum + x;
			if(std::abs(sum) >= std::abs(x))
				comp += (sum - t) + x;
			else
				comp += (x - t) + sum;
			sum = t;
		}
		double value() const noexcept { return sum + comp; }
	};

	MassBudgetSummary local{};
	NeumaierSum active_sum;
	NeumaierSum exited_sum;
	std::array<NeumaierSum, kFateCount> active_cls_sum{};
	std::array<NeumaierSum, kFateCount> exited_cls_sum{};

	for(MassTracer const& tr : tracers_)
	{
		std::size_t const cls = (tr.fate_class < kFateCount)
			? static_cast<std::size_t>(tr.fate_class)
			: static_cast<std::size_t>(MassFateClass::Unk);
		++local.active_tracer_count;
		active_sum.add(tr.mass);
		active_cls_sum[cls].add(tr.mass);
	}
	for(MassTracer const& tr : exited_tracers_)
	{
		std::size_t const cls = (tr.fate_class < kFateCount)
			? static_cast<std::size_t>(tr.fate_class)
			: static_cast<std::size_t>(MassFateClass::Unk);
		++local.exited_tracer_count;
		exited_sum.add(tr.mass);
		exited_cls_sum[cls].add(tr.mass);
	}

	local.active_tracer_mass = active_sum.value();
	local.exited_tracer_mass = exited_sum.value();
	for(std::size_t c = 0; c < kFateCount; ++c)
	{
		local.active_class_mass[c] = active_cls_sum[c].value();
		local.exited_class_mass[c] = exited_cls_sum[c].value();
	}

	NeumaierSum untracked_floor_sum;
	for(auto const& kv : floor_mass_by_cell_)
		untracked_floor_sum.add(kv.second);
	double const untracked_floor = untracked_floor_sum.value();
	local.floor_mass_added = stats_.total_floor_mass_added;

	for(std::size_t c = 0; c < kFateCount; ++c)
		local.total_class_mass[c] = local.active_class_mass[c] + local.exited_class_mass[c];
	local.total_class_mass[static_cast<std::size_t>(MassFateClass::Unk)] += untracked_floor;
	local.total_mass = local.active_tracer_mass + local.exited_tracer_mass + untracked_floor;

#ifdef RICH_MPI
	std::uint64_t counts[2] = {local.active_tracer_count, local.exited_tracer_count};
	MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
	local.active_tracer_count = counts[0];
	local.exited_tracer_count = counts[1];

	constexpr std::size_t kDoubleCount = 4 + 3 * kFateCount;
	std::array<double, kDoubleCount> vals{};
	vals[0] = local.active_tracer_mass;
	vals[1] = local.exited_tracer_mass;
	vals[2] = local.floor_mass_added;
	vals[3] = local.total_mass;
	for(std::size_t c = 0; c < kFateCount; ++c)
	{
		vals[4 + c] = local.active_class_mass[c];
		vals[4 + kFateCount + c] = local.exited_class_mass[c];
		vals[4 + 2 * kFateCount + c] = local.total_class_mass[c];
	}
	MPI_Allreduce(MPI_IN_PLACE, vals.data(), static_cast<int>(kDoubleCount), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	local.active_tracer_mass = vals[0];
	local.exited_tracer_mass = vals[1];
	local.floor_mass_added = vals[2];
	local.total_mass = vals[3];
	for(std::size_t c = 0; c < kFateCount; ++c)
	{
		local.active_class_mass[c] = vals[4 + c];
		local.exited_class_mass[c] = vals[4 + kFateCount + c];
		local.total_class_mass[c] = vals[4 + 2 * kFateCount + c];
	}
#endif
	return local;
}

std::vector<std::uint8_t> MassTransferTracker::serializeCheckpoint() const
{
	if(in_transaction_)
		throw std::logic_error("MassTransferTracker::serializeCheckpoint cannot be called inside an uncommitted transaction");

	BinaryWriter w;
	w.writeRaw(kLocalCheckpointMagic.data(), kLocalCheckpointMagic.size());
	w.writePod(kCheckpointVersion);

	// Configuration
	w.writeBool(enabled_);
	w.writeBool(record_matrix_ledger_);
	w.writeBool(auto_commit_);
	w.writePod(rng_seed_);
	w.writePod(floor_tracer_target_mass_);

	// Committed step counters & stats
	w.writePod(next_step_id_);
	w.writePod(next_floor_tracer_seq_);
	w.writePod(stats_.committed_transactions);
	w.writePod(stats_.committed_hydro_substeps);
	w.writePod(stats_.committed_amr_splits);
	w.writePod(stats_.committed_amr_merges);
	w.writePod(stats_.committed_floor_events);
	w.writePod(stats_.local_face_hops);
	w.writePod(stats_.mpi_migrated_tracers);
	w.writePod(stats_.boundary_exit_tracer_count);
	w.writePod(stats_.capped_donor_events);
	w.writePod(stats_.total_interior_mass_transferred);
	w.writePod(stats_.total_boundary_outflow_mass);
	w.writePod(stats_.total_boundary_inflow_mass);
	w.writePod(stats_.total_floor_mass_added);
	w.writePod(stats_.boundary_exit_tracer_mass);

	// Active tracers (sorted by tracer_id for byte-level determinism)
	std::vector<MassTracer> sorted_active = tracers_;
	std::sort(sorted_active.begin(), sorted_active.end(),
		[](MassTracer const& a, MassTracer const& b) { return a.tracer_id < b.tracer_id; });
	w.writePod(static_cast<std::uint64_t>(sorted_active.size()));
	for(MassTracer const& t : sorted_active)
		w.writeTracer(t);

	// Exited tracers (sorted by tracer_id)
	std::vector<MassTracer> sorted_exited = exited_tracers_;
	std::sort(sorted_exited.begin(), sorted_exited.end(),
		[](MassTracer const& a, MassTracer const& b) { return a.tracer_id < b.tracer_id; });
	w.writePod(static_cast<std::uint64_t>(sorted_exited.size()));
	for(MassTracer const& t : sorted_exited)
		w.writeTracer(t);

	// Floor mass map (sorted by cell_id)
	std::vector<std::pair<std::uint64_t, double>> sorted_floors(
		floor_mass_by_cell_.begin(), floor_mass_by_cell_.end());
	std::sort(sorted_floors.begin(), sorted_floors.end(),
		[](auto const& a, auto const& b) { return a.first < b.first; });
	w.writePod(static_cast<std::uint64_t>(sorted_floors.size()));
	for(auto const& kv : sorted_floors)
	{
		w.writePod(kv.first);
		w.writePod(kv.second);
	}

	// Sparse committed step ledger
	w.writePod(static_cast<std::uint64_t>(committed_steps_.size()));
	for(CommittedStepMatrix const& step : committed_steps_)
	{
		w.writePod(step.step_id);
		w.writePod(step.substep_index);
		w.writePod(step.kind);
		w.writePod(step.time);
		w.writePod(step.dt);
		w.writePod(step.stage_weight);

		w.writePod(static_cast<std::uint64_t>(step.pre_cell_masses.size()));
		for(auto const& kv : step.pre_cell_masses)
		{
			w.writePod(kv.first);
			w.writePod(kv.second);
		}
		w.writePod(static_cast<std::uint64_t>(step.post_cell_masses.size()));
		for(auto const& kv : step.post_cell_masses)
		{
			w.writePod(kv.first);
			w.writePod(kv.second);
		}
		w.writePod(static_cast<std::uint64_t>(step.transfers.size()));
		for(MassTransferEntry const& e : step.transfers)
			w.writeTransferEntry(e);
	}

	std::uint64_t const checksum = Fnv1a64(w.bytes.data(), w.bytes.size());
	w.writePod(checksum);
	return std::move(w.bytes);
}

void MassTransferTracker::deserializeCheckpoint(std::vector<std::uint8_t> const& buffer)
{
	if(buffer.size() < kLocalCheckpointMagic.size() + sizeof(std::uint32_t) + sizeof(std::uint64_t))
		throw std::runtime_error("MassTransferTracker checkpoint buffer too small");

	std::size_t const payload_len = buffer.size() - sizeof(std::uint64_t);
	std::uint64_t stored_checksum = 0;
	std::memcpy(&stored_checksum, buffer.data() + payload_len, sizeof(stored_checksum));
	std::uint64_t const computed_checksum = Fnv1a64(buffer.data(), payload_len);
	if(stored_checksum != computed_checksum)
		throw std::runtime_error("MassTransferTracker checkpoint checksum mismatch");

	BinaryReader r(buffer.data(), payload_len);
	std::array<char, 8> magic{};
	r.readRaw(magic.data(), magic.size());
	if(magic != kLocalCheckpointMagic)
		throw std::runtime_error("MassTransferTracker checkpoint invalid magic header");
	std::uint32_t const version = r.readPod<std::uint32_t>();
	if(version != kCheckpointVersion)
		throw std::runtime_error("MassTransferTracker checkpoint unsupported version");

	MassTransferTracker restored;
	restored.enabled_ = r.readBool();
	restored.record_matrix_ledger_ = r.readBool();
	restored.auto_commit_ = r.readBool();
	restored.rng_seed_ = r.readPod<std::uint64_t>();
	restored.floor_tracer_target_mass_ = r.readPod<double>();

	restored.next_step_id_ = r.readPod<std::uint64_t>();
	restored.next_floor_tracer_seq_ = r.readPod<std::uint64_t>();
	restored.stats_.committed_transactions = r.readPod<std::uint64_t>();
	restored.stats_.committed_hydro_substeps = r.readPod<std::uint64_t>();
	restored.stats_.committed_amr_splits = r.readPod<std::uint64_t>();
	restored.stats_.committed_amr_merges = r.readPod<std::uint64_t>();
	restored.stats_.committed_floor_events = r.readPod<std::uint64_t>();
	restored.stats_.local_face_hops = r.readPod<std::uint64_t>();
	restored.stats_.mpi_migrated_tracers = r.readPod<std::uint64_t>();
	restored.stats_.boundary_exit_tracer_count = r.readPod<std::uint64_t>();
	restored.stats_.capped_donor_events = r.readPod<std::uint64_t>();
	restored.stats_.total_interior_mass_transferred = r.readPod<double>();
	restored.stats_.total_boundary_outflow_mass = r.readPod<double>();
	restored.stats_.total_boundary_inflow_mass = r.readPod<double>();
	restored.stats_.total_floor_mass_added = r.readPod<double>();
	restored.stats_.boundary_exit_tracer_mass = r.readPod<double>();

	std::uint64_t const n_active = r.readPod<std::uint64_t>();
	restored.tracers_.resize(static_cast<std::size_t>(n_active));
	for(std::size_t i = 0; i < restored.tracers_.size(); ++i)
		restored.tracers_[i] = r.readTracer();

	std::uint64_t const n_exited = r.readPod<std::uint64_t>();
	restored.exited_tracers_.resize(static_cast<std::size_t>(n_exited));
	for(std::size_t i = 0; i < restored.exited_tracers_.size(); ++i)
		restored.exited_tracers_[i] = r.readTracer();

	std::uint64_t const n_floors = r.readPod<std::uint64_t>();
	restored.floor_mass_by_cell_.reserve(static_cast<std::size_t>(n_floors));
	for(std::uint64_t i = 0; i < n_floors; ++i)
	{
		std::uint64_t const cid = r.readPod<std::uint64_t>();
		double const m = r.readPod<double>();
		restored.floor_mass_by_cell_[cid] = m;
	}

	std::uint64_t const n_steps = r.readPod<std::uint64_t>();
	restored.committed_steps_.resize(static_cast<std::size_t>(n_steps));
	for(std::size_t s = 0; s < restored.committed_steps_.size(); ++s)
	{
		CommittedStepMatrix& step = restored.committed_steps_[s];
		step.step_id = r.readPod<std::uint64_t>();
		step.substep_index = r.readPod<std::uint64_t>();
		step.kind = r.readPod<std::uint8_t>();
		step.time = r.readPod<double>();
		step.dt = r.readPod<double>();
		step.stage_weight = r.readPod<double>();

		std::uint64_t const n_pre = r.readPod<std::uint64_t>();
		step.pre_cell_masses.resize(static_cast<std::size_t>(n_pre));
		for(std::size_t i = 0; i < step.pre_cell_masses.size(); ++i)
		{
			std::uint64_t const cid = r.readPod<std::uint64_t>();
			double const m = r.readPod<double>();
			step.pre_cell_masses[i] = {cid, m};
		}

		std::uint64_t const n_post = r.readPod<std::uint64_t>();
		step.post_cell_masses.resize(static_cast<std::size_t>(n_post));
		for(std::size_t i = 0; i < step.post_cell_masses.size(); ++i)
		{
			std::uint64_t const cid = r.readPod<std::uint64_t>();
			double const m = r.readPod<double>();
			step.post_cell_masses[i] = {cid, m};
		}

		std::uint64_t const n_tr = r.readPod<std::uint64_t>();
		step.transfers.resize(static_cast<std::size_t>(n_tr));
		for(std::size_t i = 0; i < step.transfers.size(); ++i)
			step.transfers[i] = r.readTransferEntry();
	}

	if(r.remaining() != 0)
		throw std::runtime_error("MassTransferTracker checkpoint has trailing unconsumed bytes");

	*this = std::move(restored);
}

void MassTransferTracker::saveLocalCheckpoint(std::ostream& out) const
{
	std::vector<std::uint8_t> const bytes = serializeCheckpoint();
	std::uint64_t const sz = static_cast<std::uint64_t>(bytes.size());
	out.write(reinterpret_cast<char const*>(&sz), sizeof(sz));
	if(!bytes.empty())
		out.write(reinterpret_cast<char const*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
	if(!out)
		throw std::runtime_error("MassTransferTracker::saveLocalCheckpoint write failed");
}

void MassTransferTracker::loadLocalCheckpoint(std::istream& in)
{
	std::uint64_t sz = 0;
	in.read(reinterpret_cast<char*>(&sz), sizeof(sz));
	if(!in)
		throw std::runtime_error("MassTransferTracker::loadLocalCheckpoint failed reading size");
	std::vector<std::uint8_t> bytes(static_cast<std::size_t>(sz));
	if(sz > 0)
		in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(sz));
	if(!in)
		throw std::runtime_error("MassTransferTracker::loadLocalCheckpoint failed reading payload");
	deserializeCheckpoint(bytes);
}

void MassTransferTracker::saveCheckpointFile(std::string const& filepath) const
{
	std::vector<std::uint8_t> const local_buf = serializeCheckpoint();
	int my_rank = 0;
	int nprocs = 1;
	GetMpiRankAndSize(my_rank, nprocs);
	(void)my_rank;
	(void)nprocs;

#ifdef RICH_MPI
	if(local_buf.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
		throw std::overflow_error("MassTransferTracker checkpoint exceeds MPI INT_MAX");
	int const local_len = static_cast<int>(local_buf.size());
	std::vector<int> recv_counts(static_cast<std::size_t>(nprocs), 0);
	MPI_Gather(&local_len, 1, MPI_INT, recv_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);

	std::vector<int> displs(static_cast<std::size_t>(nprocs), 0);
	std::size_t total_bytes = 0;
	if(my_rank == 0)
	{
		for(int r = 0; r < nprocs; ++r)
		{
			std::size_t const ur = static_cast<std::size_t>(r);
			displs[ur] = static_cast<int>(total_bytes);
			total_bytes += static_cast<std::size_t>(recv_counts[ur]);
		}
	}
	std::vector<std::uint8_t> gathered(my_rank == 0 ? std::max<std::size_t>(total_bytes, 1) : 1, 0);
	std::uint8_t dummy = 0;
	std::uint8_t const* send_ptr = (local_len > 0) ? local_buf.data() : &dummy;
	MPI_Gatherv(
		send_ptr, local_len, MPI_BYTE,
		gathered.data(), recv_counts.data(), displs.data(), MPI_BYTE,
		0, MPI_COMM_WORLD);

	int write_error = 0;
	if(my_rank == 0)
	{
		BinaryWriter archive;
		archive.writeRaw(kArchiveCheckpointMagic.data(), kArchiveCheckpointMagic.size());
		archive.writePod(kCheckpointVersion);
		archive.writePod(static_cast<std::uint32_t>(nprocs));
		for(int r = 0; r < nprocs; ++r)
		{
			std::size_t const ur = static_cast<std::size_t>(r);
			archive.writePod(static_cast<std::uint64_t>(recv_counts[ur]));
		}
		archive.writeRaw(gathered.data(), total_bytes);
		std::uint64_t const checksum = Fnv1a64(archive.bytes.data(), archive.bytes.size());
		archive.writePod(checksum);

		std::ofstream ofs(filepath, std::ios::binary | std::ios::trunc);
		if(!ofs)
			write_error = 1;
		else
		{
			ofs.write(reinterpret_cast<char const*>(archive.bytes.data()),
				static_cast<std::streamsize>(archive.bytes.size()));
			ofs.flush();
			if(!ofs)
				write_error = 1;
		}
	}
	MPI_Bcast(&write_error, 1, MPI_INT, 0, MPI_COMM_WORLD);
	if(write_error != 0)
		throw std::runtime_error("MassTransferTracker::saveCheckpointFile failed to write " + filepath);
#else
	BinaryWriter archive;
	archive.writeRaw(kArchiveCheckpointMagic.data(), kArchiveCheckpointMagic.size());
	archive.writePod(kCheckpointVersion);
	archive.writePod(static_cast<std::uint32_t>(1u));
	archive.writePod(static_cast<std::uint64_t>(local_buf.size()));
	archive.writeRaw(local_buf.data(), local_buf.size());
	std::uint64_t const checksum = Fnv1a64(archive.bytes.data(), archive.bytes.size());
	archive.writePod(checksum);

	std::ofstream ofs(filepath, std::ios::binary | std::ios::trunc);
	if(!ofs)
		throw std::runtime_error("MassTransferTracker::saveCheckpointFile failed to open " + filepath);
	ofs.write(reinterpret_cast<char const*>(archive.bytes.data()),
		static_cast<std::streamsize>(archive.bytes.size()));
	ofs.flush();
	if(!ofs)
		throw std::runtime_error("MassTransferTracker::saveCheckpointFile failed to write " + filepath);
#endif
}

void MassTransferTracker::loadCheckpointFile(std::string const& filepath)
{
	int my_rank = 0;
	int nprocs = 1;
	GetMpiRankAndSize(my_rank, nprocs);

	std::vector<std::uint8_t> all_payload;
	std::vector<int> send_counts(static_cast<std::size_t>(nprocs), 0);
	std::vector<int> displs(static_cast<std::size_t>(nprocs), 0);
	int read_error = 0;
	std::string error_msg;

	if(my_rank == 0)
	{
		try
		{
			std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
			if(!ifs)
				throw std::runtime_error("Could not open checkpoint file " + filepath);
			std::streamsize const file_sz = ifs.tellg();
			if(file_sz < static_cast<std::streamsize>(kArchiveCheckpointMagic.size() + sizeof(std::uint32_t) * 2 + sizeof(std::uint64_t)))
				throw std::runtime_error("Checkpoint archive too small");
			ifs.seekg(0, std::ios::beg);
			std::vector<std::uint8_t> raw(static_cast<std::size_t>(file_sz));
			if(!ifs.read(reinterpret_cast<char*>(raw.data()), file_sz))
				throw std::runtime_error("Failed reading checkpoint archive");

			std::size_t const body_len = raw.size() - sizeof(std::uint64_t);
			std::uint64_t stored_checksum = 0;
			std::memcpy(&stored_checksum, raw.data() + body_len, sizeof(stored_checksum));
			if(stored_checksum != Fnv1a64(raw.data(), body_len))
				throw std::runtime_error("Checkpoint archive checksum mismatch");

			BinaryReader r(raw.data(), body_len);
			std::array<char, 8> magic{};
			r.readRaw(magic.data(), magic.size());
			if(magic != kArchiveCheckpointMagic)
				throw std::runtime_error("Checkpoint archive magic mismatch");
			std::uint32_t const version = r.readPod<std::uint32_t>();
			if(version != kCheckpointVersion)
				throw std::runtime_error("Checkpoint archive version mismatch");
			std::uint32_t const saved_ranks = r.readPod<std::uint32_t>();
			if(saved_ranks != static_cast<std::uint32_t>(nprocs))
				throw std::runtime_error("Checkpoint archive rank count mismatch");

			std::size_t total = 0;
			for(int rk = 0; rk < nprocs; ++rk)
			{
				std::size_t const ur = static_cast<std::size_t>(rk);
				std::uint64_t const rlen = r.readPod<std::uint64_t>();
				if(rlen > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
					throw std::overflow_error("Rank checkpoint exceeds INT_MAX");
				send_counts[ur] = static_cast<int>(rlen);
				displs[ur] = static_cast<int>(total);
				total += static_cast<std::size_t>(rlen);
			}
			all_payload.resize(total);
			r.readRaw(all_payload.data(), total);
			if(r.remaining() != 0)
				throw std::runtime_error("Checkpoint archive has trailing bytes");
		}
		catch(std::exception const& ex)
		{
			read_error = 1;
			error_msg = ex.what();
		}
	}

#ifdef RICH_MPI
	MPI_Bcast(&read_error, 1, MPI_INT, 0, MPI_COMM_WORLD);
	if(read_error != 0)
		throw std::runtime_error(my_rank == 0 ? error_msg : "MassTransferTracker::loadCheckpointFile failed on rank 0");

	int local_len = 0;
	MPI_Scatter(send_counts.data(), 1, MPI_INT, &local_len, 1, MPI_INT, 0, MPI_COMM_WORLD);
	std::vector<std::uint8_t> local_buf(static_cast<std::size_t>(local_len), 0);
	std::uint8_t dummy = 0;
	std::uint8_t const* send_ptr = (my_rank == 0 && !all_payload.empty()) ? all_payload.data() : &dummy;
	std::uint8_t* recv_ptr = (local_len > 0) ? local_buf.data() : &dummy;
	MPI_Scatterv(
		send_ptr, send_counts.data(), displs.data(), MPI_BYTE,
		recv_ptr, local_len, MPI_BYTE,
		0, MPI_COMM_WORLD);
	deserializeCheckpoint(local_buf);
#else
	if(read_error != 0)
		throw std::runtime_error(error_msg);
	deserializeCheckpoint(all_payload);
#endif
}

void MassTransferTracker::canonicalizeTracerStorage()
{
	auto const less_id = [](MassTracer const& a, MassTracer const& b)
	{
		return a.tracer_id < b.tracer_id;
	};
	if(!std::is_sorted(tracers_.begin(), tracers_.end(), less_id))
		std::sort(tracers_.begin(), tracers_.end(), less_id);
	if(!std::is_sorted(exited_tracers_.begin(), exited_tracers_.end(), less_id))
		std::sort(exited_tracers_.begin(), exited_tracers_.end(), less_id);
}
