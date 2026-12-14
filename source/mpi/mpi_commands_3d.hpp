#ifndef MPI_COMMANDS_3D_HPP
#define MPI_COMMANDS_3D_HPP

#ifdef RICH_MPI

#include <mpi.h>
#include <vector>
#include "3D/tessellation/Tessellation3D.hpp"
#include <mpi_utils/serialize/Serializer.hpp>
#include "misc/utils.hpp"
#include "VOLT/Host.hpp"
#include <type_traits>
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <string>
#include "misc/universal_error.hpp"

namespace rich_mpi_3d_detail {
// Keeps data[keep[0]], data[keep[1]], ... in that order (the kept elements are distinct, so they move in parallel)
template<class T>
inline void compact_to_indices_exact_order(std::vector<T>& data,
                                           const std::vector<size_t>& keep)
{
    static_assert(std::is_default_constructible_v<T> && std::is_move_assignable_v<T>,
                  "MPI_exchange_data: the exchanged type must be default constructible and move assignable");
    static_assert(!std::is_same_v<T, bool>, "MPI_exchange_data: std::vector<bool> packs bits, which threads cannot write apart");
    std::vector<T> tmp(keep.size());
    VOLT::HostParallelFor(keep.size(), [&](size_t i)
    {
        tmp[i] = std::move(data[keep[i]]);
    });
    data.swap(tmp);
}

/* Types every value of which serializes to the same number of bytes, so that a rank knows the size of each ghost
   message from its ghost list. Trivially copyable types are; a type with dump and load says so with
   static constexpr bool fixed_wire_size = true. */
template<class T, class = void>
struct declares_fixed_wire_size : std::false_type {};

template<class T>
struct declares_fixed_wire_size<T, std::enable_if_t<T::fixed_wire_size>> : std::true_type {};

template<class T>
inline constexpr bool fixed_wire_size_v = not std::is_same_v<T, bool> and
    (is_serializable_v<T> ? declares_fixed_wire_size<T>::value : std::is_trivially_copyable_v<T>);

//! \brief The ghost exchanges' own communicator: no receive elsewhere (MPI_ANY_SOURCE, MPI_ANY_TAG) takes their messages
inline MPI_Comm HaloComm(void)
{
    static const MPI_Comm comm = []()
    {
        MPI_Comm dup;
        MPI_Comm_dup(MPI_COMM_WORLD, &dup);
        return dup;
    }();
    return comm;
}

//! \brief RICH_HALO_EXCHANGE=0 sends the ghosts as the other exchanges do (probe, then a barrier), for comparison
inline bool HaloEnabled(void)
{
    static const bool enabled = []()
    {
        const char *value = std::getenv("RICH_HALO_EXCHANGE");
        return value == nullptr or std::string(value) != "0";
    }();
    return enabled;
}

/* The ghosts' values from their owners, when each value has the same size: the receives are posted first, from the
   correspondents themselves and with the sizes the ghost lists give, so there is no probe and no closing barrier. The
   values are made as the general exchange makes them (a new T, loaded, then assigned), so the ghosts are the same. */
template<class T, class ForEachCorrespondent>
void ExchangeFixedSizeGhosts(const Tessellation3D& tess, std::vector<T>& cells, const size_t extent, const T &example_cell,
                             const ForEachCorrespondent &forEachCorrespondent)
{
    const std::vector<rank_t> &correspondents = tess.GetDuplicatedProcs();
    const std::vector<std::vector<size_t>> &sent = tess.GetDuplicatedPoints();
    const std::vector<std::vector<size_t>> &ghosts = tess.GetGhostIndeces();
    const size_t n = correspondents.size();
    if(sent.size() != n or ghosts.size() != n)
        throw UniversalError("MPI_exchange_data: the ghost lists do not match the correspondents");
    Serializer sample;
    const size_t wire = sample.insert(T()); // the bytes of every value
    const MPI_Comm comm = HaloComm();

    std::vector<Serializer> outgoing(n), incoming(n);
    std::vector<MPI_Request> receives(n, MPI_REQUEST_NULL), sends(n, MPI_REQUEST_NULL);
    for(size_t i = 0; i < n; ++i)
    {
        const size_t bytes = ghosts[i].size() * extent * wire;
        if(bytes > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw UniversalError("MPI_exchange_data: a ghost message exceeds INT_MAX bytes");
        incoming[i].resize(bytes);
        MPI_Irecv(incoming[i].getData(), static_cast<int>(bytes), MPI_BYTE, correspondents[i], 0, comm, &receives[i]);
    }

    std::vector<char> wrongSize(n, 0);
    forEachCorrespondent(n, [&](std::size_t i)
    {
        const size_t bytes = outgoing[i].insert_all_indexed(cells, sent[i], extent);
        wrongSize[i] = bytes != sent[i].size() * extent * wire or bytes > static_cast<size_t>(std::numeric_limits<int>::max());
    });
    if(std::find(wrongSize.begin(), wrongSize.end(), 1) != wrongSize.end())
        throw UniversalError("MPI_exchange_data: a value of a fixed-size type serialized to another size");
    for(size_t i = 0; i < n; ++i)
    {
        MPI_Isend(outgoing[i].getData(), static_cast<int>(outgoing[i].size()), MPI_BYTE, correspondents[i], 0, comm,
                  &sends[i]);
    }

    std::vector<MPI_Status> statuses(n);
    if(n > 0)
        MPI_Waitall(static_cast<int>(n), receives.data(), statuses.data());
    for(size_t i = 0; i < n; ++i)
    {
        int count = 0;
        MPI_Get_count(&statuses[i], MPI_BYTE, &count);
        if(static_cast<size_t>(count) != incoming[i].size())
        {
            UniversalError eo("MPI_exchange_data: a correspondent sent another number of ghosts than the ghost list has");
            eo.addEntry("Correspondent", correspondents[i]);
            eo.addEntry("Bytes expected", incoming[i].size());
            eo.addEntry("Bytes received", count);
            throw eo;
        }
    }

    cells.resize(tess.GetTotalPointNumber() * extent, example_cell);
    forEachCorrespondent(n, [&](std::size_t i)
    {
        size_t offset = 0;
        for(size_t j = 0; j < ghosts[i].size(); ++j)
        {
            for(size_t k = 0; k < extent; ++k)
            {
                T value = T();
                offset += incoming[i].extract(value, offset);
                cells.at(ghosts[i][j] * extent + k) = value;
            }
        }
    });
    if(n > 0)
        MPI_Waitall(static_cast<int>(n), sends.data(), MPI_STATUSES_IGNORE);
}

} // namespace rich_mpi_3d_detail
#include "misc/memory_profile.hpp"

/*!
\brief Sends and revs data
\param tess The tessellation
\param cells The data to send/recv
\param ghost_or_sent True for ghost cells false for sent cells.
*/
template<class T>
inline void MPI_exchange_data(const Tessellation3D& tess, std::vector<T>& cells, bool ghost_or_sent, const size_t extent = 1, const T *example_cell = nullptr)
{
	MEMORY_PROFILE_SCOPE("MPI exchange");
	T default_cell_storage{};
	if(example_cell == nullptr)
	{
		if(!cells.empty())
			example_cell = &cells[0];
		else
			example_cell = &default_cell_storage;
	}

	const std::vector<rank_t> &correspondents = (ghost_or_sent)? tess.GetDuplicatedProcs() : tess.GetSentProcs();
	const std::vector<std::vector<size_t>> &indices = (ghost_or_sent)? tess.GetDuplicatedPoints() : tess.GetSentPoints();
	// one correspondent per task: packing, unpacking and copying into cells (each correspondent's cells are its own;
	// std::vector<bool> packs bits, which threads cannot write apart)
	const bool parallel = not std::is_same_v<T, bool>;
	const auto forEachCorrespondent = [parallel](std::size_t n, const auto &task)
	{
		VOLT::HostParallelFor("rich.hydro.exchange", n, task, parallel, VOLT::Sched::Dynamic);
	};
	if constexpr(rich_mpi_3d_detail::fixed_wire_size_v<T>)
	{
		if(ghost_or_sent and rich_mpi_3d_detail::HaloEnabled())
		{
			rich_mpi_3d_detail::ExchangeFixedSizeGhosts(tess, cells, extent, *example_cell, forEachCorrespondent);
			return;
		}
	}

	std::vector<std::vector<T>> exchange = MPI_exchange_data_indexed(correspondents, cells, indices, extent, forEachCorrespondent);
	for(const std::vector<T> &data : exchange)
	{
		if(data.size() % extent != 0)
		{
			throw UniversalError("Extent size does not match");
		}
	}
	if(ghost_or_sent)
	{
		const std::vector<std::vector<size_t>> &ghost_indices = tess.GetGhostIndeces();
		cells.resize(tess.GetTotalPointNumber() * extent, *example_cell);
		forEachCorrespondent(correspondents.size(), [&](std::size_t i)
		{
			const std::vector<T> &data = exchange[i];
			for(size_t j = 0; j < data.size() / extent; ++j)
			{
				for(size_t k = 0; k < extent; ++k)
					cells.at(ghost_indices.at(i).at(j) * extent + k) = data[j * extent + k];
			}
		});
	}
	else
	{
		rich_mpi_3d_detail::compact_to_indices_exact_order(cells, tess.GetSelfIndex());
		// the received cells follow the kept ones, correspondent after correspondent
		std::vector<size_t> offsets(correspondents.size() + 1, cells.size());
		for(size_t i = 0; i < correspondents.size(); ++i)
		{
			offsets[i + 1] = offsets[i] + exchange[i].size();
		}
		cells.resize(offsets.back());
		forEachCorrespondent(correspondents.size(), [&](std::size_t i)
		{
			std::move(exchange[i].begin(), exchange[i].end(), cells.begin() + offsets[i]);
		});
		conditional_shrink(cells);
	}
}

template<class T>
inline std::vector<std::vector<T>> MPI_exchange_data(const Tessellation3D& tess, std::vector<std::vector<T>>& data)
{
    const std::vector<rank_t> &correspondents = tess.GetDuplicatedProcs();
    return MPI_exchange_data(correspondents, data);
}

#endif // RICH_MPI

#endif // MPI_COMMANDS_3D_HPP
