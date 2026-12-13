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
