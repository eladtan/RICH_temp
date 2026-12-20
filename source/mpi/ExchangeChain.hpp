#ifndef EXCHANGE_CHAIN_HPP
#define EXCHANGE_CHAIN_HPP

#ifdef RICH_MPI

#include <algorithm>
#include "mpi_commands.hpp"

class ExchangeChain
{
public:
    //! \brief For each point, by its index: (rank, index there)
    using Transfers = std::vector<std::pair<rank_t, size_t>>;

    ExchangeChain(const MPI_Comm &comm = MPI_COMM_WORLD);

    inline bool Started(void) const { return this->started; }

    static size_t PointsBefore(const std::vector<std::vector<size_t>> &sent, const std::vector<size_t> &kept);

    void Reset(size_t num);

    void Exchange(const std::vector<rank_t> &ranks, const std::vector<std::vector<size_t>> &indices, const std::vector<size_t> &localIndices);

    void Append(const ExchangeChain &other);

    inline const std::pair<rank_t, size_t> &GetOrigin(size_t currentIndex) const{return this->globalTransferOrigins.at(currentIndex);};

    inline const std::pair<rank_t, size_t> &GetTarget(size_t oldIndex) const{return this->globalTransfer.at(oldIndex);};

    inline size_t GetNorg(void) const{return this->globalTransfer.size();};

    inline const Transfers &GetTranslationMap(void) const{return this->globalTransfer;};

    inline const Transfers &GetReversedTranslationMap(void) const{return this->globalTransferOrigins;};

    ExchangeChain Reverse(void) const;
    
private:
    MPI_Comm comm;
    rank_t rank, size;
    bool started = false;
    Transfers globalTransfer; // original index -> (now rank, now index in rank)
    Transfers globalTransferOrigins; // index now [after last transfer] -> (origin rank, origin index in rank)
    Transfers lastTransfer; // index [before last transfer] -> (now rank, now index in rank)
    Transfers origins; // index now [after last transfer] -> (origin rank, origin index in rank)

    void UpdateTransferMap(const std::vector<rank_t> &ranks, const std::vector<std::vector<size_t>> &indices, const std::vector<size_t> &localIndices);

    bool KeepsMaps(const std::vector<rank_t> &ranks, const std::vector<size_t> &localIndices) const;

    void ExchangeAll(const std::vector<rank_t> &ranks, const std::vector<std::vector<size_t>> &indices, const std::vector<size_t> &localIndices);

    void ComposeLastTransfer(void);
};

template<typename T, typename Index_T = size_t>
void MPI_exchange_data(const ExchangeChain &chain, std::vector<T> &data)
{
    rank_t worldSize;
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    if(not chain.Started())
    {
        return;
    }

    const ExchangeChain::Transfers &targets = chain.GetTranslationMap();

    std::vector<std::vector<T>> toSend(worldSize);
    for(size_t index = 0; index < targets.size(); ++index)
    {
        toSend[targets[index].first].push_back(data[index]);
    }

    std::vector<std::vector<T>> received = MPI_Exchange_all_to_all(toSend, MPI_COMM_WORLD);

    const ExchangeChain::Transfers &origins = chain.GetReversedTranslationMap();
    std::vector<std::vector<std::pair<size_t, size_t>>> recvSlots(worldSize);
    for(size_t newIndex = 0; newIndex < origins.size(); ++newIndex)
    {
        recvSlots[origins[newIndex].first].emplace_back(origins[newIndex].second, newIndex);
    }
    std::vector<T> reordered(origins.size());
    for(rank_t r = 0; r < worldSize; ++r)
    {
        auto &slots = recvSlots[r];
        std::sort(slots.begin(), slots.end(),
                  [](const std::pair<size_t, size_t> &a, const std::pair<size_t, size_t> &b)
                  {
                      return a.first < b.first;
                  });
        for(size_t k = 0; k < slots.size(); ++k)
        {
            reordered[slots[k].second] = std::move(received[r][k]);
        }
    }
    data.swap(reordered);
    conditional_shrink(data);
}

#endif // RICH_MPI

#endif // EXCHANGE_CHAIN_HPP