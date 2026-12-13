#ifndef EXCHANGE_CHAIN_HPP
#define EXCHANGE_CHAIN_HPP

#ifdef RICH_MPI

#include "mpi_commands.hpp"

class ExchangeChain
{
public:
    //! \brief For each point, by its index: (rank, index there)
    using Transfers = std::vector<std::pair<rank_t, size_t>>;

    ExchangeChain(const MPI_Comm &comm = MPI_COMM_WORLD);

    void Reset(size_t num);

    void Exchange(const std::vector<rank_t> &ranks, const std::vector<std::vector<size_t>> &indices, const std::vector<size_t> &localIndices);

    inline const std::pair<rank_t, size_t> &GetOrigin(size_t currentIndex) const{return this->globalTransferOrigins.at(currentIndex);};

    inline const std::pair<rank_t, size_t> &GetTarget(size_t oldIndex) const{return this->globalTransfer.at(oldIndex);};

    inline size_t GetNorg(void) const{return this->globalTransfer.size();};

    inline const Transfers &GetTranslationMap(void) const{return this->globalTransfer;};

    inline const Transfers &GetReversedTranslationMap(void) const{return this->globalTransferOrigins;};

    ExchangeChain Reverse(void) const;
    
private:
    MPI_Comm comm;
    rank_t rank, size;
    Transfers globalTransfer; // original index -> (now rank, now index in rank)
    Transfers globalTransferOrigins; // index now [after last transfer] -> (origin rank, origin index in rank)
    Transfers lastTransfer; // index [before last transfer] -> (now rank, now index in rank)
    Transfers origins; // index now [after last transfer] -> (origin rank, origin index in rank)

    void UpdateTransferMap(const std::vector<rank_t> &ranks, const std::vector<std::vector<size_t>> &indices, const std::vector<size_t> &localIndices);

    bool KeepsMaps(const std::vector<rank_t> &ranks, const std::vector<size_t> &localIndices) const;

    void ExchangeAll(const std::vector<rank_t> &ranks, const std::vector<std::vector<size_t>> &indices, const std::vector<size_t> &localIndices);
};

template<typename T, typename Index_T = size_t>
void MPI_exchange_data(const ExchangeChain &chain, std::vector<T> &data)
{
    rank_t myRank, worldSize;
    MPI_Comm_rank(MPI_COMM_WORLD, &myRank);
    MPI_Comm_size(MPI_COMM_WORLD, &worldSize);

    if(chain.GetNorg() == 0)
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

    data.clear();
    data.insert(data.end(), received[myRank].cbegin(), received[myRank].cend());
    for(rank_t r = 0; r < worldSize; r++)
    {
        if(r != myRank)
            data.insert(data.end(), received[r].cbegin(), received[r].cend());
    }
    conditional_shrink(data);
}

#endif // RICH_MPI

#endif // EXCHANGE_CHAIN_HPP