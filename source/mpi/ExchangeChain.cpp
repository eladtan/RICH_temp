#ifdef RICH_MPI

#include "ExchangeChain.hpp"

ExchangeChain::ExchangeChain(const MPI_Comm &comm) : comm(comm)
{
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
}

size_t ExchangeChain::PointsBefore(const std::vector<std::vector<size_t>> &sent, const std::vector<size_t> &kept)
{
    size_t pointsBefore = kept.size();
    for(const std::vector<size_t> &vec : sent)
    {
        pointsBefore += vec.size();
    }
    return pointsBefore;
}

void ExchangeChain::Reset(size_t num)
{
    this->started = true;
    this->lastTransfer.resize(num);
    for(size_t i = 0; i < num; i++)
    {
        this->lastTransfer[i] = {this->rank, i};
    }
    this->globalTransfer = this->lastTransfer;
    this->globalTransferOrigins = this->lastTransfer;
    this->origins = this->lastTransfer;
}

void ExchangeChain::UpdateTransferMap(const std::vector<rank_t> &ranks, const std::vector<std::vector<size_t>> &indices, const std::vector<size_t> &localIndices)
{
    std::vector<size_t> sendAmounts(this->size, 0);
    for(size_t i = 0; i < ranks.size(); i++)
    {
        rank_t _rank = ranks[i];
        sendAmounts[_rank] = indices[i].size();
    }

    std::vector<size_t> recvAmounts(this->size);
    MPI_Alltoall(sendAmounts.data(), 1, MPI_UNSIGNED_LONG_LONG, recvAmounts.data(), 1, MPI_UNSIGNED_LONG_LONG, comm);

    std::vector<size_t> offsets(this->size, 0);
    size_t currentOffset = localIndices.size();
    for(size_t i = 0; i < ranks.size(); i++)
    {
        rank_t _rank = ranks[i];
        offsets[_rank] = currentOffset;
        currentOffset += recvAmounts[_rank];
    }

    std::vector<size_t> otherRanksOffsets(this->size, 0);
    MPI_Alltoall(offsets.data(), 1, MPI_UNSIGNED_LONG_LONG, otherRanksOffsets.data(), 1, MPI_UNSIGNED_LONG_LONG, comm);

    // Every point before the transfer either stays or is sent
    const size_t pointsBefore = ExchangeChain::PointsBefore(indices, localIndices);
    this->lastTransfer.resize(pointsBefore);
    for(size_t i = 0; i < localIndices.size(); i++)
    {
        size_t index = localIndices[i];
        this->lastTransfer.at(index) = std::make_pair(this->rank, i);
    }
    for(size_t i = 0; i < ranks.size(); i++)
    {
        rank_t _rank = ranks[i];
        size_t rankOffset = otherRanksOffsets[_rank];
        for(size_t j = 0; j < indices[i].size(); j++)
        {
            size_t index = indices[i][j];
            this->lastTransfer.at(index) = std::make_pair(_rank, rankOffset + j);
        }
    }
}

ExchangeChain ExchangeChain::Reverse(void) const
{
    ExchangeChain reversed(this->comm);
    reversed.started = this->started;
    reversed.globalTransfer = this->globalTransferOrigins;
    reversed.globalTransferOrigins = this->globalTransfer;
    reversed.lastTransfer = this->origins;
    reversed.origins = this->lastTransfer;
    return reversed;
}

// On one rank, when no point moved (the local indices are 0, 1, ...) and the last
// transfer did not move any either, Exchange would rebuild the same maps: the last
// transfer and the origins stay the identity and the global maps stay as they are
bool ExchangeChain::KeepsMaps(const std::vector<rank_t> &ranks, const std::vector<size_t> &localIndices) const
{
    const size_t n = localIndices.size();
    if(this->size != 1 or not ranks.empty() or this->lastTransfer.size() != n or this->origins.size() != n or
       this->globalTransferOrigins.size() != n or this->globalTransfer.size() != n)
    {
        return false;
    }
    for(size_t i = 0; i < n; ++i)
    {
        if(localIndices[i] != i)
        {
            return false;
        }
    }
    const auto isIdentity = [this](const Transfers &transfers)
    {
        for(size_t i = 0; i < transfers.size(); ++i)
        {
            if(transfers[i].first != this->rank or transfers[i].second != i)
            {
                return false;
            }
        }
        return true;
    };
    return isIdentity(this->lastTransfer) and isIdentity(this->origins);
}

void ExchangeChain::Exchange(const std::vector<rank_t> &ranks, const std::vector<std::vector<size_t>> &indices, const std::vector<size_t> &localIndices)
{
    if(this->KeepsMaps(ranks, localIndices))
    {
        return;
    }
    this->ExchangeAll(ranks, indices, localIndices);
}

void ExchangeChain::Append(const ExchangeChain &other)
{
    if(not other.started)
    {
        return;
    }
    if(not this->started)
    {
        *this = other;
        return;
    }
    this->lastTransfer = other.globalTransfer;
    this->ComposeLastTransfer();
}

void ExchangeChain::ExchangeAll(const std::vector<rank_t> &ranks, const std::vector<std::vector<size_t>> &indices, const std::vector<size_t> &localIndices)
{
    this->UpdateTransferMap(ranks, indices, localIndices);
    this->ComposeLastTransfer();
}

void ExchangeChain::ComposeLastTransfer(void)
{
    {
        struct ForwardInformation
        {
            size_t newIndex;
            size_t previousIndexInSender;
            rank_t globalOriginalRank;
            size_t globalOriginalIndex;
        };

        std::vector<std::vector<ForwardInformation>> toSend(this->size);
        for(size_t previousIndex = 0; previousIndex < this->lastTransfer.size(); ++previousIndex)
        {
            const auto [currentRank, currentIndex] = this->lastTransfer[previousIndex];

            auto [globalOriginalRank, globalOriginalIndex] = this->globalTransferOrigins.at(previousIndex);
            ForwardInformation &info = toSend[currentRank].emplace_back();
            info.newIndex = currentIndex;
            info.previousIndexInSender = previousIndex;
            info.globalOriginalRank = globalOriginalRank;
            info.globalOriginalIndex = globalOriginalIndex;
        }

        std::vector<std::vector<ForwardInformation>> received = MPI_Exchange_all_to_all(toSend, this->comm);
        // The rank's points after the transfer: each received once
        size_t pointsAfter = 0;
        for(const std::vector<ForwardInformation> &vec : received)
        {
            pointsAfter += vec.size();
        }
        this->origins.resize(pointsAfter);
        this->globalTransferOrigins.resize(pointsAfter);
        for(rank_t _rank = 0; _rank < this->size; _rank++)
        {
            const std::vector<ForwardInformation> &vec = received[_rank];
            for(const ForwardInformation &info : vec)
            {
                this->globalTransferOrigins.at(info.newIndex) = std::make_pair(info.globalOriginalRank, info.globalOriginalIndex);
                this->origins.at(info.newIndex) = std::make_pair(_rank, info.previousIndexInSender);
            }
        }
    }

    {
        struct UpdateOriginalInformation
        {
            size_t originalIndex;
            size_t newIndex;
        };
    
        std::vector<std::vector<UpdateOriginalInformation>> toSend(this->size);
        for(size_t currentIndex = 0; currentIndex < this->globalTransferOrigins.size(); ++currentIndex)
        {
            const auto [originalRank, originalIndex] = this->globalTransferOrigins[currentIndex];

            UpdateOriginalInformation &info = toSend[originalRank].emplace_back();
            info.originalIndex = originalIndex;
            info.newIndex = currentIndex;
        }

        std::vector<std::vector<UpdateOriginalInformation>> received = MPI_Exchange_all_to_all(toSend, this->comm);
        // The rank's original points: each reported once by the rank that now holds it
        size_t originalPoints = 0;
        for(const std::vector<UpdateOriginalInformation> &vec : received)
        {
            originalPoints += vec.size();
        }
        this->globalTransfer.resize(originalPoints);
        for(rank_t _rank = 0; _rank < this->size; _rank++)
        {
            const std::vector<UpdateOriginalInformation> &vec = received[_rank];
            for(const UpdateOriginalInformation &info : vec)
            {
                this->globalTransfer.at(info.originalIndex) = std::make_pair(_rank, info.newIndex);
            }
        }
    }
}

#endif // RICH_MPI