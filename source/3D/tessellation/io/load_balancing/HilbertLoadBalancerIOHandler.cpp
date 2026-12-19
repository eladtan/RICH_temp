#ifdef RICH_MPI

#include "HilbertLoadBalancerIOHandler.hpp"
#include <limits>
#include <stdexcept>
#include "LoadBalancerIOHandlerFactory.hpp"
#include <MeshDecomposer3D/load_balancing/InterleavedHilbertLoadBalancer.hpp>
#include "3D/tessellation/io/hilbert/ConvertorIOHandlerFactory.hpp"
#include "3D/tessellation/io/kernels/KernelIOHandlerFactory.hpp"
#include "utils/hdf5/HDF5Writer.hpp"
#include "utils/hdf5/HDF5Reader.hpp"

void HilbertLoadBalancerIOHandler::dump(HDF5Writer &writer, const std::string &group, const LoadBalancer<Vector3D> &lb) const
{
    const auto &hlb = static_cast<const HilbertLoadBalancer<Vector3D> &>(lb);
    const auto &curve = static_cast<const CurveLoadBalancer<Vector3D> &>(lb);
    writer.WriteElement(group + "/information", curve.boundaries);
    // An interleaved balancer only; a missing dataset reads back as a positional HilbertLoadBalancer
    if(const auto *interleaved = dynamic_cast<const InterleavedHilbertLoadBalancer<Vector3D> *>(&lb))
    {
        const std::vector<int> &rangeOwners = interleaved->getRangeOwners();
        writer.WriteElement(group + "/segment_owner", std::vector<curve_index_t>(rangeOwners.begin(), rangeOwners.end()));
        writer.WriteElement(group + "/pieces_per_rank", std::vector<curve_index_t>{static_cast<curve_index_t>(interleaved->getPiecesPerRank())});
    }

    auto convertor = hlb.getConvertor();
    if (convertor)
    {
        ConvertorIO::writeConvertor(writer, group + "/convertor", *convertor);
    }

    auto indexing = hlb.getIndexing();
    if (indexing)
    {
        KernelIO::writeKernel(writer, group + "/indexing", *indexing);
    }
}

std::shared_ptr<LoadBalancer<Vector3D>> HilbertLoadBalancerIOHandler::load(const HDF5Reader &reader, const std::string &group) const
{
    std::vector<curve_index_t> boundaries;
    reader.ReadElement(group + "/information", boundaries);
    std::vector<int> segmentOwner;
    if (reader.Exists(group + "/segment_owner"))
    {
        std::vector<curve_index_t> owners;
        reader.ReadElement(group + "/segment_owner", owners);
        segmentOwner.reserve(owners.size());
        for (curve_index_t owner : owners)
        {
            if (owner > static_cast<curve_index_t>(std::numeric_limits<int>::max()))
                throw std::runtime_error("HilbertLoadBalancerIOHandler: segment owner out of range");
            segmentOwner.push_back(static_cast<int>(owner));
        }
    }

    std::shared_ptr<HilbertConvertor3D<Vector3D>> convertor;
    if (reader.Exists(group + "/convertor/type"))
    {
        convertor = ConvertorIO::readConvertor(reader, group + "/convertor");
    }

    std::shared_ptr<const Kernelization3D::IndexingKernel3D<Vector3D>> indexing;
    if (reader.Exists(group + "/indexing/type"))
    {
        indexing = KernelIO::readKernel(reader, group + "/indexing");
    }
    else
    {
        indexing = std::make_shared<const Kernelization3D::Identity<Vector3D>>();
    }

    // An interleaved balancer was written with its pieces per rank; checkpoints from before it existed have range owners only
    if(reader.Exists(group + "/pieces_per_rank") or not segmentOwner.empty())
    {
        int piecesPerRank = 0;
        if(reader.Exists(group + "/pieces_per_rank"))
        {
            std::vector<curve_index_t> pieces;
            reader.ReadElement(group + "/pieces_per_rank", pieces);
            piecesPerRank = pieces.empty() ? 0 : static_cast<int>(pieces.front());
        }
        return std::make_shared<InterleavedHilbertLoadBalancer<Vector3D>>(convertor, indexing, piecesPerRank, boundaries, segmentOwner);
    }
    return std::make_shared<HilbertLoadBalancer<Vector3D>>(convertor, indexing, boundaries);
}

namespace
{
    static bool reg = (LoadBalancerIO::registerHandler("hilbert",
        std::make_unique<HilbertLoadBalancerIOHandler>()), true);
    static bool regInterleaved = (LoadBalancerIO::registerHandler(InterleavedHilbertLoadBalancer<Vector3D>::type_name,
        std::make_unique<HilbertLoadBalancerIOHandler>()), true);
}

#endif // RICH_MPI
