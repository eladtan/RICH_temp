#include "write3D.hpp"
#include "misc/memory_debug.hpp"
#include "misc/universal_error.hpp"
#include "newtonian/three_dimensional/simulation/ActiveMeshView.hpp"
#include "newtonian/three_dimensional/simulation/steps/IndividualStep.hpp"
#include <memory>

struct VTU_Output
{
    std::vector<std::vector<double>> vtu_cell_variables;
    std::vector<std::string> vtu_cell_variable_names;
    std::vector<std::string> vtu_cell_vectors_names;
    std::vector<std::vector<Vector3D>> vtu_cell_vectors;
};

void writeVTU(const std::string &filename, const HDSim3D &sim, const VTU_Output &data)
{
    std::filesystem::path vtu_name(filename);
    vtu_name.replace_extension("vtu");
    write_vtu3d::write_vtu_3d(vtu_name, data.vtu_cell_variable_names, data.vtu_cell_variables, data.vtu_cell_vectors_names, data.vtu_cell_vectors, sim.getTime(), sim.getCycle(), sim.getTessellation());
}

namespace
{
    class SnapshotAlignmentGuard
    {
    public:
        SnapshotAlignmentGuard(HDSim3D const& sim,
            std::vector<DiagnosticAppendix3D*> const& appendices,
            bool collective,
            bool force_guard = false)
            : sim_(const_cast<HDSim3D&>(sim))
        {
            Tessellation3D const& tess = sim.getTessellation();
            std::vector<ComputationalCell3D> const& cells = sim.getCells();
            std::vector<Conserved3D> const& extensives = sim.getExtensives();
            std::size_t const owned_n = tess.GetPointNo();
            std::size_t const all_points_n = tess.GetAllPointsNo();
            std::size_t const mesh_points_n = tess.getMeshPoints().size();
            std::size_t const cells_n = cells.size();
            std::size_t const extensives_n = extensives.size();

            // O(1) Global-dt fast-path bypass: zero flat_map scan, zero MPI collectives,
            // zero allocations when HDSim3D has no individual-timestep mesh state.
            // Under collective MPI, early return depends ONLY on rank-uniform flags so
            // no rank can bypass MPI_Allreduce while another rank enters it.
#ifdef RICH_MPI
            if(collective)
            {
                if(!force_guard && !sim.HasIndividualMeshState())
                    return;
            }
            else
#endif
            {
                if(!force_guard && !sim.HasIndividualMeshState() &&
                   cells_n >= owned_n &&
                   all_points_n <= owned_n &&
                   extensives_n == owned_n)
                    return;
            }

            // Linear O(owned_n) scan over sorted flat_map (avoids O(N log N) find() lookups).
            Tessellation3D::AllPointsMap const& index_map = tess.GetIndicesInAllPoints();
            bool local_identity = true;
            bool local_map_valid = true;
            if(!index_map.empty())
            {
                std::size_t expected_local = 0;
                for(auto const& entry : index_map)
                {
                    if(entry.first >= owned_n)
                        break;
                    if(entry.first != expected_local || entry.second >= owned_n)
                    {
                        local_map_valid = false;
                        local_identity = false;
                        break;
                    }
                    if(entry.second != expected_local)
                        local_identity = false;
                    ++expected_local;
                }
                if(expected_local != owned_n)
                {
                    local_map_valid = false;
                    local_identity = false;
                }
            }

            bool const already_aligned_with_ghosts =
                all_points_n <= owned_n &&
                local_map_valid &&
                mesh_points_n > owned_n &&
                cells_n == mesh_points_n &&
                extensives_n == mesh_points_n;

            bool const local_valid =
                cells_n >= owned_n &&
                all_points_n <= owned_n &&
                local_map_valid &&
                (extensives_n == owned_n || already_aligned_with_ghosts) &&
                (local_identity || already_aligned_with_ghosts || cells_n == owned_n);

            need_local_permute_ = !already_aligned_with_ghosts && !local_identity;
#ifdef RICH_MPI
            bool const has_missing_remote_ghosts =
                !appendices.empty() &&
                !already_aligned_with_ghosts &&
                cells_n == owned_n &&
                owned_n < mesh_points_n &&
                !tess.GetDuplicatedProcs().empty();
            if(!collective && has_missing_remote_ghosts)
            {
                UniversalError eo(
                    "WriteSnapshot3D: writing diagnostic appendices on an individual-timestep "
                    "MPI mesh with remote ghosts requires collective mpi_write=true "
                    "(or WriteSnapshot3DParallel)");
                eo.addEntry("Tessellation owned points", owned_n);
                eo.addEntry("Tessellation mesh points", mesh_points_n);
                eo.addEntry("Cells size", cells_n);
                throw eo;
            }
            bool const local_need_mpi_ghosts = collective && has_missing_remote_ghosts;
#else
            bool const local_need_mpi_ghosts = false;
#endif

            int flags[5] = {
                local_valid ? 0 : 1,
                need_local_permute_ ? 1 : 0,
                (need_local_permute_ || local_need_mpi_ghosts) ? 1 : 0,
                appendices.empty() ? 0 : 1,
                already_aligned_with_ghosts ? 1 : 0
            };
#ifdef RICH_MPI
            if(collective)
                MPI_Allreduce(MPI_IN_PLACE, flags, 5, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#else
            (void)collective;
#endif
            if(flags[0] != 0)
            {
                UniversalError eo(
                    "WriteSnapshot3D: tessellation does not contain all owned cells "
                    "(non-synchronized partial individual-timestep mesh); call "
                    "SynchronizeIndividualState(simulation) or use "
                    "WriteSnapshot3D(simulation, sim, ...) before writing a snapshot");
                eo.addEntry("Tessellation owned points", owned_n);
                eo.addEntry("Tessellation all points", all_points_n);
                eo.addEntry("Cells size", cells_n);
                eo.addEntry("Extensives size", extensives_n);
                throw eo;
            }

            // If an external guard (e.g. legacy MeshAlignedStateGuard) already aligned
            // cells and extensives with ghosts on any rank, never re-permute any rank.
            if(flags[4] != 0)
            {
                need_local_permute_ = false;
                return;
            }

            bool const need_align_for_appendices = (flags[3] != 0) && (flags[2] != 0);
            bool const need_view = need_align_for_appendices || (flags[1] != 0);
            if(!need_view)
                return;

            bool view_ok = true;
            if(need_align_for_appendices || need_local_permute_)
            {
                try
                {
                    view_ = std::make_unique<ActiveMeshView>(tess, owned_n);
                    if(view_->localSize() != owned_n)
                        view_ok = false;
                }
                catch(...)
                {
                    view_ok = false;
                    view_.reset();
                }
            }
            int view_err = view_ok ? 0 : 1;
#ifdef RICH_MPI
            if(collective)
                MPI_Allreduce(MPI_IN_PLACE, &view_err, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
            if(view_err != 0)
            {
                UniversalError eo(
                    "WriteSnapshot3D: cannot map synchronized cell state onto the full mesh; "
                    "synchronize individual state before writing a snapshot");
                eo.addEntry("Tessellation owned points", owned_n);
                eo.addEntry("Cells size", cells_n);
                throw eo;
            }

            if(!need_align_for_appendices)
                return;

            std::vector<ComputationalCell3D> aligned_cells;
            std::vector<Conserved3D> aligned_extensives;
            view_->gatherOwnedInto(cells, aligned_cells);
            view_->gatherOwnedInto(extensives, aligned_extensives);
#ifdef RICH_MPI
            if(collective)
            {
                tess.SyncPartialBuildDataReadOnly(aligned_cells, cells);
                tess.SyncPartialBuildDataReadOnly(aligned_extensives, extensives);
            }
            else if(mesh_points_n > owned_n)
            {
                // Non-collective single-rank write with no remote ghosts: populate local/periodic slots.
                aligned_cells.resize(mesh_points_n);
                aligned_extensives.resize(mesh_points_n);
                for(std::size_t idx = owned_n; idx < mesh_points_n; ++idx)
                {
                    std::size_t const global = view_->meshLocalToGlobal(idx);
                    if(global < owned_n)
                    {
                        aligned_cells[idx] = cells[global];
                        aligned_extensives[idx] = extensives[global];
                    }
                }
            }
#else
            tess.SyncPartialBuildDataReadOnly(aligned_cells, cells);
            tess.SyncPartialBuildDataReadOnly(aligned_extensives, extensives);
#endif
            sim_.getCells().swap(aligned_cells);
            sim_.getExtensives().swap(aligned_extensives);
            saved_cells_.swap(aligned_cells);
            saved_extensives_.swap(aligned_extensives);
            swapped_ = true;
        }

        ~SnapshotAlignmentGuard()
        {
            if(!swapped_)
                return;
            sim_.getCells().swap(saved_cells_);
            sim_.getExtensives().swap(saved_extensives_);
        }

        SnapshotAlignmentGuard(SnapshotAlignmentGuard const&) = delete;
        SnapshotAlignmentGuard& operator=(SnapshotAlignmentGuard const&) = delete;

        std::vector<std::size_t> const* localToGlobal() const
        {
            return (!swapped_ && view_ && need_local_permute_)
                ? &view_->localToGlobalMapping()
                : nullptr;
        }

    private:
        HDSim3D& sim_;
        std::unique_ptr<ActiveMeshView> view_;
        bool need_local_permute_ = false;
        bool swapped_ = false;
        std::vector<ComputationalCell3D> saved_cells_;
        std::vector<Conserved3D> saved_extensives_;
    };

    template <typename IndexMap>
    VTU_Output WriteSnapshot3DHelperImpl(HDF5Writer &file, const std::string &prefix, const HDSim3D &sim, const std::vector<DiagnosticAppendix3D*> &appendices, bool write_vtu, IndexMap const& cell_idx)
    {
        Tessellation3D const &tess = sim.getTessellation();
        vector<ComputationalCell3D> const &cells = sim.getCells();
        
        VTU_Output vtu;
        std::vector<std::vector<double>> &vtu_cell_variables = vtu.vtu_cell_variables;
        std::vector<std::string> &vtu_cell_variable_names = vtu.vtu_cell_variable_names;
        std::vector<std::string> &vtu_cell_vectors_names = vtu.vtu_cell_vectors_names;
        std::vector<std::vector<Vector3D>> &vtu_cell_vectors = vtu.vtu_cell_vectors;

        size_t Ncells = tess.GetPointNo();

        vector<double> temp(Ncells);
        for(size_t i = 0; i < Ncells; ++i)
        {
            temp[i] = tess.GetMeshPoint(i).x;
        }
        file.WriteElement(prefix +"/X", temp);

        for(size_t i = 0; i < Ncells; ++i)
        {
            temp[i] = tess.GetMeshPoint(i).y;
        }
        file.WriteElement(prefix + "/Y", temp);

        for(size_t i = 0; i < Ncells; ++i)
        {
            temp[i] = tess.GetMeshPoint(i).z;
        }
        file.WriteElement(prefix + "/Z", temp);
        
        if(write_vtu)
        {
            vtu_cell_vectors_names.push_back("Coordinates");
            std::vector<Vector3D> vel(Ncells);
            for(size_t i = 0; i < Ncells; ++i)
                vel[i] = tess.GetMeshPoint(i);
            vtu_cell_vectors.push_back(vel);
        }

        for(size_t i = 0; i < Ncells; ++i)
        {
            temp[i] = tess.GetCellCM(i).x;
        }
        file.WriteElement(prefix + "/CMx", temp);

        for(size_t i = 0; i < Ncells; ++i)
        {
            temp[i] = tess.GetCellCM(i).y;
        }
        file.WriteElement(prefix + "/CMy", temp);

        for(size_t i = 0; i < Ncells; ++i)
        {
            temp[i] = tess.GetCellCM(i).z;
        }
        file.WriteElement(prefix + "/CMz", temp);

        Ncells = tess.GetPointNo();
        temp.resize(Ncells);
        for(size_t i = 0; i < Ncells; ++i)
        {
            temp[i] = cells[cell_idx(i)].density;
        }
        file.WriteElement(prefix + "/Density", temp);

        if(write_vtu)
        {
            vtu_cell_variables.push_back(temp);
            vtu_cell_variable_names.push_back("Density");
        }

        for(size_t i = 0; i < Ncells; ++i)
        {
            temp[i] = cells[cell_idx(i)].pressure;
        }
        file.WriteElement(prefix + "/Pressure", temp);

        if(write_vtu)
        {
            vtu_cell_variables.push_back(temp);
            vtu_cell_variable_names.push_back("Pressure");
        }

        for(size_t i = 0; i < Ncells; ++i)
        {
            temp[i] = cells[cell_idx(i)].internal_energy;
        }
        file.WriteElement(prefix + "/InternalEnergy", temp);

        if(write_vtu)
        {
            vtu_cell_variables.push_back(temp);
            vtu_cell_variable_names.push_back("InternalEnergy");
        }

        std::vector<size_t> ids(Ncells);
        for(size_t i = 0; i < Ncells; ++i)
        {
            ids[i] = cells[cell_idx(i)].ID;
        }
        file.WriteElement(prefix + "/ID", ids);

        if(write_vtu)
        {
            for(size_t i = 0; i < Ncells; ++i)
            {
                temp[i] = ids[i];
            }
            vtu_cell_variables.push_back(temp);
            vtu_cell_variable_names.push_back("ID");
        }

        for(size_t i = 0; i < Ncells; ++i)
        {
            temp[i] = cells[cell_idx(i)].velocity.x;
        }
        file.WriteElement(prefix + "/Vx", temp);

        for(size_t i = 0; i < Ncells; ++i)
        {
            temp[i] = cells[cell_idx(i)].velocity.y;
        }
        file.WriteElement(prefix + "/Vy", temp);

        for(size_t i = 0; i < Ncells; ++i)
        {
            temp[i] = cells[cell_idx(i)].velocity.z;
        }
        file.WriteElement(prefix + "/Vz", temp);

        if(write_vtu)
        {
            vtu_cell_vectors_names.push_back("Velocity");
            std::vector<Vector3D> vel(Ncells);
            for(size_t i = 0; i < Ncells; ++i)
            {
                vel[i] = cells[cell_idx(i)].velocity;
            }
            vtu_cell_vectors.push_back(vel);
        }

        for(size_t i = 0; i < Ncells; ++i)
        {
            temp[i] = cells[cell_idx(i)].temperature;
        }
        file.WriteElement(prefix + "/Temperature", temp);

        if(write_vtu)
        {
            vtu_cell_variables.push_back(temp);
            vtu_cell_variable_names.push_back("Temperature");
        }

        for(size_t i = 0; i < Ncells; ++i)
        {
            temp[i] = cells[cell_idx(i)].Erad;
        }
        file.WriteElement(prefix + "/Erad", temp);

        if(write_vtu)
        {
            vtu_cell_variables.push_back(temp);
            vtu_cell_variable_names.push_back("Erad");
        }

        for(size_t i = 0; i < Ncells; ++i)
        {
            temp[i] = cells[cell_idx(i)].dt;
        }
        file.WriteElement(prefix + "/CellDt", temp);

        if(write_vtu)
        {
            vtu_cell_variables.push_back(temp);
            vtu_cell_variable_names.push_back("CellDt");
        }

        for(std::size_t g=0; g < ENERGY_GROUPS_NUM; ++g){
            for(std::size_t i=0; i < Ncells; ++i){
                temp[i] = cells[cell_idx(i)].Eg[g];
            }
            
            file.WriteElement(prefix + "/Eg_" + std::to_string(g), temp);
            
            if(write_vtu)
            {
                vtu_cell_variables.push_back(temp);
                vtu_cell_variable_names.push_back("Eg_" + std::to_string(g));
            }
        }

        for(size_t j = 0; j < ComputationalCell3D::tracerNames.size(); ++j)
        {
            for(size_t i = 0; i < Ncells; ++i)
            {
                temp[i] = cells[cell_idx(i)].tracers[j];
            }
            file.WriteElement(prefix + "/tracers/" + ComputationalCell3D::tracerNames[j], temp);

            if(write_vtu)
            {
                vtu_cell_variables.push_back(temp);
                vtu_cell_variable_names.push_back(ComputationalCell3D::tracerNames[j]);
            }
        }

        for(size_t j = 0; j < ComputationalCell3D::stickerNames.size(); ++j)
        {
            for(size_t i = 0; i < Ncells; ++i)
            {
                temp[i] = cells[cell_idx(i)].stickers[j];
            }
            file.WriteElement(prefix + "/stickers/" + ComputationalCell3D::stickerNames[j], temp);

            if(write_vtu)
            {
                vtu_cell_variables.push_back(temp);
                vtu_cell_variable_names.push_back(ComputationalCell3D::stickerNames[j]);
            }
        }

        for(size_t i = 0; i < Ncells; ++i)
        {
            temp[i] = tess.GetVolume(i);
        }
        file.WriteElement(prefix + "/Volume", temp);

        if(write_vtu)
        {
            vtu_cell_variables.push_back(temp);
            vtu_cell_variable_names.push_back("Volume");
        }

        // Appendices
        for(size_t i = 0; i < appendices.size(); ++i)
        {
            temp = (*(appendices.at(i)))(sim);
            file.WriteElement(prefix + "/" + appendices.at(i)->getName(), temp);

            if(write_vtu)
            {
                vtu_cell_variables.push_back(temp);
                vtu_cell_variable_names.push_back(appendices.at(i)->getName());
            }
        }

        return vtu;
    }

    VTU_Output WriteSnapshot3DHelperMapped(HDF5Writer &file, const std::string &prefix, const HDSim3D &sim, const std::vector<DiagnosticAppendix3D*> &appendices, bool write_vtu, std::vector<std::size_t> const* local_to_global)
    {
        if(local_to_global == nullptr)
            return WriteSnapshot3DHelperImpl(file, prefix, sim, appendices, write_vtu,
                [](std::size_t i) { return i; });
        std::vector<std::size_t> const& mapping = *local_to_global;
        return WriteSnapshot3DHelperImpl(file, prefix, sim, appendices, write_vtu,
            [&mapping](std::size_t i) { return mapping[i]; });
    }
}

VTU_Output WriteSnapshot3DHelper(HDF5Writer &file, const std::string &prefix, const HDSim3D &sim, const std::vector<DiagnosticAppendix3D*> &appendices, bool write_vtu)
{
    return WriteSnapshot3DHelperMapped(file, prefix, sim, appendices, write_vtu, nullptr);
}

#ifdef RICH_MPI
    namespace
    {
        void WriteSnapshot3DParallelImpl(HDSim3D const &sim, std::string const &filename, const vector<DiagnosticAppendix3D*> &appendices, bool write_vtu, bool force_guard)
        {
            MEMORY_DEBUG_PRINT("WriteSnapshot3DParallel: before");
            SnapshotAlignmentGuard alignment_guard(sim, appendices, true, force_guard);
            int rank = 0;
            int ws = 0; // MPI_COMM_WORLD size

            fs::path path = fs::absolute(filename).parent_path();
            fs::path ranks_files_path = path / fs::path(filename).filename().replace_extension();
            if(not fs::exists(ranks_files_path))
            {
                fs::create_directory(ranks_files_path);
            }
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            MPI_Comm_size(MPI_COMM_WORLD, &ws);
            std::string myFilePath = (ranks_files_path / std::to_string(rank)).string() + ".h5";
            Tessellation3D const &tess = sim.getTessellation();

            HDF5Writer filewriter(myFilePath);
            std::shared_ptr<HDF5Writer> globalFileWriter = (rank == 0) ? std::make_shared<HDF5Writer>(filename) : nullptr;
            
            if(rank == 0)
            {
                std::vector<double> box(6);
                box[0] = tess.GetBoxCoordinates().first.x;
                box[1] = tess.GetBoxCoordinates().first.y;
                box[2] = tess.GetBoxCoordinates().first.z;
                box[3] = tess.GetBoxCoordinates().second.x;
                box[4] = tess.GetBoxCoordinates().second.y;
                box[5] = tess.GetBoxCoordinates().second.z;
                globalFileWriter->WriteElement("/Box", box);
            }

            VTU_Output vtu = WriteSnapshot3DHelperMapped(filewriter, "", sim, appendices, write_vtu, alignment_guard.localToGlobal());

            if(rank == 0)
            {
                globalFileWriter->WriteElement("/Time", sim.getTime());
                globalFileWriter->WriteElement("/Cycle", sim.getCycle());
                globalFileWriter->WriteElement("/TimeStep", sim.getTimeStep());
            }

            writeVTU(filename, sim, vtu);
            MPI_Barrier(MPI_COMM_WORLD);
            // only rank 0 makes the shared file
            if(rank == 0)
            {
                for(int _rank = 0; _rank < ws; _rank++)
                {
                    // merge `_rank`'s file
                    std::string rankFile((ranks_files_path / std::to_string(_rank)).string() + ".h5");
                    globalFileWriter->AddExternalLink(rankFile, "/", "/rank" + std::to_string(_rank));
                }
            }
            MEMORY_DEBUG_PRINT("WriteSnapshot3DParallel: after");
        }
    }

    void WriteSnapshot3DParallel(HDSim3D const &sim, std::string const &filename, const vector<DiagnosticAppendix3D*> &appendices, bool write_vtu)
    {
        WriteSnapshot3DParallelImpl(sim, filename, appendices, write_vtu, false);
    }

    void WriteSnapshot3DParallel(Simulation& simulation, HDSim3D& sim, std::string const& filename, const vector<DiagnosticAppendix3D*>& appendices, bool write_vtu)
    {
        if(!StateSynchronized(simulation))
            SynchronizeIndividualState(simulation);
        bool const force_guard =
            GetTimeIntegrationMode(simulation) == TimeIntegrationMode::Individual;
        WriteSnapshot3DParallelImpl(static_cast<HDSim3D const&>(sim), filename, appendices, write_vtu, force_guard);
    }
#endif // RICH_MPI

namespace
{
    void WriteSnapshot3DImpl(HDSim3D const &sim, std::string const &filename, const vector<DiagnosticAppendix3D*> &appendices
#ifdef RICH_MPI
                                             , bool mpi_write
#endif // RICH_MPI
                                             , bool write_vtu
                                             , bool force_guard)
    {
        MEMORY_DEBUG_PRINT("WriteSnapshot3D: before");
        #ifdef RICH_MPI
            SnapshotAlignmentGuard alignment_guard(sim, appendices, mpi_write, force_guard);
            int rank = 0;
            int ws = 0; // MPI_COMM_WORLD size
            if(mpi_write)
            {
                MPI_Comm_rank(MPI_COMM_WORLD, &rank);
                MPI_Comm_size(MPI_COMM_WORLD, &ws);
            }
        #else
            SnapshotAlignmentGuard alignment_guard(sim, appendices, false, force_guard);
        #endif

        std::shared_ptr<HDF5Writer> filewriter = nullptr;

        #ifdef RICH_MPI
            if(rank == 0)
            {
        #endif // RICH_MPI
            filewriter = std::make_shared<HDF5Writer>(filename);
        #ifdef RICH_MPI
            }
        #endif // RICH_MPI

        Tessellation3D const &tess = sim.getTessellation();

        #ifdef RICH_MPI
            if(rank == 0)
            {
        #endif // RICH_MPI
            std::vector<double> box(6);
            box[0] = tess.GetBoxCoordinates().first.x;
            box[1] = tess.GetBoxCoordinates().first.y;
            box[2] = tess.GetBoxCoordinates().first.z;
            box[3] = tess.GetBoxCoordinates().second.x;
            box[4] = tess.GetBoxCoordinates().second.y;
            box[5] = tess.GetBoxCoordinates().second.z;
            filewriter->WriteElement("/Box", box);
        #ifdef RICH_MPI
            }
        #endif // RICH_MPI

        std::string prefix = "";

        #ifdef RICH_MPI
            if(mpi_write)
            {
                MPI_Barrier(MPI_COMM_WORLD);
                int dummy = 0;
                if(rank > 0)
                {
                    MPI_Recv(&dummy, 1, MPI_INT, rank - 1, HDF5_WRITE_BLOCK_TAG, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                    filewriter = std::make_shared<HDF5Writer>(filename, false /* don't truncate */);
                }
                prefix = "/rank" + std::to_string(rank);
            }
            else
            {
                prefix = "";
            }
        #else
            prefix = "";
        #endif

        VTU_Output vtu = WriteSnapshot3DHelperMapped(*filewriter, prefix, sim, appendices, write_vtu, alignment_guard.localToGlobal());

        #ifdef RICH_MPI
            if(rank == 0)
            {
        #endif // RICH_MPI
            filewriter->WriteElement("/Time", sim.getTime());
            filewriter->WriteElement("/Cycle", sim.getCycle());
            filewriter->WriteElement("/TimeStep", sim.getTimeStep());
        #ifdef RICH_MPI
            }
        #endif // RICH_MPI
        
        #ifdef RICH_MPI
            if(mpi_write)
            {
                if(rank < (ws - 1))
                {
                    int dummy = 0;
                    filewriter->Close();
                    MPI_Send(&dummy, 1, MPI_INT, rank + 1, HDF5_WRITE_BLOCK_TAG, MPI_COMM_WORLD);
                }
                MPI_Barrier(MPI_COMM_WORLD);
            }
            else
            {
                filewriter->Close();
            }
        #else
            filewriter->Close();
        #endif

        if(write_vtu)
        {
            writeVTU(filename, sim, vtu);
        }
        MEMORY_DEBUG_PRINT("WriteSnapshot3D: after");
    }
}

void WriteSnapshot3D(HDSim3D const &sim, std::string const &filename, const vector<DiagnosticAppendix3D*> &appendices
#ifdef RICH_MPI
                                         , bool mpi_write
#endif // RICH_MPI
                                         , bool write_vtu)
{
    WriteSnapshot3DImpl(sim, filename, appendices
#ifdef RICH_MPI
        , mpi_write
#endif
        , write_vtu, false);
}

void WriteSnapshot3D(Simulation& simulation, HDSim3D& sim, std::string const& filename,
    const vector<DiagnosticAppendix3D*>& appendices
#ifdef RICH_MPI
    , bool mpi_write
#endif
    , bool write_vtu)
{
    if(!StateSynchronized(simulation))
        SynchronizeIndividualState(simulation);
    bool const force_guard =
        GetTimeIntegrationMode(simulation) == TimeIntegrationMode::Individual;
    WriteSnapshot3DImpl(static_cast<HDSim3D const&>(sim), filename, appendices
#ifdef RICH_MPI
        , mpi_write
#endif
        , write_vtu, force_guard);
}
