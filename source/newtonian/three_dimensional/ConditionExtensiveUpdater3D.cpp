#include "ConditionExtensiveUpdater3D.hpp"
#include "default_extensive_updater.hpp"
#include "../../misc/utils.hpp"
#include "ExtensiveUpdaterKernels.hpp"
#include "VOLT/VOLT.hpp"
#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <unordered_map>
#include <utility>
#ifdef RICH_MPI
#include "../../mpi/mpi_commands.hpp"
#endif

namespace
{
std::size_t diagnostic_cell_id(const vector<ComputationalCell3D>& cells,
	std::size_t index)
{
	return index < cells.size() ? cells[index].ID :
		std::numeric_limits<std::size_t>::max();
}

void report_individual_invalid_mass(
	const vector<Conserved3D>& fluxes,
	const Tessellation3D& tess,
	const IndividualStepContext& context,
	const vector<ComputationalCell3D>& cells,
	const vector<Conserved3D>& extensives,
	const vector<Vector3D>& face_velocities,
	const vector<Vector3D>& point_velocities,
	const std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> >&
		face_values,
	std::size_t index,
	double time,
	int rank)
{
	const Conserved3D& updated = extensives[index];
	const double volume = tess.GetVolume(index);
	const double primitive_mass = cells[index].density * volume;
	const std::uint64_t no_tick = std::numeric_limits<std::uint64_t>::max();
	const unsigned int time_bin = index < context.cell_time_bins.size() ?
		static_cast<unsigned int>(context.cell_time_bins[index]) :
		std::numeric_limits<unsigned int>::max();
	const std::uint64_t primitive_tick =
		index < context.primitive_ticks.size() ?
		context.primitive_ticks[index] : no_tick;
	const std::string record_id = std::to_string(rank) + ':' +
		std::to_string(context.event_tick) + ':' +
		std::to_string(cells[index].ID);
	std::ostringstream diagnostic_record;

	std::ostringstream header;
	header << std::setprecision(17)
		<< "INDIVIDUAL_HYDRO_INVALID_MASS"
		<< " record_id=" << record_id
		<< " rank=" << rank
		<< " local_cell=" << index
		<< " cell_id=" << cells[index].ID
		<< " active=" << (context.isActive(index) ? 1 : 0)
		<< " previous_event_tick=" << context.previous_event_tick
		<< " event_tick=" << context.event_tick
		<< " primitive_tick=" << primitive_tick
		<< " time_bin=" << time_bin
		<< " previous_event_time=" << context.previous_event_time
		<< " event_time=" << context.event_time
		<< " update_time=" << time
		<< " cell_dt=" << context.cellTimeStep(index)
		<< " volume=" << volume
		<< " primitive_density=" << cells[index].density
		<< " primitive_pressure=" << cells[index].pressure
		<< " primitive_internal_energy=" << cells[index].internal_energy
		<< " primitive_mass=" << primitive_mass
		<< " updated=" << updated;
	diagnostic_record << header.str() << '\n';

	Conserved3D incident_flux_change;
	const face_vec incident_faces = tess.GetCellFaces(index);
	for(std::size_t face : incident_faces)
	{
		if(face >= fluxes.size())
		{
			std::ostringstream missing_face;
			missing_face << "INDIVIDUAL_HYDRO_INVALID_MASS_FACE"
				<< " record_id=" << record_id
				<< " rank=" << rank
				<< " cell_id=" << cells[index].ID
				<< " face=" << face
				<< " missing_flux=1";
			diagnostic_record << missing_face.str() << '\n';
			continue;
		}

		const auto neighbors = tess.GetFaceNeighbors(face);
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
		else if(second_physical)
			face_dt = context.cellTimeStep(neighbors.second);

		const double area = tess.GetArea(face);
		const double orientation = neighbors.first == index ? -1.0 : 1.0;
		const Conserved3D face_integral = fluxes[face] * (face_dt * area);
		Conserved3D applied_change = face_integral * orientation;
		applied_change.internal_energy = orientation *
			(face_integral.energy -
			 ScalarProd(cells[index].velocity, face_integral.momentum) +
			 0.5 * ScalarProd(cells[index].velocity, cells[index].velocity) *
			 face_integral.mass);
		incident_flux_change += applied_change;

		std::ostringstream face_record;
		face_record << std::setprecision(17)
			<< "INDIVIDUAL_HYDRO_INVALID_MASS_FACE"
			<< " record_id=" << record_id
			<< " rank=" << rank
			<< " cell_id=" << cells[index].ID
			<< " face=" << face
			<< " first_index=" << neighbors.first
			<< " first_id=" << diagnostic_cell_id(cells, neighbors.first)
			<< " first_active=" <<
				(neighbors.first < context.active_mask.size() &&
				 context.isActive(neighbors.first) ? 1 : 0)
			<< " second_index=" << neighbors.second
			<< " second_id=" << diagnostic_cell_id(cells, neighbors.second)
			<< " second_active=" <<
				(neighbors.second < context.active_mask.size() &&
				 context.isActive(neighbors.second) ? 1 : 0)
			<< " orientation=" << orientation
			<< " face_dt=" << face_dt
			<< " area=" << area
			<< " dt_area=" << face_dt * area
			<< " flux=" << fluxes[face]
			<< " applied_change=" << applied_change;
		if(face < face_velocities.size())
			face_record << " face_velocity=" << face_velocities[face];
		if(neighbors.first < point_velocities.size())
			face_record << " first_point_velocity=" <<
				point_velocities[neighbors.first];
		if(neighbors.second < point_velocities.size())
			face_record << " second_point_velocity=" <<
				point_velocities[neighbors.second];
		if(face < face_values.size())
			face_record << " reconstructed_first=" << face_values[face].first
				<< " reconstructed_second=" << face_values[face].second;
		diagnostic_record << face_record.str() << '\n';
	}

	std::ostringstream change_record;
	change_record << std::setprecision(17)
		<< "INDIVIDUAL_HYDRO_INVALID_MASS_CHANGE"
		<< " record_id=" << record_id
		<< " rank=" << rank
		<< " cell_id=" << cells[index].ID
		<< " primitive_mass=" << primitive_mass
		<< " updated_mass=" << updated.mass
		<< " mass_change_from_primitive=" << updated.mass - primitive_mass
		<< " incident_flux_change=" << incident_flux_change;
	diagnostic_record << change_record.str() << '\n';
	PersistIndividualHydroDiagnosticRecord(record_id, diagnostic_record.str());
}
}

ConditionExtensiveUpdater3D::Condition3D::~Condition3D() {}

ConditionExtensiveUpdater3D::Action3D::~Action3D() {}

ConditionExtensiveUpdater3D::~ConditionExtensiveUpdater3D() {}

ConditionExtensiveUpdater3D::ConditionExtensiveUpdater3D(const vector<pair<const Condition3D*, const Action3D*> >& sequence) :
	sequence_(sequence) {}

bool ConditionExtensiveUpdater3D::SequenceEmptyOnEveryRank(void) const
{
    if(SequenceEmptyAgreed_ < 0)
    {
        int Empty = sequence_.empty() ? 1 : 0;
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &Empty, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
        SequenceEmptyAgreed_ = Empty;
    }
    return SequenceEmptyAgreed_ == 1;
}

bool ConditionExtensiveUpdater3D::ForwardsCanonicalWrites(void) const
{
    // A derived class may write canonical cells after this class returns.  The type is the same on every rank, so
    // either every rank or none reaches the agreement.
    return typeid(*this) == typeid(ConditionExtensiveUpdater3D) && SequenceEmptyOnEveryRank();
}

std::vector<IndividualCanonicalWrite> const* ConditionExtensiveUpdater3D::LastForwardedCanonicalWrites(void) const
{
    if(!LastCallForwarded_ || typeid(*this) != typeid(ConditionExtensiveUpdater3D))
        return nullptr;
    return &RegularUpdate_.GetLastCanonicalWrites();
}

void ConditionExtensiveUpdater3D::UpdateIndividual(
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
    LastCallForwarded_ = false;
    bool const SequenceEmpty = SequenceEmptyOnEveryRank();
    RegularUpdate_.SetAllActiveIdentity(AllActiveIdentity_);
    RegularUpdate_.UpdateIndividual(fluxes, tess, context, cells, extensives, time, edge_velocities,
        point_velocities, interp_values, canonical_cells, canonical_extensives);

    // Match global ConditionExtensiveUpdater3D::operator() (and ExtensiveUpdaterKernels::FixEnergy):
    // restore exact conservative internal_energy = energy - Eknew on every touched and active cell
    // before any condition/action or primitive recovery runs, so stale-velocity linearized dE_th from
    // DefaultExtensiveUpdater::UpdateIndividual cannot inject spurious quadratic heating into cold
    // hypersonic cells and bypass DefaultCellUpdater::EntropyFix.
    const std::size_t owned_count = tess.GetPointNo();
    std::atomic<unsigned char> touched_invalid{0};
    auto const set_conservative_internal_energy = [&](Conserved3D& ext)
    {
        if(!(ext.mass > 0.0))
        {
            touched_invalid.store(1, std::memory_order_relaxed);
            return;
        }
        const double Eknew = 0.5 * (ext.momentum.x * ext.momentum.x +
            ext.momentum.y * ext.momentum.y + ext.momentum.z * ext.momentum.z) / ext.mass;
        ext.internal_energy = ext.energy - Eknew;
        if(IndividualHydroInvalidComponentMask(ext) != 0)
            touched_invalid.store(1, std::memory_order_relaxed);
    };
    if(canonical_extensives != nullptr && RegularUpdate_.LastCanonicalWritesComplete())
    {
        std::vector<IndividualCanonicalWrite> const& writes = RegularUpdate_.GetLastCanonicalWrites();
        const std::size_t canonical_count = canonical_extensives->size();
        VOLT::HostParallelFor("rich.hydro.update", writes.size(), [&](std::size_t k)
        {
            std::size_t const canonical_index = writes[k].CanonicalIndex;
            if(canonical_index < canonical_count)
                set_conservative_internal_energy((*canonical_extensives)[canonical_index]);
        });
        if(AllActiveIdentity_)
        {
            VOLT::HostParallelFor("rich.hydro.update", writes.size(), [&](std::size_t k)
            {
                std::size_t const idx = writes[k].CanonicalIndex;
                if(idx < owned_count && idx < extensives.size())
                    extensives[idx].internal_energy = (*canonical_extensives)[idx].internal_energy;
            });
            if(writes.size() < context.active_indices.size())
            {
                VOLT::HostParallelFor("rich.hydro.update", context.active_indices.size(), [&](std::size_t k)
                {
                    std::size_t const idx = context.active_indices[k];
                    if(idx < owned_count && idx < extensives.size())
                    {
                        set_conservative_internal_energy(extensives[idx]);
                        if(idx < canonical_count)
                        {
                            (*canonical_extensives)[idx].internal_energy = extensives[idx].internal_energy;
                            if(IndividualHydroInvalidComponentMask((*canonical_extensives)[idx]) != 0)
                                touched_invalid.store(1, std::memory_order_relaxed);
                        }
                    }
                });
            }
        }
        else
        {
            std::vector<std::uint8_t> local_written;
            Tessellation3D::AllPointsMap const& all_points_map = tess.GetIndicesInAllPoints();
            if(!writes.empty())
            {
                std::vector<std::uint8_t> canonical_written(canonical_count, 0);
                for(IndividualCanonicalWrite const& write : writes)
                    if(write.CanonicalIndex < canonical_count)
                        canonical_written[write.CanonicalIndex] = 1;
                local_written.assign(owned_count, 0);
                auto map_it = all_points_map.begin();
                auto const map_end = all_points_map.end();
                std::unordered_map<std::size_t, std::size_t> written_id_to_canonical;
                bool built_id_map = false;
                for(std::size_t i = 0; i < owned_count && i < extensives.size(); ++i)
                {
                    while(map_it != map_end && map_it->first < i)
                        ++map_it;
                    std::size_t canonical_index = canonical_count;
                    if(map_it != map_end && map_it->first == i &&
                       map_it->second < canonical_count &&
                       canonical_cells != nullptr &&
                       i < cells.size() &&
                       (*canonical_cells)[map_it->second].ID == cells[i].ID)
                    {
                        canonical_index = map_it->second;
                    }
                    else if(i < canonical_count && canonical_cells != nullptr &&
                       i < cells.size() &&
                       (*canonical_cells)[i].ID == cells[i].ID)
                    {
                        canonical_index = i;
                    }
                    else if(canonical_cells != nullptr && i < cells.size())
                    {
                        if(!built_id_map)
                        {
                            written_id_to_canonical.reserve(writes.size());
                            for(IndividualCanonicalWrite const& write : writes)
                                if(write.CanonicalIndex < canonical_count)
                                    written_id_to_canonical.emplace(
                                        (*canonical_cells)[write.CanonicalIndex].ID,
                                        write.CanonicalIndex);
                            built_id_map = true;
                        }
                        auto const found = written_id_to_canonical.find(cells[i].ID);
                        if(found != written_id_to_canonical.end())
                            canonical_index = found->second;
                    }
                    if(canonical_index < canonical_count && canonical_written[canonical_index] != 0)
                    {
                        extensives[i].internal_energy =
                            (*canonical_extensives)[canonical_index].internal_energy;
                        local_written[i] = 1;
                    }
                }
            }
            std::unordered_map<std::size_t, std::size_t> all_id_to_canonical;
            bool built_all_id_map = false;
            for(std::size_t const idx : context.active_indices)
            {
                if(idx >= owned_count || idx >= extensives.size() ||
                   (idx < local_written.size() && local_written[idx] != 0))
                    continue;
                set_conservative_internal_energy(extensives[idx]);
                std::size_t canonical_index = canonical_count;
                auto const map_it = all_points_map.find(idx);
                if(map_it != all_points_map.end() &&
                   map_it->second < canonical_count &&
                   (canonical_cells == nullptr ||
                    (idx < cells.size() && (*canonical_cells)[map_it->second].ID == cells[idx].ID)))
                {
                    canonical_index = map_it->second;
                }
                else if(idx < canonical_count &&
                   (canonical_cells == nullptr ||
                    (idx < cells.size() && (*canonical_cells)[idx].ID == cells[idx].ID)))
                {
                    canonical_index = idx;
                }
                else if(canonical_cells != nullptr && idx < cells.size())
                {
                    if(!built_all_id_map)
                    {
                        all_id_to_canonical.reserve(canonical_count);
                        for(std::size_t c = 0; c < canonical_count; ++c)
                            all_id_to_canonical.emplace((*canonical_cells)[c].ID, c);
                        built_all_id_map = true;
                    }
                    auto const found = all_id_to_canonical.find(cells[idx].ID);
                    if(found != all_id_to_canonical.end())
                        canonical_index = found->second;
                }
                if(canonical_index < canonical_count)
                    set_conservative_internal_energy((*canonical_extensives)[canonical_index]);
            }
        }
    }
    else
    {
        std::vector<std::uint8_t> touched(owned_count, 0);
        for(std::size_t idx : context.active_indices)
            if(idx < owned_count)
                touched[idx] = 1;
        const std::size_t nfluxes = fluxes.size();
        for(std::size_t face = 0; face < nfluxes; ++face)
        {
            const auto neighbors = tess.GetFaceNeighbors(face);
            if(!context.isActive(neighbors.first) && !context.isActive(neighbors.second))
                continue;
            if(neighbors.first < owned_count)
                touched[neighbors.first] = 1;
            if(neighbors.second < owned_count)
                touched[neighbors.second] = 1;
        }
        VOLT::HostParallelFor("rich.hydro.update", owned_count, [&](std::size_t i)
        {
            if(touched[i] != 0 && i < extensives.size())
                set_conservative_internal_energy(extensives[i]);
        });
    }

	std::exception_ptr action_exception;
	std::size_t action_index = std::numeric_limits<std::size_t>::max();
	try
	{
		for(std::size_t index : context.active_indices)
		{
			action_index = index;
			if(index >= owned_count || index >= cells.size() || index >= extensives.size())
				throw std::out_of_range("Condition extensive individual cell is out of range");
			if(!SequenceEmpty)
			{
				for(const auto& item : sequence_)
					if((*item.first)(index, tess, cells, time))
					{
						(*item.second)(fluxes, tess, context.cellTimeStep(index), cells,
							extensives, index, time);
						break;
					}
			}
		}
	}
	catch(...)
	{
		action_exception = std::current_exception();
	}

	std::size_t invalid_index = owned_count;
	std::uint64_t invalid_component_mask = 0;
	bool invalid_canonical = false;
	if(!SequenceEmpty || touched_invalid.load(std::memory_order_relaxed) != 0)
	{
		std::vector<std::uint64_t> owned_masks(owned_count, 0);
		VOLT::HostParallelFor("rich.hydro.update", owned_count, [&](std::size_t index)
		{
			owned_masks[index] = IndividualHydroInvalidComponentMask(extensives[index]);
		});
		for(std::size_t index = 0; index < owned_count; ++index)
		{
			if(owned_masks[index] != 0)
			{
				invalid_component_mask = owned_masks[index];
				invalid_index = index;
				break;
			}
		}
		if(invalid_component_mask == 0 && canonical_extensives != nullptr)
		{
			const std::size_t canonical_count = canonical_extensives->size();
			std::vector<std::uint64_t> canonical_masks(canonical_count, 0);
			VOLT::HostParallelFor("rich.hydro.update", canonical_count, [&](std::size_t index)
			{
				canonical_masks[index] = IndividualHydroInvalidComponentMask((*canonical_extensives)[index]);
			});
			for(std::size_t index = 0; index < canonical_count; ++index)
			{
				if(canonical_masks[index] != 0)
				{
					invalid_component_mask = canonical_masks[index];
					invalid_index = index;
					invalid_canonical = true;
					break;
				}
			}
		}
	}

	int rank = 0;
#ifdef RICH_MPI
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
	int first_failing_rank = action_exception || invalid_component_mask != 0 ?
		rank : std::numeric_limits<int>::max();
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &first_failing_rank, 1, MPI_INT, MPI_MIN,
		MPI_COMM_WORLD);
#endif
	if(first_failing_rank == std::numeric_limits<int>::max())
	{
		if(SequenceEmpty)
			LastCallForwarded_ = RegularUpdate_.LastCanonicalWritesComplete();
		return;
	}

	std::string failure_message = action_exception ?
		"Individual condition action failed" :
		"Individual condition extensive update failed on another rank";
	if((invalid_component_mask & 16) != 0 && !invalid_canonical)
	{
		report_individual_invalid_mass(fluxes, tess, context, cells,
			extensives, edge_velocities, point_velocities, interp_values,
			invalid_index, time, rank);
		failure_message =
			"Individual extensive update produced non-positive or non-finite mass";
	}
	else if((invalid_component_mask & 16) != 0)
	{
		const double mass = canonical_extensives->at(invalid_index).mass;
		const std::string record_id = std::to_string(rank) + ':' +
			std::to_string(context.event_tick) + ':' +
			std::to_string(canonical_cells->at(invalid_index).ID);
		std::ostringstream canonical_record;
		canonical_record << std::setprecision(17)
			<< "INDIVIDUAL_HYDRO_INVALID_MASS_CANONICAL"
			<< " record_id=" << record_id
			<< " rank=" << rank
			<< " canonical_cell=" << invalid_index
			<< " cell_id=" << canonical_cells->at(invalid_index).ID
			<< " previous_event_tick=" << context.previous_event_tick
			<< " event_tick=" << context.event_tick
			<< " previous_event_time=" << context.previous_event_time
			<< " event_time=" << context.event_time
			<< " update_time=" << time
			<< " updated_mass=" << mass
			<< " pre_action_mass_available=0"
			<< " updated=" << canonical_extensives->at(invalid_index)
			<< '\n';
		PersistIndividualHydroDiagnosticRecord(record_id,
			canonical_record.str());
		failure_message =
			"Individual canonical extensive update produced non-positive or "
			"non-finite mass";
	}
	else if(invalid_component_mask != 0)
	{
		const std::size_t cell_id = invalid_canonical ?
			canonical_cells->at(invalid_index).ID : cells[invalid_index].ID;
		const std::string record_id = std::to_string(rank) + ':' +
			std::to_string(context.event_tick) + ':' + std::to_string(cell_id);
		std::ostringstream record;
		record << std::setprecision(17)
			<< "INDIVIDUAL_HYDRO_INVALID_STATE record_id=" << record_id
			<< " rank=" << rank << " cell_id=" << cell_id
			<< " canonical=" << (invalid_canonical ? 1 : 0)
			<< " component_mask=" << invalid_component_mask
			<< " event_tick=" << context.event_tick
			<< " updated=" << (invalid_canonical ?
				canonical_extensives->at(invalid_index) : extensives[invalid_index])
			<< '\n';
		PersistIndividualHydroDiagnosticRecord(record_id, record.str());
		failure_message = "Individual condition extensive update produced an invalid state";
	}

	UniversalError error(failure_message);
	error.addEntry("rank", rank);
	error.addEntry("first failing rank", first_failing_rank);
	error.addEntry("previous event tick", context.previous_event_tick);
	error.addEntry("event tick", context.event_tick);
	error.addEntry("previous event time", context.previous_event_time);
	error.addEntry("event time", context.event_time);
	if(action_exception)
	{
		error.addEntry("action cell", action_index);
		try
		{
			std::rethrow_exception(action_exception);
		}
		catch(UniversalError const& action_error)
		{
			error.Append2ErrorMessage(": " + action_error.getErrorMessage());
			error.join(action_error);
		}
		catch(std::exception const& action_error)
		{
			error.Append2ErrorMessage(std::string(": ") + action_error.what());
		}
		catch(...)
		{
			error.Append2ErrorMessage(": unknown exception");
		}
	}
	if(invalid_component_mask != 0)
	{
		error.addEntry("component mask", invalid_component_mask);
		error.addEntry(invalid_canonical ? "canonical cell" : "local cell", invalid_index);
		error.addEntry("cell ID", invalid_canonical ?
			canonical_cells->at(invalid_index).ID : cells[invalid_index].ID);
		error.addEntry("mass", invalid_canonical ?
			canonical_extensives->at(invalid_index).mass : extensives[invalid_index].mass);
	}
#ifdef RICH_MPI
	// Finish every rank's failure-only record before any caller can abort MPI.
	MPI_Barrier(MPI_COMM_WORLD);
#endif
	throw error;
}

// The flat arrays of the update (ExtensiveUpdaterKernels.hpp), kept between calls
struct ConditionExtensiveUpdaterArrays
{
	TessellationStamp meshStamp; // the tessellation the cells' faces (faceOffsets, faces, first) are from
	std::size_t meshFluxes = 0; // and the number of fluxes
	VOLT::vector<std::size_t> faceOffsets, faces;
	VOLT::vector<std::uint8_t> first, status;
	VOLT::vector<double> deltas, velocities, extensives;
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
		for (size_t j = 0; j < ENERGY_GROUPS_NUM; ++j)
			e.Eg[j] += sign * delta[extensive::FirstGroup + j];
		for (size_t j = 0; j < MAX_TRACERS; ++j)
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
		for (size_t j = 0; j < ENERGY_GROUPS_NUM; ++j)
			out[extensive::FirstGroup + j] = c.Eg[j];
		for (size_t j = 0; j < MAX_TRACERS; ++j)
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
		for (size_t j = 0; j < ENERGY_GROUPS_NUM; ++j)
			c.Eg[j] = in[extensive::FirstGroup + j];
		for (size_t j = 0; j < MAX_TRACERS; ++j)
			c.tracers[j] = in[extensive::FirstTracer + j];
	}

	// Prints a cell that failed its check, with its faces and neighbors, and throws
	void ThrowBadCell(size_t i, const vector<Conserved3D>& fluxes, const Tessellation3D& tess, const double dt,
		const vector<ComputationalCell3D>& cells, vector<Conserved3D>& extensives, const vector<Vector3D>& edge_velocities,
		const vector<Vector3D>& point_velocities,
		std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > const& interp_values)
	{
		Conserved3D delta;
		UniversalError eo("Bad extesnsive update");
		int rank = 0;
#ifdef RICH_MPI
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
		std::cout << "Bad cell in ExtensiveUpdater3D, cell " << i << " rank " << rank <<" dt "<<dt<<" ID "<<cells[i].ID<< std::endl;
		std::cout << "mass " << extensives[i].mass << " energy " << extensives[i].energy << " internalE " <<
			extensives[i].internal_energy << " momentum" << abs(extensives[i].momentum) << " volume " << tess.GetVolume(i)
			<< std::endl;
		std::cout << "Old cell, density " << cells[i].density << " pressure " << cells[i].pressure << " vx " <<
			cells[i].velocity.x << " vy " << cells[i].velocity.y << " vz " << cells[i].velocity.z << std::endl;
		std::cout<<"Point "<<tess.GetMeshPoint(i)<<" CM "<<tess.GetCellCM(i)<<" d "<<abs(tess.GetMeshPoint(i) - tess.GetCellCM(i)) / tess.GetWidth(i)<<std::endl;
		for (size_t j = 0; j < ComputationalCell3D::tracerNames.size(); ++j)
		{
		  std::cout << ComputationalCell3D::tracerNames[j] << " old cell " << cells[i].tracers[j] << 
				" extensive "<<extensives[i].tracers[j]<<std::endl;
		}
		face_vec temp = tess.GetCellFaces(i);
		Conserved3D old_ext(extensives[i]);
		// recover old_extensive
		for (size_t j = 0; j < temp.size(); ++j)
		{
			double Area = tess.GetArea(temp[j]) * dt;
			//				size_t N0 = tess.GetFaceNeighbors(temp[j]).first;
			size_t N1 = tess.GetFaceNeighbors(temp[j]).second;
			if (N1 == i)
			{
			  //					double newEk = 0.5 * ScalarProd(old_ext.momentum, old_ext.momentum) / old_ext.mass;
				old_ext.mass -= Area * fluxes[temp[j]].mass;
				old_ext.momentum -= Area * fluxes[temp[j]].momentum;
				//old_ext.energy -= Area * fluxes[temp[j]].energy;
				/*					old_ext.internal_energy -= Area * fluxes[temp[j]].energy -
					newEk + 0.5 * ScalarProd(old_ext.momentum, old_ext.momentum) / old_ext.mass;*/
			}
			else
			{
			  //					double newEk = 0.5 * ScalarProd(old_ext.momentum, old_ext.momentum) / old_ext.mass;
				old_ext.mass += Area * fluxes[temp[j]].mass;
				old_ext.momentum += Area * fluxes[temp[j]].momentum;
				//					old_ext.energy += Area * fluxes[temp[j]].energy;
				/*old_ext.internal_energy += Area * fluxes[temp[j]].energy +
				  newEk - 0.5 * ScalarProd(old_ext.momentum, old_ext.momentum) / old_ext.mass;*/
			}
		}
		for (size_t j = 0; j < temp.size(); ++j)
		{
			size_t N0 = tess.GetFaceNeighbors(temp[j]).first;
			size_t N1 = tess.GetFaceNeighbors(temp[j]).second;
			double Area = tess.GetArea(temp[j]) * dt;
			double Ek = 0.5 * ScalarProd(old_ext.momentum, old_ext.momentum) / old_ext.mass;
			delta = Area * fluxes[temp[j]];
			double dEtherm1 = 0;
			if (N1 == i)
			{
				old_ext += delta;
				double Eknew1 = 0.5 * ScalarProd(old_ext.momentum, old_ext.momentum) / old_ext.mass;
				dEtherm1 = delta.energy - (Eknew1 - Ek);
				//					old_ext.internal_energy += delta.energy - (Eknew1 - Ek);
			}
			else
			{
				old_ext -= delta;
				double Eknew1 = 0.5 * ScalarProd(old_ext.momentum, old_ext.momentum) / old_ext.mass;
				dEtherm1 = -delta.energy - (Eknew1 - Ek);
				//					old_ext.internal_energy += dEtherm1;
			}
			Vector3D normalf = normalize(tess.Normal(temp[j]));
			std::cout << "Face " << temp[j] << " neigh " << N0 << "," << N1 << " mass=" << fluxes[temp[j]].mass * Area <<
				" energy= " << fluxes[temp[j]].energy * Area << " Etherm= " << dEtherm1 << " momentum= " << abs(fluxes[temp[j]].momentum) * Area <<
				" Area*dt " << Area << " normal " << normalf.x << "," << normalf.y << "," << normalf.z <<
				" face velocity "<<edge_velocities[temp[j]].x<<","<< edge_velocities[temp[j]].y<<","<< edge_velocities[temp[j]].z<<
				" point0 "<<tess.GetMeshPoint(N0)<<" point1 "<<tess.GetMeshPoint(N1)<<
				" point_vel0 "<<(N0 < point_velocities.size() ? point_velocities[N0] : Vector3D())<<
				" point_vel1 "<<(N1 < point_velocities.size() ? point_velocities[N1] : Vector3D())<<" Face CM "<<tess.FaceCM(temp[j])<< std::endl;
			eo.addEntry("Face", static_cast<double>(temp[j]));
			eo.addEntry("Face neigh 0", static_cast<double>(tess.GetFaceNeighbors(temp[j]).first));
			eo.addEntry("Face neigh 1", static_cast<double>(tess.GetFaceNeighbors(temp[j]).second));
			eo.addEntry("First input Density", interp_values[temp[j]].first.density);
			eo.addEntry("First input pressure", interp_values[temp[j]].first.pressure);
			eo.addEntry("First input internal energy", interp_values[temp[j]].first.internal_energy);
			eo.addEntry("First input vx", interp_values[temp[j]].first.velocity.x);
			eo.addEntry("First input vy", interp_values[temp[j]].first.velocity.y);
			eo.addEntry("First input vz", interp_values[temp[j]].first.velocity.z);
			eo.addEntry("Second input Density", interp_values[temp[j]].second.density);
			eo.addEntry("Second input pressure", interp_values[temp[j]].second.pressure);
			eo.addEntry("Second input internal energy", interp_values[temp[j]].second.internal_energy);
			eo.addEntry("Second input vx", interp_values[temp[j]].second.velocity.x);
			eo.addEntry("Second input vy", interp_values[temp[j]].second.velocity.y);
			eo.addEntry("Second input vz", interp_values[temp[j]].second.velocity.z);
			for (size_t k = 0; k < ComputationalCell3D::tracerNames.size(); ++k)
			{
			  std::cout << ComputationalCell3D::tracerNames[k] << " flux is " << fluxes[temp[j]].tracers[k] * Area << std::endl;
			}
		}
		for (size_t j = 0; j < temp.size(); ++j)
		{
			size_t N0 = tess.GetFaceNeighbors(temp[j]).first;
			size_t N1 = tess.GetFaceNeighbors(temp[j]).second;
			size_t Nother = N1 == i ? N0 : N1;
			std::cout << "Neigh cell " << Nother << ", density " << cells[Nother].density << " pressure " <<
				cells[Nother].pressure << " vx " << cells[Nother].velocity.x << " vy " << cells[Nother].velocity.y << " vz "
				<< cells[Nother].velocity.z << std::endl;
			for (size_t k = 0; k < ComputationalCell3D::tracerNames.size(); ++k)
			{
			  std::cout << ComputationalCell3D::tracerNames[k] << " of other " << cells[Nother].tracers[k] << std::endl;
			}
		}
		throw eo;
	}
}

void ConditionExtensiveUpdater3D::operator()(const vector<Conserved3D>& fluxes, const Tessellation3D& tess,
	const double dt, const vector<ComputationalCell3D>& cells, vector<Conserved3D>& extensives, double time,
	 const vector<Vector3D>& edge_velocities,
	const vector<Vector3D>& point_velocities,
	std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > const& interp_values) const
{
	size_t N = tess.GetPointNo();
	bool entropy = !(std::find(ComputationalCell3D::tracerNames.begin(), ComputationalCell3D::tracerNames.end(), std::string("Entropy")) ==
			 ComputationalCell3D::tracerNames.end());
	size_t entropy_index = static_cast<size_t>(std::find(ComputationalCell3D::tracerNames.begin(),
							     ComputationalCell3D::tracerNames.end(), std::string("Entropy")) - ComputationalCell3D::tracerNames.begin());
	size_t Nfluxes = fluxes.size();
	// with conditions and actions, the cells are checked after them, below
	const bool check = sequence_.empty();
	if (ExtensiveUpdateRunsSerial())
	{
		arrays_.reset();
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
		double e[extensive::fields];
		for (size_t i = 0; i < N; ++i)
		{
			Conserved3D &ext = extensives[i];
			const double Eknew = 0.5 * (ext.momentum.x * ext.momentum.x + ext.momentum.y * ext.momentum.y +
				ext.momentum.z * ext.momentum.z) / ext.mass;
			ext.internal_energy = ext.energy - Eknew;
			if (!sequence_.empty())
			{
				for (size_t j = 0; j < sequence_.size(); ++j)
				{
					if (sequence_[j].first->operator()(i, tess, cells, time))
					{
						sequence_[j].second->operator()(fluxes, tess, dt, cells, extensives, i, time);
						break;
					}
				}
			}
			ToFields(ext, e);
			const std::uint8_t status = extensive::CheckCell(e, entropy, entropy_index);
			if (status == extensive::NegativeGroup)
			{
				for (size_t j = 0; j < ENERGY_GROUPS_NUM; ++j)
				{
					if (ext.Eg[j] < 0 && ext.mass > 0)
					{
						UniversalError eo("Negative energy group");
						eo.addEntry("ID", cells[i].ID);
						eo.addEntry("group", j);
						eo.addEntry("group energy", ext.Eg[j]);
						eo.addEntry("approximate Eg", cells[i].Eg[j] * ext.mass);
						eo.addEntry("mass", ext.mass);
						throw eo;
					}
				}
			}
			if (status == extensive::BadCell)
				ThrowBadCell(i, fluxes, tess, dt, cells, extensives, edge_velocities, point_velocities, interp_values);
		}
		extensives.resize(tess.GetPointNo());
		return;
	}
	if (not arrays_)
		arrays_ = std::make_shared<ConditionExtensiveUpdaterArrays>();
	ConditionExtensiveUpdaterArrays &data = *arrays_;
	const size_t K = extensive::fields;

	data.velocities.resize(3 * N, VOLT::uninitialized);
	data.extensives.resize(N * K, VOLT::uninitialized);
	data.status.clear(); // the update writes every status
	data.status.resize(N, VOLT::uninitialized);
	VOLT::vector<double> &velocities = data.velocities;
	VOLT::vector<double> &flat_extensives = data.extensives;
	VOLT::HostParallelFor("rich.hydro.update", N, [&](size_t i)
	{
		velocities[3 * i] = cells[i].velocity.x;
		velocities[3 * i + 1] = cells[i].velocity.y;
		velocities[3 * i + 2] = cells[i].velocity.z;
		ToFields(extensives[i], flat_extensives.data() + i * K);
	});

	// Each cell's faces in increasing face index, the order the faces' fluxes are added in (when the tessellation changed)
	if (data.meshStamp.Changed(tess) or data.meshFluxes != Nfluxes)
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
			std::sort(faces.begin() + static_cast<std::ptrdiff_t>(offsets[i]), faces.begin() + static_cast<std::ptrdiff_t>(offsets[i + 1]));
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

	// Each cell gathers its faces' fluxes
	{
		VOLT::Stage stage("rich.hydro.update");
		extensive::CellUpdates kernel;
		kernel.faceOffsets = stage.Read(data.faceOffsets).data();
		kernel.faces = stage.Read(data.faces).data();
		kernel.first = stage.Read(data.first).data();
		kernel.deltas = stage.Read(data.deltas).data();
		kernel.velocities = stage.Read(data.velocities).data();
		kernel.extensives = stage.Write(data.extensives).data();
		kernel.status = stage.Write(data.status).data();
		kernel.check = check;
		kernel.entropy = entropy;
		kernel.entropyTracer = entropy_index;
		stage.For(N, kernel);
	}
	const VOLT::vector<double> &updated = data.extensives;
	const VOLT::vector<std::uint8_t> &statuses = data.status;
	VOLT::HostParallelFor("rich.hydro.update", N, [&](size_t i)
	{
		FromFields(updated.data() + i * K, extensives[i]);
	});

	for (size_t i = 0; i < N; ++i)
	{
		std::uint8_t status = statuses[i];
		if (not sequence_.empty())
		{
			for (size_t j = 0; j < sequence_.size(); ++j)
			{
				if (sequence_[j].first->operator()(i, tess, cells, time))
				{
					sequence_[j].second->operator()(fluxes, tess, dt, cells, extensives, i, time);
					break;
				}
			}
			double e[extensive::fields];
			ToFields(extensives[i], e);
			status = extensive::CheckCell(e, entropy, entropy_index);
		}
		if (status == extensive::NegativeGroup)
		{
			for(size_t j = 0; j < ENERGY_GROUPS_NUM; ++j)
			{
				if(extensives[i].Eg[j] < 0 && extensives[i].mass > 0)
				{

					UniversalError eo("Negative energy group");
					eo.addEntry("ID",cells[i].ID);
					eo.addEntry("group", j);
					eo.addEntry("group energy", extensives[i].Eg[j]);
					eo.addEntry("approximate Eg", cells[i].Eg[j] * extensives[i].mass);
					eo.addEntry("mass", extensives[i].mass);
					throw eo;
				}
			}
		}
		if (status == extensive::BadCell)
			ThrowBadCell(i, fluxes, tess, dt, cells, extensives, edge_velocities, point_velocities, interp_values);
	}
	extensives.resize(tess.GetPointNo());
}

void RegularExtensiveUpdate3D::operator()(const vector<Conserved3D>& /*fluxes*/, const Tessellation3D& /*tess*/, const double /*dt*/,
	const vector<ComputationalCell3D>& /*cells*/, vector<Conserved3D>& /*extensives*/,
	size_t /*index*/, double /*time*/)const
{
	//assert(extensives[index].internal_energy > 0);
	return;
}

void NoExtensiveUpdate3D::operator()(const vector<Conserved3D>& /*fluxes*/, 
				     const Tessellation3D& tess, const double /*dt*/, const vector<ComputationalCell3D>& cells, 
				     vector<Conserved3D>& extensives, size_t index, double /*time*/) const
{
	PrimitiveToConserved(cells[index], tess.GetVolume(index), extensives[index]);
}
