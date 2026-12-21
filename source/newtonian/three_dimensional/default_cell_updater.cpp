#include "default_cell_updater.hpp"
#include "PassiveFateTracers.hpp"
#include "../../misc/utils.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include "VOLT/Host.hpp"
#ifdef RICH_MPI
#include "../../mpi/mpi_commands.hpp"
#endif

namespace
{
	void EntropyFix(EquationOfState const& eos, ComputationalCell3D &res, size_t entropy_index, double &energy,
			Conserved3D &extensive, double Et_min)
	{
		if(!(res.density > 0) || !(res.tracers[entropy_index] > 0))
		{
			UniversalError eo("Negative EntropyFix");
			eo.addEntry("entropy", res.tracers[entropy_index]);
			eo.addEntry("density", res.density);
			throw eo;
		}
		double de = 0;
		try
		{
	  		double new_pressure = eos.sd2p(res.tracers[entropy_index], res.density, res.tracers, ComputationalCell3D::tracerNames);
			res.pressure = new_pressure;
			double new_energy = std::max(Et_min, eos.dp2e(res.density, new_pressure));
			if(new_energy == Et_min)
			{
				res.pressure = eos.de2p(res.density, new_energy);
				double new_entropy = eos.dp2s(res.density, res.pressure, res.tracers, ComputationalCell3D::tracerNames);
				res.tracers[entropy_index] = new_entropy;
				extensive.tracers[entropy_index] = new_entropy * extensive.mass;
			}
			de = new_energy - energy;
			energy += de;
			res.internal_energy = energy;
			extensive.energy += de * extensive.mass;
			extensive.internal_energy += de * extensive.mass;
		}
		catch(UniversalError const& eo)
		{
			de = Et_min - energy;
			energy = Et_min;
			res.pressure = eos.de2p(res.density, energy);
			res.internal_energy = energy;
			extensive.energy += de * extensive.mass;
			extensive.internal_energy += de * extensive.mass;
		}
		
		if(!(energy > 0))
		{
			UniversalError eo("negative thermal energu in entropy fix");
			eo.addEntry("de", de);
			eo.addEntry("energy", energy);
			eo.addEntry("entropy", res.tracers[entropy_index]);
			eo.addEntry("density", res.density);
			throw eo;
		}
	}

	void EntropyFixSR(EquationOfState const& eos, ComputationalCell3D &res, size_t entropy_index, Conserved3D &extensive, double vol)
	{
	  double new_pressure = eos.sd2p(res.tracers[entropy_index], res.density, res.tracers, ComputationalCell3D::tracerNames);
		res.pressure = new_pressure;
		double energy = eos.dp2e(res.density, res.pressure);
		double gamma = std::sqrt(1.0 / (1 - ScalarProd(res.velocity, res.velocity)));
		extensive.energy = extensive.mass*(energy*gamma + gamma - 1) - res.pressure*vol;
	}

	/* The cells the density floor changed, with their mass and momentum before it: a cell's neighbors after it in
	   the loop over cells one after another were not floored yet when it read them */
	struct Unfloored
	{
		vector<char> floored;
		vector<double> mass;
		vector<Vector3D> momentum;
	};

	// NeighborVelocity(j): the velocity of face neighbour j as the sweep has left it (momentum over mass).
	template<class NeighborVelocityT>
	bool HighRelativeKineticEnergy(Tessellation3D const& tess, size_t index, Conserved3D const& cell, double &maxDV,
		NeighborVelocityT const& NeighborVelocity, double const* e_equiv_override = nullptr)
	{
		const auto &faces = tess.GetCellFaces(index);
		size_t N = faces.size();
		maxDV = 0;
		size_t Norg = tess.GetPointNo();
		Vector3D Vcell = cell.momentum / cell.mass;
		double const Et_true = cell.energy / cell.mass - 0.5*ScalarProd(Vcell, Vcell);
		double const Et = e_equiv_override != nullptr ? *e_equiv_override : Et_true;
		double div_V = 0;
		Vector3D const r_i = tess.GetMeshPoint(index);
		for (size_t i = 0; i < N; ++i)
		{
			auto const& fn = tess.GetFaceNeighbors(faces[i]);
			size_t neighbor_j = fn.first == index ? fn.second : fn.first;
			if (neighbor_j < Norg || !tess.IsPointOutsideBox(neighbor_j))
			{
				auto const r_ij = normalize(r_i - tess.GetMeshPoint(neighbor_j));
				double const A_ij = tess.GetArea(faces[i]);
				Vector3D velocity_j = NeighborVelocity(neighbor_j);
				div_V -= 0.5*ScalarProd(Vcell+velocity_j, r_ij) * A_ij;
				maxDV = std::max(maxDV, abs(Vcell - velocity_j));
			}
		}
		div_V /= tess.GetVolume(index);
		if(div_V < 0 && (div_V * tess.GetWidth(index) < -fastabs(Vcell) * 0.05))
			return false;
		if(e_equiv_override != nullptr && Et_true >= 0.05*maxDV*maxDV)
			return false;
		return 0.005*maxDV*maxDV > Et;
	}

	// Pass 1 of regular_update / UpdateActiveCells: sets density and applies the density floor in place,
	// optionally recording the pre-floor mass and momentum into `unfloored` at slot `slot`.
	void ApplyDensityFloor(size_t i, size_t slot, std::vector<ComputationalCell3D> &res, std::vector<Conserved3D> &extensives,
		Tessellation3D const& tess, size_t Ntracers, Unfloored &unfloored)
	{
		size_t const print_id = -1;
		if(res[i].ID == print_id)
			std::cout<<"Entered cell update "<<res[i]<<std::endl;
		Conserved3D& extensive = extensives[i];
		const double vol = tess.GetVolume(i);
		res[i].density = extensive.mass / vol;
		if(res[i].density > 0 && res[i].density < 2e-21)
		{
			if (!unfloored.floored.empty())
			{
				unfloored.floored[slot] = 1;
				unfloored.mass[slot] = extensive.mass;
				unfloored.momentum[slot] = extensive.momentum;
			}
			double const d_factor = 2e-21 / res[i].density;
			double const old_mass = extensive.mass;
			res[i].density = 2e-21;
			extensive.mass *= d_factor;
			extensive.momentum *= d_factor;
			extensive.energy *= d_factor;
			extensive.internal_energy *= d_factor;
			double const added_floor_mass = extensive.mass - old_mass;
			bool const has_fate_simplex = PassiveFateTracers::HasFateSimplex();
			for (size_t j = 0; j < Ntracers; ++j)
			{
				if (has_fate_simplex && PassiveFateTracers::IsFateSlot(j))
					continue;
				extensive.tracers[j] *= d_factor;
			}
			if (has_fate_simplex)
				PassiveFateTracers::ApplyDensityFloorToFateSlots(extensive, added_floor_mass, Ntracers);
		}
	}

	// Pass 2 of regular_update / UpdateActiveCells: recovers primitive variables of one already-floored cell in place.
	// NeighborVelocity is passed to HighRelativeKineticEnergy.
	template<class NeighborVelocityT>
	void RecoverRegularCell(size_t i, std::vector<ComputationalCell3D> &res, std::vector<Conserved3D> & extensives,
		Tessellation3D const& tess, size_t entropy_index, EquationOfState const& eos, bool const includes_temperature,
		const RadiationDriver* diffusion, double const min_temperature, size_t Ntracers,
		NeighborVelocityT const& NeighborVelocity, double const dt_i = 0.0, double const dt_ref = 0.0)
	{
		size_t print_id = -1;
		try
		{
			Conserved3D& extensive = extensives[i];
			const double vol = tess.GetVolume(i);
			double const old_etherm = res[i].internal_energy;
			res[i].velocity = extensive.momentum / extensive.mass;
			double energy = extensive.internal_energy / extensive.mass;
			// extensive.energy = extensive.mass*(energy + 0.5*ScalarProd(res[i].velocity, res[i].velocity));
			for (size_t j = 0; j < Ntracers; ++j)
				res[i].tracers[j] = extensive.tracers[j] / extensive.mass;
			if (PassiveFateTracers::HasFateSimplex())
				PassiveFateTracers::RenormalizeFateCell(res[i], extensive);
			// Entropy fix if needed
			if (entropy_index < ComputationalCell3D::tracerNames.size())
			{
				double Et_min = 0;
				try
				{
					if(min_temperature > 0)
					{
						Et_min = eos.dT2e(res[i].density, min_temperature, res[i].tracers, ComputationalCell3D::tracerNames);
						if(energy < Et_min)
						{
							res[i].temperature = min_temperature;
							res[i].internal_energy = Et_min;
							extensive.energy += (res[i].internal_energy - energy) * extensive.mass;
							extensive.internal_energy += (res[i].internal_energy - energy) * extensive.mass;
							energy = Et_min;
							res[i].pressure = eos.de2p(res[i].density, res[i].internal_energy, res[i].tracers, ComputationalCell3D::tracerNames);
							double new_entropy = eos.dp2s(res[i].density, res[i].pressure, res[i].tracers, ComputationalCell3D::tracerNames);
							res[i].tracers[entropy_index] = new_entropy;
							extensive.tracers[entropy_index] = new_entropy * extensive.mass;
						}
					}
					// Do we have a negative thermal energy?
					if (energy < 0)
					{
						if(print_id == res[i].ID)
							std::cout<<"Entered entropy fix1"<<std::endl;
						EntropyFix(eos, res[i], entropy_index, energy, extensive, Et_min);
					}
					else
					{
						double maxDV = 0;
						bool scale_entropy_gate = false;
						double e_equiv = energy;
						bool low_thermal_fraction = false;
						if (dt_ref > 0.0 && dt_i > dt_ref &&
							std::isfinite(dt_ref) && std::isfinite(dt_i) &&
							std::isfinite(old_etherm) && old_etherm >= 0.0 &&
							std::isfinite(energy) && energy > old_etherm)
						{
							double const ek = 0.5 * ScalarProd(res[i].velocity, res[i].velocity);
							if (std::isfinite(ek) && energy < 0.05 * ek)
							{
								scale_entropy_gate = true;
								e_equiv = old_etherm + (dt_ref / dt_i) * (energy - old_etherm);
								double const Ek = ek * extensive.mass;
								double const E_equiv = e_equiv * extensive.mass;
								low_thermal_fraction = (E_equiv < 0.005 * (E_equiv + Ek));
							}
						}
						if (!scale_entropy_gate)
							low_thermal_fraction = (energy * extensive.mass < 0.005 * extensive.energy);
						// Is the kinetic energy small?
						if (low_thermal_fraction &&
							HighRelativeKineticEnergy(tess, i, extensive, maxDV, NeighborVelocity,
								scale_entropy_gate ? &e_equiv : nullptr))
						{
							if(print_id == res[i].ID)
								std::cout<<"Entered entropy fix2"<<std::endl;
							EntropyFix(eos, res[i], entropy_index, energy, extensive, Et_min);
						}
						else
						{
							if(print_id == res[i].ID)
								std::cout<<"Regular update "<<maxDV<<std::endl;
							double new_pressure = eos.de2p(res[i].density, energy, res[i].tracers, ComputationalCell3D::tracerNames);
						  	double new_entropy = eos.dp2s(res[i].density, new_pressure, res[i].tracers, ComputationalCell3D::tracerNames);
							// We don't need the entropy fix, update entropy
							res[i].internal_energy = energy;
							res[i].pressure = new_pressure;
							res[i].tracers[entropy_index] = new_entropy;
							extensive.tracers[entropy_index] = new_entropy * extensive.mass;
						}
					}
				}
				catch (UniversalError &eo)
				{
					eo.addEntry("Cell index", static_cast<double>(i));
					eo.addEntry("Cell mass", extensives[i].mass);
					eo.addEntry("Cell x momentum", extensives[i].momentum.x);
					eo.addEntry("Cell y momentum", extensives[i].momentum.y);
					eo.addEntry("Cell z momentum", extensives[i].momentum.z);
					eo.addEntry("Cell x location", tess.GetMeshPoint(i).x);
					eo.addEntry("Cell y location", tess.GetMeshPoint(i).y);
					eo.addEntry("Cell z location", tess.GetMeshPoint(i).z);
					eo.addEntry("cell Temperature", res[i].temperature);
					eo.addEntry("Cell volume", vol);
					eo.addEntry("Cell energy", extensives[i].energy);
					eo.addEntry("Cell thermal energy per unit mass", energy);
					eo.addEntry("Et_min", Et_min);
					eo.addEntry("old_etherm", old_etherm);
					eo.addEntry("Cell id", static_cast<double>(res[i].ID));
					for(size_t j = 0; j <ComputationalCell3D::tracerNames.size(); ++j)
						eo.addEntry(ComputationalCell3D::tracerNames[j], extensives[i].tracers[j]);
					throw eo;
				}
			}
			else
			{
			  	res[i].pressure = eos.de2p(res[i].density, energy, res[i].tracers, ComputationalCell3D::tracerNames);
				res[i].internal_energy = energy;
			}
			if(includes_temperature)
			{
				if(diffusion != nullptr)
				{
					res[i].Erad = extensive.Erad / extensive.mass;
					if(!(res[i].Erad > 0))
					{
						UniversalError eo("Negative quantity in cell update");
						eo.addEntry("Cell index", static_cast<double>(i));
						eo.addEntry("extensive.Erad", extensive.Erad);
						eo.addEntry("Cell mass", extensives[i].mass);
						eo.addEntry("Cell x momentum", extensives[i].momentum.x);
						eo.addEntry("Cell y momentum", extensives[i].momentum.y);
						eo.addEntry("Cell z momentum", extensives[i].momentum.z);
						eo.addEntry("Cell x location", tess.GetMeshPoint(i).x);
						eo.addEntry("Cell y location", tess.GetMeshPoint(i).y);
						eo.addEntry("Cell z location", tess.GetMeshPoint(i).z);
						eo.addEntry("Cell volume", vol);
						eo.addEntry("Cell energy", extensives[i].energy);
						eo.addEntry("Cell thermal energy per unit mass", energy);
						eo.addEntry("Cell id", static_cast<double>(res[i].ID));
						throw eo;
					}
					

					// update group energies
					for(std::size_t g=0; g < ENERGY_GROUPS_NUM; ++g){
						res[i].Eg[g] = extensive.Eg[g] / extensive.mass;
					}
				}
				res[i].temperature = eos.de2T(res[i].density, res[i].internal_energy, res[i].tracers, ComputationalCell3D::tracerNames);
				if(min_temperature > 0 && res[i].temperature < min_temperature)
				{
					res[i].temperature = min_temperature;
					double old_e = res[i].internal_energy;
                        res[i].internal_energy = eos.dT2e(res[i].density, res[i].temperature, res[i].tracers, ComputationalCell3D::tracerNames);
					extensive.energy += (res[i].internal_energy - old_e) * extensive.mass;
					extensive.internal_energy += (res[i].internal_energy - old_e) * extensive.mass;
                        res[i].pressure = eos.de2p(res[i].density, res[i].internal_energy, res[i].tracers, ComputationalCell3D::tracerNames);
                        if (entropy_index < ComputationalCell3D::tracerNames.size())
					{
						double new_entropy = eos.dp2s(res[i].density, res[i].pressure, res[i].tracers, ComputationalCell3D::tracerNames);
						res[i].tracers[entropy_index] = new_entropy;
						extensive.tracers[entropy_index] = new_entropy * extensive.mass;
					}
				}
			}
			if (!(res[i].density > 0) || !(res[i].pressure > 0) || (!std::isfinite(fastabs(extensives[i].momentum))))
			{
				UniversalError eo("Negative quantity in cell update");
				eo.addEntry("Cell index", static_cast<double>(i));
				eo.addEntry("Cell mass", extensives[i].mass);
				eo.addEntry("Cell x momentum", extensives[i].momentum.x);
				eo.addEntry("Cell y momentum", extensives[i].momentum.y);
				eo.addEntry("Cell z momentum", extensives[i].momentum.z);
				eo.addEntry("Cell x location", tess.GetMeshPoint(i).x);
				eo.addEntry("Cell y location", tess.GetMeshPoint(i).y);
				eo.addEntry("Cell z location", tess.GetMeshPoint(i).z);
				eo.addEntry("Cell volume", vol);
				eo.addEntry("Cell energy", extensives[i].energy);
				eo.addEntry("Cell thermal energy per unit mass", energy);
				eo.addEntry("Cell id", static_cast<double>(res[i].ID));
				throw eo;
			}
			if(print_id == res[i].ID)
				std::cout<<"Exited cell update "<<res[i]<<std::endl;
		}
		catch (UniversalError &eo)
		{
			eo.addEntry("Cell index", static_cast<double>(i));
			eo.addEntry("Cell mass", extensives[i].mass);
			eo.addEntry("Cell x momentum", extensives[i].momentum.x);
			eo.addEntry("Cell y momentum", extensives[i].momentum.y);
			eo.addEntry("Cell z momentum", extensives[i].momentum.z);
			eo.addEntry("Cell energy", extensives[i].energy);
			throw eo;
		}
	}

	void regular_update(std::vector<ComputationalCell3D> &res, std::vector<Conserved3D> & extensives,
		Tessellation3D const& tess, size_t entropy_index,
		EquationOfState const& eos, bool const includes_temperature, const RadiationDriver* diffusion, double const min_temperature,
		IndividualStepContext const* context = nullptr)
	{
		size_t Nloop = tess.GetPointNo();
		size_t Ntracers = ComputationalCell3D::tracerNames.size();
		double const dt_ref = (context != nullptr && context->anchor_time_step > 0.0 &&
			std::isfinite(context->anchor_time_step))
			? context->anchor_time_step
			: 0.0;
		// Pass 1: apply the density floor of every cell first (the cells' updates below may then run on host threads)
		Unfloored unfloored;
		if (entropy_index < Ntracers)
		{
			unfloored.floored.assign(Nloop, 0);
			unfloored.mass.resize(Nloop);
			unfloored.momentum.resize(Nloop);
		}
		VOLT::HostParallelFor("rich.hydro.update", Nloop, [&](size_t i)
		{
			ApplyDensityFloor(i, i, res, extensives, tess, Ntracers, unfloored);
		});
		// Pass 2: recover every cell; neighbours with index > i read their pre-floor mass/momentum
		VOLT::HostParallelFor("rich.hydro.update", Nloop, [&](size_t i)
		{
			auto const NeighborVelocity = [&](size_t neighbor_j)
			{
				return neighbor_j > i && neighbor_j < unfloored.floored.size() && unfloored.floored[neighbor_j] ?
					unfloored.momentum[neighbor_j] / unfloored.mass[neighbor_j] :
					extensives.at(neighbor_j).momentum / extensives[neighbor_j].mass;
			};
			double const dt_i = (dt_ref > 0.0 && i < context->cell_time_steps.size())
				? context->cell_time_steps[i]
				: 0.0;
			RecoverRegularCell(i, res, extensives, tess, entropy_index, eos, includes_temperature, diffusion,
				min_temperature, Ntracers, NeighborVelocity, dt_i, dt_ref);
		}, eos.ThreadSafe());
	}

	void regular_updateSR(std::vector<ComputationalCell3D> &res, std::vector<Conserved3D> & extensives,
		Tessellation3D const& tess, size_t entropy_index,
		EquationOfState const& eos, double G)
	{
		size_t Nloop = tess.GetPointNo();
		size_t Ntracers = ComputationalCell3D::tracerNames.size();
		VOLT::HostParallelFor("rich.hydro.update", Nloop, [&](size_t i)
		{
			try
			{
				double v = GetVelocity(extensives[i], G);
				const double volume = 1.0 / tess.GetVolume(i);
				if (fastabs(extensives[i].momentum)*1e8 < extensives[i].mass)
				{
					res[i].velocity = extensives[i].momentum / extensives[i].mass;
					//v = abs(res[i].velocity);
				}
				else
					res[i].velocity = v * extensives[i].momentum / abs(extensives[i].momentum);
				double gamma_1 = std::sqrt(1 - ScalarProd(res[i].velocity, res[i].velocity));
				res[i].density = extensives[i].mass *gamma_1*volume;
				//				double r = fastabs(tess.GetMeshPoint(i));
				if (res[i].density < 0)
					throw UniversalError("Negative density");
				for (size_t j = 0; j < extensives[i].tracers.size(); ++j)
					res[i].tracers[j] = extensives[i].tracers[j] / extensives[i].mass;
				if (fastabs(res[i].velocity) < 1e-5)
					res[i].pressure = (G - 1)*((extensives[i].energy - ScalarProd(extensives[i].momentum, res[i].velocity))*volume
						+ (0.5*ScalarProd(res[i].velocity, res[i].velocity))*res[i].density);
				else
					res[i].pressure = (G - 1)*(extensives[i].energy*volume - ScalarProd(extensives[i].momentum, res[i].velocity)*volume
						+ (1.0 / gamma_1 - 1)*res[i].density);
				// Entropy fix if needed
				if (entropy_index < Ntracers)
				{
					if (!(extensives[i].tracers[entropy_index] > 0))
					{
						UniversalError eo("Negative entropy");
						eo.addEntry("Extensive Entropy", extensives[i].tracers[entropy_index]);
						throw eo;
					}
					// Do we have a negative thermal energy?
					if (res[i].pressure < 0)
					{
						EntropyFixSR(eos, res[i], entropy_index, extensives[i], 1.0 / volume);
					}
					else
					{
					  double new_entropy = eos.dp2s(res[i].density, res[i].pressure, res[i].tracers, ComputationalCell3D::tracerNames);
						// We don't need the entropy fix, update entropy
						res[i].tracers[entropy_index] = new_entropy;
						extensives[i].tracers[entropy_index] = new_entropy * extensives[i].mass;
					}
				}
				if (!(res[i].density > 0) || !(res[i].pressure > 0)||(!std::isfinite(fastabs(extensives[i].momentum))))
				{
					UniversalError eo("Negative quantity in cell update");
					throw eo;
				}
				res[i].internal_energy = eos.dp2e(res[i].density, res[i].pressure,res[i].tracers,ComputationalCell3D::tracerNames);
			}
			catch (UniversalError &eo)
			{
			  eo.addEntry("Cell ID", static_cast<double>(res[i].ID));
				eo.addEntry("Cell volume", tess.GetVolume(i));
				eo.addEntry("Cell index", static_cast<double>(i));
				eo.addEntry("Cell mass", extensives[i].mass);
				eo.addEntry("Cell x momentum", extensives[i].momentum.x);
				eo.addEntry("Cell y momentum", extensives[i].momentum.y);
				eo.addEntry("Cell z momentum", extensives[i].momentum.z);
				eo.addEntry("Cell x location", tess.GetMeshPoint(i).x);
				eo.addEntry("Cell y location", tess.GetMeshPoint(i).y);
				eo.addEntry("Cell z location", tess.GetMeshPoint(i).z);
				eo.addEntry("Cell energy", extensives[i].energy);
				eo.addEntry("Number of tracers", static_cast<double>(Ntracers));
				for (size_t j = 0; j < Ntracers; ++j)
					eo.addEntry("Tracer extensive value", extensives[i].tracers[j]);
				eo.addEntry("Entropy index", static_cast<double>(entropy_index));
				throw;
			}
		}, eos.ThreadSafe());
	}

    // The sparse sweep needs the active targets owned, strictly ascending (the order of the full sweep), and arrays
    // that hold every owned target; otherwise the full path runs.
    bool SparseRecoveryApplies(vector<ComputationalCell3D> const& Cells, vector<Conserved3D> const& Extensives,
        size_t OwnedCount, std::vector<size_t> const& ActiveIndices)
    {
        if(Cells.size() < OwnedCount || Extensives.size() < OwnedCount)
            return false;
        for(size_t Position = 0; Position < ActiveIndices.size(); ++Position)
            if(ActiveIndices[Position] >= OwnedCount ||
                (Position > 0 && ActiveIndices[Position - 1] >= ActiveIndices[Position]))
                return false;
        return true;
    }
    // Compact POD snapshot of only the fields mutated by ApplyDensityFloor/RecoverRegularCell.
    // Preserves bit-for-bit strong exception safety without allocating full ComputationalCell3D + Conserved3D vectors.
    struct SavedActiveState
    {
        SavedActiveState() noexcept {}
        double density;
        double pressure;
        double internal_energy;
        double temperature;
        double vx, vy, vz;
        double erad;
        std::array<double, ENERGY_GROUPS_NUM> eg;
        std::array<double, MAX_TRACERS> cell_tracers;
        double ext_energy;
        double ext_internal_energy;
        double ext_entropy;
    };

    struct SavedScratchSoftCapGuard
    {
        std::vector<SavedActiveState>& buf;
        ~SavedScratchSoftCapGuard()
        {
            constexpr size_t kSoftCapBytes = 16u * 1024u * 1024u;
            if (buf.capacity() * sizeof(SavedActiveState) > kSoftCapBytes)
                std::vector<SavedActiveState>().swap(buf);
        }
    };

    void UpdateActiveCellsImpl(vector<ComputationalCell3D>& Cells, EquationOfState const& Eos,
        const Tessellation3D& Tess, vector<Conserved3D>& Extensives, std::vector<size_t> const& ActiveIndices,
        size_t& entropy_index, bool includes_temperature, const RadiationDriver* diffusion, double min_temperature,
        IndividualStepContext const* context)
    {
        // The full path recovers every owned target in index order on copies and keeps the active ones.  An active
        // target's recovery reads its own state and, in HighRelativeKineticEnergy, the momentum and mass of its face
        // neighbours as the sweep has left them: a lower-index owned target after its density floor (the only step that
        // changes either), any other cell as it was.  Here Pass 1 floors all active targets in parallel while recording
        // pre-floor (mass, momentum) for active cells in compact O(N_active) storage (ActiveUnfloored), and Pass 2
        // recovers all active targets in parallel via SweptVelocity so lower-index passive neighbours get their floored
        // velocity on the fly and higher-index active neighbours read their pre-floor velocity, matching the serial
        // sweep bit for bit.
        entropy_index = ComputationalCell3D::tracerNames.size();
        vector<string>::const_iterator it = binary_find(ComputationalCell3D::tracerNames.begin(),
            ComputationalCell3D::tracerNames.end(), string("Entropy"));
        if (it != ComputationalCell3D::tracerNames.end())
            entropy_index = static_cast<size_t>(it - ComputationalCell3D::tracerNames.begin());
        size_t const Nactive = ActiveIndices.size();
        if (Nactive == 0)
            return;
        size_t const OwnedCount = Tess.GetPointNo();
        size_t const Ntracers = ComputationalCell3D::tracerNames.size();
        size_t const EntropyIdx = entropy_index;
        bool const has_entropy = EntropyIdx < Ntracers;
        bool const has_fate_simplex = PassiveFateTracers::HasFateSimplex();
        bool const save_rad = includes_temperature && diffusion != nullptr;
        bool const all_active = Nactive == OwnedCount;
        double const dt_ref = (context != nullptr && context->anchor_time_step > 0.0 &&
            std::isfinite(context->anchor_time_step))
            ? context->anchor_time_step
            : 0.0;

        // The full path leaves both arrays untouched when it throws, so the mutated fields of
        // active targets are saved in a reusable thread-local POD buffer (zero mmap/small_vector overhead).
        thread_local std::vector<SavedActiveState> saved_scratch;
        SavedScratchSoftCapGuard saved_scratch_guard{saved_scratch};
        saved_scratch.resize(Nactive);
        SavedActiveState* const saved_scratch_data = saved_scratch.data();
        std::vector<std::array<double, MAX_TRACERS>> saved_fate_ext;
        if (has_fate_simplex)
            saved_fate_ext.resize(Nactive);
        VOLT::HostParallelFor("rich.hydro.update", Nactive, [&](size_t Position) {
            size_t const Index = ActiveIndices[Position];
            ComputationalCell3D const& c = Cells[Index];
            Conserved3D const& e = Extensives[Index];
            SavedActiveState& s = saved_scratch_data[Position];
            s.density = c.density;
            s.pressure = c.pressure;
            s.internal_energy = c.internal_energy;
            s.temperature = c.temperature;
            s.vx = c.velocity.x;
            s.vy = c.velocity.y;
            s.vz = c.velocity.z;
            if (save_rad)
            {
                s.erad = c.Erad;
                for (size_t g = 0; g < ENERGY_GROUPS_NUM && g < c.Eg.size(); ++g)
                    s.eg[g] = c.Eg[g];
            }
            for (size_t tr = 0; tr < Ntracers && tr < MAX_TRACERS; ++tr)
                s.cell_tracers[tr] = c.tracers[tr];
            s.ext_energy = e.energy;
            s.ext_internal_energy = e.internal_energy;
            if (has_entropy)
                s.ext_entropy = e.tracers[EntropyIdx];
            if (has_fate_simplex)
            {
                auto const& fstate = PassiveFateTracers::GetState();
                for (size_t k = 0; k < fstate.fate_count; ++k)
                    saved_fate_ext[Position][k] = e.tracers[fstate.fate_indices[k]];
            }
        });

        Unfloored ActiveUnfloored;
        std::vector<std::pair<size_t, Conserved3D> > saved_floored_ext;
        bool any_floored = false;
        try {
            // Pass 1: set density and detect whether any active cell actually hits the 2e-21 density floor.
            // In the common case (zero floored cells), ActiveUnfloored allocates 0 bytes.
            std::atomic<std::uint8_t> any_needs_floor{0};
            VOLT::HostParallelFor("rich.hydro.update", Nactive, [&](size_t Position) {
                size_t const i = ActiveIndices[Position];
                double const density = Extensives[i].mass / Tess.GetVolume(i);
                Cells[i].density = density;
                if (density > 0 && density < 2e-21)
                    any_needs_floor.store(1, std::memory_order_relaxed);
            });
            if (any_needs_floor.load(std::memory_order_relaxed) != 0)
            {
                if (has_entropy)
                {
                    ActiveUnfloored.floored.assign(Nactive, 0);
                    ActiveUnfloored.mass.resize(Nactive);
                    ActiveUnfloored.momentum.resize(Nactive);
                    any_floored = true;
                }
                for (size_t Position = 0; Position < Nactive; ++Position)
                {
                    size_t const i = ActiveIndices[Position];
                    if (Cells[i].density > 0 && Cells[i].density < 2e-21)
                    {
                        saved_floored_ext.emplace_back(i, Extensives[i]);
                        ApplyDensityFloor(i, Position, Cells, Extensives, Tess, Ntracers, ActiveUnfloored);
                    }
                }
            }

            // O(1) lookup structures for SweptVelocity (only needed when Entropy tracer is active
            // and not all owned cells are active; replaces ~500k binary_search/lower_bound calls per rank).
            std::vector<std::uint8_t> active_mask;
            std::vector<size_t> active_slot;
            if (has_entropy && !all_active)
            {
                active_mask.assign(OwnedCount, 0);
                for (size_t idx : ActiveIndices)
                    active_mask[idx] = 1;
                if (any_floored)
                {
                    active_slot.assign(OwnedCount, Nactive);
                    for (size_t Position = 0; Position < Nactive; ++Position)
                        if (ActiveUnfloored.floored[Position])
                            active_slot[ActiveIndices[Position]] = Position;
                }
            }

            // Pass 2: recover active targets in parallel (or serially when Eos.ThreadSafe() is false)
            if (all_active)
            {
                VOLT::HostParallelFor("rich.hydro.update", Nactive, [&](size_t Current) {
                    auto const SweptVelocity = [&](size_t j) {
                        if (any_floored && j > Current && j < OwnedCount && ActiveUnfloored.floored[j])
                            return ActiveUnfloored.momentum[j] / ActiveUnfloored.mass[j];
                        return Extensives.at(j).momentum / Extensives[j].mass;
                    };
                    double const dt_i = (dt_ref > 0.0 && Current < context->cell_time_steps.size())
                        ? context->cell_time_steps[Current]
                        : 0.0;
                    RecoverRegularCell(Current, Cells, Extensives, Tess, EntropyIdx, Eos, includes_temperature, diffusion,
                        min_temperature, Ntracers, SweptVelocity, dt_i, dt_ref);
                }, Eos.ThreadSafe());
            }
            else
            {
                VOLT::HostParallelFor("rich.hydro.update", Nactive, [&](size_t Position) {
                    size_t const Current = ActiveIndices[Position];
                    auto const SweptVelocity = [&](size_t j) {
                        if (j < Current) {
                            if (active_mask[j] == 0) {
                                // regular_update's density floor of passive target j, as the full sweep applied it before Current.
                                Conserved3D const& Passive = Extensives.at(j);
                                double const Density = Passive.mass / Tess.GetVolume(j);
                                if (Density > 0 && Density < 2e-21) {
                                    double const DFactor = 2e-21 / Density;
                                    double Mass = Passive.mass;
                                    Mass *= DFactor;
                                    Vector3D Momentum = Passive.momentum;
                                    Momentum *= DFactor;
                                    return Momentum / Mass;
                                }
                            }
                            return Extensives.at(j).momentum / Extensives[j].mass;
                        }
                        if (any_floored && j > Current && j < OwnedCount) {
                            size_t const Slot = active_slot[j];
                            if (Slot < Nactive)
                                return ActiveUnfloored.momentum[Slot] / ActiveUnfloored.mass[Slot];
                        }
                        return Extensives.at(j).momentum / Extensives[j].mass;
                    };
                    double const dt_i = (dt_ref > 0.0 && Current < context->cell_time_steps.size())
                        ? context->cell_time_steps[Current]
                        : 0.0;
                    RecoverRegularCell(Current, Cells, Extensives, Tess, EntropyIdx, Eos, includes_temperature, diffusion,
                        min_temperature, Ntracers, SweptVelocity, dt_i, dt_ref);
                }, Eos.ThreadSafe());
            }
        }
        catch(...) {
            for(size_t Position = 0; Position < Nactive; ++Position) {
                size_t const Index = ActiveIndices[Position];
                ComputationalCell3D& c = Cells[Index];
                Conserved3D& e = Extensives[Index];
                SavedActiveState const& s = saved_scratch[Position];
                c.density = s.density;
                c.pressure = s.pressure;
                c.internal_energy = s.internal_energy;
                c.temperature = s.temperature;
                c.velocity.Set(s.vx, s.vy, s.vz);
                if (save_rad)
                {
                    c.Erad = s.erad;
                    for (size_t g = 0; g < ENERGY_GROUPS_NUM && g < c.Eg.size(); ++g)
                        c.Eg[g] = s.eg[g];
                }
                for (size_t tr = 0; tr < Ntracers && tr < MAX_TRACERS; ++tr)
                    c.tracers[tr] = s.cell_tracers[tr];
                e.energy = s.ext_energy;
                e.internal_energy = s.ext_internal_energy;
                if (has_entropy)
                    e.tracers[EntropyIdx] = s.ext_entropy;
                if (has_fate_simplex)
                {
                    auto const& fstate = PassiveFateTracers::GetState();
                    for (size_t k = 0; k < fstate.fate_count; ++k)
                        e.tracers[fstate.fate_indices[k]] = saved_fate_ext[Position][k];
                }
            }
            for(auto const& floored_entry : saved_floored_ext)
                Extensives[floored_entry.first] = floored_entry.second;
            throw;
        }
    }
}

DefaultCellUpdater::DefaultCellUpdater(bool SR, double G, bool const includes_temperature, double const min_temperature, const RadiationDriver* diffusion) :SR_(SR), G_(G), includes_temperature_(includes_temperature), min_temperature_(min_temperature), diffusion_(diffusion), entropy_index_(9999999) {}

void DefaultCellUpdater::UpdateIndividual(
	vector<ComputationalCell3D> &res,
	EquationOfState const& eos,
	const Tessellation3D& tess,
	vector<Conserved3D>& extensives,
	const IndividualStepContext& context) const
{
	size_t const owned_count = tess.GetPointNo();
	if(!SR_ && SparseRecoveryApplies(res, extensives, owned_count, context.active_indices))
	{
		UpdateActiveCellsImpl(res, eos, tess, extensives, context.active_indices,
			entropy_index_, includes_temperature_, diffusion_, min_temperature_, &context);
		return;
	}

	// Fallback for special relativity or non-canonical active index order:
	// recover on copies and write back only the active targets.
	vector<ComputationalCell3D> candidate_cells = res;
	vector<Conserved3D> candidate_extensives = extensives;
	if(!SR_)
	{
		entropy_index_ = ComputationalCell3D::tracerNames.size();
		vector<string>::const_iterator it = binary_find(ComputationalCell3D::tracerNames.begin(),
			ComputationalCell3D::tracerNames.end(), string("Entropy"));
		if(it != ComputationalCell3D::tracerNames.end())
			entropy_index_ = static_cast<size_t>(it - ComputationalCell3D::tracerNames.begin());
		regular_update(candidate_cells, candidate_extensives, tess, entropy_index_, eos,
			includes_temperature_, diffusion_, min_temperature_, &context);
#ifdef RICH_MPI
		if(entropy_index_ < ComputationalCell3D::tracerNames.size())
			candidate_extensives.resize(tess.GetPointNo());
#endif
	}
	else
	{
		UpdateCells(candidate_cells, eos, tess, candidate_extensives, false);
	}
	for(size_t index : context.active_indices)
	{
		if(index >= res.size() || index >= candidate_cells.size() ||
		   index >= extensives.size() || index >= candidate_extensives.size())
			throw std::out_of_range(
				"Individual cell update index is out of range");
		res[index] = candidate_cells[index];
		extensives[index] = candidate_extensives[index];
	}
}

void DefaultCellUpdater::UpdateActiveCells(vector<ComputationalCell3D>& Cells, EquationOfState const& Eos,
    const Tessellation3D& Tess, vector<Conserved3D>& Extensives, std::vector<size_t> const& ActiveIndices) const
{
    UpdateActiveCellsImpl(Cells, Eos, Tess, Extensives, ActiveIndices,
        entropy_index_, includes_temperature_, diffusion_, min_temperature_, nullptr);
}

void DefaultCellUpdater::operator()(vector<ComputationalCell3D> &res, EquationOfState const& eos,
	const Tessellation3D& tess, vector<Conserved3D>& extensives) const
{
	UpdateCells(res, eos, tess, extensives, true);
}

void DefaultCellUpdater::UpdateCells(vector<ComputationalCell3D> &res,
	EquationOfState const& eos, const Tessellation3D& tess,
	vector<Conserved3D>& extensives,
	bool const synchronize_entropy_ghosts) const
{
#ifndef RICH_MPI
	(void)synchronize_entropy_ghosts;
#endif
  entropy_index_ = ComputationalCell3D::tracerNames.size();
  vector<string>::const_iterator it = binary_find(ComputationalCell3D::tracerNames.begin(),
						  ComputationalCell3D::tracerNames.end(), string("Entropy"));
  if (it != ComputationalCell3D::tracerNames.end())
    entropy_index_ = static_cast<size_t>(it - ComputationalCell3D::tracerNames.begin());
#ifdef RICH_MPI
	if (synchronize_entropy_ghosts &&
		entropy_index_ < ComputationalCell3D::tracerNames.size())
	{
		MPI_exchange_data(tess, extensives, true);
	}
#endif
	if (!SR_)
		regular_update(res, extensives, tess, entropy_index_, eos, includes_temperature_, diffusion_, min_temperature_);
	else
		regular_updateSR(res, extensives, tess, entropy_index_, eos, G_);
#ifdef RICH_MPI
	if (entropy_index_ < ComputationalCell3D::tracerNames.size())
		extensives.resize(tess.GetPointNo());
#endif

}
