#ifndef PASSIVE_FATE_TRACERS_HPP
#define PASSIVE_FATE_TRACERS_HPP 1

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "computational_cell.hpp"
#include "conserved_3d.hpp"

/*! \brief Registry and simplex-enforcement helpers for strictly passive fate-fraction tracers.
 *
 *  Passive tracers are advected conservatively by the finite-volume flux calculator and
 *  cell updater, but are excluded from EOS change detection (DiffusionForce), sound-speed
 *  cache invalidation (IndividualStep), and spherical-background deviation checks so that
 *  enabling hidden fate labels leaves hydrodynamic and radiation evolution bitwise identical.
 *
 *  Fate-simplex slots (e.g., fate_cap, fate_esc, fate_inj, fate_int, fate_ret, fate_unk)
 *  additionally enforce:
 *    - non-negative upwind face weights summing to 1 so sum_{k in fate} F_{fate,k} == F_rho;
 *    - routing of density-floor mass additions strictly into the designated unknown slot
 *      (fate_unk) without scaling existing physical fate masses;
 *    - per-cell simplex conservation (Y_k >= 0, sum Y_k == 1) after conserved-to-primitive
 *      recovery.
 */
class PassiveFateTracers
{
public:
	static constexpr std::size_t kInvalidIndex = static_cast<std::size_t>(-1);

	struct State
	{
		std::uint64_t passive_mask = 0;
		std::uint64_t fate_simplex_mask = 0;
		std::size_t fate_unknown_index = kInvalidIndex;
		std::size_t fate_count = 0;
		std::array<std::size_t, MAX_TRACERS> fate_indices{};
	};

	//! \brief Merge base and fate tracer names, deduplicate, sort alphabetically, and validate capacity.
	//! Keeps binary_find(..., "Entropy") valid across RICH.
	static std::vector<std::string> BuildSortedTracerNames(
		std::vector<std::string> const& base_names,
		std::vector<std::string> const& fate_names);

	//! \brief Configure passive and fate-simplex tracer masks from an ordered tracerNames vector.
	//! Every name starting with `fate_prefix` is marked both passive and part of the fate simplex.
	//! Any additional names in `extra_passive_names` are marked passive (without simplex coupling).
	static void Configure(
		std::vector<std::string> const& tracer_names,
		std::string const& fate_prefix = "fate_",
		std::string const& unknown_name = "fate_unk",
		std::vector<std::string> const& extra_passive_names = {});

	//! \brief Reset all passive and fate-simplex masks to disabled (zero overhead on hot paths).
	static void Reset() noexcept;

	//! \brief Read-only access to the active configuration snapshot.
	static State const& GetState() noexcept { return state_; }

	static bool HasPassiveTracers() noexcept { return state_.passive_mask != 0; }
	static bool HasFateSimplex() noexcept { return state_.fate_simplex_mask != 0; }

	static bool IsPassive(std::size_t index) noexcept
	{
		return index < 64 && ((state_.passive_mask & (std::uint64_t(1) << index)) != 0);
	}

	static bool IsFateSlot(std::size_t index) noexcept
	{
		return index < 64 && ((state_.fate_simplex_mask & (std::uint64_t(1) << index)) != 0);
	}

	static std::size_t FateUnknownIndex() noexcept { return state_.fate_unknown_index; }
	static std::uint64_t PassiveMask() noexcept { return state_.passive_mask; }
	static std::uint64_t FateSimplexMask() noexcept { return state_.fate_simplex_mask; }

	//! \brief Enforce sum_{k in fate} F_{fate,k} == F_rho with non-negative upwind weights.
	static void RenormalizeFateFaceFlux(
		ComputationalCell3D const& upwind,
		Conserved3D& flux) noexcept;

	//! \brief Enforce Y_k >= 0 and sum_{k in fate} Y_k == 1 on passive fate slots only.
	//! Leaves mass, momentum, energy, radiation, and all non-fate tracers untouched.
	static void RenormalizeFateCell(
		ComputationalCell3D& cell,
		Conserved3D& extensive) noexcept;

	//! \brief Route density-floor mass additions strictly to fate_unk without rescaling fate masses.
	static void ApplyDensityFloorToFateSlots(
		Conserved3D& extensive,
		double added_floor_mass,
		std::size_t n_tracers) noexcept;

private:
	static State state_;
};

#endif // PASSIVE_FATE_TRACERS_HPP
