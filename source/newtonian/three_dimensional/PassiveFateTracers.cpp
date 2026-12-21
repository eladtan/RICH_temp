#include "PassiveFateTracers.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

PassiveFateTracers::State PassiveFateTracers::state_{};

std::vector<std::string> PassiveFateTracers::BuildSortedTracerNames(
	std::vector<std::string> const& base_names,
	std::vector<std::string> const& fate_names)
{
	std::vector<std::string> combined;
	combined.reserve(base_names.size() + fate_names.size());
	combined.insert(combined.end(), base_names.begin(), base_names.end());
	combined.insert(combined.end(), fate_names.begin(), fate_names.end());
	std::sort(combined.begin(), combined.end());
	combined.erase(std::unique(combined.begin(), combined.end()), combined.end());
	if(combined.size() > static_cast<std::size_t>(MAX_TRACERS))
	{
		throw std::runtime_error(
			"PassiveFateTracers::BuildSortedTracerNames: total tracer count (" +
			std::to_string(combined.size()) + ") exceeds compile-time MAX_TRACERS (" +
			std::to_string(MAX_TRACERS) + ")");
	}
	return combined;
}

void PassiveFateTracers::Configure(
	std::vector<std::string> const& tracer_names,
	std::string const& fate_prefix,
	std::string const& unknown_name,
	std::vector<std::string> const& extra_passive_names)
{
	if(tracer_names.size() > static_cast<std::size_t>(MAX_TRACERS))
	{
		throw std::runtime_error(
			"PassiveFateTracers::Configure: tracer_names size exceeds MAX_TRACERS");
	}
	if(tracer_names.size() > 64)
	{
		throw std::runtime_error(
			"PassiveFateTracers::Configure: tracer count exceeds 64-bit mask capacity");
	}
	if(!std::is_sorted(tracer_names.begin(), tracer_names.end()))
	{
		throw std::invalid_argument(
			"PassiveFateTracers::Configure: tracer_names must be alphabetically sorted");
	}

	State next{};
	for(std::size_t i = 0; i < tracer_names.size(); ++i)
	{
		std::string const& name = tracer_names[i];
		bool const is_fate = !fate_prefix.empty() &&
			name.size() >= fate_prefix.size() &&
			name.compare(0, fate_prefix.size(), fate_prefix) == 0;
		bool const is_extra_passive = std::find(
			extra_passive_names.begin(), extra_passive_names.end(), name) !=
			extra_passive_names.end();
		if(is_fate || is_extra_passive)
			next.passive_mask |= (std::uint64_t(1) << i);
		if(is_fate)
		{
			next.fate_simplex_mask |= (std::uint64_t(1) << i);
			next.fate_indices[next.fate_count++] = i;
		}
		if(!unknown_name.empty() && name == unknown_name)
			next.fate_unknown_index = i;
	}
	state_ = next;
}

void PassiveFateTracers::Reset() noexcept
{
	state_ = State{};
}

void PassiveFateTracers::RenormalizeFateFaceFlux(
	ComputationalCell3D const& upwind,
	Conserved3D& flux) noexcept
{
	std::size_t const n_fate = state_.fate_count;
	if(n_fate == 0)
		return;

	double const f_mass = flux.mass;
	if(!std::isfinite(f_mass) || f_mass == 0.0)
	{
		for(std::size_t k = 0; k < n_fate; ++k)
			flux.tracers[state_.fate_indices[k]] = 0.0;
		return;
	}

	double sum_w = 0.0;
	std::array<double, MAX_TRACERS> weights{};
	for(std::size_t k = 0; k < n_fate; ++k)
	{
		std::size_t const slot = state_.fate_indices[k];
		double const val = upwind.tracers[slot];
		double const w = (std::isfinite(val) && val > 0.0) ? val : 0.0;
		weights[k] = w;
		sum_w += w;
	}

	if(sum_w > 0.0 && std::isfinite(sum_w))
	{
		double const inv_sum = 1.0 / sum_w;
		for(std::size_t k = 0; k < n_fate; ++k)
			flux.tracers[state_.fate_indices[k]] = (weights[k] * inv_sum) * f_mass;
		return;
	}

	// Degenerate zero-weight upwind state: assign mass flux cleanly to fate_unk if present.
	for(std::size_t k = 0; k < n_fate; ++k)
		flux.tracers[state_.fate_indices[k]] = 0.0;
	if(state_.fate_unknown_index < static_cast<std::size_t>(MAX_TRACERS) &&
	   IsFateSlot(state_.fate_unknown_index))
	{
		flux.tracers[state_.fate_unknown_index] = f_mass;
	}
}

void PassiveFateTracers::RenormalizeFateCell(
	ComputationalCell3D& cell,
	Conserved3D& extensive) noexcept
{
	std::size_t const n_fate = state_.fate_count;
	if(n_fate == 0)
		return;

	double const mass = extensive.mass;
	if(!std::isfinite(mass) || mass <= 0.0)
		return;

	double sum_m = 0.0;
	std::array<double, MAX_TRACERS> clamped{};
	for(std::size_t k = 0; k < n_fate; ++k)
	{
		std::size_t const slot = state_.fate_indices[k];
		double const m_k = extensive.tracers[slot];
		double const pos = (std::isfinite(m_k) && m_k > 0.0) ? m_k : 0.0;
		clamped[k] = pos;
		sum_m += pos;
	}

	if(sum_m > 0.0 && std::isfinite(sum_m))
	{
		double const inv_sum = 1.0 / sum_m;
		for(std::size_t k = 0; k < n_fate; ++k)
		{
			std::size_t const slot = state_.fate_indices[k];
			double const frac = clamped[k] * inv_sum;
			cell.tracers[slot] = frac;
			extensive.tracers[slot] = frac * mass;
		}
		return;
	}

	for(std::size_t k = 0; k < n_fate; ++k)
	{
		std::size_t const slot = state_.fate_indices[k];
		cell.tracers[slot] = 0.0;
		extensive.tracers[slot] = 0.0;
	}
	if(state_.fate_unknown_index < static_cast<std::size_t>(MAX_TRACERS) &&
	   IsFateSlot(state_.fate_unknown_index))
	{
		cell.tracers[state_.fate_unknown_index] = 1.0;
		extensive.tracers[state_.fate_unknown_index] = mass;
	}
}

void PassiveFateTracers::ApplyDensityFloorToFateSlots(
	Conserved3D& extensive,
	double added_floor_mass,
	std::size_t n_tracers) noexcept
{
	if(!HasFateSimplex() || !(added_floor_mass > 0.0) || !std::isfinite(added_floor_mass))
		return;
	if(state_.fate_unknown_index < n_tracers &&
	   state_.fate_unknown_index < static_cast<std::size_t>(MAX_TRACERS))
	{
		extensive.tracers[state_.fate_unknown_index] += added_floor_mass;
	}
}
