#include "hdsim_3d.hpp"
#include "newtonian/three_dimensional/simulation/RuntimeLog.hpp"
#include "CourantFriedrichsLewy.hpp"
#include "CFL1D.hpp"
#include "misc/memory_debug.hpp"
#include "misc/memory_profile.hpp"
#ifdef RICH_MPI
#include <MeshDecomposer3D/load_balancing/HilbertLoadBalancer.hpp>
#endif
#include "3D/tessellation/voronoi/exception/MadVoroException.hpp"
#include "3D/tessellation/Voronoi3D.hpp"
#include "newtonian/three_dimensional/simulation/ActiveMeshView.hpp"
#include "newtonian/three_dimensional/default_extensive_updater.hpp"
#include "newtonian/three_dimensional/default_cell_updater.hpp"
#include "newtonian/three_dimensional/PassiveFateTracers.hpp"
#include "newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "newtonian/three_dimensional/ConditionExtensiveUpdater3D.hpp"
#include "newtonian/three_dimensional/ConservativeForce3D.hpp"
#include "newtonian/three_dimensional/SeveralSources3D.hpp"
#include "newtonian/three_dimensional/RoundCells3D.hpp"
#include "Radiation/DiffusionForce.hpp"
#include "spherical_symmetry/SphericalShellProjector3D.hpp"
#include "VOLT/Host.hpp"
#include <algorithm>
#include <atomic>
#include <tuple>
#include <array>
#include <chrono>
#include <cmath>
#include <typeinfo>
#include <cstdlib>
#include <cstdint>
#include <iomanip>
#include <cstring>
#include <limits>
#include <numeric>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>


namespace
{
	template <typename Vec>
	struct ThreadLocalCapacityCapGuard
	{
		Vec& vec;
		std::size_t max_capacity;
		~ThreadLocalCapacityCapGuard()
		{
			if(vec.capacity() > max_capacity)
				Vec().swap(vec);
		}
	};

	bool IsKnownSafeIndividualSource(SourceTerm3D const& src)
	{
		std::type_info const& ti = typeid(src);
		if(ti == typeid(ZeroForce3D) ||
		   ti == typeid(ConservativeForce3D) ||
		   ti == typeid(DiffusionForce))
			return true;
		if(ti == typeid(SeveralSources3D))
		{
			auto const& several = static_cast<SeveralSources3D const&>(src);
			for(std::shared_ptr<SourceTerm3D> const& child : several.GetSources())
				if(child == nullptr || !IsKnownSafeIndividualSource(*child))
					return false;
			return true;
		}
		return false;
	}

	void StampGlobalCellTimeStep(
		Tessellation3D const& tess,
		std::vector<ComputationalCell3D>& cells,
		double dt)
	{
		if(!std::isfinite(dt) || !(dt > 0.0))
			return;
		size_t const owned_count = std::min(tess.GetPointNo(), cells.size());
		for(size_t i = 0; i < owned_count; ++i)
			cells[i].dt = dt;
	}

	struct StrictBooleanEnvironment
	{
		bool value;
		bool valid;
	};

	StrictBooleanEnvironment ReadStrictBooleanEnvironment(char const* name)
	{
		char const* const value = std::getenv(name);
		if(value == nullptr || value[0] == '\0' ||
		   std::strcmp(value, "0") == 0 ||
		   std::strcmp(value, "false") == 0 ||
		   std::strcmp(value, "off") == 0 ||
		   std::strcmp(value, "no") == 0)
			return {false, true};
		if(std::strcmp(value, "1") == 0 ||
		   std::strcmp(value, "true") == 0 ||
		   std::strcmp(value, "on") == 0 ||
		   std::strcmp(value, "yes") == 0)
			return {true, true};
		return {false, false};
	}

	#ifdef RICH_MPI
	double get_time()
	{
		return MPI_Wtime();
	}
	#else
	std::chrono::time_point<std::chrono::high_resolution_clock> get_time()
	{
		return std::chrono::high_resolution_clock::now();
	}
	#endif

	template <class T>
	void DisplayTime(T const& t1, T const& t2, std::string const& msg)
	{
		if(!RuntimeLogDetailed())
			return;
		#ifdef RICH_MPI
			int rank = -1;
			MPI_Comm_rank(MPI_COMM_WORLD, &rank);
			if(rank == 0)
				std::cout<<msg<<" "<<t2 - t1<<" seconds"<<std::endl;
		#else
			std::cout<<msg<< std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count()<<" mseconds"<<std::endl;
		#endif
	}

	double StepDiagnosticWallTime(void)
	{
		return std::chrono::duration<double>(
			std::chrono::steady_clock::now().time_since_epoch()).count();
	}

	double IndividualHydroWallTime()
	{
		#ifdef RICH_MPI
			return MPI_Wtime();
		#else
			return std::chrono::duration<double>(
				std::chrono::steady_clock::now().time_since_epoch()).count();
		#endif
	}

	// Per rank: the wall seconds of each phase, their total, and the active
	// and canonical cell counts.
	constexpr size_t individual_hydro_phase_count = 13;
	constexpr size_t individual_hydro_total_index = individual_hydro_phase_count;
	constexpr size_t individual_hydro_active_index = individual_hydro_phase_count + 1;
	constexpr size_t individual_hydro_canonical_index = individual_hydro_phase_count + 2;
	constexpr size_t individual_hydro_record_count = individual_hydro_canonical_index + 1;
	using IndividualHydroPhaseRecord =
		std::array<double, individual_hydro_record_count>;

	void ReportIndividualHydroPhaseTiming(
		IndividualHydroPhaseRecord const& local_record)
	{
		static std::array<char const*, individual_hydro_phase_count> const names = {{
			"setup", "first_mesh", "first_gather_sync",
			"first_update_source_scatter", "generator_prediction", "event_mesh",
			"event_gather_sync", "cell_face", "flux", "extensive", "point_motion",
			"source", "final_update_scatter_reuse"
		}};
		int rank = 0;
		int rank_count = 1;
		#ifdef RICH_MPI
			MPI_Comm_rank(MPI_COMM_WORLD, &rank);
			MPI_Comm_size(MPI_COMM_WORLD, &rank_count);
		#endif
		std::vector<double> gathered;
		if(rank == 0)
			gathered.resize(static_cast<size_t>(rank_count) *
				individual_hydro_record_count);
		#ifdef RICH_MPI
			MPI_Gather(local_record.data(),
				static_cast<int>(individual_hydro_record_count), MPI_DOUBLE,
				rank == 0 ? gathered.data() : nullptr,
				static_cast<int>(individual_hydro_record_count), MPI_DOUBLE,
				0, MPI_COMM_WORLD);
		#else
			gathered.assign(local_record.begin(), local_record.end());
		#endif
		if(rank != 0)
			return;

		auto statistic = [&](size_t field, double quantile)
		{
			std::vector<double> values(static_cast<size_t>(rank_count));
			for(int source_rank = 0; source_rank < rank_count; ++source_rank)
				values[static_cast<size_t>(source_rank)] =
					gathered[static_cast<size_t>(source_rank) *
						individual_hydro_record_count + field];
			std::sort(values.begin(), values.end());
			if(quantile == 0.5 && values.size() % 2 == 0)
				return 0.5 * (values[values.size() / 2 - 1] +
					values[values.size() / 2]);
			size_t const index = std::min(values.size() - 1,
				static_cast<size_t>(std::ceil(quantile * values.size())) - 1);
			return values[index];
		};
		double active_cells_global = 0;
		double canonical_cells_global = 0;
		for(int source_rank = 0; source_rank < rank_count; ++source_rank)
		{
			size_t const offset = static_cast<size_t>(source_rank) *
				individual_hydro_record_count;
			active_cells_global += gathered[offset + individual_hydro_active_index];
			canonical_cells_global +=
				gathered[offset + individual_hydro_canonical_index];
		}
		std::cout << "INDIVIDUAL_HYDRO_PHASE_TIMING"
			<< " ranks=" << rank_count
			<< " active_cells_global=" << active_cells_global
			<< " canonical_cells_global=" << canonical_cells_global;
		for(size_t phase = 0; phase < individual_hydro_phase_count; ++phase)
			std::cout << " " << names[phase] << "_median=" << statistic(phase, 0.5)
				<< " " << names[phase] << "_p95=" << statistic(phase, 0.95)
				<< " " << names[phase] << "_max=" << statistic(phase, 1.0);
		std::cout << " total_median=" << statistic(individual_hydro_total_index, 0.5)
			<< " total_p95=" << statistic(individual_hydro_total_index, 0.95)
			<< " total_max=" << statistic(individual_hydro_total_index, 1.0)
			<< std::endl;
    }

	// Agrees a run-wide value across ranks on first use: every rank must pass
	// the same value (unset counts as the fallback), else every rank throws.
	double AgreedIndividualValue(double local, char const* name)
	{
		double extrema[2] = {local, -local};
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, extrema, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
		if(extrema[0] != -extrema[1])
			throw std::invalid_argument(std::string(name) + " differs across MPI ranks");
		return extrema[0];
	}

	struct IndividualMeshBuildRecord
	{
		char const* result = "none";
		char const* reason = "none";
		size_t initial_target = 0;
		size_t final_target = 0;
		size_t attempts = 0;
		// Why the partial mesh was rebuilt (collective, traced runs only):
		// some rank added target cells, or only depths changed; and how many
		// depth-only rounds were re-expanded on the same mesh instead.
		size_t rebuilds_for_additions = 0;
		size_t rebuilds_depth_only = 0;
		size_t reexpansions = 0;
		double partial_seconds = 0;
		double full_seconds = 0;
		// Closure bookkeeping per attempt (the closure round after build k,
		// k = 1..4, the last slot also taking later ones), this rank's counts;
		// summed over ranks in the record.  Slots: new targets added locally at
		// depth 1 and 2, added at depth 1 and 2 at their owner on a remote
		// request, added as batched supports, local and remote depth
		// decreases of existing targets, batch calls without a valid record,
		// batched neighbours skipped as remote, and whether this rank added any.
		// This rank's seconds by stage, summed over the partial attempts (RICH_INDIVIDUAL_PERF_TRACE): the seven
		// MadVoro stages of BuildPartiallyParallel (prepare, Delaunay, point tree, radii, range finder, ghost
		// points, Voronoi), the ActiveMeshView mapping, and the ghost-point rounds.
		static constexpr size_t madvoro_stages = 7;
		double stage_seconds[madvoro_stages] = {};
		double mapping_seconds = 0;
		double ghost_rounds = 0;
		static constexpr size_t closure_slots = 4;
		static constexpr size_t closure_counts = 10;
		double closure[closure_slots][closure_counts] = {};
		double* closureRound(void)
		{
			size_t const slot = attempts == 0 ? 0 : std::min(attempts, closure_slots) - 1;
			return closure[slot];
		}
	};

	// Rank-0 record per individual event-mesh build (RICH_INDIVIDUAL_PERF_TRACE):
	// the result and its reason, the closure threshold, the per-rank target
	// before and after closure growth (maximum, and the largest fraction of a
	// rank's owned cells with that rank), the partial attempts, and the
	// maximum over ranks of the wall time: whole call, partial attempts, full
	// build.  Result, reason and attempts are decided collectively.
	// Moves each adjacency record to the slot of the cell with its ID (records
	// of removed cells are dropped, new cells start empty).  Local, O(cells).
	template<class Record>
	void RealignRecordsById(vector<Record>& records, vector<ComputationalCell3D> const& cells, size_t count)
	{
		std::unordered_map<size_t, Record> by_id;
		by_id.reserve(records.size());
		for(Record& record : records)
			if(record.cell_id != std::numeric_limits<size_t>::max())
				by_id.emplace(record.cell_id, std::move(record));
		records.assign(count, Record());
		for(size_t index = 0; index < count && index < cells.size(); ++index)
		{
			auto const found = by_id.find(cells[index].ID);
			if(found != by_id.end())
				records[index] = std::move(found->second);
		}
	}

	struct PartialBuildCrossoverTunerState
	{
		double per_rank_threshold = 0.95;
		double global_threshold = 0.55;
		double ema_full_s_per_cell = 0.0;
		double ema_boundary_partial_s_per_cell = 0.0;
		unsigned long long ema_canonical_count = 0;
		std::uint64_t full_samples = 0;
		std::uint64_t boundary_partial_samples = 0;
		std::uint64_t fallback_count = 0;
		int slow_streak = 0;
		int fast_streak = 0;
		bool individual_mesh_state_active = false;
	};

	struct HDSimRuntimeRegistry
	{
		std::mutex mutex;
		std::atomic<std::size_t> entry_count{0};
		std::atomic<std::size_t> individual_active_count{0};
		std::unordered_map<HDSim3D const*, PartialBuildCrossoverTunerState> states;
	};

	// Immortal heap-allocated registry avoids static initialization/destruction order UB.
	HDSimRuntimeRegistry& HDSimRuntimeStates()
	{
		static HDSimRuntimeRegistry* registry = new HDSimRuntimeRegistry();
		return *registry;
	}

	void EraseHDSimRuntimeState(HDSim3D const* sim) noexcept
	{
		HDSimRuntimeRegistry& registry = HDSimRuntimeStates();
		if(registry.entry_count.load(std::memory_order_acquire) == 0)
			return;
		try
		{
			std::lock_guard<std::mutex> lock(registry.mutex);
			auto const it = registry.states.find(sim);
			if(it != registry.states.end())
			{
				if(it->second.individual_mesh_state_active)
					registry.individual_active_count.fetch_sub(1, std::memory_order_release);
				registry.states.erase(it);
				registry.entry_count.fetch_sub(1, std::memory_order_release);
			}
		}
		catch(...)
		{
		}
	}

	void MarkIndividualMeshState(HDSim3D const* sim, bool active)
	{
		HDSimRuntimeRegistry& registry = HDSimRuntimeStates();
		if(!active && registry.individual_active_count.load(std::memory_order_acquire) == 0)
			return;
		std::lock_guard<std::mutex> lock(registry.mutex);
		auto it = registry.states.find(sim);
		if(!active)
		{
			if(it != registry.states.end() && it->second.individual_mesh_state_active)
			{
				it->second.individual_mesh_state_active = false;
				registry.individual_active_count.fetch_sub(1, std::memory_order_release);
			}
			return;
		}
		if(it == registry.states.end())
		{
			auto inserted = registry.states.emplace(sim, PartialBuildCrossoverTunerState());
			it = inserted.first;
			registry.entry_count.fetch_add(1, std::memory_order_release);
		}
		if(!it->second.individual_mesh_state_active)
		{
			it->second.individual_mesh_state_active = true;
			registry.individual_active_count.fetch_add(1, std::memory_order_release);
		}
	}

	void ResetPartialBuildCrossoverEmaOnly(HDSim3D const* sim) noexcept
	{
		HDSimRuntimeRegistry& registry = HDSimRuntimeStates();
		if(registry.entry_count.load(std::memory_order_acquire) == 0)
			return;
		try
		{
			std::lock_guard<std::mutex> lock(registry.mutex);
			auto const it = registry.states.find(sim);
			if(it != registry.states.end())
			{
				PartialBuildCrossoverTunerState& state = it->second;
				state.ema_full_s_per_cell = 0.0;
				state.ema_boundary_partial_s_per_cell = 0.0;
				state.ema_canonical_count = 0;
				state.full_samples = 0;
				state.boundary_partial_samples = 0;
				state.slow_streak = 0;
				state.fast_streak = 0;
			}
		}
		catch(...)
		{
		}
	}

	void MaybeResetEmaOnCellCountJump(PartialBuildCrossoverTunerState& state,
		unsigned long long global_canonical_count)
	{
		if(state.ema_canonical_count > 0 && global_canonical_count > 0)
		{
			double const prev = static_cast<double>(state.ema_canonical_count);
			double const curr = static_cast<double>(global_canonical_count);
			if(curr > 1.25 * prev || curr < 0.75 * prev)
			{
				state.ema_full_s_per_cell = 0.0;
				state.ema_boundary_partial_s_per_cell = 0.0;
				state.full_samples = 0;
				state.boundary_partial_samples = 0;
				state.slow_streak = 0;
				state.fast_streak = 0;
			}
		}
		state.ema_canonical_count = global_canonical_count;
	}

	std::pair<double, double> GetPartialBuildCrossoverThresholds(HDSim3D const* sim)
	{
		HDSimRuntimeRegistry& registry = HDSimRuntimeStates();
		std::lock_guard<std::mutex> lock(registry.mutex);
		auto it = registry.states.find(sim);
		if(it == registry.states.end())
		{
			auto inserted = registry.states.emplace(sim, PartialBuildCrossoverTunerState());
			it = inserted.first;
			registry.entry_count.fetch_add(1, std::memory_order_release);
		}
		return std::make_pair(it->second.per_rank_threshold, it->second.global_threshold);
	}

	void LogPartialBuildCrossoverAdjustment(char const* event_name,
		PartialBuildCrossoverTunerState const& state,
		double f_sample, double sample_s)
	{
		int rank = 0;
#ifdef RICH_MPI
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
		if(rank != 0)
			return;
		double const n_cells = static_cast<double>(state.ema_canonical_count);
		std::cout << "RICH_ITS_AUTOTUNE param=partial_build_crossover"
			<< " event=" << event_name
			<< " per_rank=" << state.per_rank_threshold
			<< " global=" << state.global_threshold
			<< " ema_full_s=" << (state.ema_full_s_per_cell * n_cells)
			<< " ema_boundary_partial_s=" << (state.ema_boundary_partial_s_per_cell * n_cells)
			<< " fallbacks=" << state.fallback_count;
		if(f_sample >= 0.0)
			std::cout << " f=" << f_sample;
		if(sample_s > 0.0)
			std::cout << " sample_s=" << sample_s;
		std::cout << std::endl;
	}

	std::pair<double, double> UpdatePartialBuildCrossoverOnFull(
		HDSim3D const* sim, double agreed_full_s,
		unsigned long long global_canonical_count, bool is_fallback)
	{
		constexpr double kEmaAlpha = 0.25;
		PartialBuildCrossoverTunerState snapshot;
		bool should_log = false;
		{
			HDSimRuntimeRegistry& registry = HDSimRuntimeStates();
			std::lock_guard<std::mutex> lock(registry.mutex);
			auto it = registry.states.find(sim);
			if(it == registry.states.end())
			{
				auto inserted = registry.states.emplace(sim, PartialBuildCrossoverTunerState());
				it = inserted.first;
				registry.entry_count.fetch_add(1, std::memory_order_release);
			}
			PartialBuildCrossoverTunerState& state = it->second;
			MaybeResetEmaOnCellCountJump(state, global_canonical_count);
			if(std::isfinite(agreed_full_s) && agreed_full_s > 0.0 && global_canonical_count > 0)
			{
				double const full_s_per_cell =
					agreed_full_s / static_cast<double>(global_canonical_count);
				if(std::isfinite(full_s_per_cell) && full_s_per_cell > 0.0)
				{
					state.ema_full_s_per_cell = (state.full_samples == 0)
						? full_s_per_cell
						: (kEmaAlpha * full_s_per_cell + (1.0 - kEmaAlpha) * state.ema_full_s_per_cell);
					++state.full_samples;
				}
			}
			if(is_fallback)
			{
				++state.fallback_count;
				state.per_rank_threshold = std::max(0.75, state.per_rank_threshold - 0.03);
				state.global_threshold = std::max(0.25, state.global_threshold - 0.05);
				state.fast_streak = 0;
				state.slow_streak = 0;
				should_log = true;
			}
			snapshot = state;
		}
		if(should_log)
			LogPartialBuildCrossoverAdjustment("fallback", snapshot, -1.0, agreed_full_s);
		return std::make_pair(snapshot.per_rank_threshold, snapshot.global_threshold);
	}

	std::pair<double, double> UpdatePartialBuildCrossoverOnBoundaryPartial(
		HDSim3D const* sim, double f, double agreed_partial_s,
		unsigned long long global_canonical_count)
	{
		constexpr double kEmaAlpha = 0.25;
		PartialBuildCrossoverTunerState snapshot;
		char const* log_event = nullptr;
		{
			HDSimRuntimeRegistry& registry = HDSimRuntimeStates();
			std::lock_guard<std::mutex> lock(registry.mutex);
			auto it = registry.states.find(sim);
			if(it == registry.states.end())
			{
				auto inserted = registry.states.emplace(sim, PartialBuildCrossoverTunerState());
				it = inserted.first;
				registry.entry_count.fetch_add(1, std::memory_order_release);
			}
			PartialBuildCrossoverTunerState& state = it->second;
			MaybeResetEmaOnCellCountJump(state, global_canonical_count);
			if(std::isfinite(agreed_partial_s) && agreed_partial_s > 0.0 && global_canonical_count > 0)
			{
				double const partial_s_per_cell =
					agreed_partial_s / static_cast<double>(global_canonical_count);
				if(std::isfinite(partial_s_per_cell) && partial_s_per_cell > 0.0)
				{
					state.ema_boundary_partial_s_per_cell = (state.boundary_partial_samples == 0)
						? partial_s_per_cell
						: (kEmaAlpha * partial_s_per_cell + (1.0 - kEmaAlpha) * state.ema_boundary_partial_s_per_cell);
					++state.boundary_partial_samples;
					if(f >= state.global_threshold - 0.15 &&
					   state.full_samples > 0 && state.ema_full_s_per_cell > 0.0)
					{
						if(partial_s_per_cell > 1.05 * state.ema_full_s_per_cell)
						{
							++state.slow_streak;
							state.fast_streak = 0;
							if(state.slow_streak >= 2)
							{
								double const prev_global = state.global_threshold;
								state.global_threshold = std::max(0.25, state.global_threshold - 0.05);
								state.slow_streak = 0;
								if(state.global_threshold != prev_global)
									log_event = "slow_boundary_tighten";
							}
						}
						else if(partial_s_per_cell < 0.80 * state.ema_full_s_per_cell)
						{
							// Zero fallbacks during the streak is enforced because every
							// fallback resets fast_streak = 0, allowing per_rank to recover
							// back toward 0.95 after 3 consecutive clean fast builds.
							++state.fast_streak;
							state.slow_streak = 0;
							if(state.fast_streak >= 3)
							{
								double const prev_global = state.global_threshold;
								double const prev_per_rank = state.per_rank_threshold;
								state.global_threshold = std::min(0.85, state.global_threshold + 0.05);
								state.per_rank_threshold = std::min(0.95, state.per_rank_threshold + 0.02);
								state.fast_streak = 0;
								if(state.global_threshold != prev_global ||
								   state.per_rank_threshold != prev_per_rank)
									log_event = "fast_boundary_relax";
							}
						}
						else
						{
							state.slow_streak = 0;
							state.fast_streak = 0;
						}
					}
				}
			}
			snapshot = state;
		}
		if(log_event != nullptr)
			LogPartialBuildCrossoverAdjustment(log_event, snapshot, f, agreed_partial_s);
		return std::make_pair(snapshot.per_rank_threshold, snapshot.global_threshold);
	}

	struct AgreedMeshBuildStats
	{
		double seconds_max = 0.0;
		double full_seconds_max = 0.0;
		unsigned long long target_final_sum = 0;
	};

	void ReportIndividualMeshBuild(IndividualMeshBuildRecord const& record,
		char const* stage, double threshold_fraction, size_t canonical_count,
		size_t active_count, double seconds,
		AgreedMeshBuildStats* out_stats = nullptr)
	{
		double const owned = std::max(1.0, static_cast<double>(canonical_count));
		double maxima[7] = {
			static_cast<double>(record.initial_target),
			static_cast<double>(record.final_target),
			static_cast<double>(record.initial_target) / owned,
			static_cast<double>(record.final_target) / owned,
			seconds, record.partial_seconds, record.full_seconds};
		double sums[3] = {
			static_cast<double>(record.final_target),
			static_cast<double>(active_count),
			static_cast<double>(canonical_count)};
		int rank = 0;
		struct
		{
			double value;
			int rank;
		} hottest = {maxima[3], 0};
#ifdef RICH_MPI
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
		hottest.rank = rank;
		MPI_Allreduce(MPI_IN_PLACE, maxima, 7, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE, sums, 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE, &hottest, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
#endif
		if(out_stats != nullptr)
		{
			out_stats->seconds_max = maxima[4];
			out_stats->full_seconds_max = maxima[6];
			out_stats->target_final_sum = static_cast<unsigned long long>(std::llround(sums[0]));
		}
		// Per-rank split of this call: MadVoro stages, the rest of the build calls, the view mapping, and the
		// closure/exchange work between builds (the call's time minus the build calls and the mapping); maxima,
		// sums (for means) and the split of the rank with the most MadVoro compute (Delaunay, tree, radii,
		// Voronoi).
		constexpr size_t split_count = IndividualMeshBuildRecord::madvoro_stages + 4;
		double split[split_count] = {};
		double madvoro_sum = 0;
		for(size_t stage = 0; stage < IndividualMeshBuildRecord::madvoro_stages; ++stage)
		{
			split[stage] = record.stage_seconds[stage];
			madvoro_sum += record.stage_seconds[stage];
		}
		// Residuals are signed (not clamped) so that an accounting error shows.  The closure residual also holds
		// untimed full/parity-path mappings when those run (full_seconds is reported separately).
		split[IndividualMeshBuildRecord::madvoro_stages] = record.partial_seconds - madvoro_sum;
		split[IndividualMeshBuildRecord::madvoro_stages + 1] = record.mapping_seconds;
		split[IndividualMeshBuildRecord::madvoro_stages + 2] =
			seconds - record.partial_seconds - record.full_seconds - record.mapping_seconds;
		split[IndividualMeshBuildRecord::madvoro_stages + 3] = record.ghost_rounds;
		double split_max[split_count];
		double split_sum[split_count];
		std::copy(split, split + split_count, split_max);
		std::copy(split, split + split_count, split_sum);
		struct
		{
			double value;
			int rank;
		} busiest = {split[1] + split[2] + split[3] + split[6], 0};
		double busiest_split[split_count];
		std::copy(split, split + split_count, busiest_split);
		struct
		{
			double value;
			int rank;
		} slowest = {seconds, 0};
		double slowest_split[split_count];
		std::copy(split, split + split_count, slowest_split);
#ifdef RICH_MPI
		slowest.rank = rank;
		MPI_Allreduce(MPI_IN_PLACE, &slowest, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
		MPI_Bcast(slowest_split, static_cast<int>(split_count), MPI_DOUBLE, slowest.rank, MPI_COMM_WORLD);
		busiest.rank = rank;
		MPI_Allreduce(MPI_IN_PLACE, split_max, static_cast<int>(split_count), MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE, split_sum, static_cast<int>(split_count), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE, &busiest, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
		MPI_Bcast(busiest_split, static_cast<int>(split_count), MPI_DOUBLE, busiest.rank, MPI_COMM_WORLD);
		int rank_count = 1;
		MPI_Comm_size(MPI_COMM_WORLD, &rank_count);
#else
		int const rank_count = 1;
#endif
		double closure[IndividualMeshBuildRecord::closure_slots][IndividualMeshBuildRecord::closure_counts];
		std::copy(&record.closure[0][0], &record.closure[0][0] + sizeof(closure) / sizeof(double), &closure[0][0]);
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, &closure[0][0], static_cast<int>(sizeof(closure) / sizeof(double)), MPI_DOUBLE,
			MPI_SUM, MPI_COMM_WORLD);
#endif
		if(rank != 0)
			return;
		string const stage_text(stage);
		char const* const mesh = stage_text.find("first-half") == string::npos ? "event" :
			(stage_text.find("shadow") == string::npos ? "first_half" : "first_half_shadow");
		string reason(record.reason);
		std::replace(reason.begin(), reason.end(), ' ', '_');
		std::cout << "INDIVIDUAL_MESH_BUILD mesh=" << mesh
			<< " result=" << record.result << " reason=" << reason
			<< " attempts=" << record.attempts
			<< " rebuilds_additions=" << record.rebuilds_for_additions
			<< " rebuilds_depth_only=" << record.rebuilds_depth_only
			<< " reexpansions=" << record.reexpansions
			<< " threshold=" << threshold_fraction
			<< " active_global=" << sums[1]
			<< " canonical_global=" << sums[2]
			<< " target_initial_max=" << maxima[0]
			<< " target_final_max=" << maxima[1]
			<< " target_final_sum=" << sums[0]
			<< " fraction_initial_max=" << maxima[2]
			<< " fraction_final_max=" << maxima[3]
			<< " fraction_final_max_rank=" << hottest.rank
			<< " seconds_max=" << maxima[4]
			<< " partial_seconds_max=" << maxima[5]
			<< " full_seconds_max=" << maxima[6];
		// stages=name:max/mean/busiest over the call; ghost rounds summed over the attempts.
		static char const* const split_names[split_count] = {"prepare", "delaunay", "tree", "radii", "range",
			"ghosts", "voronoi", "build_other", "mapping", "closure", "ghost_rounds"};
		std::cout << " busiest_rank=" << busiest.rank << " slowest_rank=" << slowest.rank
			<< " full_seconds_max=" << maxima[6] << " stages=";
		for(size_t item = 0; item < split_count; ++item)
			std::cout << (item > 0 ? "," : "") << split_names[item] << ":" << split_max[item] << "/"
				<< split_sum[item] / rank_count << "/" << busiest_split[item] << "/" << slowest_split[item];
		// closure_a<k>=local_d1,local_d2,remote_d1,remote_d2,batch,promote_local,
		// promote_remote,batch_invalid,batch_remote_skipped,ranks_adding
		for(size_t slot = 0; slot < IndividualMeshBuildRecord::closure_slots && slot < record.attempts; ++slot)
		{
			std::cout << " closure_a" << slot + 1 << "=";
			for(size_t count = 0; count < IndividualMeshBuildRecord::closure_counts; ++count)
				std::cout << (count > 0 ? "," : "") << static_cast<unsigned long long>(closure[slot][count]);
		}
		std::cout << std::endl;
	}

	bool HasPositiveThermalMargin(Conserved3D const& state, double mass_threshold)
	{
		if (not (state.mass > 0.0) or not (state.mass > mass_threshold) or not std::isfinite(state.mass) or not std::isfinite(state.energy) or not std::isfinite(abs(state.momentum)))
		{
			return false;
		}
		double const kinetic_energy = ScalarProd(state.momentum, state.momentum) / (2.0 * state.mass);
		double const internal_energy = state.energy - kinetic_energy;
		double const energy_scale = std::max(std::abs(state.energy), std::abs(kinetic_energy));
		return internal_energy > 1e-12 * energy_scale and std::isfinite(internal_energy);
	}

	struct IndividualFaceGeometry
	{
		size_t neighbor;
		double area;
		Vector3D centroid;
		Vector3D normal;
	};

	struct IndividualCellGeometry
	{
		size_t global;
		double volume;
		Vector3D centroid;
		vector<IndividualFaceGeometry> faces;
	};

	size_t GlobalNeighbor(Tessellation3D const& tess,
		size_t local_neighbor,
		size_t global_cell_count)
	{
		auto const& map = tess.GetIndicesInAllPoints();
		auto const found = map.find(local_neighbor);
		if(found == map.end() || found->second >= global_cell_count)
			return std::numeric_limits<size_t>::max();
		return found->second;
	}

	IndividualCellGeometry CaptureCellGeometry(Tessellation3D const& tess,
		size_t local,
		size_t global,
		size_t global_cell_count)
	{
		IndividualCellGeometry result;
		result.global = global;
		result.volume = tess.GetVolume(local);
		result.centroid = tess.GetCellCM(local);
		vector<size_t> neighbors;
		tess.GetNeighbors(local, neighbors);
		face_vec const& faces = tess.GetCellFaces(local);
		if(neighbors.size() != faces.size())
			throw std::logic_error("Voronoi face/neighbor count mismatch during partial parity check");
		result.faces.reserve(faces.size());
		for(size_t i = 0; i < faces.size(); ++i)
		{
			Vector3D normal = tess.Normal(faces[i]);
			double const normal_size = abs(normal);
			if(!(normal_size > 0))
				throw std::logic_error("Zero Voronoi face normal during partial parity check");
			normal *= 1.0 / normal_size;
			if(neighbors[i] < tess.getMeshPoints().size())
			{
				Vector3D const outward = tess.GetMeshPoint(neighbors[i]) -
					tess.GetMeshPoint(local);
				if(ScalarProd(normal, outward) < 0)
					normal *= -1;
			}
			result.faces.push_back({GlobalNeighbor(tess, neighbors[i], global_cell_count),
				tess.GetArea(faces[i]), tess.FaceCM(faces[i]), normal});
		}
		return result;
	}

	vector<IndividualCellGeometry> CaptureSelectedGeometry(
		Tessellation3D const& tess,
		ActiveMeshView const& view,
		vector<size_t> const& active,
		size_t global_cell_count)
	{
		vector<IndividualCellGeometry> result;
		result.reserve(active.size());
		for(size_t global : active)
		{
			if(!view.containsGlobal(global))
				throw std::logic_error(
					"Selected cell missing during partial parity check");
			result.push_back(CaptureCellGeometry(tess, view.globalToLocal(global),
				global, global_cell_count));
		}
		return result;
	}

	bool GeometryClose(double left, double right, double relative = 2e-8)
	{
		return std::abs(left - right) <= relative *
			std::max({1.0, std::abs(left), std::abs(right)});
	}

	bool GeometryClose(Vector3D const& left, Vector3D const& right,
		double relative = 2e-8)
	{
		return GeometryClose(left.x, right.x, relative) &&
			GeometryClose(left.y, right.y, relative) &&
			GeometryClose(left.z, right.z, relative);
	}

	bool GeometryCloseAtScale(Vector3D const& left, Vector3D const& right,
		double scale, double relative = 2e-8)
	{
		double const safe_scale = std::max(1.0, std::abs(scale));
		return GeometryClose(left.x / safe_scale, right.x / safe_scale, relative) &&
			GeometryClose(left.y / safe_scale, right.y / safe_scale, relative) &&
			GeometryClose(left.z / safe_scale, right.z / safe_scale, relative);
	}

	bool ActiveGeometryMatches(vector<IndividualCellGeometry> const& partial,
		Tessellation3D const& full,
		ActiveMeshView const& full_view,
		size_t global_cell_count,
		bool report_mismatch = true)
	{
		for(IndividualCellGeometry const& expected : partial)
		{
			size_t const full_local = full_view.globalToLocal(expected.global);
			IndividualCellGeometry const candidate = CaptureCellGeometry(full,
				full_local, expected.global,
				global_cell_count);
			double const cell_width = full.GetWidth(full_local);
			if(!GeometryClose(expected.volume, candidate.volume))
			{
				if(report_mismatch)
					std::cout << "Individual partial parity mismatch: cell "
						<< expected.global << " volume partial=" << expected.volume
						<< " full=" << candidate.volume << std::endl;
				return false;
			}
			if(!GeometryCloseAtScale(expected.centroid, candidate.centroid,
				cell_width))
			{
				if(report_mismatch)
					std::cout << "Individual partial parity mismatch: cell "
						<< expected.global << " centroid partial=" << expected.centroid
						<< " full=" << candidate.centroid << std::endl;
				return false;
			}
			if(expected.faces.size() != candidate.faces.size())
			{
				if(report_mismatch)
					std::cout << "Individual partial parity mismatch: cell "
						<< expected.global << " face count partial="
						<< expected.faces.size() << " full=" << candidate.faces.size()
						<< std::endl;
				return false;
			}
			vector<unsigned char> used(candidate.faces.size(), 0);
			for(IndividualFaceGeometry const& expected_face : expected.faces)
			{
				size_t best = candidate.faces.size();
				double best_distance = std::numeric_limits<double>::max();
				for(size_t i = 0; i < candidate.faces.size(); ++i)
				{
					if(used[i] || candidate.faces[i].neighbor != expected_face.neighbor)
						continue;
					double const distance = abs(candidate.faces[i].centroid -
						expected_face.centroid);
					if(distance < best_distance)
					{
						best = i;
						best_distance = distance;
					}
				}
				if(best == candidate.faces.size())
				{
					if(report_mismatch)
						std::cout << "Individual partial parity mismatch: cell "
							<< expected.global << " has no full face for neighbor "
							<< expected_face.neighbor << std::endl;
					return false;
				}
				if(!GeometryClose(expected_face.area, candidate.faces[best].area) ||
				   !GeometryCloseAtScale(expected_face.centroid,
					candidate.faces[best].centroid, cell_width) ||
				   !GeometryClose(expected_face.normal, candidate.faces[best].normal))
				{
					if(report_mismatch)
						std::cout << "Individual partial parity mismatch: cell "
							<< expected.global << " neighbor " << expected_face.neighbor
							<< " face area partial=" << expected_face.area
							<< " full=" << candidate.faces[best].area
							<< " centroid partial=" << expected_face.centroid
							<< " full=" << candidate.faces[best].centroid
							<< " normal partial=" << expected_face.normal
							<< " full=" << candidate.faces[best].normal << std::endl;
					return false;
				}
				used[best] = 1;
			}
		}
		return true;
	}

#ifdef RICH_MPI
	// Identity of every mesh point for one event: (owning rank, canonical index
	// on that rank); points outside the box are (-2, face-independent sentinel).
	// Collective (SyncPartialBuildData).
	vector<std::pair<int, size_t> > MeshPointIdentities(Tessellation3D& tess,
		ActiveMeshView const& view, size_t canonical_count, int rank)
	{
		size_t const mesh_size = tess.getMeshPoints().size();
		vector<int> owner(mesh_size, -1);
		auto const& procs = tess.GetDuplicatedProcs();
		auto const& ghosts = tess.GetGhostIndeces();
		for(size_t peer = 0; peer < ghosts.size() && peer < procs.size(); ++peer)
			for(size_t const ghost : ghosts[peer])
				if(ghost < mesh_size)
					owner[ghost] = procs[peer];
		vector<size_t> canonical(canonical_count);
		std::iota(canonical.begin(), canonical.end(), 0);
		vector<size_t> mesh_index(tess.GetPointNo(), ActiveMeshView::invalidIndex());
		for(size_t local = 0; local < view.localSize() && local < mesh_index.size(); ++local)
			mesh_index[local] = view.localToGlobal(local);
		tess.SyncPartialBuildData(mesh_index, canonical);
		vector<std::pair<int, size_t> > identities(mesh_size,
			std::make_pair(-1, ActiveMeshView::invalidIndex()));
		for(size_t point = 0; point < mesh_size; ++point)
		{
			if(tess.IsPointOutsideBox(point))
				identities[point] = std::make_pair(-2, std::numeric_limits<size_t>::max());
			else if(point < mesh_index.size())
				identities[point] = std::make_pair(point < tess.GetPointNo() ? rank : owner[point],
					mesh_index[point]);
		}
		return identities;
	}

	struct IdentifiedCellGeometry
	{
		size_t global = 0;
		double volume = 0;
		double width = 0;
		Vector3D centroid;
		// (neighbour identity, area, face centroid, unit normal), stably sorted by identity only; faces sharing an
		// identity (e.g. physical boundary faces) are matched by nearest face centre in the comparison.
		vector<std::tuple<std::pair<int, size_t>, double, Vector3D, Vector3D> > faces;
		// Any non-finite volume, width, centroid, area, face centre, or a normal without a finite positive length.
		bool invalid = false;
	};

	vector<IdentifiedCellGeometry> CaptureIdentifiedGeometry(Tessellation3D& tess,
		ActiveMeshView const& view, vector<size_t> const& cells, size_t canonical_count, int rank)
	{
		vector<std::pair<int, size_t> > const identities =
			MeshPointIdentities(tess, view, canonical_count, rank);
		vector<IdentifiedCellGeometry> result;
		result.reserve(cells.size());
		vector<size_t> neighbors;
		for(size_t const global : cells)
		{
			if(!view.containsGlobal(global))
				throw std::logic_error("Re-expansion check: selected cell missing from the mesh");
			size_t const local = view.globalToLocal(global);
			IdentifiedCellGeometry cell;
			cell.global = global;
			cell.volume = tess.GetVolume(local);
			cell.width = tess.GetWidth(local);
			cell.centroid = tess.GetCellCM(local);
			tess.GetNeighbors(local, neighbors);
			face_vec const& faces = tess.GetCellFaces(local);
			auto finite = [](Vector3D const& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); };
			cell.invalid = !(std::isfinite(cell.volume) && std::isfinite(cell.width) && cell.width > 0 &&
				finite(cell.centroid));
			for(size_t i = 0; i < faces.size() && i < neighbors.size(); ++i)
			{
				// Outward from this cell: the face's own orientation follows its
				// neighbour order, which two builds need not share.
				Vector3D normal = tess.GetFaceNeighbors(faces[i]).first == local ?
					tess.Normal(faces[i]) : -1.0 * tess.Normal(faces[i]);
				// Scale before normalising so that large finite components cannot overflow the norm.
				double const scale = std::max({std::abs(normal.x), std::abs(normal.y), std::abs(normal.z)});
				bool normal_valid = std::isfinite(scale) && scale > 0;
				if(normal_valid)
				{
					normal *= 1.0 / scale;
					double const length = abs(normal);
					normal_valid = std::isfinite(length) && length > 0;
					if(normal_valid)
						normal *= 1.0 / length;
				}
				double const area = tess.GetArea(faces[i]);
				Vector3D const centre = tess.FaceCM(faces[i]);
				cell.invalid = cell.invalid || !normal_valid || !std::isfinite(area) || !finite(centre);
				cell.faces.emplace_back(neighbors[i] < identities.size() ? identities[neighbors[i]] :
					std::make_pair(-1, ActiveMeshView::invalidIndex()), area, centre, normal);
			}
			std::stable_sort(cell.faces.begin(), cell.faces.end(), [](auto const& a, auto const& b)
				{return std::get<0>(a) < std::get<0>(b);});
			result.push_back(std::move(cell));
		}
		return result;
	}

	// Collective: compares the kept and the rebuilt mesh cell by cell, prints one
	// rank-0 line, and returns whether every rank's cells agree.  Topology must
	// match exactly; with w the cell width, the geometry must satisfy
	// |dV| <= 1e-12 max(V, w^3), |dA| <= 1e-12 max(A, w^2), a centroid or face
	// centre shift <= 1e-12 w + 64 DBL_EPSILON max(|x_a|, |x_b|) (coordinate
	// round-off: TDE cells at |x| ~ 1e3 with w ~ 0.05 differ by ~1.5e-12 w
	// between two builds), and a face-normal angle <= 1e-10 rad (outward
	// normals; opposite ones fail).  Any non-finite value fails.  The line
	// also reports the maxima against the provisional A1 opt-in limits.
	bool CheckReexpandComparison(vector<IdentifiedCellGeometry> const& kept,
		vector<IdentifiedCellGeometry> const& rebuilt, std::uint64_t event_tick)
	{
		double worst[5] = {0, 0, 0, 0, 0}; // ratios to the tolerances: volume, area, centroid, face centre, normal
		// The same maxima against the provisional A1 opt-in limits (astra, 2026-09-29): |dV| <= 1e-8 max(|V|, w^3),
		// |dA| <= 1e-7 max(|A|, w^2), centroid and face-centre shifts <= 1e-8 w + 64 DBL_EPSILON max(|x_a|, |x_b|).
		double provisional[4] = {0, 0, 0, 0};
		// cells, topology mismatches, faces, non-finite, cells and faces over any tolerance
		unsigned long long counts[6] = {kept.size(), 0, 0, 0, 0, 0};
		// Worst-area face, for the conditioning diagnosis: ratio, area kept, area rebuilt, w, V, smallest face
		// area of the cell / w^2, face count, cell centroid, |dV| / max(V, w^3), neighbour rank.
		double worst_face[12] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
		bool const same_cells = kept.size() == rebuilt.size();
		for(size_t c = 0; c < kept.size(); ++c)
		{
			IdentifiedCellGeometry const& a = kept[c];
			if(!same_cells || rebuilt[c].global != a.global || rebuilt[c].faces.size() != a.faces.size())
			{
				++counts[1];
				continue;
			}
			IdentifiedCellGeometry const& b = rebuilt[c];
			if(a.invalid || b.invalid)
			{
				++counts[3];
				continue;
			}
			double const w = a.width;
			double const volume_ratio = std::abs(a.volume - b.volume) / (1e-12 * std::max(std::abs(a.volume), w * w * w));
			worst[0] = std::max(worst[0], volume_ratio);
			provisional[0] = std::max(provisional[0], std::abs(a.volume - b.volume) /
				(1e-8 * std::max({std::abs(a.volume), std::abs(b.volume), w * w * w})));
			auto provisional_scale = [w](Vector3D const& x, Vector3D const& y)
			{
				return 1e-8 * w + 64 * std::numeric_limits<double>::epsilon() * std::max(abs(x), abs(y));
			};
			bool cell_over = volume_ratio > 1;
			auto position_scale = [w](Vector3D const& x, Vector3D const& y)
			{
				return 1e-12 * w + 64 * std::numeric_limits<double>::epsilon() * std::max(abs(x), abs(y));
			};
			double const centroid_ratio = abs(a.centroid - b.centroid) / position_scale(a.centroid, b.centroid);
			worst[2] = std::max(worst[2], centroid_ratio);
			provisional[2] = std::max(provisional[2], abs(a.centroid - b.centroid) /
				provisional_scale(a.centroid, b.centroid));
			cell_over = cell_over || centroid_ratio > 1;
			bool topology = true;
			// Faces are grouped by identity (same order in both lists); within a group each kept face is paired
			// with the nearest unused rebuilt face centre.
			vector<size_t> partner(a.faces.size(), a.faces.size());
			for(size_t first = 0; first < a.faces.size() && topology;)
			{
				size_t last = first;
				while(last < a.faces.size() && std::get<0>(a.faces[last]) == std::get<0>(a.faces[first]))
					++last;
				for(size_t f = first; f < last; ++f)
					if(std::get<0>(b.faces[f]) != std::get<0>(a.faces[first]))
						topology = false;
				if(topology)
				{
					vector<bool> used(last - first, false);
					for(size_t f = first; f < last; ++f)
					{
						size_t best = last;
						double best_distance = std::numeric_limits<double>::infinity();
						for(size_t g = first; g < last; ++g)
						{
							// Overflow-resistant distance: scale by the largest component difference.
							Vector3D const d = std::get<2>(a.faces[f]) - std::get<2>(b.faces[g]);
							double const scale = std::max({std::abs(d.x), std::abs(d.y), std::abs(d.z)});
							double const distance = scale > 0 ? scale * abs(d * (1.0 / scale)) : 0;
							if(!used[g - first] && std::isfinite(distance) && distance < best_distance)
							{
								best = g;
								best_distance = distance;
							}
						}
						if(best == last)
						{
							// No finite pairing: counted as a topology mismatch (collective rejection below).
							topology = false;
							break;
						}
						used[best - first] = true;
						partner[f] = best;
					}
				}
				first = last;
			}
			for(size_t f = 0; f < a.faces.size() && topology; ++f)
			{
				size_t const g = partner[f];
				++counts[2];
				double const area_a = std::get<1>(a.faces[f]);
				double const area_b = std::get<1>(b.faces[g]);
				Vector3D const& centre_a = std::get<2>(a.faces[f]);
				Vector3D const& centre_b = std::get<2>(b.faces[g]);
				Vector3D const& normal_a = std::get<3>(a.faces[f]);
				Vector3D const& normal_b = std::get<3>(b.faces[g]);
				double const area_ratio = std::abs(area_a - area_b) / (1e-12 * std::max(std::abs(area_a), w * w));
				worst[1] = std::max(worst[1], area_ratio);
				provisional[1] = std::max(provisional[1], std::abs(area_a - area_b) /
					(1e-7 * std::max({std::abs(area_a), std::abs(area_b), w * w})));
				double const centre_ratio = abs(centre_a - centre_b) / position_scale(centre_a, centre_b);
				worst[3] = std::max(worst[3], centre_ratio);
				provisional[3] = std::max(provisional[3], abs(centre_a - centre_b) / provisional_scale(centre_a, centre_b));
				// Angle between the two outward unit normals; opposite normals count as a full turn.
				double const angle = ScalarProd(normal_a, normal_b) > 0 ? abs(CrossProduct(normal_a, normal_b)) : 2.0;
				worst[4] = std::max(worst[4], angle / 1e-10);
				bool const face_over = area_ratio > 1 || centre_ratio > 1 || angle > 1e-10;
				counts[5] += face_over ? 1 : 0;
				cell_over = cell_over || face_over;
				if(area_ratio > worst_face[0])
				{
					double smallest = std::numeric_limits<double>::infinity();
					for(auto const& face : a.faces)
						smallest = std::min(smallest, std::get<1>(face));
					worst_face[0] = area_ratio;
					worst_face[1] = area_a;
					worst_face[2] = area_b;
					worst_face[3] = w;
					worst_face[4] = a.volume;
					worst_face[5] = smallest / (w * w);
					worst_face[6] = static_cast<double>(a.faces.size());
					worst_face[7] = a.centroid.x;
					worst_face[8] = a.centroid.y;
					worst_face[9] = a.centroid.z;
					worst_face[10] = volume_ratio * 1e-12;
					worst_face[11] = static_cast<double>(std::get<0>(a.faces[f]).first);
				}
			}
			if(!topology)
				++counts[1];
			else if(cell_over)
				++counts[4];
		}
		int rank = 0;
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
		MPI_Allreduce(MPI_IN_PLACE, counts, 6, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE, worst, 5, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE, provisional, 4, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
		struct { double value; int rank; } worst_owner = {worst_face[0], rank}, located;
		MPI_Allreduce(&worst_owner, &located, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
		MPI_Bcast(worst_face, 12, MPI_DOUBLE, located.rank, MPI_COMM_WORLD);
		bool const agree = counts[1] == 0 && counts[3] == 0 && worst[0] <= 1 && worst[1] <= 1 && worst[2] <= 1 &&
			worst[3] <= 1 && worst[4] <= 1;
		if(rank == 0)
			std::cout << "INDIVIDUAL_REEXPAND_VERIFY event_tick=" << event_tick << " cells=" << counts[0]
				<< " faces=" << counts[2] << " topology_mismatch_cells=" << counts[1] << " non_finite=" << counts[3]
				<< std::setprecision(3) << " ratio_volume=" << worst[0] << " ratio_area=" << worst[1]
				<< " ratio_centroid=" << worst[2] << " ratio_face_centre=" << worst[3] << " ratio_normal=" << worst[4]
				<< " cells_over=" << counts[4] << " faces_over=" << counts[5]
				<< " provisional_volume=" << provisional[0] << " provisional_area=" << provisional[1]
				<< " provisional_centroid=" << provisional[2] << " provisional_face_centre=" << provisional[3]
				<< " result=" << (agree ? "agree" : "mismatch") << std::endl;
		if(rank == 0 && worst_face[0] > 1)
			std::cout << "INDIVIDUAL_REEXPAND_VERIFY_WORST event_tick=" << event_tick << std::setprecision(6)
				<< " rank=" << located.rank << " area_ratio=" << worst_face[0] << std::setprecision(17)
				<< " area_kept=" << worst_face[1] << " area_rebuilt=" << worst_face[2] << std::setprecision(6)
				<< " face_area_over_w2=" << worst_face[1] / (worst_face[3] * worst_face[3])
				<< " smallest_face_over_w2=" << worst_face[5] << " faces=" << worst_face[6] << " width=" << worst_face[3]
				<< " volume=" << worst_face[4] << " volume_rel_diff=" << worst_face[10] << " neighbour_rank="
				<< worst_face[11] << " centroid=" << worst_face[7] << "," << worst_face[8] << "," << worst_face[9]
				<< std::endl;
		return agree;
	}
#endif
}

#ifdef RICH_MPI
bool IndividualClosureTestAccess::retainedMatchesFullBuild(HDSim3D& sim, std::vector<size_t> const& checked,
	std::uint64_t tick)
{
	int rank = 0;
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	size_t const canonical_count = sim.individual_points_.size();
	// Each stage can fail on one rank only; agree before the next collective stage.
	auto all_ok = [](bool ok)
	{
		int flag = ok ? 1 : 0;
		MPI_Allreduce(MPI_IN_PLACE, &flag, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
		return flag != 0;
	};
	vector<IdentifiedCellGeometry> kept;
	bool ok = true;
	try
	{
		ActiveMeshView const view(sim.tess_, canonical_count);
		for(size_t global : checked)
			ok = ok && global < canonical_count && view.containsGlobal(global);
		if(ok)
			kept = CaptureIdentifiedGeometry(sim.tess_, view, checked, canonical_count, rank);
	}
	catch(...)
	{
		ok = false;
	}
	if(!all_ok(ok))
		return false;
	sim.tess_.BuildParallel(sim.individual_points_, true, true);
	vector<IdentifiedCellGeometry> rebuilt;
	try
	{
		ActiveMeshView const full_view(sim.tess_, canonical_count);
		rebuilt = CaptureIdentifiedGeometry(sim.tess_, full_view, checked, canonical_count, rank);
	}
	catch(...)
	{
		ok = false;
	}
	if(!all_ok(ok))
		return false;
	return CheckReexpandComparison(kept, rebuilt, tick);
}
#endif

Tessellation3D& HDSim3D::getTessellation(void)
{
	return tess_;
}

vector<ComputationalCell3D>& HDSim3D::getCells(void)
{
	return cells_;
}

vector<Conserved3D>& HDSim3D::getExtensives(void)
{
	return extensive_;
}

const vector<Conserved3D>& HDSim3D::getExtensives(void) const
{
	return extensive_;
}

void HDSim3D::SetSphericalShellProjector(
	std::shared_ptr<SphericalShellProjector3D> projector,
	FluxCalculator3D const& perturbation_flux_calculator)
{
	spherical_shell_projector_ = std::move(projector);
	spherical_shell_geometry_ = spherical_shell_projector_ ? spherical_shell_projector_->GetShellGeometry() : nullptr;
	spherical_perturbation_flux_calculator_ = spherical_shell_projector_ ? &perturbation_flux_calculator : nullptr;
	RefreshSphericalShellGeometry("initial mesh", true);
}

void HDSim3D::RefreshSphericalShellGeometry(char const* update_name, bool always_report)
{
	if(not spherical_shell_geometry_)
	{
		return;
	}
	bool const mesh_changed = spherical_shell_geometry_->Update(tess_);
	if(not always_report and not mesh_changed)
	{
		return;
	}
#ifdef RICH_MPI
	int rank = -1;
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	if (rank != 0)
		return;
#endif
	std::cout << "Spherical shell update (" << update_name << "): " << spherical_shell_geometry_->GetShellRadii().size() << " shells" << std::endl;
}

FluxCalculator3D const& HDSim3D::GetSphericalPerturbationFluxCalculator(void) const
{
	if(not spherical_perturbation_flux_calculator_)
	{
		throw UniversalError("Spherical symmetry requires a perturbation flux calculator");
	}
	return *spherical_perturbation_flux_calculator_;
}

FluxCalculator3D const& HDSim3D::GetFullStateFluxCalculator(void) const
{
	return spherical_shell_projector_ ? GetSphericalPerturbationFluxCalculator() : fc_;
}

void HDSim3D::ApplySphericalBackgroundCorrection(
	vector<ComputationalCell3D> const& stage_input_cells,
	vector<Conserved3D> const& stage_input_extensives,
	vector<Vector3D> const& face_velocities,
	vector<Vector3D> const& point_velocities,
	double time,
	double dt,
	bool source_before_extensive_update,
	vector<Conserved3D>& full_candidate,
	vector<double>* stage_energy_excess)
{
	if (!spherical_shell_projector_)
		return;

	size_t const local_count = tess_.GetPointNo();
	if (stage_energy_excess != nullptr && stage_energy_excess->size() != local_count)
		throw std::logic_error(
			"HDSim3D::ApplySphericalBackgroundCorrection: stage energy excess size mismatch");
	vector<Conserved3D> background_extensives;
	spherical_shell_projector_->ProjectExtensives(tess_,
		stage_input_extensives, background_extensives);
	double maximum_background_deviation = 0;
	for (size_t i = 0; i < local_count; ++i) {
		double scale =
			std::abs(background_extensives[i].mass) +
			abs(background_extensives[i].momentum) +
			std::abs(background_extensives[i].energy) +
			std::abs(background_extensives[i].internal_energy);
		double deviation =
			std::abs(stage_input_extensives[i].mass -
				background_extensives[i].mass) +
			abs(stage_input_extensives[i].momentum -
				background_extensives[i].momentum) +
			std::abs(stage_input_extensives[i].energy -
				background_extensives[i].energy) +
			std::abs(stage_input_extensives[i].internal_energy -
				background_extensives[i].internal_energy);
		for (size_t tracer = 0; tracer < MAX_TRACERS; ++tracer) {
			if (PassiveFateTracers::IsPassive(tracer))
				continue;
			scale += std::abs(background_extensives[i].tracers[tracer]);
			deviation += std::abs(stage_input_extensives[i].tracers[tracer] -
				background_extensives[i].tracers[tracer]);
		}
		maximum_background_deviation = std::max(maximum_background_deviation, deviation / std::max(scale, 1e-300));
	}
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &maximum_background_deviation, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
	bool const symmetric_to_roundoff = maximum_background_deviation <= 1e-12;
	vector<ComputationalCell3D> background_cells = stage_input_cells;
	background_extensives.resize(local_count);
	background_cells.resize(local_count);
	cu_(background_cells, eos_, tess_, background_extensives);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, background_extensives, true);
	MPI_exchange_data(tess_, background_cells, true);
#endif

	vector<Conserved3D> background_fluxes;
	std::vector<std::pair<ComputationalCell3D, ComputationalCell3D>> background_face_values;
	fc_.Calculate(background_fluxes, tess_, face_velocities, background_cells, background_extensives, eos_, time, dt, background_face_values);

	vector<Conserved3D> background_candidate = background_extensives;
	vector<double> background_excess;
	auto apply_background_source = [&]()
	{
		if (stage_energy_excess != nullptr) {
			background_excess.assign(local_count, 0.0);
			source_.ApplyWithStageEnergyExcess(tess_, background_cells, background_fluxes, point_velocities,
				time, dt, background_candidate, background_excess);
		}
		else {
			source_(tess_, background_cells, background_fluxes, point_velocities,
				time, dt, background_candidate);
		}
	};
	if (source_before_extensive_update) {
		double const source_start = StepDiagnosticWallTime();
		apply_background_source();
		last_source_step_timing_.second_seconds +=
			StepDiagnosticWallTime() - source_start;
		++last_source_step_timing_.calls;
		eu_(background_fluxes, tess_, dt, background_cells,
			background_candidate, time, face_velocities,
			point_velocities, background_face_values);
	}
	else {
		eu_(background_fluxes, tess_, dt, background_cells,
			background_candidate, time, face_velocities,
			point_velocities, background_face_values);
		double const source_start = StepDiagnosticWallTime();
		apply_background_source();
		last_source_step_timing_.first_seconds +=
			StepDiagnosticWallTime() - source_start;
		++last_source_step_timing_.calls;
	}

	vector<Conserved3D> background_rate = background_candidate;
	for (size_t i = 0; i < local_count; ++i)
	{
		background_rate[i] -= background_extensives[i];
	}
	vector<Conserved3D> projected_background_rate;
	spherical_shell_projector_->ProjectRates(tess_,
		background_rate, projected_background_rate);

	// Evolve a nonspherical state with the ordinary 3-D operator and only
	// replace the angular error of the spherical-background contribution:
	// P L_S(PU) + L(U) - L_S(PU).
	if (!symmetric_to_roundoff)
		++spherical_perturbation_evaluation_count_;

	if (stage_energy_excess != nullptr) {
		vector<Conserved3D> background_excess_conserved(local_count);
		for (size_t i = 0; i < local_count; ++i)
			background_excess_conserved[i].energy = background_excess[i];
		vector<Conserved3D> projected_background_excess;
		spherical_shell_projector_->ProjectRates(tess_,
			background_excess_conserved, projected_background_excess);
		for (size_t i = 0; i < local_count; ++i) {
			if (symmetric_to_roundoff)
				(*stage_energy_excess)[i] = projected_background_excess[i].energy;
			else
				(*stage_energy_excess)[i] = projected_background_excess[i].energy +
					((*stage_energy_excess)[i] - background_excess[i]);
		}
	}

	for(size_t i = 0; i < local_count; ++i)
	{
		if(symmetric_to_roundoff)
		{
			full_candidate[i] = background_extensives[i] + projected_background_rate[i];
		}
		else
		{
			Conserved3D const full_rate = full_candidate[i] - stage_input_extensives[i];
			full_candidate[i] = stage_input_extensives[i] + projected_background_rate[i] + (full_rate - background_rate[i]);
		}
		if(full_candidate[i].mass > 0)
		{
			full_candidate[i].internal_energy = full_candidate[i].energy - ScalarProd(full_candidate[i].momentum, full_candidate[i].momentum) / (2.0 * full_candidate[i].mass);
		}
	}
}

HDSim3D::HDSim3D(Tessellation3D& tess,
	vector<ComputationalCell3D>& cells,
	vector<Conserved3D>& extensives,
	const EquationOfState& eos,
	ProgressTracker &pt,
	const PointMotion3D& pm,
	TimeStepFunction3D& tsc,
	const FluxCalculator3D& fc,
	const CellUpdater3D& cu,
	const ExtensiveUpdater3D& eu,
	const SourceTerm3D& source,
	const pair<vector<string>, vector<string> >& tsn,
	bool SR
	#ifdef RICH_MPI
	, std::shared_ptr<CostCalculator3D> cost_calc
	#endif // RICH_MPI
	) :
	tess_(tess),
	eos_(eos), cells_(cells), extensive_(extensives), pm_(pm), tsc_(tsc), fc_(fc), cu_(cu), eu_(eu), source_(source), pt_(pt),
	special_relativity_(SR)
	#ifdef RICH_MPI
	, cost_calc_(cost_calc), exchange_chain_(MPI_COMM_WORLD)
	#endif // RICH_MPI
{
	EraseHDSimRuntimeState(this);
	const bool validity_check = tess.GetPointNo() <= cells.size();
	assert(validity_check);
	assert(tsn.second.size() <= MAX_STICKERS);
	assert(tsn.first.size() <= MAX_TRACERS);
	// sort tracers and stickers
	size_t N = tess.GetPointNo();
	vector<size_t> tindex = sort_index(tsn.first);
	vector<size_t> sindex = sort_index(tsn.second);
	ComputationalCell3D::tracerNames = VectorValues(tsn.first, tindex);
	ComputationalCell3D::stickerNames = VectorValues(tsn.second, sindex);
	for (size_t i = 0; i < N; ++i)
	{
		for (size_t j = 0; j < tindex.size(); ++j)
			cells_[i].tracers[j] = cells[i].tracers[tindex[j]];
		for (size_t j = 0; j < sindex.size(); ++j)
			cells_[i].stickers[j] = cells[i].stickers[sindex[j]];
	}

#ifdef RICH_MPI
	ComputationalCell3D cdummy;
	MPI_exchange_data(tess_, cells_, true);
#endif
	extensive_.resize(N);
	if (SR)
	{
		for (size_t i = 0; i < N; ++i)
			PrimitiveToConservedSR(cells_[i], tess.GetVolume(i), extensive_[i], eos_);
	}
	else
	{
		for (size_t i = 0; i < N; ++i)
			PrimitiveToConserved(cells_[i], tess.GetVolume(i), extensive_[i]);
	}
}

HDSim3D::~HDSim3D(void)
{
	EraseHDSimRuntimeState(this);
}

bool HDSim3D::HasIndividualMeshState(void) const
{
	HDSimRuntimeRegistry& registry = HDSimRuntimeStates();
	if(registry.individual_active_count.load(std::memory_order_acquire) == 0)
		return false;
	std::lock_guard<std::mutex> lock(registry.mutex);
	auto const it = registry.states.find(this);
	return it != registry.states.end() && it->second.individual_mesh_state_active;
}

void HDSim3D::MarkIndividualMeshStateActive(void)
{
	MarkIndividualMeshState(this, true);
}

void HDSim3D::ResetIndividualPartialBuildEma(void) noexcept
{
	ResetPartialBuildCrossoverEmaOnly(this);
}

namespace
{
	void CalcFaceVelocities(Tessellation3D const& tess, vector<Vector3D> const& point_vel, vector<Vector3D>& res)
	{
		size_t N = tess.GetTotalFacesNumber();
		res.resize(N);
		VOLT::HostParallelFor("rich.hydro.motion", N, [&](size_t i)
		{
			if (tess.BoundaryFace(i))
				res[i] = Vector3D();
			else
			{
				try
				{
					res[i] = tess.CalcFaceVelocity(i, point_vel[tess.GetFaceNeighbors(i).first], point_vel[tess.GetFaceNeighbors(i).second]);
				}
				catch (UniversalError & /*eo*/)
				{
					throw;
				}
			}
		});
	}

	void CalcActiveIncidentFaceVelocities(Tessellation3D const& tess,
		vector<Vector3D> const& point_vel,
		vector<unsigned char> const& active_mask,
		vector<Vector3D>& res)
	{
		size_t const N = tess.GetTotalFacesNumber();
		size_t const MaskSize = active_mask.size();
		res.resize(N);
		VOLT::HostParallelFor("rich.hydro.motion", N, [&](size_t i)
		{
			if(tess.BoundaryFace(i))
			{
				res[i] = Vector3D();
				return;
			}
			auto const& Neighbors = tess.GetFaceNeighbors(i);
			bool const Active =
				(Neighbors.first < MaskSize && active_mask[Neighbors.first] != 0) ||
				(Neighbors.second < MaskSize && active_mask[Neighbors.second] != 0);
			if(!Active)
			{
				res[i] = Vector3D();
				return;
			}
			res[i] = tess.CalcFaceVelocity(i, point_vel[Neighbors.first],
				point_vel[Neighbors.second]);
		});
	}

	void CalcOwnedActiveFaceVelocities(Tessellation3D const& tess,
		vector<Vector3D> const& point_vel,
		vector<size_t> const& active_indices,
		vector<unsigned char> const& active_mask,
		vector<Vector3D>& res)
	{
		size_t const N = tess.GetTotalFacesNumber();
		size_t const OwnedCount = tess.GetPointNo();
		size_t const MaskSize = active_mask.size();
		res.resize(N);
		VOLT::HostParallelFor("rich.hydro.motion", N, [&](size_t i)
		{
			res[i] = Vector3D();
		});
		VOLT::HostParallelFor("rich.hydro.motion", active_indices.size(), [&](size_t idx)
		{
			size_t const Local = active_indices[idx];
			face_vec const& Faces = tess.GetCellFaces(Local);
			for(size_t const Face : Faces)
			{
				if(tess.BoundaryFace(Face))
					continue;
				auto const& Neighbors = tess.GetFaceNeighbors(Face);
				if(Neighbors.second == Local && Neighbors.first < OwnedCount &&
				   Neighbors.first < MaskSize && active_mask[Neighbors.first] != 0)
					continue;
				res[Face] = tess.CalcFaceVelocity(Face, point_vel[Neighbors.first],
					point_vel[Neighbors.second]);
			}
		});
	}

	void MovePoints(Tessellation3D& tess, std::vector<Vector3D> const& point_vel, double const dt)
	{
		size_t const N = tess.GetPointNo();
		std::vector<Vector3D>& points = tess.accessMeshPoints();
		VOLT::HostParallelFor("rich.hydro.motion", N, [&](size_t i)
		{
			points[i] += point_vel[i] * dt;
		});
	}

	//! \brief res = other, element by element on the host's threads (res keeps its storage when it is large enough)
	template<typename T>
	void ParallelCopy(vector<T>& res, vector<T> const& other)
	{
		res.resize(other.size());
		VOLT::HostParallelFor("rich.hydro.update", other.size(), [&](size_t i)
		{
			res[i] = other[i];
		});
	}

	#ifdef RICH_MPI
		void UpdateTessellation(Tessellation3D& tess, const vector<Vector3D>& point_vel, double dt, ExchangeChain &chain, vector<Vector3D> &points, std::vector<Vector3D> const* orgpoints = nullptr)
	#else // RICH_MPI
		void UpdateTessellation(Tessellation3D& tess, const vector<Vector3D>& point_vel, double dt, vector<Vector3D> &points, std::vector<Vector3D> const* orgpoints = nullptr)
	#endif // RICH_MPI
	{
		MEMORY_PROFILE_SCOPE("tessellation rebuild");
		if (orgpoints == nullptr)
		{
			const vector<Vector3D> &mesh = tess.getMeshPoints();
			points.assign(mesh.begin(), mesh.end());
		}
		else
			points = *orgpoints;
		points.resize(tess.GetPointNo());
		if(orgpoints != nullptr)
		{
			size_t const N = points.size();
			for (size_t i = 0; i < N; ++i)
				points[i] += point_vel[i] * dt;
		}
		
		#ifdef RICH_MPI
		tess.BuildParallel(points);
		chain.Exchange(tess.GetSentProcs(), tess.GetSentPoints(), tess.GetSelfIndex());
		#else // RICH_MPI
		tess.Build(points);
		#endif // RICH_MPI
	}

	void ExtensiveAvg(vector<Conserved3D>& res, vector<Conserved3D> const& other)
	{
		assert(res.size() == other.size());
		size_t N = res.size();
		VOLT::HostParallelFor("rich.hydro.update", N, [&](size_t i)
		{
			res[i] += other[i];
			res[i] *= 0.5;
			double kinetic = 0.5 * ScalarProd(res[i].momentum, res[i].momentum) / res[i].mass;
    		res[i].internal_energy = res[i].energy - kinetic;
		});
	}

	std::pair<std::vector<size_t>, std::vector<size_t>>
	FindXBoundaryFaces(const Tessellation3D& tess)
	{
		auto box = tess.GetBoxCoordinates();
		Vector3D ll = box.first;
		Vector3D ur = box.second;
		size_t Norg = tess.GetPointNo();
		std::vector<size_t> left_faces, right_faces;
		size_t Nfaces = tess.GetTotalFacesNumber();
		for (size_t i = 0; i < Nfaces; ++i)
		{
			if (!tess.BoundaryFace(i))
				continue;
			Vector3D normal = normalize(tess.Normal(i));
			if (std::abs(normal.x) < 0.5)
				continue;
			size_t n0 = tess.GetFaceNeighbors(i).first;
			size_t n1 = tess.GetFaceNeighbors(i).second;
			size_t ghost = (n0 < Norg) ? n1 : n0;
			Vector3D ghost_point = tess.GetMeshPoint(ghost);
			if (ghost_point.x < ll.x)
				left_faces.push_back(i);
			else if (ghost_point.x > ur.x)
				right_faces.push_back(i);
		}
		return std::make_pair(left_faces, right_faces);
	}

	double SetBoundaryFaceVelocities(
		const std::vector<size_t>& face_indices,
		const Tessellation3D& tess,
		const std::vector<ComputationalCell3D>& cells,
		const EquationOfState& eos,
		const Hllc3D& hllc,
		const ComputationalCell3D* external_state,
		std::vector<Vector3D>& face_vel)
	{
		double weighted_vx = 0;
		double total_area = 0;
		size_t Norg = tess.GetPointNo();
		for (size_t fi : face_indices)
		{
			const std::pair<size_t, size_t>& neighbors = tess.GetFaceNeighbors(fi);
			size_t n0 = neighbors.first;
			size_t n1 = neighbors.second;
			size_t interior = (n0 < Norg) ? n0 : n1;
			Vector3D raw_normal = normalize(tess.Normal(fi));
			double sign = (n0 < Norg) ? 1.0 : -1.0;
			double nx_sign = (raw_normal.x * sign > 0) ? 1.0 : -1.0;
			Vector3D outward_normal(nx_sign, 0, 0);

			double contact_speed;
			if (external_state == nullptr)
			{
				const ComputationalCell3D& cell = cells[interior];
				ComputationalCell3D vacuum_state = cell;
				double vac_factor = 1e-10;
				vacuum_state.velocity = Vector3D(0, 0, 0);
				vacuum_state.density = cell.density * vac_factor;
				vacuum_state.pressure = cell.pressure * vac_factor * 0.01;
				vacuum_state.internal_energy = eos.dp2e(vacuum_state.density, vacuum_state.pressure, cell.tracers, ComputationalCell3D::tracerNames);
				std::pair<double, double> ustar_pstar = hllc.GetUstarPstar(cell, vacuum_state, eos, outward_normal);
				contact_speed = ustar_pstar.first;
			}
			else
			{
				std::pair<double, double> ustar_pstar = hllc.GetUstarPstar(cells[interior], *external_state, eos, outward_normal);
				contact_speed = ustar_pstar.first;
			}
			face_vel[fi] = contact_speed * outward_normal;
			double area = tess.GetArea(fi);
			weighted_vx += contact_speed * outward_normal.x * area;
			total_area += area;
		}
		return (total_area > 0) ? (weighted_vx / total_area) : 0.0;
	}

	double OverrideBoundaryFluxes(
		const std::vector<size_t>& face_indices,
		const Tessellation3D& tess,
		const std::vector<ComputationalCell3D>& cells,
		const EquationOfState& eos,
		const Hllc3D& hllc,
		const ComputationalCell3D* external_state,
		std::vector<Conserved3D>& fluxes,
		std::vector<Vector3D>& face_vel)
	{
		double weighted_vx = 0;
		double total_area = 0;
		size_t Norg = tess.GetPointNo();
		for (size_t fi : face_indices)
		{
			const std::pair<size_t, size_t>& neighbors = tess.GetFaceNeighbors(fi);
			size_t n0 = neighbors.first;
			size_t n1 = neighbors.second;
			size_t interior = (n0 < Norg) ? n0 : n1;
			Vector3D raw_normal = normalize(tess.Normal(fi));
			double sign = (n0 < Norg) ? 1.0 : -1.0;
			double nx_sign = (raw_normal.x * sign > 0) ? 1.0 : -1.0;
			Vector3D outward_normal(nx_sign, 0, 0);

			double contact_speed;
			if (external_state == nullptr)
			{
				const ComputationalCell3D& cell = cells[interior];
				ComputationalCell3D vacuum_state = cell;
				double vac_factor = 1e-10;
				vacuum_state.density = cell.density * vac_factor;
				vacuum_state.pressure = cell.pressure * vac_factor;
				vacuum_state.internal_energy = eos.dp2e(vacuum_state.density, vacuum_state.pressure, cell.tracers, ComputationalCell3D::tracerNames);
				std::pair<double, double> ustar_pstar = hllc.GetUstarPstar(cell, vacuum_state, eos, outward_normal);
				contact_speed = ustar_pstar.first;
				fluxes[fi] = Conserved3D();
			}
			else
			{
				std::pair<double, double> ustar_pstar = hllc.GetUstarPstar(cells[interior], *external_state, eos, outward_normal);
				contact_speed = ustar_pstar.first;
				Vector3D fv = contact_speed * outward_normal;
				RotateSolveBack3D(outward_normal, cells[interior], *external_state, fv, hllc, fluxes[fi], eos);
			}
			face_vel[fi] = contact_speed * outward_normal;
			double area = tess.GetArea(fi);
			weighted_vx += contact_speed * outward_normal.x * area;
			total_area += area;
		}
		return (total_area > 0) ? (weighted_vx / total_area) : 0.0;
	}

	void SetBoxAndRebuild(Tessellation3D& tess, const Vector3D& new_ll, const Vector3D& new_ur,
		std::vector<Vector3D>& points_scratch
	#ifdef RICH_MPI
		, ExchangeChain& chain
	#endif
	)
	{
		tess.SetBox(new_ll, new_ur);
		const vector<Vector3D>& mesh = tess.getMeshPoints();
		points_scratch.assign(mesh.begin(), mesh.end());
		points_scratch.resize(tess.GetPointNo());
	#ifdef RICH_MPI
		tess.BuildParallel(points_scratch);
		chain.Exchange(tess.GetSentProcs(), tess.GetSentPoints(), tess.GetSelfIndex());
	#else
		tess.Build(points_scratch);
	#endif
	}
}

void HDSim3D::PrepareIndividualEntryPointVelocities(double next_time_step)
{
	MarkIndividualMeshState(this, true);
	individual_entry_point_velocities_.clear();
	if(!pm_.MovedPoints() || !(std::isfinite(next_time_step) && next_time_step > 0))
		return;
	double const time = pt_.getTime();
	// Owned primitives may have changed since the last exchange (the TDE's
	// central sink runs after the global step); the point motion reads the
	// neighbours'.
#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif
	vector<Vector3D> velocities;
	pm_(tess_, cells_, time, velocities);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, velocities, true);
#endif
	pm_.ApplyFix(tess_, cells_, time, next_time_step, velocities);
	// The tightest individual hydro limit on this state with these velocities
	// (as SynchronizedTimeStepLimits before its drift guard, CFL part: the
	// source part is in the global suggestion the anchor also takes): the
	// anchor must not exceed it (TDE job 10233030: thermal-floored cells at
	// 1.82e-3 against an anchor of 0.9 x the 2.09e-3 global suggestion took
	// the bin below).  Collective.
	individual_entry_reference_step_ = 0;
	if(auto const* cfl = dynamic_cast<CourantFriedrichsLewy const*>(&tsc_))
	{
		size_t const N = tess_.GetPointNo();
		vector<Vector3D> mesh_velocities(velocities.begin(),
			velocities.begin() + static_cast<std::ptrdiff_t>(std::min(N, velocities.size())));
		mesh_velocities.resize(N);
#ifdef RICH_MPI
		MPI_exchange_data(tess_, mesh_velocities, true);
#endif
		vector<Vector3D> face_velocities;
		CalcFaceVelocities(tess_, mesh_velocities, face_velocities);
		vector<double> limits;
		cfl->CellTimeSteps(tess_, cells_, eos_, face_velocities, limits, false);
		double minimum = std::numeric_limits<double>::infinity();
		for(size_t local = 0; local < std::min(N, limits.size()); ++local)
			if(std::isfinite(limits[local]) && limits[local] > 0)
				minimum = std::min(minimum, limits[local]);
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, &minimum, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
#endif
		individual_entry_reference_step_ = std::isfinite(minimum) ? minimum : 0;
	}
	size_t const owned = std::min(tess_.GetPointNo(), std::min(velocities.size(), cells_.size()));
	individual_entry_point_velocities_.reserve(owned);
	for(size_t i = 0; i < owned; ++i)
		individual_entry_point_velocities_.emplace_back(cells_[i].ID, velocities[i]);
}



double HDSim3D::ComputeIndividualEntryIntervalBound(void)
{
	// After the scheduler state became owned-only: the limits a synchronized
	// event takes (wave speed, the entry state's sources after the post-step
	// sink/AMR callback, the drift guard for the entry velocities), so the
	// first interval respects all of them.  Collective.  A stationary mesh
	// (no entry velocities) takes them with generators at rest.
	size_t const N = tess_.GetPointNo();
	// By stable ID, as setInitialPointVelocities applies them.
	std::unordered_map<size_t, Vector3D> by_id;
	by_id.reserve(individual_entry_point_velocities_.size());
	for(auto const& entry : individual_entry_point_velocities_)
		by_id.emplace(entry.first, entry.second);
	vector<Vector3D> velocities(N, Vector3D());
	for(size_t i = 0; i < std::min(N, cells_.size()); ++i)
	{
		auto const found = by_id.find(cells_[i].ID);
		if(found != by_id.end())
			velocities[i] = found->second;
	}
	vector<double> limits(N, std::numeric_limits<double>::infinity());
	vector<Vector3D> accelerations;
	if(!SynchronizedTimeStepLimits(velocities, limits, accelerations))
		return 0;
	double minimum = std::numeric_limits<double>::infinity();
	for(size_t i = 0; i < std::min(N, limits.size()); ++i)
		if(std::isfinite(limits[i]) && limits[i] > 0)
			minimum = std::min(minimum, limits[i]);
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &minimum, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
#endif
	return std::isfinite(minimum) ? minimum : 0;
}

void HDSim3D::timeAdvance2(void)
{
	MarkIndividualMeshState(this, false);
	last_source_step_timing_ = SourceStepTiming();
	last_mesh_build_timing_ = MeshBuildTiming();
	RefreshSphericalShellGeometry("timeAdvance2 entry");
	MEMORY_PROFILE_SCOPE("hydro timeAdvance2");
#ifdef RICH_MPI
	this->exchange_chain_.Reset(tess_.GetPointNo());
#endif // RICH_MPI
	MEMORY_DEBUG_PRINT("hydro: after MPI reset");
	const double time = pt_.getTime();
	vector<Vector3D> &point_vel = this->point_vel_scratch_;
	vector<Vector3D> &face_vel = this->face_vel_scratch_;
	vector<Conserved3D> &fluxes = this->fluxes_scratch_;
	vector<Conserved3D> &mid_extensives = this->mid_extensives_scratch_;
	std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > &face_values = this->face_values_scratch_;
	point_vel.clear();
	face_vel.clear();
	face_vel_build_generation_ = kNoFaceVelocityGeneration;
	fluxes.clear();
	pm_(tess_, cells_, time, point_vel);
#ifdef RICH_MPI
	Vector3D vdummy;
	MPI_exchange_data(tess_, point_vel, true);
#endif

	CalcFaceVelocities(tess_, point_vel, face_vel);
	double dt = tsc_(tess_, cells_, eos_, face_vel, time);
	pm_.ApplyFix(tess_, cells_, time, dt, point_vel);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, point_vel, true);
#endif
	CalcFaceVelocities(tess_, point_vel, face_vel);
	if (auto* cfl = dynamic_cast<CourantFriedrichsLewy*>(&tsc_))
		cfl->SetPointVelocities(&point_vel);
	else if (auto* cfl1d = dynamic_cast<CFL1D*>(&tsc_))
		cfl1d->SetPointVelocities(&point_vel);
	dt = tsc_(tess_, cells_, eos_, face_vel, time);
	MEMORY_DEBUG_PRINT("hydro: after CFL + face velocities");
	auto t1 = get_time();
	auto t2 = t1;
	GetFullStateFluxCalculator().Calculate(
		fluxes, tess_, face_vel, cells_, extensive_,
		eos_, time, dt, face_values);
	MEMORY_DEBUG_PRINT("hydro: after flux calc");
	ParallelCopy(mid_extensives, extensive_);
	eu_(fluxes, tess_, dt, cells_, mid_extensives, time,
		face_vel, point_vel, face_values);
	MEMORY_DEBUG_PRINT("hydro: after extensive update");
	bool const track_stage_energy_excess = source_.HasStageEnergyExcess();
	vector<double> stage1_energy_excess;
	t1 = get_time();
	double const first_source_start = StepDiagnosticWallTime();
	if (track_stage_energy_excess)
	{
		stage1_energy_excess.assign(tess_.GetPointNo(), 0.0);
		source_.ApplyWithStageEnergyExcess(tess_, cells_, fluxes, point_vel, time, dt,
			mid_extensives, stage1_energy_excess);
	}
	else
	{
		source_(tess_, cells_, fluxes, point_vel, time, dt,
			mid_extensives);
	}
	last_source_step_timing_.first_seconds +=
		StepDiagnosticWallTime() - first_source_start;
	++last_source_step_timing_.calls;
	t2 = get_time();
	DisplayTime(t1, t2, "Source time ");
	ApplySphericalBackgroundCorrection(cells_, extensive_, face_vel,
		point_vel, time, dt, false, mid_extensives,
		track_stage_energy_excess ? &stage1_energy_excess : nullptr);
	MEMORY_DEBUG_PRINT("hydro: after source terms");
	// if (pt_.getCycle() % 10 == 0 && pm_.MovedPoints())
	// {
		// vector<Vector3D>& mesh = tess_.accessMeshPoints();
		// mesh.resize(tess_.GetPointNo());
		// vector<size_t> order = HilbertOrder3D(mesh);
		// size_t Nlocal = order.size();
		// ApplyPermutation(mesh, order);
		// mid_extensives.resize(Nlocal);
		// ApplyPermutation(mid_extensives, order);
		// extensive_.resize(Nlocal);
		// ApplyPermutation(extensive_, order);
		// cells_.resize(Nlocal);
		// ApplyPermutation(cells_, order);
		// point_vel.resize(Nlocal);
		// ApplyPermutation(point_vel, order);
// #ifdef RICH_MPI
		// tess_.PreparePoints(mesh, order);
// #endif
	// }
	Conserved3D edummy;
	ComputationalCell3D cdummy;
	if(pm_.MovedPoints())
	{
		MovePoints(tess_, point_vel, dt);
		t1 = get_time();
		{
			MeshBuildTimer mesh_build_timer(last_mesh_build_timing_);
		#ifdef RICH_MPI
			UpdateTessellation(tess_, point_vel, dt, this->exchange_chain_, this->tessellation_points_scratch_);
		#else // RICH_MPI
			UpdateTessellation(tess_, point_vel, dt, this->tessellation_points_scratch_);
		#endif // RICH_MPI
		}
		RefreshSphericalShellGeometry("timeAdvance2 mesh build", true);
		t2 = get_time();
		DisplayTime(t1, t2, "Voronoi build time ");
#ifdef RICH_MPI
		MPI_exchange_data(tess_, mid_extensives, false);
		MPI_exchange_data(tess_, extensive_, false);
		MPI_exchange_data(tess_, cells_, false);
		if (track_stage_energy_excess)
			MPI_exchange_data(tess_, stage1_energy_excess, false);
		MPI_exchange_data(tess_, point_vel, false);
		MPI_exchange_data(tess_, point_vel, true);
#endif
	}
	MEMORY_DEBUG_PRINT("hydro: after Voronoi rebuild");
cu_(cells_, eos_, tess_, mid_extensives);
#ifdef RICH_MPI
MPI_exchange_data(tess_, cells_, true);
#endif
	MEMORY_DEBUG_PRINT("hydro: after cell update (1st half)");

	CalcFaceVelocities(tess_, point_vel, face_vel);
	face_vel_build_generation_ = tess_.GetBuildGeneration();
	vector<Conserved3D> &stage_two_input_extensives = this->u1_scratch_;
	ParallelCopy(stage_two_input_extensives, mid_extensives);
	GetFullStateFluxCalculator().Calculate(
		fluxes, tess_, face_vel, cells_,
		mid_extensives, eos_, time + dt, dt, face_values);
	vector<double> stage2_energy_excess;
	t1 = get_time();
	double const second_source_start = StepDiagnosticWallTime();
	if (track_stage_energy_excess)
	{
		stage2_energy_excess.assign(tess_.GetPointNo(), 0.0);
		source_.ApplyWithStageEnergyExcess(tess_, cells_, fluxes, point_vel, time + dt, dt,
			mid_extensives, stage2_energy_excess);
	}
	else
	{
		source_(tess_, cells_, fluxes, point_vel, time + dt, dt,
			mid_extensives);
	}
	last_source_step_timing_.second_seconds +=
		StepDiagnosticWallTime() - second_source_start;
	++last_source_step_timing_.calls;
	t2 = get_time();
	DisplayTime(t1, t2, "Second source time ");
	eu_(fluxes, tess_, dt, cells_, mid_extensives, time + dt, face_vel, point_vel, face_values);
	ApplySphericalBackgroundCorrection(cells_, stage_two_input_extensives, face_vel, point_vel,
		time + dt, dt, true, mid_extensives,
		track_stage_energy_excess ? &stage2_energy_excess : nullptr);
	if (track_stage_energy_excess)
	{
		size_t const N_final = tess_.GetPointNo();
		if (stage1_energy_excess.size() != N_final || stage2_energy_excess.size() != N_final)
			throw std::logic_error(
				"HDSim3D::timeAdvance2: stage energy excess size mismatch");
		// DefaultExtensiveUpdater's dual-energy branch sets mid.energy = mid.internal_energy + Ek_2,
		// so capping excess at the exact ExtensiveAvg Jensen kinetic excess guarantees
		// E_int^{n+1} >= 0.5*(E_int^n + mid.internal_energy) without suppressing shock heating
		// or conservative-branch cancellation.
		bool const clamp_to_jensen =
			(dynamic_cast<DefaultExtensiveUpdater const*>(&eu_) != nullptr);
		VOLT::HostParallelFor("rich.hydro.update", N_final, [&](size_t i)
		{
			double excess = stage1_energy_excess[i] + stage2_energy_excess[i];
			if (clamp_to_jensen)
			{
				constexpr double kDblMax = std::numeric_limits<double>::max();
				constexpr double kHalfMax = 0.5 * kDblMax;
				constexpr double kSafeVel = 1e150;
				constexpr double kSafeMass = 1e150;
				double const m0 = extensive_[i].mass;
				double const m2 = mid_extensives[i].mass;
				Vector3D const& p0 = extensive_[i].momentum;
				Vector3D const& p2 = mid_extensives[i].momentum;
				if (m0 > 0.0 && m2 > 0.0 && std::isfinite(m0) && std::isfinite(m2) &&
					std::isfinite(p0.x) && std::isfinite(p0.y) && std::isfinite(p0.z) &&
					std::isfinite(p2.x) && std::isfinite(p2.y) && std::isfinite(p2.z) &&
					(m0 >= 1.0 || (std::abs(p0.x) < kHalfMax * m0 &&
					               std::abs(p0.y) < kHalfMax * m0 &&
					               std::abs(p0.z) < kHalfMax * m0)) &&
					(m2 >= 1.0 || (std::abs(p2.x) < kHalfMax * m2 &&
					               std::abs(p2.y) < kHalfMax * m2 &&
					               std::abs(p2.z) < kHalfMax * m2)))
				{
					Vector3D const v2 = p2 / m2;
					Vector3D const v0 = p0 / m0;
					if (std::abs(v2.x) < kSafeVel && std::abs(v2.y) < kSafeVel && std::abs(v2.z) < kSafeVel &&
						std::abs(v0.x) < kSafeVel && std::abs(v0.y) < kSafeVel && std::abs(v0.z) < kSafeVel)
					{
						Vector3D const dv = v2 - v0;
						double const dv2 = ScalarProd(dv, dv);
						if (std::isfinite(dv2) && m0 < kSafeMass && m2 < kSafeMass)
						{
							double const mu = 0.5 * m0 * m2 / (m0 + m2);
							if (std::isfinite(mu) && (dv2 <= 1.0 || mu < kDblMax / dv2))
							{
								double const jensen_excess = mu * dv2;
								if (std::isfinite(jensen_excess) && excess > jensen_excess)
									excess = jensen_excess;
							}
						}
					}
				}
			}
			if (excess != 0.0)
				mid_extensives[i].energy -= excess;
		});
	}
	ExtensiveAvg(extensive_, mid_extensives);
cu_(cells_, eos_, tess_, extensive_);
	StampGlobalCellTimeStep(tess_, cells_, dt);
#ifdef RICH_MPI
MPI_exchange_data(tess_, cells_, true);
#endif
MEMORY_DEBUG_PRINT("hydro: after cell update (2nd half)");
}

void HDSim3D::timeAdvanceIndividual(const IndividualStepContext& context)
{
	last_source_step_timing_ = SourceStepTiming();
	last_mesh_build_timing_ = MeshBuildTiming();
	if(special_relativity_ || spherical_shell_projector_ != nullptr)
		throw std::logic_error("Individual timesteps support only Newtonian Cartesian 3D hydro");
	if(!eu_.SupportsIndividualTimeSteps())
		throw std::logic_error("Configured extensive updater does not support individual timesteps");
	if(!source_.SupportsIndividualTimeSteps())
		throw std::logic_error("Configured source term does not support individual timesteps");
	if(!GetFullStateFluxCalculator().SupportsIndividualTimeSteps())
		throw std::logic_error("Configured flux reconstruction does not support second-order individual timesteps");
	MarkIndividualMeshState(this, true);
	MEMORY_PROFILE_SCOPE("hydro timeAdvanceIndividual");
	// Agreed across ranks before any rank rejects it: the flag gates
	// collectives (the phase and mesh-build reports).
	static int const phase_trace_agreed = []()
	{
		StrictBooleanEnvironment const parsed =
			ReadStrictBooleanEnvironment("RICH_INDIVIDUAL_PERF_TRACE");
		int const Code = !parsed.valid ? -1 : (parsed.value ? 1 : 0);
		return static_cast<int>(AgreedIndividualValue(Code, "RICH_INDIVIDUAL_PERF_TRACE"));
	}();
	if(phase_trace_agreed < 0)
		throw std::invalid_argument(
			"RICH_INDIVIDUAL_PERF_TRACE must be a strict boolean");
	bool const phase_trace = phase_trace_agreed != 0;
	IndividualHydroPhaseRecord phase_record = {{}};
	double phase_start = phase_trace ? IndividualHydroWallTime() : 0;
	auto finish_phase = [&](size_t phase)
	{
		if(!phase_trace)
			return;
		double const finish = IndividualHydroWallTime();
		phase_record.at(phase) += finish - phase_start;
		phase_start = finish;
	};
	const size_t canonical_count = extensive_.size();
#ifdef RICH_MPI
	bool const entropy_fix_enabled = std::find(
		ComputationalCell3D::tracerNames.begin(),
		ComputationalCell3D::tracerNames.end(), string("Entropy")) !=
		ComputationalCell3D::tracerNames.end();
#endif
	if(context.active_mask.size() != canonical_count)
		throw std::logic_error(
			"Individual hydro context does not match the canonical owned-cell count");
	auto any_rank = [](bool value)
	{
#ifdef RICH_MPI
		int flag = value ? 1 : 0;
		MPI_Allreduce(MPI_IN_PLACE, &flag, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
		return flag != 0;
#else
		return value;
#endif
	};
	auto all_ranks = [](bool value)
	{
#ifdef RICH_MPI
		int flag = value ? 1 : 0;
		MPI_Allreduce(MPI_IN_PLACE, &flag, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
		return flag != 0;
#else
		return value;
#endif
	};
	vector<Vector3D>& point_vel = point_vel_scratch_;
	vector<Vector3D>& face_vel = face_vel_scratch_;
	face_vel_build_generation_ = kNoFaceVelocityGeneration;
	vector<Conserved3D>& fluxes = fluxes_scratch_;
	auto& face_values = face_values_scratch_;
	if(context.point_velocities.size() != canonical_count)
		context.point_velocities.assign(canonical_count, Vector3D());
	if(context.cached_accelerations.size() != canonical_count)
		context.cached_accelerations.assign(canonical_count, Vector3D());
	if(context.gravity_half_kick_pending.size() != canonical_count)
		context.gravity_half_kick_pending.assign(canonical_count, 0);

	if(individual_points_.size() != canonical_count)
	{
		if(tess_.GetPointNo() != canonical_count)
			throw std::logic_error(
				"Cannot initialize canonical individual generator positions from a partial mesh");
		individual_points_.resize(canonical_count);
		for(size_t global = 0; global < canonical_count; ++global)
			individual_points_[global] = tess_.GetMeshPoint(global);
	}
	if(individual_centroids_.size() != canonical_count)
	{
		if(tess_.GetPointNo() != canonical_count)
			throw std::logic_error(
				"Cannot initialize canonical individual cell centroids from a partial mesh");
		individual_centroids_.resize(canonical_count);
		for(size_t global = 0; global < canonical_count; ++global)
			individual_centroids_[global] = tess_.GetCellCM(global);
	}
	vector<Vector3D> all_points = individual_points_;
	context.gravity_source_points = individual_centroids_;
	context.gravity_source_masses.resize(extensive_.size());
	context.gravity_source_ids.resize(extensive_.size());
	for(size_t global = 0; global < extensive_.size(); ++global)
	{
		context.gravity_source_masses[global] = extensive_[global].mass;
		context.gravity_source_ids[global] =
			static_cast<std::uint64_t>(cells_[global].ID);
	}

	bool const local_all_active =
		context.active_indices.size() == canonical_count &&
		std::all_of(context.active_mask.begin(), context.active_mask.end(),
			[](unsigned char value) { return value != 0; });
	bool const local_first_half_needs_geometry =
		individual_closure_probe_ == nullptr &&
		source_.IndividualFirstHalfNeedsGeometry(context);
	bool const local_first_half_can_defer =
		individual_closure_probe_ != nullptr ||
		source_.IndividualFirstHalfCanRunOnEventMesh(context);
	static bool const exact_d2_rebuild = []()
	{
		char const* const v = std::getenv("RICH_INDIVIDUAL_EXACT_DEPTH2_REBUILD");
		return v != nullptr && v[0] == '1' && v[1] == '\0';
	}();
	static StrictBooleanEnvironment const parity_setting_env =
		ReadStrictBooleanEnvironment("RICH_VERIFY_PARTIAL_BUILD");
	bool const local_d2_patch_disabled =
		exact_d2_rebuild ||
		context.verify_partial_build ||
		parity_setting_env.value ||
		tess_.HasPeriodic() ||
		individual_centroids_.size() != canonical_count;
	bool const local_parity_requested =
		context.verify_partial_build || parity_setting_env.value;
	bool const local_default_auto_partial =
		context.partial_build_fraction == 0.95 &&
		context.mesh_build_policy == IndividualMeshBuildPolicy::AutoPartial &&
		source_.SupportsPartialMesh() &&
		spherical_shell_projector_ == nullptr;
	unsigned long long init_sums[7] = {
		local_all_active ? 0ULL : 1ULL,
		static_cast<unsigned long long>(canonical_count),
		local_first_half_needs_geometry ? 1ULL : 0ULL,
		local_first_half_can_defer ? 0ULL : 1ULL,
		local_d2_patch_disabled ? 1ULL : 0ULL,
		local_parity_requested ? 1ULL : 0ULL,
		local_default_auto_partial ? 0ULL : 1ULL
	};
	int rank_count_mpi = 1;
#ifdef RICH_MPI
	MPI_Comm_size(MPI_COMM_WORLD, &rank_count_mpi);
	MPI_Allreduce(MPI_IN_PLACE, init_sums, 7, MPI_UNSIGNED_LONG_LONG,
		MPI_SUM, MPI_COMM_WORLD);
#endif
	bool const globally_all_active = (init_sums[0] == 0ULL);
	unsigned long long const global_canonical_count = init_sums[1];
	bool const first_half_needs_geometry = (init_sums[2] > 0ULL);
	bool const first_half_can_defer = (init_sums[3] == 0ULL);
	bool const globally_d2_patch_disabled = (init_sums[4] > 0ULL);
	bool const globally_parity_requested = (init_sums[5] > 0ULL);
	bool const globally_default_auto_partial = (init_sums[6] == 0ULL);
	size_t const mean_canonical_count = rank_count_mpi > 0
		? static_cast<size_t>(global_canonical_count /
			static_cast<unsigned long long>(rank_count_mpi))
		: canonical_count;
	bool const partial_requested =
		context.mesh_build_policy == IndividualMeshBuildPolicy::AutoPartial &&
		source_.SupportsPartialMesh() && spherical_shell_projector_ == nullptr &&
		!globally_all_active;
	if(individual_mesh_restore_pending_)
	{
		bool const globally_has_target = any_rank(!individual_mesh_target_ids_.empty());
		bool restore_failed = false;
		vector<size_t> restore_target;
		if(partial_requested && globally_has_target)
		{
			std::unordered_map<size_t, size_t> id_to_global;
			id_to_global.reserve(cells_.size());
			for(size_t global = 0; global < cells_.size(); ++global)
				id_to_global[cells_[global].ID] = global;
			restore_target.reserve(individual_mesh_target_ids_.size());
			for(size_t id : individual_mesh_target_ids_)
			{
				auto const found = id_to_global.find(id);
				if(found == id_to_global.end())
				{
					restore_failed = true;
					break;
				}
				restore_target.push_back(found->second);
			}

			if(!any_rank(restore_failed))
			{
				try
				{
					{
						MeshBuildTimer mesh_build_timer(last_mesh_build_timing_);
#ifdef RICH_MPI
						tess_.BuildPartiallyParallel(all_points, restore_target, true, true);
#else
						tess_.BuildPartially(all_points, restore_target);
#endif
					}
					ActiveMeshView restored_view(tess_, canonical_count);
					(void)restored_view;
				}
				catch(...)
				{
					restore_failed = true;
				}
			}
		}

		if(partial_requested && globally_has_target && any_rank(restore_failed))
		{
			{
				MeshBuildTimer mesh_build_timer(last_mesh_build_timing_);
				++last_mesh_build_timing_.full_builds;
#ifdef RICH_MPI
				tess_.BuildParallel(all_points, true, true);
#else
				tess_.Build(all_points);
#endif
			}
			individual_mesh_target_ids_.clear();
			std::cerr << "Individual partial Voronoi restart fallback: "
				"saved target closure could not be restored" << std::endl;
		}
		else if(!partial_requested)
			individual_mesh_target_ids_.clear();
		individual_mesh_restore_pending_ = false;
	}

	// Optional collective env overrides in (0, 1]:
	//   RICH_INDIVIDUAL_PARTIAL_BUILD_FRACTION (per-rank, and global when unset below)
	//   RICH_INDIVIDUAL_GLOBAL_PARTIAL_BUILD_FRACTION (global-target gate)
	// With defaults (context.partial_build_fraction == 0.95 and both envs unset),
	// keep the 0.95 per-rank gate and 0.55 global-target gate; explicit non-default
	// user/env partial_build_fraction values apply transparently to both gates
	// unless RICH_INDIVIDUAL_GLOBAL_PARTIAL_BUILD_FRACTION overrides the global gate.
	auto const parse_env_partial_fraction = [](char const* name) -> double
	{
		char const* const value = std::getenv(name);
		double parsed = -1.0;
		bool valid = true;
		if(value != nullptr && value[0] != '\0')
		{
			char* end = nullptr;
			parsed = std::strtod(value, &end);
			if(end == value || *end != '\0' || !std::isfinite(parsed) ||
			   !(parsed > 0.0) || parsed > 1.0)
			{
				valid = false;
				parsed = -2.0;
			}
		}
		double const agreed = AgreedIndividualValue(parsed, name);
		if(!valid || agreed < -1.5)
			throw std::invalid_argument(
				std::string(name) + " must be a number in (0, 1]");
		return agreed;
	};
	static double const env_partial_build_fraction =
		parse_env_partial_fraction("RICH_INDIVIDUAL_PARTIAL_BUILD_FRACTION");
	static double const env_global_partial_build_fraction =
		parse_env_partial_fraction("RICH_INDIVIDUAL_GLOBAL_PARTIAL_BUILD_FRACTION");
	bool const using_default_partial_fraction =
		env_partial_build_fraction <= 0.0 && context.partial_build_fraction == 0.95;
	bool const auto_tune_partial_thresholds =
		env_partial_build_fraction <= 0.0 &&
		env_global_partial_build_fraction <= 0.0 &&
		globally_default_auto_partial &&
		!globally_parity_requested &&
		individual_closure_probe_ == nullptr;
	double effective_partial_build_fraction =
		env_partial_build_fraction > 0.0 ? env_partial_build_fraction :
		context.partial_build_fraction;
	double effective_global_partial_build_fraction =
		env_global_partial_build_fraction > 0.0 ? env_global_partial_build_fraction :
		(using_default_partial_fraction ? 0.55 : effective_partial_build_fraction);
	if(auto_tune_partial_thresholds)
	{
		std::pair<double, double> const tuned = GetPartialBuildCrossoverThresholds(this);
		effective_partial_build_fraction = tuned.first;
		effective_global_partial_build_fraction = tuned.second;
	}
	bool const per_rank_threshold_active = effective_partial_build_fraction < 1.0;
	bool const global_threshold_active = effective_global_partial_build_fraction < 1.0;
	bool const any_partial_threshold_active =
		per_rank_threshold_active || global_threshold_active;
	size_t const partial_threshold_base = std::max(canonical_count, mean_canonical_count);
	size_t partial_full_threshold = static_cast<size_t>(
		effective_partial_build_fraction * static_cast<double>(partial_threshold_base));
	unsigned long long global_partial_full_threshold = static_cast<unsigned long long>(
		effective_global_partial_build_fraction *
		static_cast<double>(global_canonical_count));
	auto refresh_tuned_thresholds = [&](std::pair<double, double> const& tuned)
	{
		effective_partial_build_fraction = tuned.first;
		effective_global_partial_build_fraction = tuned.second;
		partial_full_threshold = static_cast<size_t>(
			effective_partial_build_fraction * static_cast<double>(partial_threshold_base));
		global_partial_full_threshold = static_cast<unsigned long long>(
			effective_global_partial_build_fraction *
			static_cast<double>(global_canonical_count));
	};
	// On large-scale partial events (>=500k global cells), speculative Shell 3
	// inflates the partial target substantially (up to 2.7x on b30 and ~1.5x on
	// b31/b32) while 2-shell builds already close all depth-0/1 cells (d1=0)
	// and only miss <1% passive depth-2 outer neighbours that `can_patch_d2_cm`
	// patches in-place without a second Voronoi rebuild.
	bool const skip_speculative_shell3 =
		individual_closure_probe_ == nullptr &&
		!globally_d2_patch_disabled &&
		any_partial_threshold_active &&
		global_canonical_count >= 500000ULL;
	unsigned long long last_global_target = 0;
	auto exceeds_partial_threshold = [&](size_t local_target) -> bool
	{
		if(!any_partial_threshold_active)
			return false;
		unsigned long long counts[2] = {
			static_cast<unsigned long long>(local_target),
			(per_rank_threshold_active && local_target > partial_full_threshold) ? 1ULL : 0ULL
		};
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPI_UNSIGNED_LONG_LONG,
			MPI_SUM, MPI_COMM_WORLD);
#endif
		last_global_target = counts[0];
		return counts[1] > 0 ||
			(global_threshold_active && counts[0] > global_partial_full_threshold);
	};

	vector<size_t> seed;
	vector<size_t> seed_depth_two;
	vector<size_t> warm_target;
	if(partial_requested)
	{
	seed = context.active_indices;
	vector<unsigned char> seeded(canonical_count, 0);
	for(size_t global : seed)
		seeded.at(global) = 1;
	// Reuse the previous face halo.  Synchronizing the previous activity mask is
	// essential in MPI: a locally passive cell adjacent to a remote active cell
	// must be a target so its reconstruction slope can be sent to the face owner.
	std::unique_ptr<ActiveMeshView> previous_view;
	bool previous_mapping_failed = false;
	try
	{
		previous_view.reset(new ActiveMeshView(tess_, canonical_count));
	}
	catch(...)
	{
		previous_mapping_failed = true;
	}
	if(!any_rank(previous_mapping_failed))
	{
		std::unique_ptr<IndividualStepContext> previous_context;
		bool previous_sync_failed = false;
		try
		{
			// Only isActive() of the previous mesh points is read below.
			previous_context.reset(new IndividualStepContext(
				previous_view->RemapActivity(context)));
		}
		catch(...)
		{
			previous_sync_failed = true;
		}
		if(!any_rank(previous_sync_failed))
		{
			size_t const prev_owned = tess_.GetPointNo();
			size_t const prev_faces = tess_.GetTotalFacesNumber();
			auto const& prev_fn = tess_.GetAllFaceNeighbors();
			bool const use_prev_bulk = prev_fn.size() >= prev_faces;
			auto const& prev_l2g = previous_view->localToGlobalMapping();
			for(size_t face = 0; face < prev_faces; ++face)
			{
				auto const& neighbors = use_prev_bulk
					? prev_fn[face]
					: tess_.GetFaceNeighbors(face);
				if(!previous_context->isActive(neighbors.first) &&
				   !previous_context->isActive(neighbors.second))
					continue;
				size_t const pair_idx[2] = {neighbors.first, neighbors.second};
				for(size_t local : pair_idx)
				{
					if(local >= prev_owned)
						continue;
					size_t const global = local < prev_l2g.size()
						? prev_l2g[local]
						: previous_view->localToGlobal(local);
					if(global < canonical_count && !seeded[global])
					{
						seeded[global] = 1;
						seed.push_back(global);
					}
				}
			}
		}
	}
	{
		// Two-shell seed from the adjacency cache.  The closure loop after a
		// build expands active cells to depth one and those to depth two, and
		// rebuilds whenever it adds a cell; seeding both shells up front makes
		// the first build the last one in the common case.  Local neighbours
		// are resolved by stable ID; remote ones are requested from their
		// owner, one sparse exchange per depth.  The cache is a predictor
		// only: the closure check after the build still decides.
		if(individual_adjacency_realign_pending_)
			RealignRecordsById(individual_adjacency_, cells_, canonical_count);
		individual_adjacency_realign_pending_ = false;
		if(individual_adjacency_.size() != canonical_count)
			individual_adjacency_.assign(canonical_count,
				IndividualAdjacencyRecord());
		// The lookups of emplace(cells_[global].ID, global) over every cell in
		// index order, rehashed only when the IDs changed since the last use.
		CanonicalIdIndex& CanonicalIds = SharedCanonicalIdIndex();
		CanonicalIds.Refresh(cells_, canonical_count);
		std::unordered_map<size_t, size_t> const& index_by_id = CanonicalIds.Map();
		int rank = 0;
		int rank_count = 1;
#ifdef RICH_MPI
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
		MPI_Comm_size(MPI_COMM_WORLD, &rank_count);
#endif
		vector<unsigned char> depth_two_seeded(canonical_count, 0);
		auto record_valid = [&](size_t global)
		{
			IndividualAdjacencyRecord const& record =
				individual_adjacency_[global];
			return record.cell_id == cells_[global].ID &&
				record.neighbor_ids.size() == record.neighbor_owners.size();
		};
		// Expand `sources` by one shell: local neighbours not yet seeded at
		// this depth or shallower go to `shell`, remote ones to their owner.
		vector<size_t> touched_owners;
		auto expand = [&](vector<size_t> const& sources,
			vector<unsigned char>& mark, vector<size_t>& shell,
			vector<vector<size_t> >& remote)
		{
			for(size_t global : sources)
			{
				if(!record_valid(global))
					continue;
				IndividualAdjacencyRecord const& record =
					individual_adjacency_[global];
				for(size_t entry = 0; entry < record.neighbor_ids.size();
					++entry)
				{
					int const owner = record.neighbor_owners[entry];
					if(owner == rank)
					{
						auto const found =
							index_by_id.find(record.neighbor_ids[entry]);
						if(found == index_by_id.end() ||
						   seeded[found->second] || mark[found->second])
							continue;
						mark[found->second] = 1;
						shell.push_back(found->second);
					}
					else if(owner >= 0 && owner < rank_count)
					{
						size_t const bucket = static_cast<size_t>(owner);
						if(remote[bucket].empty())
							touched_owners.push_back(bucket);
						remote[bucket].push_back(record.neighbor_ids[entry]);
					}
				}
			}
		};
#ifdef RICH_MPI
		auto exchange_and_receive = [&](vector<vector<size_t> >& remote,
			vector<unsigned char>& mark, vector<size_t>& shell)
		{
			for(size_t const bucket : touched_owners)
			{
				auto& reqs = remote[bucket];
				if(reqs.size() > 1)
				{
					std::sort(reqs.begin(), reqs.end());
					reqs.erase(std::unique(reqs.begin(), reqs.end()), reqs.end());
				}
			}
			auto const incoming = MPI_Exchange_sparse_by_rank(remote, MPI_COMM_WORLD);
			for(size_t const bucket : touched_owners)
				remote[bucket].clear();
			touched_owners.clear();
			for(auto const& peer_entry : incoming)
				for(size_t id : peer_entry.second)
				{
					auto const found = index_by_id.find(id);
					if(found == index_by_id.end() ||
					   seeded[found->second] || mark[found->second])
						continue;
					mark[found->second] = 1;
					shell.push_back(found->second);
				}
		};
#endif
		// Depth one: face neighbours of the active cells.  `seeded` already
		// marks the active cells and the previous-halo seed.
		vector<size_t> depth_one;
		vector<vector<size_t> > remote_requests(
			static_cast<size_t>(rank_count));
		expand(context.active_indices, seeded, depth_one, remote_requests);
#ifdef RICH_MPI
		exchange_and_receive(remote_requests, seeded, depth_one);
#else
		for(size_t const bucket : touched_owners)
			remote_requests[bucket].clear();
		touched_owners.clear();
#endif
		seed.insert(seed.end(), depth_one.begin(), depth_one.end());
		// Depth two: neighbours of every depth-one cell, the previous-halo
		// seed included since the last mesh knew it as depth one.
		vector<size_t> depth_one_sources;
		depth_one_sources.reserve(seed.size());
		for(size_t global : seed)
			if(!context.isActive(global))
				depth_one_sources.push_back(global);
		expand(depth_one_sources, depth_two_seeded, seed_depth_two,
			remote_requests);
#ifdef RICH_MPI
		exchange_and_receive(remote_requests, depth_two_seeded, seed_depth_two);
#else
		for(size_t const bucket : touched_owners)
			remote_requests[bucket].clear();
		touched_owners.clear();
#endif
		// Speculative third shell (both segmented and positional ownership):
		// closure only requires two shells (depth 0/1/2), and seeding the thin
		// outer third shell proactively avoids 2x-3x partial mesh rebuilds when
		// in-place depth-2 patching is disabled (probes, parity, periodic, or
		// small <500k unit-test meshes).  Skipped on large-scale partial events
		// where 2-shell targets already have d1=0 and `can_patch_d2_cm` patches
		// the <1% missing depth-2 centroids/volumes without rebuilding.
		if(!skip_speculative_shell3)
		{
			size_t const two_shell_count = seed.size() + seed_depth_two.size();
			unsigned long long s3_counts[3] = {
				static_cast<unsigned long long>(two_shell_count),
				(per_rank_threshold_active &&
				 two_shell_count > partial_full_threshold) ? 1ULL : 0ULL,
				seed_depth_two.empty() ? 0ULL : 1ULL
			};
#ifdef RICH_MPI
			MPI_Allreduce(MPI_IN_PLACE, s3_counts, 3, MPI_UNSIGNED_LONG_LONG,
				MPI_SUM, MPI_COMM_WORLD);
#endif
			bool const two_shell_exceeds =
				(per_rank_threshold_active && s3_counts[1] > 0ULL) ||
				(global_threshold_active && s3_counts[0] > global_partial_full_threshold);
			bool const try_shell_three = !two_shell_exceeds && (s3_counts[2] > 0ULL);
			if(try_shell_three)
			{
				vector<size_t> depth_three;
				expand(seed_depth_two, depth_two_seeded, depth_three,
					remote_requests);
#ifdef RICH_MPI
				exchange_and_receive(remote_requests, depth_two_seeded, depth_three);
#endif
				bool local_fits_s3 = true;
				bool global_fits_s3 = true;
				if(any_partial_threshold_active)
				{
					local_fits_s3 = !per_rank_threshold_active ||
						(two_shell_count + depth_three.size() <= partial_full_threshold);
					if(global_threshold_active)
					{
						unsigned long long global_with_s3 = static_cast<unsigned long long>(
							two_shell_count + (local_fits_s3 ? depth_three.size() : 0));
#ifdef RICH_MPI
						MPI_Allreduce(MPI_IN_PLACE, &global_with_s3, 1,
							MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
						global_fits_s3 = global_with_s3 <= global_partial_full_threshold;
					}
				}
				if(local_fits_s3 && global_fits_s3)
					seed_depth_two.insert(seed_depth_two.end(),
						depth_three.begin(), depth_three.end());
			}
		}
	}
	}

	auto remember_partial_target = [&](vector<size_t> const& target)
	{
		individual_mesh_target_ids_.clear();
		individual_mesh_target_ids_.reserve(target.size());
		for(size_t global : target)
			individual_mesh_target_ids_.push_back(cells_.at(global).ID);
	};
	bool const mesh_trace = phase_trace;
	bool const mesh_timing = mesh_trace;
	bool const time_full_build = mesh_timing || auto_tune_partial_thresholds;
	bool build_parity_requested = false;
	IndividualMeshBuildRecord mesh_record;
	auto build_event_mesh_impl = [&](vector<Vector3D> const& points,
		vector<size_t> const& initial_seed, vector<size_t> const& depth_two_seed,
		vector<size_t>& cached_target,
		char const* stage, bool allow_static_reuse = false) -> ActiveMeshView
	{
		auto full_build = [&](char const* reason) -> ActiveMeshView
		{
			InvalidateIndividualStaticCanonicalMesh();
			individual_mesh_target_ids_.clear();
			cached_target.clear();
			mesh_record.result = "full";
			mesh_record.reason = reason;
			double const full_start = time_full_build ? IndividualHydroWallTime() : 0;
			auto const start = get_time();
			{
				MeshBuildTimer mesh_build_timer(last_mesh_build_timing_);
				++last_mesh_build_timing_.full_builds;
#ifdef RICH_MPI
				tess_.BuildParallel(points, true, true);
#else
				tess_.Build(points);
#endif
			}
			if(time_full_build)
				mesh_record.full_seconds += IndividualHydroWallTime() - full_start;
			auto const finish = get_time();
			DisplayTime(start, finish, string("Individual full Voronoi build (") + reason + ") ");
			RefreshSphericalShellGeometry(stage, true);
			ActiveMeshView view(tess_, canonical_count);
			if(individual_closure_probe_ == nullptr &&
			   view.localSize() == canonical_count &&
			   tess_.GetPointNo() == canonical_count &&
			   points.size() == canonical_count)
			{
				individual_static_canonical_mesh_valid_ = true;
				individual_static_canonical_mesh_generation_ = tess_.GetBuildGeneration();
				individual_static_canonical_mesh_cached_epoch_ = individual_static_canonical_mesh_epoch_;
				individual_static_canonical_mesh_count_ = canonical_count;
				individual_static_canonical_mesh_ids_.resize(canonical_count);
				for(size_t global = 0; global < canonical_count; ++global)
					individual_static_canonical_mesh_ids_[global] = cells_[global].ID;
			}
			return view;
		};

		if(allow_static_reuse && !context.verify_partial_build &&
		   individual_closure_probe_ == nullptr && !individual_mesh_restore_pending_)
		{
			std::unique_ptr<ActiveMeshView> static_view;
			bool const cached_canonical_ok =
				individual_static_canonical_mesh_valid_ &&
				individual_mesh_target_ids_.empty() &&
				tess_.GetBuildGeneration() == individual_static_canonical_mesh_generation_ &&
				individual_static_canonical_mesh_cached_epoch_ == individual_static_canonical_mesh_epoch_ &&
				individual_static_canonical_mesh_count_ == canonical_count &&
				tess_.GetPointNo() == canonical_count &&
				individual_static_canonical_mesh_ids_.size() == canonical_count &&
				points.size() == canonical_count;
			bool const external_canonical_ok =
				!cached_canonical_ok &&
				spherical_shell_projector_ == nullptr &&
				individual_mesh_target_ids_.empty() &&
				tess_.GetPointNo() == canonical_count &&
				points.size() == canonical_count &&
				(canonical_count == 0 || tess_.GetTotalFacesNumber() > 0);
			bool local_static_ok = cached_canonical_ok || external_canonical_ok;
			if(local_static_ok)
			{
				try
				{
					static_view.reset(new ActiveMeshView(tess_, canonical_count));
					if(static_view->localSize() != canonical_count ||
					   static_view->globalSize() != canonical_count)
						local_static_ok = false;
					for(size_t local = 0; local_static_ok && local < canonical_count; ++local)
					{
						size_t const global = static_view->localToGlobal(local);
						if(global >= canonical_count ||
						   !static_view->containsGlobal(global) ||
						   static_view->globalToLocal(global) != local ||
						   (cached_canonical_ok &&
						    cells_[global].ID != individual_static_canonical_mesh_ids_[global]))
						{
							local_static_ok = false;
							break;
						}
						Vector3D const& cached = tess_.GetMeshPoint(local);
						Vector3D const& expected = points[global];
						if(cached.x != expected.x || cached.y != expected.y ||
						   cached.z != expected.z)
						{
							local_static_ok = false;
							break;
						}
						if(external_canonical_ok)
						{
							double const volume = tess_.GetVolume(local);
							if(!std::isfinite(volume) || !(volume > 0.0))
							{
								local_static_ok = false;
								break;
							}
						}
					}
				}
				catch(...)
				{
					local_static_ok = false;
					static_view.reset();
				}
			}
			if(all_ranks(local_static_ok))
			{
				mesh_record.result = "static-reuse";
				mesh_record.reason = "unchanged canonical mesh";
				return std::move(*static_view);
			}
			InvalidateIndividualStaticCanonicalMesh();
		}
		if(!partial_requested)
			return full_build("policy or source requires full geometry");

		vector<unsigned char> included(canonical_count, 0);
		vector<unsigned char> depth(canonical_count, 255);
		vector<size_t> target;
		target.reserve(initial_seed.size() * 2 + 8);
		for(size_t global : context.active_indices)
		{
			included.at(global) = 1;
			depth[global] = 0;
			target.push_back(global);
		}
		for(size_t global : initial_seed)
			if(!included.at(global))
			{
				included[global] = 1;
				depth[global] = 1;
				target.push_back(global);
			}
		// Depth-two seeds carry their depth so the closure loop does not
		// expand them; a cell also seeded at depth one keeps depth one.
		for(size_t global : depth_two_seed)
			if(!included.at(global))
			{
				included[global] = 1;
				depth[global] = 2;
				target.push_back(global);
			}
		for(size_t global : cached_target)
			if(!included.at(global))
			{
				included[global] = 1;
				target.push_back(global);
			}

		// Dual closure threshold: fall back to a full build only when any rank
		// exceeds effective_partial_build_fraction (default 0.95) of max(owned,
		// mean_owned) OR the global target exceeds min(0.55, effective_fraction)
		// of all cells (disabled when effective_fraction >= 1.0).
		auto exceeds_threshold = [&](size_t local_target) -> bool
		{
			return exceeds_partial_threshold(local_target);
		};
		mesh_record.initial_target = target.size();
		mesh_record.final_target = target.size();
		if(exceeds_threshold(target.size()))
			return full_build("closure threshold");

		std::unordered_map<size_t, size_t> const* support_index_by_id = nullptr;
		// One collectively agreed decision whether the partial/full parity check runs (the settings are rank-local),
		// used by both closure exits below.  Collective.
		// The setting is parsed without throwing and validated collectively, so an invalid value on one rank
		// stops every rank at the same point.
		static StrictBooleanEnvironment const parity_setting = ReadStrictBooleanEnvironment("RICH_VERIFY_PARTIAL_BUILD");
		if(any_rank(!parity_setting.valid))
			throw std::invalid_argument("RICH_VERIFY_PARTIAL_BUILD must be a strict boolean on every rank");
		bool const parity_requested = any_rank(context.verify_partial_build || parity_setting.value);
		build_parity_requested = parity_requested;
		for(;;)
		{
			bool partial_build_failed = false;
			string partial_build_error;
			++mesh_record.attempts;
#ifdef RICH_MPI
			// The re-expansion check applies to this attempt's closure only.
			size_t const reexpansions_at_attempt = mesh_record.reexpansions;
#endif
			double const partial_start = mesh_timing ? IndividualHydroWallTime() : 0;
			try
			{
				InvalidateIndividualStaticCanonicalMesh();
				auto const start = get_time();
				{
					MeshBuildTimer mesh_build_timer(last_mesh_build_timing_);
#ifdef RICH_MPI
					tess_.BuildPartiallyParallel(points, target, true, true);
#else
					tess_.BuildPartially(points, target);
#endif
				}
				auto const finish = get_time();
				DisplayTime(start, finish, "Individual partial Voronoi build ");
#ifdef RICH_MPI
				if(Voronoi3D const* const voronoi = dynamic_cast<Voronoi3D const*>(&tess_))
				{
					auto const& stages = voronoi->engine().GetPartialBuildStageSeconds();
					for(size_t stage = 0; stage < IndividualMeshBuildRecord::madvoro_stages; ++stage)
						mesh_record.stage_seconds[stage] += stages[stage];
					mesh_record.ghost_rounds += static_cast<double>(voronoi->engine().GetLastGhostIterations());
				}
#endif
			}
			catch(MadVoro::Exception::MadVoroException const& error)
			{
				partial_build_failed = true;
				partial_build_error = error.getErrorMessage();
			}
			catch(UniversalError const& error)
			{
				partial_build_failed = true;
				partial_build_error = error.getErrorMessage();
			}
			catch(std::exception const& error)
			{
				partial_build_failed = true;
				partial_build_error = error.what();
			}
			catch(...)
			{
				partial_build_failed = true;
				partial_build_error = "non-standard exception";
			}
			if(mesh_timing)
				mesh_record.partial_seconds += IndividualHydroWallTime() - partial_start;
			if(any_rank(partial_build_failed))
			{
#ifdef RICH_MPI
				int rank = 0;
				MPI_Comm_rank(MPI_COMM_WORLD, &rank);
				int reporting_rank = partial_build_failed ?
					rank : std::numeric_limits<int>::max();
				MPI_Allreduce(MPI_IN_PLACE, &reporting_rank, 1, MPI_INT,
					MPI_MIN, MPI_COMM_WORLD);
				if(rank == reporting_rank)
#endif
					std::cerr << "Individual partial Voronoi build failed"
#ifdef RICH_MPI
						<< " on rank " << rank
#endif
						<< ": " << partial_build_error << std::endl;
				return full_build("partial build exception");
			}

			std::unique_ptr<ActiveMeshView> view_ptr;
			bool mapping_failed = false;
			double const mapping_start = IndividualHydroWallTime();
			try
			{
				view_ptr.reset(new ActiveMeshView(tess_, canonical_count));
			}
			catch(...)
			{
				mapping_failed = true;
			}
			mesh_record.mapping_seconds += IndividualHydroWallTime() - mapping_start;
			if(any_rank(mapping_failed))
				return full_build("partial mapping invariant");
			ActiveMeshView& view = *view_ptr;
			vector<size_t> additions;
			vector<size_t> neighbors;
			bool closure_changed = false;
			// Batch cached local neighbours of a new depth-one cell as depth-two
			// supports in the same rebuild.  The ID lookup is built on first use.
			auto add_cached_supports = [&](size_t global)
			{
				if(global >= individual_adjacency_.size())
					return;
				IndividualAdjacencyRecord const& record = individual_adjacency_[global];
				if(record.cell_id != cells_[global].ID || record.neighbor_ids.size() != record.neighbor_owners.size())
				{
					++mesh_record.closureRound()[7];
					return;
				}
				if(support_index_by_id == nullptr)
				{
					CanonicalIdIndex& CanonicalIds = SharedCanonicalIdIndex();
					CanonicalIds.Refresh(cells_, canonical_count);
					support_index_by_id = &CanonicalIds.Map();
				}
				int local_rank = 0;
#ifdef RICH_MPI
				MPI_Comm_rank(MPI_COMM_WORLD, &local_rank);
#endif
				for(size_t entry = 0; entry < record.neighbor_ids.size(); ++entry)
				{
					if(record.neighbor_owners[entry] != local_rank)
					{
						++mesh_record.closureRound()[8];
						continue;
					}
					auto const found = support_index_by_id->find(record.neighbor_ids[entry]);
					if(found == support_index_by_id->end() || included[found->second])
						continue;
					included[found->second] = 1;
					depth[found->second] = 2;
					additions.push_back(found->second);
					++mesh_record.closureRound()[4];
				}
			};
#ifdef RICH_MPI
			// Map each remote ghost to the canonical index on its owning rank.
			// A newly appearing cross-rank face must make that endpoint a target
			// on its owner; otherwise its cached centroid can be stale even when
			// the active cell geometry itself looks complete.
			int rank = 0;
			int rank_count = 1;
			MPI_Comm_rank(MPI_COMM_WORLD, &rank);
			MPI_Comm_size(MPI_COMM_WORLD, &rank_count);
			vector<int> ghost_owner(tess_.getMeshPoints().size(), -1);
			auto const& duplicate_ranks = tess_.GetDuplicatedProcs();
			auto const& ghost_indices = tess_.GetGhostIndeces();
			bool ghost_mapping_valid =
				duplicate_ranks.size() == ghost_indices.size();
			for(size_t peer = 0; peer < ghost_indices.size(); ++peer)
			{
				if(peer >= duplicate_ranks.size())
				{
					ghost_mapping_valid = false;
					continue;
				}
				for(size_t ghost : ghost_indices[peer])
				{
					if(duplicate_ranks[peer] < 0 ||
					   duplicate_ranks[peer] >= rank_count ||
					   ghost >= ghost_owner.size() ||
					   (ghost_owner[ghost] >= 0 &&
					    ghost_owner[ghost] != duplicate_ranks[peer]))
					{
						ghost_mapping_valid = false;
						continue;
					}
					ghost_owner[ghost] = duplicate_ranks[peer];
				}
			}
			if(!all_ranks(ghost_mapping_valid))
				return full_build("remote ghost ownership invariant");

			vector<size_t> canonical_indices(canonical_count);
			std::iota(canonical_indices.begin(), canonical_indices.end(), 0);
			vector<size_t> mesh_owner_indices(
				tess_.GetPointNo(), ActiveMeshView::invalidIndex());
			for(size_t local = 0; local < view.localSize(); ++local)
				mesh_owner_indices[local] = view.localToGlobal(local);
			tess_.SyncPartialBuildData(mesh_owner_indices, canonical_indices);
			vector<unsigned char> canonical_target = included;
			vector<unsigned char> mesh_target(tess_.GetPointNo(), 0);
			for(size_t local = 0; local < view.localSize(); ++local)
				mesh_target[local] = included[view.localToGlobal(local)];
			tess_.SyncPartialBuildData(mesh_target, canonical_target);
			vector<vector<size_t> > remote_requests(
				static_cast<size_t>(rank_count));
#endif
			vector<size_t> frontier;
			frontier.reserve(target.size());
			for(size_t global : target)
				if(depth[global] < 2 && view.containsGlobal(global))
					frontier.push_back(global);
			vector<unsigned char> expanded_depth(canonical_count, 255);
#ifdef RICH_MPI
			bool const closure_reexpand = individual_closure_probe_ != nullptr &&
				individual_closure_probe_->closure_reexpand >= 0 ? individual_closure_probe_->closure_reexpand != 0 : true;
#endif
			// Expansion rounds on this mesh.  A depth decrease requested by
			// another rank for a cell already built here needs only that cell's
			// neighbours on this mesh, not a new build: re-expand on this mesh
			// until no rank changes a depth, rebuilding only if some rank added
			// a target cell.  Every continuation decision is collective.
#ifdef RICH_MPI
			vector<size_t> remote_depth_frontier;
#endif
			auto const& closure_fn = tess_.GetAllFaceNeighbors();
			bool const use_closure_bulk = closure_fn.size() >= tess_.GetTotalFacesNumber();
			size_t const closure_owned_n = tess_.GetPointNo();
#ifdef RICH_MPI
			vector<unsigned char> sent_ghost_depth(ghost_owner.size(), 255);
			vector<size_t> touched_closure_owners;
#endif
			for(;;)
			{
			while(!frontier.empty())
			{
				size_t const global = frontier.back();
				frontier.pop_back();
				if(depth[global] >= 2 ||
				   expanded_depth[global] <= depth[global] ||
				   !view.containsGlobal(global))
					continue;
				expanded_depth[global] = depth[global];
				if(individual_closure_probe_ != nullptr)
					individual_closure_probe_->expansions.push_back({mesh_record.attempts, mesh_record.reexpansions,
						global, static_cast<size_t>(depth[global])});
				size_t const local = view.globalToLocal(global);
				if(local >= closure_owned_n)
					continue;
				face_vec const& cell_faces = tess_.GetCellFaces(local);
				if(!use_closure_bulk)
					tess_.GetNeighbors(local, neighbors);
				size_t const n_nb = use_closure_bulk ? cell_faces.size() : neighbors.size();
				for(size_t nb_i = 0; nb_i < n_nb; ++nb_i)
				{
					size_t const neighbor = use_closure_bulk
						? (closure_fn[cell_faces[nb_i]].first == local
							? closure_fn[cell_faces[nb_i]].second
							: closure_fn[cell_faces[nb_i]].first)
						: neighbors[nb_i];
					size_t const neighbor_global = view.meshLocalToGlobal(neighbor);
					unsigned char const neighbor_depth =
						static_cast<unsigned char>(depth[global] + 1);
					if(neighbor_global >= canonical_count)
					{
#ifdef RICH_MPI
						if(neighbor < ghost_owner.size() &&
						   ghost_owner[neighbor] >= 0 &&
						   ghost_owner[neighbor] != rank &&
						   neighbor < mesh_owner_indices.size() &&
						   mesh_owner_indices[neighbor] !=
						       ActiveMeshView::invalidIndex() &&
						   neighbor_depth < sent_ghost_depth[neighbor])
						{
							sent_ghost_depth[neighbor] = neighbor_depth;
							size_t const owner = static_cast<size_t>(
								ghost_owner[neighbor]);
							if(remote_requests[owner].empty())
								touched_closure_owners.push_back(owner);
							remote_requests[owner].push_back(
								mesh_owner_indices[neighbor]);
							remote_requests[owner].push_back(
								static_cast<size_t>(neighbor_depth));
						}
#endif
						continue;
					}
					if(!included[neighbor_global])
					{
						included[neighbor_global] = 1;
						depth[neighbor_global] = neighbor_depth;
						additions.push_back(neighbor_global);
						++mesh_record.closureRound()[neighbor_depth < 2 ? 0 : 1];
						if(neighbor_depth < 2)
							add_cached_supports(neighbor_global);
					}
					else if(neighbor_depth < depth[neighbor_global])
					{
						++mesh_record.closureRound()[5];
						depth[neighbor_global] = neighbor_depth;
						if(neighbor_depth < 2 && view.containsGlobal(neighbor_global))
							frontier.push_back(neighbor_global);
					}
				}
			}

#ifdef RICH_MPI
			auto const incoming_requests =
				MPI_Exchange_sparse_by_rank(remote_requests, MPI_COMM_WORLD);
			for(size_t const owner : touched_closure_owners)
				remote_requests[owner].clear();
			touched_closure_owners.clear();
			bool remote_request_valid = true;
			for(auto const& peer_entry : incoming_requests)
			{
				auto const& requests = peer_entry.second;
				if(requests.size() % 2 != 0)
				{
					remote_request_valid = false;
					continue;
				}
				for(size_t request = 0; request < requests.size(); request += 2)
				{
					size_t const global = requests[request];
					size_t const requested_depth = requests[request + 1];
					if(global >= canonical_count || requested_depth > 2)
					{
						remote_request_valid = false;
						continue;
					}
					unsigned char const new_depth =
						static_cast<unsigned char>(requested_depth);
					if(!included[global])
					{
						included[global] = 1;
						depth[global] = new_depth;
						additions.push_back(global);
						closure_changed = true;
						++mesh_record.closureRound()[new_depth < 2 ? 2 : 3];
						if(new_depth < 2)
							add_cached_supports(global);
					}
					else if(new_depth < depth[global])
					{
						++mesh_record.closureRound()[6];
						if(individual_closure_probe_ != nullptr)
							++individual_closure_probe_->remote_promotions;
						depth[global] = new_depth;
						if(new_depth < 2)
						{
							closure_changed = true;
							if(view.containsGlobal(global))
								remote_depth_frontier.push_back(global);
							else
								add_cached_supports(global);
						}
					}
				}
			}
			int closure_flags[2] = {
				remote_request_valid ? 1 : 0,
				remote_depth_frontier.empty() ? 1 : 0
			};
			MPI_Allreduce(MPI_IN_PLACE, closure_flags, 2, MPI_INT, MPI_MIN,
				MPI_COMM_WORLD);
			if(closure_flags[0] == 0)
				return full_build("remote closure request invariant");
			// Always finish expanding already-built remote promotions on this
			// mesh before rebuilding (even when `additions` is non-empty), so
			// newly discovered depth-2 neighbours merge into a single Attempt 2
			// rebuild instead of cascading into Attempt 3.
			bool const ReexpandOnThisMesh = closure_reexpand &&
				(closure_flags[1] == 0);
			if(ReexpandOnThisMesh)
			{
				++mesh_record.reexpansions;
				if(individual_closure_probe_ != nullptr)
					individual_closure_probe_->promoted_at_continue.push_back(remote_depth_frontier);
				for(size_t global : remote_depth_frontier)
					if(depth[global] < 2 && view.containsGlobal(global))
						frontier.push_back(global);
				remote_depth_frontier.clear();
				closure_changed = false;
				continue;
			}
#endif
			break;
			}
			closure_changed = closure_changed || !additions.empty();
			if(!additions.empty())
				mesh_record.closureRound()[9] = 1;

			// If every active cell (depth 0) and every direct neighbour (depth 1)
			// is already built and closed on this mesh, and only a tiny handful of
			// depth-2 cells (from moving-mesh Voronoi flips beyond shell 3) are
			// missing, patch their drifted centroids (`individual_centroids_`) and
			// positive canonical volumes (`mass / density`) into the unbuilt
			// depth-2 slots of `tess_.GetAllCM()` and `tess_.GetAllVolumes()`
			// instead of throwing away and rebuilding millions of cells.  Disabled
			// for closure probes, parity checks, periodic meshes, or when
			// RICH_INDIVIDUAL_EXACT_DEPTH2_REBUILD=1 on any rank.
			if(any_rank(closure_changed))
			{
				bool local_has_d1_addition = false;
				for(size_t const g : additions)
				{
					if(depth[g] < 2)
					{
						local_has_d1_addition = true;
						break;
					}
				}
				bool local_d2_blocked =
					exact_d2_rebuild ||
					local_has_d1_addition || tess_.HasPeriodic() ||
					individual_centroids_.size() != canonical_count ||
					(closure_changed && additions.empty());
#ifdef RICH_MPI
				local_d2_blocked = local_d2_blocked || !remote_depth_frontier.empty();
#endif
				size_t const owned_n = tess_.GetPointNo();
				size_t const mesh_points_n = tess_.getMeshPoints().size();
				bool local_dup_ok =
					view.localSize() == owned_n &&
					view.globalToLocalMap().size() == canonical_count;
#ifdef RICH_MPI
				auto const& dup_procs = tess_.GetDuplicatedProcs();
				auto const& dup_all_points = tess_.GetDuplicatedAllPointIndices();
				auto const& d2_ghost_indices = tess_.GetGhostIndeces();
				size_t const all_points_n = tess_.GetAllPointsNo();
				local_dup_ok = local_dup_ok &&
					dup_procs.size() == dup_all_points.size() &&
					dup_procs.size() == d2_ghost_indices.size();
				for(size_t peer = 0; local_dup_ok && peer < dup_all_points.size(); ++peer)
				{
					for(size_t const all_pt : dup_all_points[peer])
					{
						if(all_pt >= all_points_n ||
						   tess_.GetInputIndexForAllPoint(all_pt) >= canonical_count)
						{
							local_dup_ok = false;
							break;
						}
					}
					for(size_t const ghost : d2_ghost_indices[peer])
					{
						if(ghost >= mesh_points_n)
						{
							local_dup_ok = false;
							break;
						}
					}
				}
#endif
				unsigned long long d2_counts[4] = {
					static_cast<unsigned long long>(additions.size()),
					static_cast<unsigned long long>(target.size()),
					local_d2_blocked ? 1ULL : 0ULL,
					local_dup_ok ? 0ULL : 1ULL
				};
#ifdef RICH_MPI
				MPI_Allreduce(MPI_IN_PLACE, d2_counts, 4, MPI_UNSIGNED_LONG_LONG,
					MPI_SUM, MPI_COMM_WORLD);
#endif
				unsigned long long const d2_patch_cap = skip_speculative_shell3
					? std::max<unsigned long long>(512ULL, d2_counts[1] / 25ULL)
					: std::max<unsigned long long>(64ULL, d2_counts[1] / 200ULL);
				bool const can_patch_d2_cm =
					individual_closure_probe_ == nullptr &&
					!parity_requested &&
					d2_counts[2] == 0 &&
					d2_counts[0] > 0 &&
					d2_counts[0] <= d2_patch_cap;
				if(can_patch_d2_cm)
				{
					// Patch (cm.x, cm.y, cm.z, volume) into unbuilt depth-2 slots so
					// depth-1 RoundCells3D (cold=true) also sees positive GetWidth()
					// instead of 0.0 from SyncGhostValues().  Direct O(dup_all_points)
					// exchange avoids O(canonical_count) copies and the extra
					// duplicateMappingValidInt collective of SyncPartialBuildDataReadOnly.
					vector<Vector3D>& mesh_cm = tess_.GetAllCM();
					vector<double>& mesh_vol = tess_.GetAllVolumes();
					auto const apply_geo = [&](size_t idx, std::array<double, 4> const& geo)
					{
						if(idx < mesh_cm.size() &&
						   std::isfinite(geo[0]) && std::isfinite(geo[1]) &&
						   std::isfinite(geo[2]))
							mesh_cm[idx].Set(geo[0], geo[1], geo[2]);
						if(idx < mesh_vol.size() && !(mesh_vol[idx] > 0.0) &&
						   geo[3] > 0.0 && std::isfinite(geo[3]))
							mesh_vol[idx] = geo[3];
					};
					if(d2_counts[3] == 0ULL)
					{
						auto const& g2l = view.globalToLocalMap();
						auto const geo_for_canonical = [&](size_t g) -> std::array<double, 4>
						{
							size_t const src_local = g2l[g];
							if(src_local < owned_n)
							{
								Vector3D const& c = tess_.GetCellCM(src_local);
								return std::array<double, 4>{
									c.x, c.y, c.z, tess_.GetVolume(src_local)};
							}
							double vol = 0.0;
							if(g < extensive_.size() && g < cells_.size())
							{
								double const m = extensive_[g].mass;
								double const rho = cells_[g].density;
								if(m > 0.0 && rho > 0.0 &&
								   std::isfinite(m) && std::isfinite(rho) &&
								   (rho >= 1.0 || m < std::numeric_limits<double>::max() * rho))
									vol = m / rho;
							}
							Vector3D const& c = individual_centroids_[g];
							return std::array<double, 4>{c.x, c.y, c.z, vol};
						};
						for(size_t idx = owned_n; idx < mesh_points_n; ++idx)
						{
							if(tess_.IsPointOutsideBox(idx))
								continue;
							size_t const g = view.meshLocalToGlobal(idx);
							if(g < canonical_count && !view.containsGlobal(g))
								apply_geo(idx, geo_for_canonical(g));
						}
#ifdef RICH_MPI
						thread_local vector<vector<std::array<double, 4> > > send_geo;
						struct SendGeoCapGuard {
							vector<vector<std::array<double, 4> > >& bufs;
							~SendGeoCapGuard() {
								for(auto& buf : bufs)
									if(buf.capacity() > 16384)
										vector<std::array<double, 4> >().swap(buf);
							}
						} const send_geo_cap_guard{send_geo};
						send_geo.resize(dup_procs.size());
						for(size_t peer = 0; peer < dup_procs.size(); ++peer)
						{
							auto const& peer_pts = dup_all_points[peer];
							auto& buf = send_geo[peer];
							buf.resize(peer_pts.size());
							for(size_t j = 0; j < peer_pts.size(); ++j)
								buf[j] = geo_for_canonical(
									tess_.GetInputIndexForAllPoint(peer_pts[j]));
						}
						auto const incoming = MPI_exchange_data(dup_procs, send_geo);
						for(size_t peer = 0; peer < incoming.size() && peer < d2_ghost_indices.size(); ++peer)
						{
							auto const& recv_buf = incoming[peer];
							auto const& ghosts = d2_ghost_indices[peer];
							size_t const n = std::min(recv_buf.size(), ghosts.size());
							for(size_t j = 0; j < n; ++j)
							{
								size_t const idx = ghosts[j];
								if(tess_.IsPointOutsideBox(idx))
									continue;
								size_t const g = view.meshLocalToGlobal(idx);
								bool const is_unbuilt_remote = (g >= canonical_count &&
									idx < ghost_owner.size() && ghost_owner[idx] >= 0 &&
									idx < mesh_target.size() && mesh_target[idx] == 0);
								if(is_unbuilt_remote)
									apply_geo(idx, recv_buf[j]);
							}
						}
#endif
					}
					else
					{
						vector<std::array<double, 4> > canonical_geo(canonical_count);
						for(size_t g = 0; g < canonical_count; ++g)
						{
							double vol = 0.0;
							if(g < extensive_.size() && g < cells_.size())
							{
								double const m = extensive_[g].mass;
								double const rho = cells_[g].density;
								if(m > 0.0 && rho > 0.0 &&
								   std::isfinite(m) && std::isfinite(rho) &&
								   (rho >= 1.0 || m < std::numeric_limits<double>::max() * rho))
									vol = m / rho;
							}
							Vector3D const& c = individual_centroids_[g];
							canonical_geo[g] = std::array<double, 4>{c.x, c.y, c.z, vol};
						}
						vector<std::array<double, 4> > synced_geo(owned_n);
						for(size_t local = 0; local < owned_n; ++local)
						{
							Vector3D const& c = tess_.GetCellCM(local);
							double const v = tess_.GetVolume(local);
							std::array<double, 4> const entry{c.x, c.y, c.z, v};
							if(local < view.localSize())
								canonical_geo[view.localToGlobal(local)] = entry;
							synced_geo[local] = entry;
						}
						tess_.SyncPartialBuildDataReadOnly(synced_geo, canonical_geo);
						for(size_t idx = owned_n; idx < synced_geo.size(); ++idx)
						{
							if(tess_.IsPointOutsideBox(idx))
								continue;
							size_t const g = view.meshLocalToGlobal(idx);
							bool const is_unbuilt_local =
								(g < canonical_count && !view.containsGlobal(g));
#ifdef RICH_MPI
							bool const is_unbuilt_remote = (g >= canonical_count &&
								idx < ghost_owner.size() && ghost_owner[idx] >= 0 &&
								idx < mesh_target.size() && mesh_target[idx] == 0);
#else
							bool const is_unbuilt_remote = false;
#endif
							if(!(is_unbuilt_local || is_unbuilt_remote))
								continue;
							apply_geo(idx, synced_geo[idx]);
						}
					}
					additions.clear();
					closure_changed = false;
				}
			}

			if(!any_rank(closure_changed))
			{
				bool closed = true;
				size_t closure_active = ActiveMeshView::invalidIndex();
				size_t closure_neighbor = ActiveMeshView::invalidIndex();
				size_t closure_neighbor_global = ActiveMeshView::invalidIndex();
				for(size_t global : context.active_indices)
				{
					if(!view.containsGlobal(global))
					{
						closed = false;
						closure_active = global;
						break;
					}
					size_t const local = view.globalToLocal(global);
					tess_.GetNeighbors(local, neighbors);
					for(size_t neighbor : neighbors)
					{
						size_t const neighbor_global = view.meshLocalToGlobal(neighbor);
						if(neighbor_global < canonical_count &&
						   neighbor >= tess_.GetPointNo())
						{
							closed = false;
							closure_active = global;
							closure_neighbor = neighbor;
							closure_neighbor_global = neighbor_global;
							break;
						}
#ifdef RICH_MPI
						if(neighbor_global >= canonical_count &&
						   neighbor < ghost_owner.size() &&
						   ghost_owner[neighbor] >= 0 &&
						   (neighbor >= mesh_target.size() ||
						    mesh_target[neighbor] == 0))
						{
							closed = false;
							closure_active = global;
							closure_neighbor = neighbor;
							closure_neighbor_global =
								neighbor < mesh_owner_indices.size() ?
								mesh_owner_indices[neighbor] :
								ActiveMeshView::invalidIndex();
							break;
						}
#endif
					}
					if(!closed)
						break;
				}
				bool const globally_closed = all_ranks(closed);
				if(globally_closed && individual_closure_probe_ != nullptr)
				{
					individual_closure_probe_->final_depth = depth;
					individual_closure_probe_->final_target = target;
				}
#ifdef RICH_MPI
				bool const reexpand_verify = individual_closure_probe_ != nullptr &&
					individual_closure_probe_->reexpand_verify > 0;
				if(globally_closed && mesh_record.reexpansions > reexpansions_at_attempt && reexpand_verify)
				{
					vector<size_t> checked;
					for(size_t global = 0; global < canonical_count; ++global)
						if(included[global] && depth[global] < 2 && view.containsGlobal(global))
							checked.push_back(global);
					vector<IdentifiedCellGeometry> const kept =
						CaptureIdentifiedGeometry(tess_, view, checked, canonical_count, rank);
					bool rebuild_failed = false;
					++mesh_record.attempts;
					try
					{
						MeshBuildTimer mesh_build_timer(last_mesh_build_timing_);
						tess_.BuildPartiallyParallel(points, target, true, true);
					}
					catch(...)
					{
						rebuild_failed = true;
					}
					if(any_rank(rebuild_failed))
						return full_build("re-expansion check rebuild failed");
					std::unique_ptr<ActiveMeshView> rebuilt_view;
					bool rebuilt_mapping_failed = false;
					try
					{
						rebuilt_view.reset(new ActiveMeshView(tess_, canonical_count));
					}
					catch(...)
					{
						rebuilt_mapping_failed = true;
					}
					if(any_rank(rebuilt_mapping_failed))
						return full_build("re-expansion check mapping invariant");
					bool missing = false;
					for(size_t const global : checked)
						missing = missing || !rebuilt_view->containsGlobal(global);
					if(any_rank(missing))
						return full_build("re-expansion check lost a checked cell");
					vector<IdentifiedCellGeometry> const rebuilt =
						CaptureIdentifiedGeometry(tess_, *rebuilt_view, checked, canonical_count, rank);
					// A mismatch on any rank rejects the kept mesh collectively.
					if(!CheckReexpandComparison(kept, rebuilt, context.event_tick))
						return full_build("re-expansion check mismatch");
					// Continue on the rebuilt mesh; the ordinary partial/full parity
					// check below still runs when it is requested.
					view_ptr = std::move(rebuilt_view);
					if(!parity_requested)
					{
						cached_target = target;
						remember_partial_target(target);
						mesh_record.result = "partial";
						mesh_record.reason = "closed after re-expansion check";
						return std::move(*view_ptr);
					}
				}
#endif
				if(globally_closed)
				{
						if(!parity_requested)
						{
							cached_target = target;
							remember_partial_target(target);
							mesh_record.result = "partial";
							mesh_record.reason = "closed";
							return std::move(*view_ptr);
					}

					// Active-face reconstruction also consumes slopes from depth-one
					// neighbors, so parity must cover both source layers.
					vector<size_t> reconstruction_cells;
					for(size_t global = 0; global < canonical_count; ++global)
						if(included[global] && depth[global] < 2)
							reconstruction_cells.push_back(global);
					vector<IndividualCellGeometry> const partial_geometry =
						CaptureSelectedGeometry(tess_, *view_ptr, reconstruction_cells,
							canonical_count);
					double const reference_wall_start =
						mesh_timing ? IndividualHydroWallTime() : 0;
					auto const reference_start = get_time();
					{
						MeshBuildTimer mesh_build_timer(last_mesh_build_timing_);
						++last_mesh_build_timing_.full_builds;
#ifdef RICH_MPI
						tess_.BuildParallel(points, true, true);
#else
						tess_.Build(points);
#endif
					}
					if(mesh_timing)
						mesh_record.full_seconds +=
							IndividualHydroWallTime() - reference_wall_start;
					auto const reference_finish = get_time();
					DisplayTime(reference_start, reference_finish,
						"Individual full-reference Voronoi parity build ");
					std::unique_ptr<ActiveMeshView> full_view;
					bool full_mapping_failed = false;
					try
					{
						full_view.reset(new ActiveMeshView(tess_, canonical_count));
					}
					catch(...)
					{
						full_mapping_failed = true;
					}
					if(any_rank(full_mapping_failed))
						return full_build("full-reference mapping invariant");
					bool const geometry_matches = ActiveGeometryMatches(partial_geometry,
						tess_, *full_view, canonical_count);
						if(!all_ranks(geometry_matches))
						{
							std::cout << "Individual partial Voronoi fallback: debug parity mismatch"
								<< std::endl;
							cached_target.clear();
							individual_mesh_target_ids_.clear();
							mesh_record.result = "full";
							mesh_record.reason = "debug parity mismatch";
							return std::move(*full_view);
					}
					bool rebuild_failed = false;
					++mesh_record.attempts;
					double const rebuild_start = mesh_timing ? IndividualHydroWallTime() : 0;
					try
					{
						MeshBuildTimer mesh_build_timer(last_mesh_build_timing_);
#ifdef RICH_MPI
						tess_.BuildPartiallyParallel(points, target, true, true);
#else
						tess_.BuildPartially(points, target);
#endif
					}
					catch(...)
					{
						rebuild_failed = true;
					}
					if(mesh_timing)
						mesh_record.partial_seconds += IndividualHydroWallTime() - rebuild_start;
					if(any_rank(rebuild_failed))
						return full_build("partial rebuild after parity check failed");
					std::unique_ptr<ActiveMeshView> rebuilt_view;
					bool rebuilt_mapping_failed = false;
					try
					{
						rebuilt_view.reset(new ActiveMeshView(tess_, canonical_count));
					}
					catch(...)
					{
						rebuilt_mapping_failed = true;
					}
						if(any_rank(rebuilt_mapping_failed))
							return full_build("partial rebuild mapping invariant");
						cached_target = target;
						remember_partial_target(target);
						mesh_record.result = "partial";
						mesh_record.reason = "closed after parity check";
					return std::move(*rebuilt_view);
				}
				if(!closed)
				{
#ifdef RICH_MPI
					int rank = 0;
					MPI_Comm_rank(MPI_COMM_WORLD, &rank);
					std::cerr << "Individual partial closure incomplete on rank " << rank
						<< ": active=" << closure_active
						<< " neighbor_local=" << closure_neighbor
						<< " neighbor_global=" << closure_neighbor_global
						<< " target_size=" << target.size();
					if(closure_neighbor_global < included.size())
						std::cerr << " included="
							<< static_cast<int>(included[closure_neighbor_global]);
					if(closure_neighbor < tess_.getMeshPoints().size())
						std::cerr << " geometric_owner="
							<< tess_.GetOwner(tess_.GetMeshPoint(closure_neighbor));
					std::cerr << std::endl;
#endif
				}
				return full_build("incomplete active reconstruction closure");
			}

			bool const rebuild_for_additions =
				mesh_trace && any_rank(!additions.empty());
			if(individual_closure_probe_ != nullptr)
				individual_closure_probe_->rebuild_local_additions.push_back(additions.size());
			target.insert(target.end(), additions.begin(), additions.end());
			mesh_record.final_target = target.size();
			if(exceeds_threshold(target.size()))
				return full_build("expanded closure threshold");
			if(mesh_trace)
			{
				if(rebuild_for_additions)
					++mesh_record.rebuilds_for_additions;
				else
					++mesh_record.rebuilds_depth_only;
			}
		}
	};
	auto build_event_mesh = [&](vector<Vector3D> const& points,
		vector<size_t> const& initial_seed, vector<size_t> const& depth_two_seed,
		vector<size_t>& cached_target,
		char const* stage, bool allow_static_reuse = false) -> ActiveMeshView
	{
		mesh_record = IndividualMeshBuildRecord();
		build_parity_requested = false;
		last_global_target = 0;
		bool const measure_build_wall = mesh_trace || auto_tune_partial_thresholds;
		double const start = measure_build_wall ? IndividualHydroWallTime() : 0;
		ActiveMeshView view = build_event_mesh_impl(points, initial_seed,
			depth_two_seed, cached_target, stage, allow_static_reuse);
		double const BuildSeconds = measure_build_wall ? IndividualHydroWallTime() - start : 0;
		AgreedMeshBuildStats agreed_stats;
		if(mesh_trace)
			ReportIndividualMeshBuild(mesh_record, stage, effective_partial_build_fraction,
				canonical_count, context.active_indices.size(),
				BuildSeconds, &agreed_stats);
		bool const is_partial_fallback =
			mesh_record.result != nullptr &&
			std::strcmp(mesh_record.result, "full") == 0 &&
			mesh_record.attempts > 0;
		if(is_partial_fallback && individual_closure_probe_ == nullptr &&
		   !globally_parity_requested && !build_parity_requested)
			NoteIndividualPartialMeshFallback(context);
		if(auto_tune_partial_thresholds && !globally_parity_requested &&
		   !build_parity_requested && global_canonical_count > 0 &&
		   mesh_record.result != nullptr)
		{
			if(std::strcmp(mesh_record.result, "full") == 0)
			{
				// Clean full builds use full call BuildSeconds (matching partial
				// BuildSeconds apples-to-apples incl. mapping); fallbacks use
				// mesh_record.full_seconds so failed partial attempts don't skew ema_full_s.
				double agreed_full_s = is_partial_fallback
					? (mesh_trace ? agreed_stats.full_seconds_max : mesh_record.full_seconds)
					: (mesh_trace ? agreed_stats.seconds_max : BuildSeconds);
#ifdef RICH_MPI
				if(!mesh_trace)
					MPI_Allreduce(MPI_IN_PLACE, &agreed_full_s, 1, MPI_DOUBLE,
						MPI_MAX, MPI_COMM_WORLD);
#endif
				refresh_tuned_thresholds(
					UpdatePartialBuildCrossoverOnFull(
						this, agreed_full_s, global_canonical_count, is_partial_fallback));
			}
			else if(std::strcmp(mesh_record.result, "partial") == 0)
			{
				unsigned long long const global_target =
					mesh_trace ? agreed_stats.target_final_sum : last_global_target;
				double const f = static_cast<double>(global_target) /
					static_cast<double>(global_canonical_count);
				if(f >= effective_global_partial_build_fraction - 0.20)
				{
					double agreed_partial_s = mesh_trace ? agreed_stats.seconds_max : BuildSeconds;
#ifdef RICH_MPI
					if(!mesh_trace)
						MPI_Allreduce(MPI_IN_PLACE, &agreed_partial_s, 1, MPI_DOUBLE,
							MPI_MAX, MPI_COMM_WORLD);
#endif
					refresh_tuned_thresholds(
						UpdatePartialBuildCrossoverOnBoundaryPartial(
							this, f, agreed_partial_s, global_canonical_count));
				}
			}
		}
		return view;
	};

	// Closure test seam (IndividualClosureTestProbe): build only the event
	// mesh from the probe's seeds and report; every rank has a probe attached.
	if(individual_closure_probe_ != nullptr)
	{
		IndividualClosureTestProbe& probe = *individual_closure_probe_;
		probe.clearOutputs();
		vector<size_t> probe_cached_target;
		(void)build_event_mesh(all_points, probe.depth_one_seed, probe.depth_two_seed, probe_cached_target,
			"individual closure test");
		probe.attempts = mesh_record.attempts;
		probe.reexpansions = mesh_record.reexpansions;
		probe.result = mesh_record.result == nullptr ? "" : mesh_record.result;
		probe.reason = mesh_record.reason == nullptr ? "" : mesh_record.reason;
		return;
	}

	// Skip the first-half Voronoi build when every rank's source can apply its
	// first-half kick from cached state, or defer geometry-requiring first-half
	// work (e.g. DiffusionForce) onto event_mesh right after event_gather_sync.
	// first_half_needs_geometry and first_half_can_defer were already fused into
	// the initial setup MPI_Allreduce.
	bool const first_half_from_cache = !first_half_needs_geometry;
	bool const first_half_deferred_to_event_mesh =
		first_half_needs_geometry && first_half_can_defer;
	bool const static_mesh_reuse_allowed =
		!pm_.MovedPoints() &&
		!context.verify_partial_build &&
		individual_closure_probe_ == nullptr;
	// At first_mesh, all_points (individual_points_) have not moved yet even on a
	// moving mesh; exact coordinate + cell-ID checks guard canonical-mesh reuse.
	bool const first_mesh_reuse_allowed =
		!context.verify_partial_build &&
		individual_closure_probe_ == nullptr;
	finish_phase(0);
	thread_local vector<ComputationalCell3D> local_cells_scratch;
	thread_local vector<Conserved3D> local_extensives_scratch;
	vector<ComputationalCell3D>& local_cells = local_cells_scratch;
	vector<Conserved3D>& local_extensives = local_extensives_scratch;
	struct IndividualScratchCapGuard {
		vector<ComputationalCell3D>& cells_buf;
		vector<Conserved3D>& ext_buf;
		size_t max_cap;
		~IndividualScratchCapGuard() {
			if(cells_buf.capacity() > max_cap)
				vector<ComputationalCell3D>().swap(cells_buf);
			if(ext_buf.capacity() > max_cap)
				vector<Conserved3D>().swap(ext_buf);
		}
	} const scratch_cap_guard{
		local_cells, local_extensives,
		4 * std::max<size_t>(canonical_count, 4096)
	};
	const double event_dt = context.event_time - context.previous_event_time;
	if(first_half_from_cache || first_half_deferred_to_event_mesh)
	{
		finish_phase(1);
		finish_phase(2);
		double const first_source_start = StepDiagnosticWallTime();
		source_.ApplyIndividualFirstHalfFromCache(cells_,
			context.point_velocities, context.previous_event_time, context,
			extensive_);
		last_source_step_timing_.first_seconds +=
			StepDiagnosticWallTime() - first_source_start;
		++last_source_step_timing_.calls;
		finish_phase(3);
	}
	else
	{
	ActiveMeshView first_view = build_event_mesh(all_points, seed, seed_depth_two, warm_target,
		"timeAdvanceIndividual first-half mesh", first_mesh_reuse_allowed);
	finish_phase(1);
		for(size_t local = 0; local < first_view.localSize(); ++local)
		{
			size_t const global = first_view.localToGlobal(local);
			if(context.isActive(global))
				individual_centroids_[global] = tess_.GetCellCM(local);
		}
	context.gravity_source_points = individual_centroids_;
	IndividualStepContext first_context = first_view.RemapContextPacked(context);
	first_view.gatherOwnedInto(cells_, local_cells);
	first_view.gatherOwnedInto(extensive_, local_extensives);
	tess_.SyncPartialBuildDataReadOnly(local_cells, cells_);
	tess_.SyncPartialBuildDataReadOnly(local_extensives, extensive_);
	finish_phase(2);
	fluxes.assign(tess_.GetTotalFacesNumber(), Conserved3D());
	point_vel = first_context.point_velocities;
	face_vel.clear();
	double const first_source_start = StepDiagnosticWallTime();
	source_.ApplyIndividual(tess_, local_cells, fluxes, point_vel,
		context.previous_event_time, first_context, IndividualSourcePhase::FirstHalf,
		local_extensives);
	last_source_step_timing_.first_seconds +=
		StepDiagnosticWallTime() - first_source_start;
	++last_source_step_timing_.calls;
	for(size_t local : first_context.active_indices)
	{
		size_t const global = first_view.localToGlobal(local);
		context.cached_accelerations[global] = first_context.cached_accelerations[local];
		context.gravity_half_kick_pending[global] =
			first_context.gravity_half_kick_pending[local];
	}
	first_view.scatterOwned(local_cells, cells_);
	first_view.scatterOwned(local_extensives, extensive_);
	finish_phase(3);
	}

	auto const prediction_start = get_time();
	if(pm_.MovedPoints())
		for(size_t global = 0; global < all_points.size(); ++global)
		{
			all_points[global] += context.point_velocities[global] * event_dt;
			individual_centroids_[global] +=
				context.point_velocities[global] * event_dt;
		}
	auto const prediction_finish = get_time();
	DisplayTime(prediction_start, prediction_finish, "Individual generator prediction ");
	finish_phase(4);

	ActiveMeshView event_view = build_event_mesh(all_points, seed, seed_depth_two, warm_target,
		"timeAdvanceIndividual event mesh", static_mesh_reuse_allowed);
		for(size_t local = 0; local < event_view.localSize(); ++local)
		{
			size_t const global = event_view.localToGlobal(local);
			if(context.isActive(global))
				individual_centroids_[global] = tess_.GetCellCM(local);
		}
	context.gravity_source_points = individual_centroids_;
	finish_phase(5);
	IndividualStepContext local_context = event_view.RemapContextPacked(context);
	std::vector<size_t> const& EventLocalToGlobal = event_view.localToGlobalMapping();
	bool local_event_identity = event_view.localSize() == canonical_count;
	for(size_t Local = 0; local_event_identity && Local < EventLocalToGlobal.size(); ++Local)
		local_event_identity = EventLocalToGlobal[Local] == Local;
	// Fused 4-int collective for event mesh topology:
	//   [0] all_active_identity_event (IdentityUpdater fast path)
	//   [1] !event_mesh_is_partial (eliminates standalone any_rank in pm)
	//   [2] direct_full_identity_mesh (direct MPI_exchange_data for local_cells,
	//       entropy ghost (mass, momentum), and point_vel without std::map lookups)
	//   [3] partial_dup_mapping_ok (direct O(dup_all_points) partial local_cells
	//       and entropy ghost sync without RB-tree AllPointsMap scans or extra
	//       duplicateMappingValidInt collectives)
	bool all_active_identity_event = false;
	bool event_mesh_is_partial = event_view.localSize() != canonical_count;
#ifdef RICH_MPI
	bool direct_full_identity_mesh = false;
	bool partial_dup_mapping_ok = false;
	auto const dup_procs_event = tess_.GetDuplicatedProcs();
	auto const& dup_all_event = tess_.GetDuplicatedAllPointIndices();
	auto const& ghost_indices_event = tess_.GetGhostIndeces();
#endif
	{
		bool const LocalIdentity = local_event_identity &&
			local_context.active_indices.size() == canonical_count;
#ifdef RICH_MPI
		size_t const owned_n = tess_.GetPointNo();
		size_t const total_points = tess_.GetTotalPointNumber();
		size_t const mesh_points_n = tess_.getMeshPoints().size();
		size_t const all_points_n = tess_.GetAllPointsNo();
		bool local_direct_full_ok = local_event_identity &&
			!tess_.HasPeriodic() &&
			owned_n == canonical_count &&
			owned_n == all_points_n &&
			total_points >= owned_n &&
			total_points == mesh_points_n;
		if(local_direct_full_ok)
		{
			auto const& dup_pts = tess_.GetDuplicatedPoints();
			if(dup_procs_event.size() != dup_pts.size() ||
			   dup_procs_event.size() != dup_all_event.size() ||
			   dup_procs_event.size() != ghost_indices_event.size())
				local_direct_full_ok = false;
			vector<unsigned char> ghost_covered(
				local_direct_full_ok ? (total_points - owned_n) : 0, 0);
			for(size_t p = 0; local_direct_full_ok && p < dup_procs_event.size(); ++p)
			{
				if(dup_pts[p].size() != dup_all_event[p].size())
				{
					local_direct_full_ok = false;
					break;
				}
				for(size_t k = 0; k < dup_pts[p].size(); ++k)
				{
					size_t const idx = dup_pts[p][k];
					if(idx >= owned_n || dup_all_event[p][k] != idx ||
					   tess_.GetInputIndexForAllPoint(idx) != idx)
					{
						local_direct_full_ok = false;
						break;
					}
				}
				for(size_t g : ghost_indices_event[p])
				{
					if(g < owned_n || g >= total_points)
					{
						local_direct_full_ok = false;
						break;
					}
					ghost_covered[g - owned_n] = 1;
				}
			}
			for(size_t g = owned_n; local_direct_full_ok && g < total_points; ++g)
				if(ghost_covered[g - owned_n] == 0 && !tess_.IsPointOutsideBox(g))
					local_direct_full_ok = false;
		}
		bool local_partial_dup_ok =
			!tess_.HasPeriodic() &&
			event_view.localSize() == owned_n &&
			event_view.globalToLocalMap().size() == canonical_count &&
			dup_procs_event.size() == dup_all_event.size() &&
			dup_procs_event.size() == ghost_indices_event.size();
		for(size_t p = 0; local_partial_dup_ok && p < dup_all_event.size(); ++p)
		{
			for(size_t const all_pt : dup_all_event[p])
				if(all_pt >= all_points_n ||
				   tess_.GetInputIndexForAllPoint(all_pt) >= canonical_count)
				{
					local_partial_dup_ok = false;
					break;
				}
			for(size_t const g : ghost_indices_event[p])
				if(g >= mesh_points_n)
				{
					local_partial_dup_ok = false;
					break;
				}
		}
		int flags[4] = {
			LocalIdentity ? 1 : 0,
			event_mesh_is_partial ? 0 : 1,
			local_direct_full_ok ? 1 : 0,
			local_partial_dup_ok ? 1 : 0
		};
		MPI_Allreduce(MPI_IN_PLACE, flags, 4, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
		all_active_identity_event = (flags[0] != 0);
		event_mesh_is_partial = (flags[1] == 0);
		direct_full_identity_mesh = (flags[2] != 0);
		partial_dup_mapping_ok = (flags[3] != 0);
#else
		all_active_identity_event = LocalIdentity;
#endif
	}
	if(local_event_identity)
	{
		local_cells.assign(cells_.begin(), cells_.end());
		local_extensives.assign(extensive_.begin(), extensive_.end());
	}
	else
	{
		event_view.gatherOwnedInto(cells_, local_cells);
		event_view.gatherOwnedInto(extensive_, local_extensives);
	}
#ifdef RICH_MPI
	if(direct_full_identity_mesh)
		MPI_exchange_data(tess_, local_cells, true);
	else if(partial_dup_mapping_ok)
	{
		size_t const owned_n = tess_.GetPointNo();
		size_t const mesh_points_n = tess_.getMeshPoints().size();
		local_cells.resize(mesh_points_n);
		for(size_t ghost = owned_n; ghost < mesh_points_n; ++ghost)
		{
			size_t const g = event_view.meshLocalToGlobal(ghost);
			if(g < canonical_count)
				local_cells[ghost] = cells_[g];
		}
		vector<vector<size_t> > dup_canonical(dup_all_event.size());
		for(size_t peer = 0; peer < dup_all_event.size(); ++peer)
		{
			auto const& peer_pts = dup_all_event[peer];
			auto& dst = dup_canonical[peer];
			dst.resize(peer_pts.size());
			for(size_t j = 0; j < peer_pts.size(); ++j)
				dst[j] = tess_.GetInputIndexForAllPoint(peer_pts[j]);
		}
		auto const incoming_cells =
			MPI_exchange_data_indexed(dup_procs_event, cells_, dup_canonical);
		for(size_t peer = 0;
			peer < incoming_cells.size() && peer < ghost_indices_event.size(); ++peer)
		{
			auto const& recv_buf = incoming_cells[peer];
			auto const& ghosts = ghost_indices_event[peer];
			size_t const n = std::min(recv_buf.size(), ghosts.size());
			for(size_t j = 0; j < n; ++j)
				local_cells[ghosts[j]] = recv_buf[j];
		}
	}
	else
#endif
		tess_.SyncPartialBuildDataReadOnly(local_cells, cells_);
	// Conserved-change accounting & pre-flux extensive ghost sync check:
	// ConditionActionFlux1, DefaultExtensiveUpdater, empty-condition
	// ConditionExtensiveUpdater3D, and deferred FirstHalfOnEventMesh sources
	// never read ghost local_extensives before cu_.UpdateIndividual (which
	// runs its own SyncPartialBuildData when entropy_fix_enabled).
	// ForwardsCanonicalWrites may be collective on its first call.
	IndividualCanonicalWriteLog const* const WriteLog =
		dynamic_cast<IndividualCanonicalWriteLog const*>(&eu_);
	bool const LogForwardable = WriteLog != nullptr && WriteLog->ForwardsCanonicalWrites();
	FluxCalculator3D const& FullStateFluxCalc = GetFullStateFluxCalculator();
	bool const UseActiveIncidentFaceVel =
		typeid(FullStateFluxCalc) == typeid(ConditionActionFlux1);
#ifdef RICH_MPI
	bool const SafePreFluxExtensivesSkip =
		UseActiveIncidentFaceVel &&
		LogForwardable &&
		(typeid(eu_) == typeid(DefaultExtensiveUpdater) ||
		 typeid(eu_) == typeid(ConditionExtensiveUpdater3D)) &&
		typeid(cu_) == typeid(DefaultCellUpdater) &&
		IsKnownSafeIndividualSource(source_);
	bool const need_pre_flux_extensives_sync = !SafePreFluxExtensivesSkip;
#else
	bool const need_pre_flux_extensives_sync = true;
#endif
	if(need_pre_flux_extensives_sync)
		tess_.SyncPartialBuildDataReadOnly(local_extensives, extensive_);
	{
		// Record the face neighbours of every owned cell in this event mesh
		// by stable ID.  Local supports map through the view; remote ghosts
		// carry their owner's ID in the synced primitive copy.  A full build
		// refreshes every cell; a partial one refreshes its targets.
		if(individual_adjacency_realign_pending_)
			RealignRecordsById(individual_adjacency_, cells_, canonical_count);
		individual_adjacency_realign_pending_ = false;
		if(individual_adjacency_.size() != canonical_count)
			individual_adjacency_.assign(canonical_count,
				IndividualAdjacencyRecord());
		size_t const owned_count = event_view.localSize();
		size_t const mesh_size = tess_.getMeshPoints().size();
		size_t const scratch_soft_cap = 4 * std::max<size_t>(canonical_count, 4096);
		thread_local vector<int> ghost_owner;
		ThreadLocalCapacityCapGuard<vector<int> > const ghost_owner_cap_guard{
			ghost_owner, scratch_soft_cap};
		ghost_owner.assign(mesh_size, -1);
		int rank = 0;
#ifdef RICH_MPI
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
		{
			auto const& duplicate_ranks = tess_.GetDuplicatedProcs();
			auto const& ghost_indices = tess_.GetGhostIndeces();
			for(size_t peer = 0; peer < ghost_indices.size() &&
				peer < duplicate_ranks.size(); ++peer)
				for(size_t ghost : ghost_indices[peer])
					if(ghost < mesh_size)
						ghost_owner[ghost] = duplicate_ranks[peer];
		}
#endif
		thread_local vector<unsigned char> ghost_outside;
		ThreadLocalCapacityCapGuard<vector<unsigned char> > const ghost_outside_cap_guard{
			ghost_outside, scratch_soft_cap};
		size_t const ghost_span = mesh_size > owned_count ? (mesh_size - owned_count) : 0;
		ghost_outside.resize(ghost_span);
		for(size_t g = 0; g < ghost_span; ++g)
			ghost_outside[g] = tess_.IsPointOutsideBox(owned_count + g) ? 1 : 0;
		auto const& all_fn = tess_.GetAllFaceNeighbors();
		bool const use_adj_bulk = all_fn.size() >= tess_.GetTotalFacesNumber();
		bool const no_local_ghosts = local_event_identity && !tess_.HasPeriodic();
		vector<size_t> neighbors;
		if(!use_adj_bulk)
			neighbors.reserve(32);
		for(size_t local = 0; local < owned_count; ++local)
		{
			size_t const global = local_event_identity ? local : EventLocalToGlobal[local];
			if(global >= canonical_count)
				continue;
			IndividualAdjacencyRecord& record = individual_adjacency_[global];
			record.cell_id = cells_[global].ID;
			record.neighbor_ids.clear();
			record.neighbor_owners.clear();
			face_vec const& cell_faces = tess_.GetCellFaces(local);
			if(!use_adj_bulk)
				tess_.GetNeighbors(local, neighbors);
			size_t const n_nb = use_adj_bulk ? cell_faces.size() : neighbors.size();
			if(record.neighbor_ids.capacity() < n_nb)
				record.neighbor_ids.reserve(n_nb);
			if(record.neighbor_owners.capacity() < n_nb)
				record.neighbor_owners.reserve(n_nb);
			for(size_t nb_i = 0; nb_i < n_nb; ++nb_i)
			{
				size_t const neighbor = use_adj_bulk
					? (all_fn[cell_faces[nb_i]].first == local
						? all_fn[cell_faces[nb_i]].second
						: all_fn[cell_faces[nb_i]].first)
					: neighbors[nb_i];
				if(neighbor < owned_count)
				{
					size_t const neighbor_global =
						local_event_identity ? neighbor : EventLocalToGlobal[neighbor];
					if(neighbor_global < canonical_count)
					{
						record.neighbor_ids.push_back(cells_[neighbor_global].ID);
						record.neighbor_owners.push_back(rank);
					}
					continue;
				}
				if(neighbor >= mesh_size || ghost_outside[neighbor - owned_count] != 0)
					continue;
				if(!no_local_ghosts)
				{
					size_t const neighbor_global =
						event_view.meshLocalToGlobal(neighbor);
					if(neighbor_global < canonical_count)
					{
						record.neighbor_ids.push_back(cells_[neighbor_global].ID);
						record.neighbor_owners.push_back(rank);
						continue;
					}
				}
				int const owner = ghost_owner[neighbor];
				if(owner < 0 || owner == rank || neighbor >= local_cells.size())
					continue;
				record.neighbor_ids.push_back(local_cells[neighbor].ID);
				record.neighbor_owners.push_back(owner);
			}
		}
	}
	point_vel = local_context.point_velocities;
	finish_phase(6);

	fluxes.assign(tess_.GetTotalFacesNumber(), Conserved3D());
	if(first_half_deferred_to_event_mesh)
	{
		double const deferred_first_start = StepDiagnosticWallTime();
		source_.ApplyIndividualFirstHalfOnEventMesh(tess_, local_cells, fluxes,
			point_vel, context.previous_event_time, local_context,
			local_extensives);
		last_source_step_timing_.first_seconds +=
			StepDiagnosticWallTime() - deferred_first_start;
		for(size_t local : local_context.active_indices)
			extensive_[local_event_identity ? local : EventLocalToGlobal[local]] =
				local_extensives[local];
		finish_phase(3);
	}
	if(UseActiveIncidentFaceVel &&
	   local_context.active_indices.size() < event_view.localSize())
		CalcActiveIncidentFaceVelocities(tess_, point_vel, local_context.active_mask, face_vel);
	else
		CalcFaceVelocities(tess_, point_vel, face_vel);
	if(auto* cfl = dynamic_cast<CourantFriedrichsLewy*>(&tsc_))
		cfl->SetPointVelocities(&point_vel);
	else if(auto* cfl1d = dynamic_cast<CFL1D*>(&tsc_))
		cfl1d->SetPointVelocities(&point_vel);
	finish_phase(7);
	GetFullStateFluxCalculator().CalculateIndividual(fluxes, tess_, face_vel,
		local_cells, local_extensives, eos_, local_context, face_values);
	finish_phase(8);
    bool const ChangeAccountingSized = individual_conserved_change_.size() == canonical_count;
    IndividualCanonicalWriteLog const* const ForwardedLog =
        LogForwardable && ChangeAccountingSized ? WriteLog : nullptr;
	vector<IndividualPreFluxState>& pre_flux = individual_pre_flux_extensives_scratch_;
	if(ForwardedLog == nullptr)
	{
		pre_flux.resize(canonical_count);
		for(size_t global = 0; global < canonical_count; ++global)
			pre_flux[global] = IndividualPreFluxState{extensive_[global].mass,
				extensive_[global].energy, extensive_[global].internal_energy};
	}
    // All-active identity transaction: all_active_identity_event was already
    // reduced in the event_gather_sync fused collective above.
    IndividualCanonicalWriteLog const* IdentityUpdater = nullptr;
    if(all_active_identity_event) {
        IdentityUpdater = dynamic_cast<IndividualCanonicalWriteLog const*>(&eu_);
        if(IdentityUpdater != nullptr && !IdentityUpdater->SetAllActiveIdentity(false))
            IdentityUpdater = nullptr;
    }
    struct IdentityGuard {
        IndividualCanonicalWriteLog const* Updater;
        ~IdentityGuard() {
            if(Updater != nullptr)
                Updater->SetAllActiveIdentity(false);
        }
    } const IdentityReset{IdentityUpdater};
    if(IdentityUpdater != nullptr)
        IdentityUpdater->SetAllActiveIdentity(true);
	eu_.UpdateIndividual(fluxes, tess_, local_context, local_cells, local_extensives,
		context.event_time, face_vel, point_vel, face_values, &cells_, &extensive_);
    if(IdentityUpdater != nullptr)
        IdentityUpdater->SetAllActiveIdentity(false);
	if(individual_conserved_change_.size() != canonical_count)
	{
		DrainIndividualChangeWakeSamples();
		individual_conserved_change_.assign(canonical_count,
			IndividualConservedChange());
		for(size_t global = 0; global < canonical_count; ++global)
		{
			individual_conserved_change_[global].mass_at_activation =
				pre_flux[global].Mass;
			individual_conserved_change_[global].energy_at_activation =
				pre_flux[global].Energy;
		}
	}
	// A woken cell that activates now is sampled before its own update is
	// added: the wake bounds the change it took while passive.
	{
		double const wake_ratio_limit = IndividualChangeWakeRatioLimit();
		for(size_t const global : context.active_indices)
			if(global < canonical_count)
				individual_change_wake_accounting_.SampleAtActivation(
					individual_conserved_change_[global], cells_[global].ID, wake_ratio_limit);
	}
	auto const AccumulateChange = [this](size_t Global, double PreMass, double PreEnergy, double PreInternalEnergy)
	{
		double const dm = extensive_[Global].mass - PreMass;
		double const de = extensive_[Global].energy - PreEnergy;
		double const dth = extensive_[Global].internal_energy - PreInternalEnergy;
		if(dm == 0 && de == 0 && dth == 0)
			return;
		IndividualConservedChange& change = individual_conserved_change_[Global];
		change.mass_abs_change += std::abs(dm);
		change.mass_loss += std::max(0.0, -dm);
		change.thermal_loss += std::max(0.0, -dth);
		change.energy_abs_change += std::abs(de);
	};
    if(ForwardedLog != nullptr)
    {
        std::vector<IndividualCanonicalWrite> const* const Writes = ForwardedLog->LastForwardedCanonicalWrites();
        if(Writes == nullptr)
            throw std::logic_error(
                "Individual conserved-change accounting: the extensive updater left no complete canonical write log");
        for(IndividualCanonicalWrite const& Write : *Writes)
            AccumulateChange(Write.CanonicalIndex, Write.Mass, Write.Energy, Write.InternalEnergy);
    }
	else
		for(size_t global = 0; global < canonical_count; ++global)
			AccumulateChange(global, pre_flux[global].Mass, pre_flux[global].Energy,
				pre_flux[global].InternalEnergy);
	if(local_context.gravity_source_masses.size() != extensive_.size())
		throw std::logic_error(
			"Individual gravity source mass cache has the wrong canonical size");
	for(size_t global = 0; global < extensive_.size(); ++global)
		local_context.gravity_source_masses[global] = extensive_[global].mass;
	// Second-half source terms may depend on primitive fields; recover them
	// from the flux-updated extensive state before source evaluation.
#ifdef RICH_MPI
	bool const is_default_cell_updater =
		typeid(cu_) == typeid(DefaultCellUpdater);
	bool const entropy_dup_mapping_ok = partial_dup_mapping_ok;
	auto const sync_entropy_ghost_extensives = [&]()
	{
		if(!entropy_fix_enabled)
			return;
		size_t const owned_n = tess_.GetPointNo();
		// Confirm DefaultCellUpdater + SparseRecoveryApplies (owned, strictly
		// ascending active_indices) so HighRelativeKineticEnergy reads ONLY
		// ghost (mass, momentum) and ONLY for active cells with low thermal
		// fraction that border at least one non-outside-box ghost.
		bool local_sparse_ok = is_default_cell_updater &&
			local_cells.size() >= owned_n &&
			local_extensives.size() >= owned_n;
		for(size_t pos = 0; local_sparse_ok && pos < local_context.active_indices.size(); ++pos)
		{
			size_t const idx = local_context.active_indices[pos];
			if(idx >= owned_n || (pos > 0 && local_context.active_indices[pos - 1] >= idx))
				local_sparse_ok = false;
		}
		bool local_needs_ghost_mm = false;
		if(local_sparse_ok)
		{
			double const dt_ref = (local_context.anchor_time_step > 0.0 &&
				std::isfinite(local_context.anchor_time_step))
				? local_context.anchor_time_step
				: 0.0;
			auto const& all_face_neighbors = tess_.GetAllFaceNeighbors();
			bool const use_bulk_faces = all_face_neighbors.size() >= tess_.GetTotalFacesNumber();
			constexpr double kDblMax = std::numeric_limits<double>::max();
			for(size_t const local : local_context.active_indices)
			{
				Conserved3D const& ext = local_extensives[local];
				double const vol = tess_.GetVolume(local);
				double const mass = ext.mass;
				bool may_enter_hrke = false;
				if(!(vol > 0.0 && mass > 0.0 && std::isfinite(vol) && std::isfinite(mass) &&
				     std::isfinite(ext.internal_energy) && std::isfinite(ext.energy) &&
				     std::isfinite(ext.momentum.x) && std::isfinite(ext.momentum.y) &&
				     std::isfinite(ext.momentum.z) &&
				     (vol >= 1.0 || mass < kDblMax * vol) &&
				     (mass >= 1.0 || std::abs(ext.internal_energy) < kDblMax * mass)))
				{
					may_enter_hrke = true;
				}
				else
				{
					double const density = mass / vol;
					double const energy = ext.internal_energy / mass;
					if(!(std::isfinite(density) && density >= 2e-21 &&
					     std::isfinite(energy) && energy >= 0.0 &&
					     ext.energy >= ext.internal_energy))
					{
						may_enter_hrke = true;
					}
					else
					{
						double const dt_i = (dt_ref > 0.0 &&
							local < local_context.cell_time_steps.size())
							? local_context.cell_time_steps[local]
							: 0.0;
						bool const has_dt_scaling = (dt_ref > 0.0 && dt_i > dt_ref &&
							std::isfinite(dt_i));
						double const old_etherm = local_cells[local].internal_energy;
						bool const scale_entropy_gate = has_dt_scaling &&
							std::isfinite(old_etherm) && old_etherm >= 0.0 &&
							energy > old_etherm;
						if(has_dt_scaling)
						{
							if(!(mass >= 1.0 ||
							     (std::abs(ext.momentum.x) < kDblMax * mass &&
							      std::abs(ext.momentum.y) < kDblMax * mass &&
							      std::abs(ext.momentum.z) < kDblMax * mass)))
							{
								may_enter_hrke = true;
							}
							else
							{
								Vector3D const v = ext.momentum / mass;
								if(std::abs(v.x) > 1e150 || std::abs(v.y) > 1e150 ||
								   std::abs(v.z) > 1e150)
								{
									may_enter_hrke = true;
								}
								else
								{
									double const v2 = ScalarProd(v, v);
									if(!(std::isfinite(v2) &&
									     (v2 <= 1.0 || mass < (0.5 * kDblMax) / v2)))
									{
										may_enter_hrke = true;
									}
									else
									{
										double const Ek = 0.5 * mass * v2;
										double const e_check = scale_entropy_gate
											? (old_etherm + (dt_ref / dt_i) * (energy - old_etherm))
											: energy;
										double const E_check = e_check * mass;
										if(!(std::isfinite(Ek) && std::isfinite(E_check) &&
										     Ek < 0.25 * kDblMax && E_check < 0.25 * kDblMax) ||
										   E_check < 0.0051 * (E_check + Ek) ||
										   ext.internal_energy < 0.0051 * ext.energy)
											may_enter_hrke = true;
									}
								}
							}
						}
						else if(ext.internal_energy < 0.0051 * ext.energy)
						{
							may_enter_hrke = true;
						}
					}
				}
				if(!may_enter_hrke)
					continue;
				face_vec const& cell_faces = tess_.GetCellFaces(local);
				for(size_t const face_idx : cell_faces)
				{
					auto const& fn = use_bulk_faces
						? all_face_neighbors[face_idx]
						: tess_.GetFaceNeighbors(face_idx);
					size_t const nb = (fn.first == local) ? fn.second : fn.first;
					if(nb >= owned_n && !tess_.IsPointOutsideBox(nb))
					{
						local_needs_ghost_mm = true;
						break;
					}
				}
				if(local_needs_ghost_mm)
					break;
			}
		}
		size_t const total_points = tess_.GetTotalPointNumber();
		int votes[3] = {
			local_sparse_ok ? 1 : 0,
			local_needs_ghost_mm ? 0 : 1,
			entropy_dup_mapping_ok ? 1 : 0
		};
		MPI_Allreduce(MPI_IN_PLACE, votes, 3, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
		if(votes[0] == 0)
		{
			tess_.SyncPartialBuildData(local_extensives, extensive_);
			return;
		}
		if(votes[1] != 0)
			return;
		if(direct_full_identity_mesh)
		{
			thread_local vector<double> mm_flat;
			ThreadLocalCapacityCapGuard<vector<double> > const mm_flat_cap_guard{
				mm_flat, 16 * std::max<size_t>(canonical_count, 4096)};
			mm_flat.resize(owned_n * 4);
			for(size_t local = 0; local < owned_n; ++local)
			{
				Conserved3D const& e = local_extensives[local];
				mm_flat[4 * local] = e.mass;
				mm_flat[4 * local + 1] = e.momentum.x;
				mm_flat[4 * local + 2] = e.momentum.y;
				mm_flat[4 * local + 3] = e.momentum.z;
			}
			MPI_exchange_data(tess_, mm_flat, true, 4);
			if(local_extensives.size() < total_points)
				local_extensives.resize(total_points);
			for(size_t ghost = owned_n; ghost < total_points; ++ghost)
			{
				local_extensives[ghost].mass = mm_flat[4 * ghost];
				local_extensives[ghost].momentum.Set(
					mm_flat[4 * ghost + 1], mm_flat[4 * ghost + 2], mm_flat[4 * ghost + 3]);
			}
			return;
		}
		if(votes[2] != 0)
		{
			// Direct O(dup_all_points) partial exchange: bit-identical to
			// SyncPartialBuildDataReadOnly without copying all canonical_count
			// cells or running the extra duplicateMappingValidInt MPI_Allreduce.
			size_t const mesh_points_n = tess_.getMeshPoints().size();
			if(local_extensives.size() < mesh_points_n)
				local_extensives.resize(mesh_points_n);
			auto const& g2l = event_view.globalToLocalMap();
			for(size_t ghost = owned_n; ghost < mesh_points_n; ++ghost)
			{
				size_t const g = event_view.meshLocalToGlobal(ghost);
				if(g >= canonical_count)
					continue;
				size_t const src_local = g2l[g];
				Conserved3D const& src = (src_local < owned_n)
					? local_extensives[src_local]
					: extensive_[g];
				local_extensives[ghost].mass = src.mass;
				local_extensives[ghost].momentum = src.momentum;
			}
			thread_local vector<vector<std::array<double, 4> > > send_mm;
			struct SendMmCapGuard {
				vector<vector<std::array<double, 4> > >& bufs;
				~SendMmCapGuard() {
					for(auto& buf : bufs)
						if(buf.capacity() > 16384)
							vector<std::array<double, 4> >().swap(buf);
				}
			} const send_mm_cap_guard{send_mm};
			send_mm.resize(dup_procs_event.size());
			for(size_t peer = 0; peer < dup_procs_event.size(); ++peer)
			{
				auto const& peer_pts = dup_all_event[peer];
				auto& buf = send_mm[peer];
				buf.resize(peer_pts.size());
				for(size_t j = 0; j < peer_pts.size(); ++j)
				{
					size_t const g = tess_.GetInputIndexForAllPoint(peer_pts[j]);
					size_t const src_local = g2l[g];
					Conserved3D const& src = (src_local < owned_n)
						? local_extensives[src_local]
						: extensive_[g];
					buf[j] = std::array<double, 4>{
						src.mass, src.momentum.x, src.momentum.y, src.momentum.z};
				}
			}
			auto const incoming = MPI_exchange_data(dup_procs_event, send_mm);
			for(size_t peer = 0; peer < incoming.size() && peer < ghost_indices_event.size(); ++peer)
			{
				auto const& recv_buf = incoming[peer];
				auto const& ghosts = ghost_indices_event[peer];
				size_t const n = std::min(recv_buf.size(), ghosts.size());
				for(size_t j = 0; j < n; ++j)
				{
					size_t const ghost = ghosts[j];
					auto const& entry = recv_buf[j];
					local_extensives[ghost].mass = entry[0];
					local_extensives[ghost].momentum.Set(entry[1], entry[2], entry[3]);
				}
			}
			return;
		}
		vector<std::array<double, 4> > canonical_mm(canonical_count);
		for(size_t g = 0; g < canonical_count; ++g)
		{
			Conserved3D const& e = extensive_[g];
			canonical_mm[g] = std::array<double, 4>{e.mass, e.momentum.x, e.momentum.y, e.momentum.z};
		}
		vector<std::array<double, 4> > local_mm(owned_n);
		for(size_t local = 0; local < owned_n; ++local)
		{
			Conserved3D const& e = local_extensives[local];
			std::array<double, 4> const entry{e.mass, e.momentum.x, e.momentum.y, e.momentum.z};
			size_t const global = local_event_identity ? local : EventLocalToGlobal[local];
			if(global < canonical_count)
				canonical_mm[global] = entry;
			local_mm[local] = entry;
		}
		tess_.SyncPartialBuildDataReadOnly(local_mm, canonical_mm);
		if(local_extensives.size() < local_mm.size())
			local_extensives.resize(local_mm.size());
		for(size_t ghost = owned_n; ghost < local_mm.size(); ++ghost)
		{
			auto const& entry = local_mm[ghost];
			local_extensives[ghost].mass = entry[0];
			local_extensives[ghost].momentum.Set(entry[1], entry[2], entry[3]);
		}
	};
	sync_entropy_ghost_extensives();
#endif
	cu_.UpdateIndividual(local_cells, eos_, tess_, local_extensives, local_context);
	finish_phase(9);
	// Close the elapsed interval with SecondHalf sources (using the closing
	// interval's point_vel) and recover true end-of-step primitives BEFORE
	// choosing next-interval mesh point velocities (eliminates 0.5*g*dt
	// pre-SecondHalf velocity lag in RoundCells3D, HLLC advection, and CFL).
	double const second_source_start = StepDiagnosticWallTime();
	source_.ApplyIndividual(tess_, local_cells, fluxes, point_vel,
		context.event_time, local_context, IndividualSourcePhase::SecondHalf,
		local_extensives);
	last_source_step_timing_.second_seconds +=
		StepDiagnosticWallTime() - second_source_start;
	++last_source_step_timing_.calls;
	for(size_t local = 0; local < event_view.localSize(); ++local)
	{
		size_t const global = local_event_identity ? local : EventLocalToGlobal[local];
		context.cached_accelerations[global] = local_context.cached_accelerations[local];
		context.gravity_half_kick_pending[global] =
			local_context.gravity_half_kick_pending[local];
	}
	finish_phase(11);
#ifdef RICH_MPI
	sync_entropy_ghost_extensives();
#endif
	cu_.UpdateIndividual(local_cells, eos_, tess_, local_extensives, local_context);
	if(local_event_identity)
	{
		std::copy_n(local_cells.begin(), canonical_count, cells_.begin());
		std::copy_n(local_extensives.begin(), canonical_count, extensive_.begin());
	}
	else
	{
		event_view.scatterOwned(local_cells, cells_);
		event_view.scatterOwned(local_extensives, extensive_);
	}
	finish_phase(12);
	// The elapsed intervals are closed.  Choose the velocities that move the
	// generators of the cells activated here through their coming interval,
	// from the post-SecondHalf recovered primitives and the event-mesh geometry.
	// The same velocities close that interval's fluxes at its end.
	{
		vector<Vector3D> next_point_velocities;
		pm_(tess_, local_cells, context.event_time, next_point_velocities);
        RoundCells3D const* const RoundCellsMotion =
            (typeid(pm_) == typeid(RoundCells3D))
                ? static_cast<RoundCells3D const*>(&pm_)
                : nullptr;
        if(RoundCellsMotion != nullptr && pm_.MovedPoints())
        {
            // Hydrostatic-gated leapfrog midpoint gravity velocity shift:
            // in ballistic gravity-dominated cells (2*P < |g|*R*rho), shifts
            // base Lagrangian drift from v_0 -> v_0 + 0.5*alpha*g*dt_mid so
            // generators track midpoint velocity v^* (2nd-order KDK), while
            // staying identically zero in hydrostatic equilibria (alpha == 0).
            // Runs before RoundCells3D::ApplyFix* so SlowDownAll, no_move_,
            // and box-boundary overshoot guards are always enforced afterward.
            size_t const owned_n = tess_.GetPointNo();
            for(size_t const local : local_context.active_indices)
            {
                if(local >= owned_n || local >= next_point_velocities.size() ||
                   local >= local_context.gravity_half_kick_pending.size() ||
                   local >= local_context.cached_accelerations.size() ||
                   local_context.gravity_half_kick_pending[local] == 0)
                    continue;
                Vector3D const& g = local_context.cached_accelerations[local];
                if(!(std::isfinite(g.x) && std::isfinite(g.y) && std::isfinite(g.z)))
                    continue;
                double const g_mag = fastabs(g);
                double const R = tess_.GetWidth(local);
                double const rho = local_cells[local].density;
                double const P = local_cells[local].pressure;
                if(!(g_mag > 0.0 && R > 0.0 && rho > 0.0 &&
                     std::isfinite(g_mag) && std::isfinite(R) &&
                     std::isfinite(rho) && std::isfinite(P)))
                    continue;
                double const g_scale = g_mag * R;
                if(!(g_scale > 0.0 && std::isfinite(g_scale)))
                    continue;
                double const denom = g_scale * rho;
                if(!(denom > 0.0 && std::isfinite(denom)))
                    continue;
                // Avoid overflow in (2*P)/denom: if P >= 0.5*denom then alpha == 0.
                if(P >= 0.5 * denom)
                    continue;
                double const alpha = P <= 0.0 ? 1.0 : (1.0 - (2.0 * P) / denom);
                if(!(alpha > 0.0))
                    continue;
                double const dt_nom = local_context.nominalCellTimeStep(local);
                if(!(dt_nom > 0.0 && std::isfinite(dt_nom)))
                    continue;
                double dt_mid = dt_nom;
                if(g_mag >= 1.0 || R < std::numeric_limits<double>::max() * g_mag)
                {
                    double const dt_grav_cap = 0.25 * std::sqrt(R / g_mag);
                    if(std::isfinite(dt_grav_cap) && dt_grav_cap > 0.0)
                        dt_mid = std::min(dt_mid, dt_grav_cap);
                }
                next_point_velocities[local] += g * (0.5 * alpha * dt_mid);
            }
        }
        struct ActiveTargetsGuard {
            RoundCells3D const* Motion;
            ~ActiveTargetsGuard() {
                if(Motion != nullptr)
                    Motion->SetIndividualActiveTargets(nullptr);
            }
        } const ActiveTargetsReset{RoundCellsMotion};
        if(RoundCellsMotion != nullptr)
        {
            // Pass each owned event-mesh cell's own interval dt_i into
            // RoundCells3D so centroid-rounding dw is capped BEFORE SlowDownAll
            // and box-boundary overshoot protection runs unconditionally over
            // dt_i AFTER SlowDownAll (never inverting either guard).
            vector<double> cell_dts(event_view.localSize(), event_dt);
            for(size_t local = 0; local < event_view.localSize(); ++local)
            {
                double const cell_dt = local_context.cellTimeStep(local);
                double const nominal_dt = local_context.nominalCellTimeStep(local);
                double candidate = event_dt;
                if(cell_dt > candidate && std::isfinite(cell_dt))
                    candidate = cell_dt;
                if(nominal_dt > candidate && std::isfinite(nominal_dt))
                    candidate = nominal_dt;
                cell_dts[local] = candidate;
            }
            RoundCellsMotion->SetIndividualActiveTargets(&local_context.active_indices);
            if(event_mesh_is_partial)
            {
                vector<Vector3D> all_next_velocities = context.point_velocities;
                RoundCellsMotion->ApplyFixIndividualWithCellTimeSteps(tess_,
                    local_cells, cells_, context.event_time, event_dt, cell_dts,
                    next_point_velocities, all_next_velocities);
            }
            else
                RoundCellsMotion->ApplyFixWithCellTimeSteps(tess_, local_cells,
                    context.event_time, event_dt, cell_dts, next_point_velocities);
        }
        else if(event_mesh_is_partial)
        {
            vector<Vector3D> all_next_velocities = context.point_velocities;
            pm_.ApplyFixIndividual(tess_, local_cells, cells_,
                context.event_time, event_dt, next_point_velocities,
                all_next_velocities);
        }
        else
            pm_.ApplyFix(tess_, local_cells, context.event_time, event_dt,
                next_point_velocities);
		// Only cells whose interval begins at this event replace their cached
		// velocity; passive closure cells keep the velocity of their own interval.
		for(size_t local : local_context.active_indices)
		{
			if(local >= next_point_velocities.size())
				throw std::logic_error(
					"Individual point-velocity update is outside the event mesh");
			context.point_velocities.at(
				local_event_identity ? local : EventLocalToGlobal[local]) =
				next_point_velocities[local];
		}
		if(local_event_identity)
			point_vel.assign(context.point_velocities.begin(), context.point_velocities.end());
		else
			event_view.gatherOwnedInto(context.point_velocities, point_vel);
#ifdef RICH_MPI
		if(direct_full_identity_mesh)
			MPI_exchange_data(tess_, point_vel, true);
		else
#endif
			tess_.SyncPartialBuildDataReadOnly(point_vel, context.point_velocities);
		// Timestep limits are evaluated from these face velocities.
		if(local_context.active_indices.size() < event_view.localSize())
			CalcOwnedActiveFaceVelocities(tess_, point_vel, local_context.active_indices,
				local_context.active_mask, face_vel);
		else
			CalcFaceVelocities(tess_, point_vel, face_vel);
	}
	finish_phase(10);
	// all_points is not used after this point.
	individual_points_.swap(all_points);
	if(phase_trace)
	{
		phase_record[individual_hydro_total_index] = std::accumulate(
			phase_record.begin(),
			phase_record.begin() + individual_hydro_phase_count, 0.0);
		phase_record[individual_hydro_active_index] =
			static_cast<double>(context.active_indices.size());
		phase_record[individual_hydro_canonical_index] =
			static_cast<double>(canonical_count);
		ReportIndividualHydroPhaseTiming(phase_record);
	}
}

namespace
{
	double IndividualGuardFraction(char const* name, double fallback)
	{
		char const* const value = std::getenv(name);
		if(value == nullptr || value[0] == '\0')
			return fallback;
		char* end = nullptr;
		double const parsed = std::strtod(value, &end);
		if(end == value || !(parsed > 0) || !(parsed <= 1) || !std::isfinite(parsed))
			throw std::invalid_argument(std::string(name) +
				" must be a number in (0, 1]");
		return parsed;
	}

	// Fraction of a cell's mass one interval may remove (mass-loss limit).
	double IndividualMassLossFraction()
	{
		static double const value =
			IndividualGuardFraction("RICH_INDIVIDUAL_MASS_LOSS_FRACTION", 0.25);
		return value;
	}

	// Fraction of a cell's thermal energy one interval may remove.  The
	// radiation retries test the thermal energy, and a cell whose own-face
	// fluxes were built from its interval-start state can overdraw thermal
	// content that finer neighbours already removed.
	double IndividualThermalLossFraction()
	{
		static double const value =
			IndividualGuardFraction("RICH_INDIVIDUAL_THERMAL_LOSS_FRACTION", 0.5);
		return value;
	}

	// Relative conserved change that wakes a passive cell.
	double IndividualWakeChangeFraction()
	{
		static double const value =
			IndividualGuardFraction("RICH_INDIVIDUAL_WAKE_CHANGE_FRACTION", 0.25);
		return value;
	}

	// As IndividualGuardFraction, but zero is a legal value meaning "off".
	double IndividualOptionalFraction(char const* name, double fallback)
	{
		char const* const value = std::getenv(name);
		if(value == nullptr || value[0] == '\0')
			return fallback;
		char* end = nullptr;
		double const parsed = std::strtod(value, &end);
		if(end == value || !(parsed >= 0) || !(parsed <= 1) || !std::isfinite(parsed))
			throw std::invalid_argument(std::string(name) +
				" must be a number in [0, 1]");
		return parsed;
	}

	// Fraction of the distance to a neighbouring generator that a cell's own
	// generator may cover relative to that neighbour within one interval;
	// 0 = off.  Honouring the assigned bin does not bound this: a RoundCells
	// kick held for a long interval overshoots the centroid by (G - 1) times
	// the offset, G = chi c dt / R, and the next kicks drive neighbours into
	// each other within one legal interval (cell 50107, 2026-09-22: G ~ 7 in
	// bin 37, then a pair closing at 5.4 in bin 36).  At 0.2 the same restart
	// passed the abort point (early robustness gate, t >= 0.180) with 0.61x the
	// events and 0.94x the step wall of the aborting configuration over the
	// matched window t = 0.141161735..0.174667985 (jobs 10200856 vs 10200855).
	// That evidence limited the full relative speed |w_i - w_j|; since
	// 2026-09-24 only the closing speed limits, with the default 0.25.
	double IndividualMeshDriftFraction()
	{
		static double const value =
			IndividualOptionalFraction("RICH_INDIVIDUAL_MESH_DRIFT_FRACTION", 0.25);
		return value;
	}

	// Rank-0 aggregate per event; one representative cell at detailed level.
	void ReportIndividualConservedGuard(char const* kind,
		unsigned long long local_count, double local_extreme, size_t local_id,
		std::uint64_t event_tick)
	{
		unsigned long long count = local_count;
		int rank = 0;
#ifdef RICH_MPI
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
		MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
			MPI_COMM_WORLD);
#endif
		if(count == 0 || rank != 0)
			return;
		std::cout << "INDIVIDUAL_CONSERVED_GUARD event_tick=" << event_tick
			<< ' ' << kind << '=' << count;
		if(RuntimeLogDetailed() && local_count > 0)
			std::cout << std::setprecision(6) << " rank0_example_cell=" << local_id
				<< " ratio=" << local_extreme;
		std::cout << std::endl;
	}

	// Guard floor (applied unconditionally since 2026-09-25: on the TDE the thermal-loss guard held near-vacuum cells at
	// the central sink's edge at 0.02-0.05 of the global step, and the floor
	// gave 4.4x the individual throughput with a state closer to the global
	// run's (guard-floor A/B/G from snap_full_54; the crash-50107 restart passed
	// with it, the drift guard never below the floor there).  The floor is the
	// smallest hydro/source limit (CFL and source term, not radiation's cap)
	// over the owned cells, each cached from the
	// cell's latest activation or synchronized evaluation: the hydro part of
	// the step a global step would take, except that inactive cells contribute
	// Guard limits below the floor in one event and the deepest one:
	// kind 0 drift, 1 mass loss, 2 thermal loss.
	struct IndividualGuardFloorTally
	{
		unsigned long long below[3] = {0, 0, 0};
		double ratio = std::numeric_limits<double>::infinity();
		unsigned long long id = 0;
		double record[9] = {-1, -1, -1, 0, 0, 0, -1, -1, -1};

		void note(int kind, double guard_limit, double floor, double hydro_limit,
			size_t cell_id, Vector3D const& position, ComputationalCell3D const& cell)
		{
			++below[kind];
			double const deepest = guard_limit / floor;
			if(!(deepest < ratio))
				return;
			ratio = deepest;
			id = static_cast<unsigned long long>(cell_id);
			double const values[9] = {static_cast<double>(kind), guard_limit,
				hydro_limit, position.x, position.y, position.z,
				cell.density, fastabs(cell.velocity), cell.pressure};
			std::copy(values, values + 9, record);
		}
	};

	// Fused guard reporting in suggestIndividualTimeSteps: one 16-ull
	// MPI_Allreduce(SUM), plus wake MAX and floor MINLOC/Bcast only when their
	// global counts are nonzero.
	void ReportIndividualGuardsFused(
		unsigned long long DriftLimited, double DriftTightest, size_t DriftId,
		unsigned long long Overruns, double WorstOverrun, size_t OverrunId,
		IndividualChangeWakeAccounting::Tally const& WakeLocal,
		unsigned long long WakeOutstanding, double WakeLimit,
		unsigned long long MassLimited, double MassTightest, size_t MassId,
		unsigned long long ThermalLimited, double ThermalTightest, size_t ThermalId,
		bool FloorReport, IndividualGuardFloorTally const& FloorTally,
		double GuardFloor, bool FloorApplied,
		unsigned long long FloorCovered, unsigned long long OwnedCount,
		std::uint64_t EventTick)
	{
		unsigned long long Counts[16] = {
			DriftLimited, Overruns,
			WakeLocal.issued, WakeLocal.sampled, WakeLocal.sampled_above,
			WakeLocal.censored, WakeLocal.censored_above,
			WakeLocal.sampled_after_issue_above, WakeOutstanding,
			MassLimited, ThermalLimited,
			FloorReport ? FloorTally.below[0] : 0ULL,
			FloorReport ? FloorTally.below[1] : 0ULL,
			FloorReport ? FloorTally.below[2] : 0ULL,
			FloorReport ? FloorCovered : 0ULL,
			FloorReport ? OwnedCount : 0ULL
		};
		int Rank = 0;
#ifdef RICH_MPI
		MPI_Comm_rank(MPI_COMM_WORLD, &Rank);
		MPI_Allreduce(MPI_IN_PLACE, Counts, 16, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
			MPI_COMM_WORLD);
#endif
		auto const PrintConservedGuard = [&](char const* Kind, unsigned long long GlobalCount,
			unsigned long long LocalCount, double LocalExtreme, size_t LocalId)
		{
			if(GlobalCount == 0 || Rank != 0)
				return;
			std::cout << "INDIVIDUAL_CONSERVED_GUARD event_tick=" << EventTick
				<< ' ' << Kind << '=' << GlobalCount;
			if(RuntimeLogDetailed() && LocalCount > 0)
				std::cout << std::setprecision(6) << " rank0_example_cell=" << LocalId
					<< " ratio=" << LocalExtreme;
			std::cout << std::endl;
		};
		PrintConservedGuard("mesh_drift_limited", Counts[0], DriftLimited, DriftTightest, DriftId);
		PrintConservedGuard("step_overruns", Counts[1], Overruns, WorstOverrun, OverrunId);

		double WakeLargest[4] = {WakeLocal.sampled_largest, WakeLocal.censored_largest,
			WakeLocal.issued_largest, WakeLocal.sampled_after_issue_largest};
		bool const WakeActive = Counts[2] != 0 || Counts[3] != 0 || Counts[5] != 0;
		if(WakeActive)
		{
#ifdef RICH_MPI
			MPI_Allreduce(MPI_IN_PLACE, WakeLargest, 4, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
			if(Rank == 0)
			{
				std::cout << "INDIVIDUAL_CHANGE_WAKE_ACTIVATION event_tick=" << EventTick
					<< " issued=" << Counts[2] << " samples=" << Counts[3]
					<< " above_limit=" << Counts[4] << " censored=" << Counts[5]
					<< " censored_above_limit=" << Counts[6]
					<< " after_issue_above_limit=" << Counts[7]
					<< " outstanding=" << Counts[8]
					<< std::setprecision(6) << " largest_ratio=" << WakeLargest[0]
					<< " censored_largest_ratio=" << WakeLargest[1]
					<< " issued_largest_ratio=" << WakeLargest[2]
					<< " after_issue_largest_ratio=" << WakeLargest[3]
					<< " limit=" << WakeLimit;
				if(RuntimeLogDetailed() && WakeLocal.sampled > 0)
					std::cout << " rank0_example_cell=" << WakeLocal.sampled_largest_id
						<< " rank0_ratio=" << WakeLocal.sampled_largest;
				std::cout << std::endl;
			}
		}

		PrintConservedGuard("mass_limited", Counts[9], MassLimited, MassTightest, MassId);
		PrintConservedGuard("thermal_limited", Counts[10], ThermalLimited, ThermalTightest,
			ThermalId);

		double FloorRatio = FloorTally.ratio;
		if(FloorReport && Counts[11] + Counts[12] + Counts[13] > 0)
		{
			unsigned long long Id = FloorTally.id;
			double Record[9];
			std::copy(FloorTally.record, FloorTally.record + 9, Record);
#ifdef RICH_MPI
			struct
			{
				double value;
				int rank;
			} Deepest = {FloorTally.ratio, Rank};
			MPI_Allreduce(MPI_IN_PLACE, &Deepest, 1, MPI_DOUBLE_INT, MPI_MINLOC,
				MPI_COMM_WORLD);
			MPI_Bcast(Record, 9, MPI_DOUBLE, Deepest.rank, MPI_COMM_WORLD);
			MPI_Bcast(&Id, 1, MPI_UNSIGNED_LONG_LONG, Deepest.rank, MPI_COMM_WORLD);
			FloorRatio = Deepest.value;
#endif
			if(Rank == 0)
			{
				static char const* const Names[3] = {"drift", "mass", "thermal"};
				int const Kind = static_cast<int>(Record[0]);
				std::ostringstream Line;
				Line << std::setprecision(6) << "INDIVIDUAL_GUARD_FLOOR event_tick=" << EventTick
					<< " floor=" << GuardFloor << " applied=" << (FloorApplied ? 1 : 0)
					<< " covered=" << Counts[14] << " owned=" << Counts[15]
					<< " below_drift=" << Counts[11] << " below_mass=" << Counts[12]
					<< " below_thermal=" << Counts[13];
				if(Kind >= 0 && Kind < 3)
					Line << " deepest_ratio=" << FloorRatio
						<< " example_id=" << Id
						<< " example_reason=" << Names[Kind]
						<< " example_guard_limit=" << Record[1]
						<< " example_hydro_limit=" << Record[2]
						<< " example_position=" << Record[3] << ',' << Record[4] << ','
						<< Record[5]
						<< " example_density=" << Record[6]
						<< " example_speed=" << Record[7]
						<< " example_pressure=" << Record[8];
				std::cout << Line.str() << std::endl;
			}
		}
	}
}

void HDSim3D::suggestIndividualTimeSteps(const IndividualStepContext& context,
	vector<double>& time_step_limits) const
{
	ActiveMeshView const view(tess_, context.active_mask.size());
	IndividualStepContext local_context = view.RemapOwnedActiveOnly(context);
	size_t const owned_n = tess_.GetPointNo();
	std::vector<size_t> const& suggest_l2g = view.localToGlobalMapping();
	bool local_suggest_identity = (owned_n == cells_.size() &&
		suggest_l2g.size() == owned_n);
	for(size_t local = 0; local_suggest_identity && local < owned_n; ++local)
		local_suggest_identity = (suggest_l2g[local] == local);
	size_t const suggest_soft_cap = 4 * std::max<size_t>(cells_.size(), 4096);
	thread_local vector<double> local_limits;
	ThreadLocalCapacityCapGuard<vector<double> > const local_limits_cap_guard{
		local_limits, suggest_soft_cap};
	double const anchor_dt = (context.anchor_time_step > 0.0 &&
		std::isfinite(context.anchor_time_step)) ? context.anchor_time_step : 0.0;
	local_limits.assign(owned_n, std::numeric_limits<double>::infinity());
	{
		thread_local vector<ComputationalCell3D> local_cells;
		ThreadLocalCapacityCapGuard<vector<ComputationalCell3D> > const local_cells_cap_guard{
			local_cells, suggest_soft_cap};
		bool const is_exact_cfl = (typeid(tsc_) == typeid(CourantFriedrichsLewy));
		bool const safe_sparse_local_cells = is_exact_cfl &&
			IsKnownSafeIndividualSource(
				static_cast<CourantFriedrichsLewy const&>(tsc_).GetSource());
		if(!safe_sparse_local_cells)
		{
			// Custom TimeStepFunction3D or custom SourceTerm3D may read full
			// primitive fields on passive owned or ghost cells.
			view.gatherOwnedInto(cells_, local_cells);
			tess_.SyncPartialBuildDataReadOnly(local_cells, cells_);
		}
		else
		{
			// Sync only 24 B Vector3D velocities (8.3x smaller MPI payload than
			// ~200 B ComputationalCell3D) for passive owned + MPI ghost neighbors
			// needed by CourantFriedrichsLewy's shear guard, reusing thread-local
			// scratch vectors to avoid per-event mmap/munmap page-fault overhead.
			thread_local vector<Vector3D> local_velocities;
			ThreadLocalCapacityCapGuard<vector<Vector3D> > const local_velocities_cap_guard{
				local_velocities, suggest_soft_cap};
			bool direct_vel_exchange = false;
#ifdef RICH_MPI
			{
				size_t const total_points = tess_.GetTotalPointNumber();
				bool local_direct_vel_ok = local_suggest_identity &&
					!tess_.HasPeriodic() &&
					owned_n == tess_.GetAllPointsNo() &&
					total_points >= owned_n &&
					total_points == tess_.getMeshPoints().size();
				if(local_direct_vel_ok)
				{
					auto const peers = tess_.GetDuplicatedProcs();
					auto const& dup_pts = tess_.GetDuplicatedPoints();
					auto const& dup_all = tess_.GetDuplicatedAllPointIndices();
					auto const& ghost_indices = tess_.GetGhostIndeces();
					if(peers.size() != dup_pts.size() ||
					   peers.size() != dup_all.size() ||
					   peers.size() != ghost_indices.size())
						local_direct_vel_ok = false;
					vector<unsigned char> ghost_covered(
						local_direct_vel_ok ? (total_points - owned_n) : 0, 0);
					for(size_t p = 0; local_direct_vel_ok && p < peers.size(); ++p)
					{
						if(dup_pts[p].size() != dup_all[p].size())
						{
							local_direct_vel_ok = false;
							break;
						}
						for(size_t k = 0; k < dup_pts[p].size(); ++k)
						{
							size_t const idx = dup_pts[p][k];
							if(idx >= owned_n || dup_all[p][k] != idx ||
							   tess_.GetInputIndexForAllPoint(idx) != idx)
							{
								local_direct_vel_ok = false;
								break;
							}
						}
						for(size_t g : ghost_indices[p])
						{
							if(g < owned_n || g >= total_points)
							{
								local_direct_vel_ok = false;
								break;
							}
							ghost_covered[g - owned_n] = 1;
						}
					}
					for(size_t g = owned_n; local_direct_vel_ok && g < total_points; ++g)
						if(ghost_covered[g - owned_n] == 0 && !tess_.IsPointOutsideBox(g))
							local_direct_vel_ok = false;
				}
				int ok_int = local_direct_vel_ok ? 1 : 0;
				MPI_Allreduce(MPI_IN_PLACE, &ok_int, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
				direct_vel_exchange = (ok_int != 0);
			}
#endif
			if(direct_vel_exchange)
			{
#ifdef RICH_MPI
				local_velocities.resize(owned_n);
				for(size_t local = 0; local < owned_n; ++local)
					local_velocities[local] = cells_[local].velocity;
				MPI_exchange_data(tess_, local_velocities, true);
#endif
			}
			else
			{
				thread_local vector<Vector3D> canonical_velocities;
				ThreadLocalCapacityCapGuard<vector<Vector3D> > const canonical_velocities_cap_guard{
					canonical_velocities, suggest_soft_cap};
				canonical_velocities.resize(cells_.size());
				for(size_t global = 0; global < cells_.size(); ++global)
					canonical_velocities[global] = cells_[global].velocity;
				view.gatherOwnedInto(canonical_velocities, local_velocities);
				tess_.SyncPartialBuildDataReadOnly(local_velocities, canonical_velocities);
			}
			local_cells.resize(local_velocities.size());
			if(local_context.active_indices.empty())
			{
				// ConservativeForce3D sizes source_limits by local_cells.size() and
				// writes [0, owned_n); CourantFriedrichsLewy loops 0 times.
			}
			else if(local_context.active_indices.size() == owned_n)
			{
				// All owned cells active: copy full owned cells once and write
				// only ghost velocities (avoids double-writing [0, owned_n)).
				if(local_suggest_identity)
					std::copy_n(cells_.begin(), owned_n, local_cells.begin());
				else
					for(size_t local = 0; local < owned_n; ++local)
						local_cells[local] = cells_.at(suggest_l2g[local]);
				for(size_t idx = owned_n; idx < local_velocities.size(); ++idx)
					local_cells[idx].velocity = local_velocities[idx];
			}
			else if(!tess_.HasPeriodic() &&
			        local_context.active_indices.size() < local_velocities.size() / 16)
			{
				auto const& all_face_neighbors = tess_.GetAllFaceNeighbors();
				bool const use_bulk_faces = all_face_neighbors.size() >= tess_.GetTotalFacesNumber();
				for(size_t const local : local_context.active_indices)
				{
					face_vec const& cell_faces = tess_.GetCellFaces(local);
					for(size_t const face_idx : cell_faces)
					{
						auto const& fn = use_bulk_faces
							? all_face_neighbors[face_idx]
							: tess_.GetFaceNeighbors(face_idx);
						size_t const other = (fn.first == local) ? fn.second : fn.first;
						if(other < local_velocities.size())
							local_cells[other].velocity = local_velocities[other];
					}
				}
				for(size_t const local : local_context.active_indices)
					local_cells[local] = cells_.at(view.localToGlobal(local));
			}
			else
			{
				for(size_t idx = 0; idx < owned_n; ++idx)
					if(!local_context.isActive(idx))
						local_cells[idx].velocity = local_velocities[idx];
				for(size_t idx = owned_n; idx < local_velocities.size(); ++idx)
					local_cells[idx].velocity = local_velocities[idx];
				for(size_t const local : local_context.active_indices)
					local_cells[local] = cells_.at(view.localToGlobal(local));
			}
		}
		tsc_.SuggestIndividualTimeSteps(tess_, local_cells, eos_, face_vel_scratch_,
			context.event_time, local_context, local_limits);
		if(individual_limit_reason_.size() != extensive_.size())
			individual_limit_reason_.assign(extensive_.size(), 0);
		bool has_sub_anchor_hydro = false;
		for(size_t const local : local_context.active_indices)
		{
			size_t const global = local_suggest_identity ? local : view.localToGlobal(local);
			individual_limit_reason_.at(global) = 0;
			if(local_limits.at(local) < time_step_limits.at(global))
			{
				individual_limit_reason_.at(global) = 1;
				if(anchor_dt > 0.0 && local_limits.at(local) < anchor_dt)
					has_sub_anchor_hydro = true;
			}
			time_step_limits.at(global) = std::min(
				time_step_limits.at(global), local_limits.at(local));
		}
		if(has_sub_anchor_hydro)
		{
			if(safe_sparse_local_cells)
			{
				// Distinguish pure wave-speed hydro CFL (reason 1) from source limits
				// (reason 5) via the pure read-only cached source query so anchor
				// hysteresis never relaxes a cell constrained by SourceTerm3D below
				// anchor_dt (even when SourceCFL >= 0.82 or source_limit lies in
				// (hydro_limit, anchor_dt)).
				auto const& cfl_ref = static_cast<CourantFriedrichsLewy const&>(tsc_);
				double const source_cfl = cfl_ref.GetSourceCFL();
				thread_local vector<double> source_check_limits;
				ThreadLocalCapacityCapGuard<vector<double> > const source_check_cap_guard{
					source_check_limits, suggest_soft_cap};
				source_check_limits.assign(local_cells.size(),
					std::numeric_limits<double>::infinity());
				cfl_ref.GetSource().SuggestIndividualTimeSteps(
					tess_, local_cells, local_context, source_check_limits);
				for(size_t const local : local_context.active_indices)
				{
					size_t const global = local_suggest_identity ? local : view.localToGlobal(local);
					if(individual_limit_reason_.at(global) != 1 ||
					   !(local_limits.at(local) < anchor_dt))
						continue;
					double const raw_src = local < source_check_limits.size() ?
						source_check_limits[local] : std::numeric_limits<double>::infinity();
					double src_lim = std::numeric_limits<double>::infinity();
					if(std::isnan(raw_src) || std::isnan(source_cfl))
						src_lim = std::numeric_limits<double>::quiet_NaN();
					else if(std::isfinite(raw_src) && std::isfinite(source_cfl))
					{
						if(raw_src <= 0.0 || source_cfl <= 0.0)
							src_lim = raw_src * source_cfl;
						else if(raw_src < std::numeric_limits<double>::max() / std::max(1.0, source_cfl))
							src_lim = raw_src * source_cfl;
					}
					if(!(src_lim >= anchor_dt))
						individual_limit_reason_.at(global) = 5;
				}
			}
			else
			{
				// Custom TimeStepFunction3D or custom SourceTerm3D: avoid invoking
				// SuggestIndividualTimeSteps twice and never relax unknown limits.
				for(size_t const local : local_context.active_indices)
				{
					size_t const global = local_suggest_identity ? local : view.localToGlobal(local);
					if(individual_limit_reason_.at(global) == 1 &&
					   local_limits.at(local) < anchor_dt)
						individual_limit_reason_.at(global) = 5;
				}
			}
		}
	}
	// Guard floor: the smallest cached hydro/source limit over the owned cells.
	double guard_floor = std::numeric_limits<double>::infinity();
	unsigned long long floor_covered = 0;
	{
		bool const all_canonical_active =
			local_context.active_indices.size() == cells_.size() &&
			view.localSize() == cells_.size();
		if(all_canonical_active)
		{
			// Every canonical cell gets a fresh limit right here: rebuild the
			// indexed mirror directly and skip unordered_map flush/rehash.
			individual_hydro_limit_by_id_.clear();
			IndividualHydroLimitIds_.resize(cells_.size());
			IndividualHydroLimitValues_.resize(cells_.size());
			for(size_t local = 0; local < owned_n; ++local)
			{
				size_t const global = local_suggest_identity ? local : suggest_l2g[local];
				IndividualHydroLimitIds_[global] = cells_[global].ID;
				double const hydro_limit = local_limits[local];
				double const val = (std::isfinite(hydro_limit) && hydro_limit > 0) ? hydro_limit :
					std::numeric_limits<double>::infinity();
				IndividualHydroLimitValues_[global] = val;
				if(std::isfinite(val))
				{
					guard_floor = std::min(guard_floor, val);
					++floor_covered;
				}
			}
			IndividualHydroLimitIndexedValid_ = true;
		}
		else
		{
			bool IdsAligned = IndividualHydroLimitIndexedValid_ &&
				IndividualHydroLimitIds_.size() == cells_.size() &&
				IndividualHydroLimitValues_.size() == cells_.size();
			for(size_t Index = 0; IdsAligned && Index < cells_.size(); ++Index)
				IdsAligned = IndividualHydroLimitIds_[Index] == cells_[Index].ID;
			if(!IdsAligned)
			{
				FlushIndividualHydroLimitCache();
				if(individual_hydro_limit_by_id_.size() > 2 * cells_.size() + 64)
				{
					std::unordered_map<size_t, double> kept;
					kept.reserve(cells_.size());
					for(ComputationalCell3D const& cell : cells_)
					{
						auto const found = individual_hydro_limit_by_id_.find(cell.ID);
						if(found != individual_hydro_limit_by_id_.end())
							kept.insert(*found);
					}
					individual_hydro_limit_by_id_.swap(kept);
				}
				IndividualHydroLimitIds_.resize(cells_.size());
				IndividualHydroLimitValues_.assign(cells_.size(),
					std::numeric_limits<double>::infinity());
				for(size_t Index = 0; Index < cells_.size(); ++Index)
				{
					size_t const CellId = cells_[Index].ID;
					IndividualHydroLimitIds_[Index] = CellId;
					auto const Found = individual_hydro_limit_by_id_.find(CellId);
					if(Found != individual_hydro_limit_by_id_.end())
						IndividualHydroLimitValues_[Index] = Found->second;
				}
				IndividualHydroLimitIndexedValid_ = true;
			}
			for(size_t const local : local_context.active_indices)
			{
				double const hydro_limit = local_limits.at(local);
				IndividualHydroLimitValues_[view.localToGlobal(local)] =
					(std::isfinite(hydro_limit) && hydro_limit > 0) ? hydro_limit :
					std::numeric_limits<double>::infinity();
			}
			for(double const Value : IndividualHydroLimitValues_)
			{
				if(std::isfinite(Value))
				{
					guard_floor = std::min(guard_floor, Value);
					++floor_covered;
				}
			}
		}
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, &guard_floor, 1, MPI_DOUBLE, MPI_MIN,
			MPI_COMM_WORLD);
#endif
	}
	// Kept for drivers that need the global-step reference between events
	// (GetIndividualGlobalStepReference); the same value on every rank.
	individual_global_step_reference_ =
		std::isfinite(guard_floor) && guard_floor > 0 ? guard_floor : 0;
	bool const apply_floor = std::isfinite(guard_floor) && guard_floor > 0;
	// Prevent ITS-only conserved guards (mesh_drift, mass_loss, thermal_loss)
	// on low-density halo cells from dropping into b29 when global hydro
	// guard_floor dips marginally below anchor_time_step (within [0.5*anchor, anchor)).
	// Genuine cell hydro/source CFL limits (< anchor) are already applied in
	// time_step_limits and are never weakened by floor_guard.
	double effective_guard_floor = guard_floor;
	if(apply_floor && context.anchor_time_step > 0.0 &&
	   std::isfinite(context.anchor_time_step) &&
	   guard_floor >= 0.5 * context.anchor_time_step)
		effective_guard_floor = std::max(guard_floor, context.anchor_time_step);
	IndividualGuardFloorTally floor_tally;
	// A guard limit below the floor and binding is counted and raised to the floor.
	auto floor_guard = [&](int kind, double& limit, size_t global)
	{
		if(!apply_floor || !(limit < effective_guard_floor) || !(limit < time_step_limits.at(global)))
			return;
		double hydro_limit = std::numeric_limits<double>::infinity();
		Vector3D position;
		if(view.containsGlobal(global))
		{
			size_t const local = view.globalToLocal(global);
			if(local < local_limits.size())
				hydro_limit = local_limits[local];
			position = tess_.GetMeshPoint(local);
		}
		floor_tally.note(kind, limit, effective_guard_floor, hydro_limit, cells_[global].ID,
			position, cells_[global]);
		limit = effective_guard_floor;
	};
	// The effective guard settings, once per run on rank 0: nothing else in a
	// log shows a guard that never binds.
	static bool guards_reported = false;
	if(!guards_reported)
	{
		guards_reported = true;
		int guards_rank = 0;
#ifdef RICH_MPI
		MPI_Comm_rank(MPI_COMM_WORLD, &guards_rank);
#endif
		if(guards_rank == 0)
			std::cout << "INDIVIDUAL_GUARDS mesh_drift_fraction=" << IndividualMeshDriftFraction()
				<< " mass_loss_fraction=" << IndividualMassLossFraction()
				<< " thermal_loss_fraction=" << IndividualThermalLossFraction()
				<< " wake_change_fraction=" << IndividualWakeChangeFraction() << std::endl;
	}
	// Mesh-deformation limit: a generator may not close more than a fraction
	// of the distance to a neighbouring generator within one interval.  The
	// CFL bounds gas motion across the faces that exist when an interval opens
	// and says nothing about the mesh deforming under its own point velocities.
	// Two neighbours approaching at the closing speed -(w_i - w_j).(x_i - x_j)/d
	// meet on the timescale d/closing, and can be driven through each other
	// within one long interval (the negative-mass abort of cell 50107).  A pair
	// moving apart or sliding past each other cannot cross, so only the
	// closing component limits (user's decision, 2026-09-24).  Tangential
	// sliding still rotates faces and can shrink a neighbour's cell or open a
	// new face within the interval; this guard does not bound that (the
	// mass-loss and conserved-change wake guards act on its consequences).
	double const drift_fraction = IndividualMeshDriftFraction();
	vector<Vector3D> const& local_point_velocities = point_vel_scratch_;
	unsigned long long drift_limited = 0;
	double drift_tightest = std::numeric_limits<double>::infinity();
	size_t drift_id = 0;
	if(drift_fraction > 0)
	{
	auto const& drift_fn = tess_.GetAllFaceNeighbors();
	auto const& drift_pts = tess_.getMeshPoints();
	bool const use_drift_bulk =
		drift_fn.size() >= tess_.GetTotalFacesNumber() &&
		drift_pts.size() >= tess_.GetTotalPointNumber();
	for(size_t const local : local_context.active_indices)
	{
		if(local >= local_point_velocities.size())
			continue;
		Vector3D const& point_velocity = local_point_velocities[local];
		Vector3D const& point = use_drift_bulk ? drift_pts[local] : tess_.GetMeshPoint(local);
		double limit = std::numeric_limits<double>::infinity();
		auto const& faces = tess_.GetCellFaces(local);
		for(size_t const face : faces)
		{
			auto const& neighbors = use_drift_bulk
				? drift_fn[face]
				: tess_.GetFaceNeighbors(face);
			size_t const other = neighbors.first == local ?
				neighbors.second : neighbors.first;
			if(other >= local_point_velocities.size())
				continue;
			if(other >= owned_n && tess_.BoundaryFace(face))
				continue;
			Vector3D const separation = point -
				((use_drift_bulk && other < drift_pts.size()) ? drift_pts[other] : tess_.GetMeshPoint(other));
			double const distance = fastabs(separation);
			if(!(distance > 0))
				continue;
			double const closing = -ScalarProd(
				point_velocity - local_point_velocities[other], separation) / distance;
			if(!(closing > 0))
				continue;
			limit = std::min(limit, drift_fraction * distance / closing);
		}
		// A degenerate pair (two generators almost on top of each other)
		// would otherwise drive the limit to zero and stall the scheduler.
		// Four bins below this cell's own CFL is as far as mesh drift may
		// tighten it; closer than that is the regulariser's problem.
		double const hydro_limit = local_limits.at(local);
		if(std::isfinite(hydro_limit) && hydro_limit > 0)
			limit = std::max(limit, 0.0625 * hydro_limit);
		size_t const global = local_suggest_identity ? local : view.localToGlobal(local);
		floor_guard(0, limit, global);
		if(limit < time_step_limits.at(global))
		{
			double const interval = context.cellTimeStep(global);
			time_step_limits.at(global) = limit;
			individual_limit_reason_.at(global) = 2;
			++drift_limited;
			double const ratio = interval > 0 ? limit / interval :
				std::numeric_limits<double>::infinity();
			if(ratio < drift_tightest)
			{
				drift_tightest = ratio;
				drift_id = cells_[global].ID;
			}
		}
		else if(anchor_dt > 0.0 && std::isfinite(limit) && limit < anchor_dt &&
		        individual_limit_reason_.at(global) == 1)
		{
			individual_limit_reason_.at(global) = 2;
		}
	}
	}
	// Step audit: an interval must never outlast the limit in force when it
	// opened.  A limit that is computed but not honoured buys nothing, and the
	// crashes so far ran intervals several times longer than the state at
	// their own start allowed, so report that ratio directly.  The stored
	// limit is this function's own; limits added after it can only shrink the
	// interval further, so an overrun reported here is a real one.
	if(individual_limit_at_activation_.size() != extensive_.size())
		individual_limit_at_activation_.assign(extensive_.size(),
			std::numeric_limits<double>::infinity());
	unsigned long long overruns = 0;
	double worst_overrun = 0;
	size_t overrun_id = 0;
	for(size_t const global : context.active_indices)
	{
		if(global >= individual_limit_at_activation_.size())
			continue;
		double const opened_with = individual_limit_at_activation_[global];
		double const interval = context.cellTimeStep(global);
		if(!(opened_with > 0) || !std::isfinite(opened_with) || !(interval > 0))
			continue;
		double const ratio = interval / opened_with;
		if(!(ratio > 1.000001))
			continue;
		++overruns;
		if(ratio > worst_overrun)
		{
			worst_overrun = ratio;
			overrun_id = cells_[global].ID;
		}
	}
	// Mass-loss limit: no interval may remove more than a fraction of a cell's
	// mass.  The CFL bounds wave speeds, not the fraction of content a face
	// flux may carry; every negative-mass abort so far lost ~100% of a cell
	// with the CFL satisfied.  The rate is the mass lost over the interval
	// that just closed, from this cell's own faces and its neighbours' faces
	// alike, so it also covers mesh motion relative to the gas.
	double const loss_fraction = IndividualMassLossFraction();
	double const thermal_fraction = IndividualThermalLossFraction();
	unsigned long long limited = 0;
	unsigned long long thermal_limited = 0;
	double tightest_ratio = std::numeric_limits<double>::infinity();
	size_t tightest_id = 0;
	double thermal_tightest = std::numeric_limits<double>::infinity();
	size_t thermal_id = 0;
	// Cell trace, limits half (the geometry half is printed where the point
	// velocities are chosen): per traced active cell, the hydro/source limit,
	// the drift timescale min_j |r_i - r_j| / |w_i - w_j| whatever the drift
	// fraction (the drift limit is the fraction times it, floored at 1/16 of
	// the hydro limit), the mass- and thermal-loss limits before this
	// function resets their accumulators, and the limit this function leaves.
	double const wake_ratio_limit = IndividualChangeWakeRatioLimit();
	if(individual_conserved_change_.size() == extensive_.size())
		for(size_t global : context.active_indices)
		{
			if(global >= individual_conserved_change_.size())
				continue;
			IndividualConservedChange& change = individual_conserved_change_[global];
			individual_change_wake_accounting_.SampleAtActivation(change, cells_[global].ID,
				wake_ratio_limit);
			double const interval = context.cellTimeStep(global);
			double const mass = extensive_[global].mass;
			if(change.mass_loss > 0 && interval > 0 && mass > 0 &&
				std::isfinite(change.mass_loss))
			{
				double limit = loss_fraction * mass * interval / change.mass_loss;
				floor_guard(1, limit, global);
				if(limit < time_step_limits.at(global))
				{
					time_step_limits.at(global) = limit;
					individual_limit_reason_.at(global) = 3;
					++limited;
					double const ratio = limit / interval;
					if(ratio < tightest_ratio)
					{
						tightest_ratio = ratio;
						tightest_id = cells_[global].ID;
					}
				}
				else if(anchor_dt > 0.0 && std::isfinite(limit) && limit < anchor_dt &&
				        individual_limit_reason_.at(global) == 1)
				{
					individual_limit_reason_.at(global) = 3;
				}
			}
			double const thermal = extensive_[global].internal_energy;
			if(change.thermal_loss > 0 && interval > 0 && thermal > 0 &&
				std::isfinite(change.thermal_loss))
			{
				double limit =
					thermal_fraction * thermal * interval / change.thermal_loss;
				floor_guard(2, limit, global);
				if(limit < time_step_limits.at(global))
				{
					time_step_limits.at(global) = limit;
					individual_limit_reason_.at(global) = 4;
					++thermal_limited;
					double const ratio = limit / interval;
					if(ratio < thermal_tightest)
					{
						thermal_tightest = ratio;
						thermal_id = cells_[global].ID;
					}
				}
				else if(anchor_dt > 0.0 && std::isfinite(limit) && limit < anchor_dt &&
				        individual_limit_reason_.at(global) == 1)
				{
					individual_limit_reason_.at(global) = 4;
				}
			}
			change.mass_at_activation = mass;
			change.energy_at_activation = extensive_[global].energy;
			change.mass_loss = 0;
			change.thermal_loss = 0;
			change.mass_abs_change = 0;
			change.energy_abs_change = 0;
		}
	unsigned long long const WakeOutstanding =
		IndividualChangeWakeAccounting::Outstanding(individual_conserved_change_);
	ReportIndividualGuardsFused(
		drift_limited, drift_tightest, drift_id,
		overruns, worst_overrun, overrun_id,
		individual_change_wake_accounting_.GetTally(),
		WakeOutstanding, wake_ratio_limit,
		limited, tightest_ratio, tightest_id,
		thermal_limited, thermal_tightest, thermal_id,
		true, floor_tally, effective_guard_floor, apply_floor,
		floor_covered, static_cast<unsigned long long>(cells_.size()),
		context.event_tick);
	individual_change_wake_accounting_.ClearTally();
	for(size_t const global : context.active_indices)
		if(global < individual_limit_at_activation_.size())
			individual_limit_at_activation_[global] =
				time_step_limits.at(global);
}

bool HDSim3D::CellTimeStepLimitsStale(void) const
{
	if(dynamic_cast<CourantFriedrichsLewy const*>(&tsc_) == nullptr)
		return false;
	return face_vel_build_generation_ != tess_.GetBuildGeneration() ||
		cells_.size() < tess_.GetPointNo() ||
		face_vel_scratch_.size() < tess_.GetTotalFacesNumber();
}

bool HDSim3D::CollectCellTimeStepLimits(vector<double>& limits) const
{
	auto const* cfl = dynamic_cast<CourantFriedrichsLewy const*>(&tsc_);
	if(cfl == nullptr || CellTimeStepLimitsStale())
		return false;
	cfl->CellTimeSteps(tess_, cells_, eos_, face_vel_scratch_, limits, false);
	return true;
}

bool HDSim3D::RefreshIndividualAccelerations(
	vector<Vector3D>& accelerations) const
{
	size_t const N = tess_.GetPointNo();
	int usable = source_.UsesIndividualAccelerationCache() &&
		source_.SupportsIndividualAccelerationRefresh() &&
		cells_.size() == N && extensive_.size() == N ? 1 : 0;
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &usable, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
	accelerations.clear();
	if(usable == 0)
		return false;
	source_.RefreshIndividualAccelerations(tess_, cells_, extensive_,
		getTime(), accelerations);
	return true;
}

bool HDSim3D::SynchronizedTimeStepLimits(
	vector<Vector3D> const& point_velocities, vector<double>& limits,
	vector<Vector3D>& accelerations) const
{
	auto const* cfl = dynamic_cast<CourantFriedrichsLewy const*>(&tsc_);
	size_t const N = tess_.GetPointNo();
	int usable = cfl != nullptr && cells_.size() == N &&
		extensive_.size() == N && point_velocities.size() >= N ? 1 : 0;
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &usable, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
	if(usable == 0)
		return false;
	vector<Vector3D> mesh_velocities(point_velocities.begin(),
		point_velocities.begin() + static_cast<std::ptrdiff_t>(N));
#ifdef RICH_MPI
	// As the global step: ghosts carry their owners' velocities; boundary
	// faces move with zero velocity (CalcFaceVelocities).
	MPI_exchange_data(tess_, mesh_velocities, true);
#endif
	vector<Vector3D> face_velocities;
	CalcFaceVelocities(tess_, mesh_velocities, face_velocities);
	// As CourantFriedrichsLewy::SuggestIndividualTimeSteps: the wave-speed
	// rule and the source term's per-cell limits times the source factor.
	cfl->CellTimeSteps(tess_, cells_, eos_, face_velocities, limits, false);
	vector<double> source_limits(N, std::numeric_limits<double>::infinity());
	accelerations.clear();
	source_.SynchronizedIndividualLimits(tess_, cells_, extensive_, getTime(),
		source_limits, accelerations);
	individual_limit_reason_.assign(N, 0);
	double const source_cfl = cfl->GetSourceCFL();
	for(size_t local = 0; local < N; ++local)
	{
		double const hydro_cfl_only = limits[local];
		double const raw_src = source_limits[local];
		double src_lim = std::numeric_limits<double>::infinity();
		if(std::isnan(raw_src) || std::isnan(source_cfl))
			src_lim = std::numeric_limits<double>::quiet_NaN();
		else if(std::isfinite(raw_src) && std::isfinite(source_cfl))
		{
			if(raw_src <= 0.0 || source_cfl <= 0.0)
				src_lim = raw_src * source_cfl;
			else if(raw_src < std::numeric_limits<double>::max() / std::max(1.0, source_cfl))
				src_lim = raw_src * source_cfl;
		}
		limits[local] = std::min(hydro_cfl_only, src_lim);
		if(std::isfinite(limits[local]) && limits[local] > 0.0)
		{
			// Anchor hysteresis only relaxes cells with limit >= 0.82 * anchor_dt
			// up to anchor_dt <= limit / 0.82. Mark reason 5 whenever src_lim binds
			// or could lie below anchor_dt (src_lim * 0.82 < hydro_cfl_only).
			bool const source_constrains_hysteresis =
				!(std::isfinite(hydro_cfl_only) && hydro_cfl_only > 0.0) ||
				(std::isfinite(src_lim) &&
				 (src_lim <= hydro_cfl_only || src_lim * 0.82 < hydro_cfl_only));
			individual_limit_reason_[local] = source_constrains_hysteresis ? 5 : 1;
		}
	}
	// As suggestIndividualTimeSteps: a generator may close at most a fraction
	// of the distance to a face neighbour, with the same floor of four bins
	// below the cell's own limit.  New neighbours (at rest) change this bound.
	// It also stops at the smallest limit of any cell (the guard floor), here
	// exact since every cell's limit is at hand; these limits also refresh the
	// floor's cache.
	double const drift_fraction = IndividualMeshDriftFraction();
	FlushIndividualHydroLimitCache();
	individual_hydro_limit_by_id_.clear();
	for(size_t local = 0; local < N; ++local)
		if(std::isfinite(limits[local]) && limits[local] > 0)
			individual_hydro_limit_by_id_[cells_[local].ID] = limits[local];
	double guard_floor = std::numeric_limits<double>::infinity();
	unsigned long long sync_below_floor = 0;
	for(size_t local = 0; local < N; ++local)
		if(std::isfinite(limits[local]) && limits[local] > 0)
			guard_floor = std::min(guard_floor, limits[local]);
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &guard_floor, 1, MPI_DOUBLE, MPI_MIN,
		MPI_COMM_WORLD);
#endif
	if(!std::isfinite(guard_floor))
		guard_floor = 0;
	if(drift_fraction > 0)
		for(size_t local = 0; local < N; ++local)
		{
			Vector3D const& point_velocity = mesh_velocities[local];
			Vector3D const& point = tess_.GetMeshPoint(local);
			double limit = std::numeric_limits<double>::infinity();
			for(size_t const face : tess_.GetCellFaces(local))
			{
				if(tess_.BoundaryFace(face))
					continue;
				auto const& neighbors = tess_.GetFaceNeighbors(face);
				size_t const other = neighbors.first == local ?
					neighbors.second : neighbors.first;
				if(other >= mesh_velocities.size())
					continue;
				Vector3D const separation = point - tess_.GetMeshPoint(other);
				double const distance = fastabs(separation);
				if(!(distance > 0))
					continue;
				double const closing = -ScalarProd(
					point_velocity - mesh_velocities[other], separation) / distance;
				if(closing > 0)
					limit = std::min(limit, drift_fraction * distance / closing);
			}
			double const own_limit = limits[local];
			if(std::isfinite(own_limit) && own_limit > 0)
				limit = std::max(limit, 0.0625 * own_limit);
			if(limit < guard_floor && limit < limits[local])
			{
				++sync_below_floor;
				limit = guard_floor;
			}
			if(limit < limits[local])
			{
				limits[local] = limit;
				individual_limit_reason_[local] = 2;
			}
			else if(individual_limit_reason_[local] == 1 &&
			        std::isfinite(limit) && limit * 0.82 < own_limit)
			{
				individual_limit_reason_[local] = 2;
			}
		}
	{
		unsigned long long below = sync_below_floor;
		int rank = 0;
#ifdef RICH_MPI
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
		MPI_Allreduce(MPI_IN_PLACE, &below, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
			MPI_COMM_WORLD);
#endif
		if(rank == 0)
		{
			std::ostringstream line;
			line << std::setprecision(6) << "INDIVIDUAL_GUARD_FLOOR_SYNCHRONIZED floor="
				<< guard_floor << " applied=1"
				<< " below_drift=" << below << " owned_cells_rank0=" << N;
			std::cout << line.str() << std::endl;
		}
	}
	return true;
}

double HDSim3D::IndividualChangeWakeRatioLimit(void) const
{
	return 2 * IndividualWakeChangeFraction();
}

void HDSim3D::DrainIndividualChangeWakeSamples(void) const
{
	individual_change_wake_accounting_.Drain(individual_conserved_change_,
		IndividualChangeWakeRatioLimit());
}

void HDSim3D::suggestIndividualChangeWakes(const IndividualStepContext& context,
	vector<double>& change_ratios) const
{
	// Conserved-change wake: a passive cell whose mass or energy has moved by
	// more than a fraction of its activation value ends its interval at the
	// next event.  Signal-speed wakes cannot see this; a near-vacuum cell fed
	// by dense neighbours can change by an order of magnitude within one
	// interval while every wave-speed criterion is satisfied.  The scheduler
	// sets the deadline (finalizeChangeWakes): it used to be the last event
	// spacing, a difference of two floating-point times that rounded a
	// power-of-two spacing just short and so dropped a bin every event.
	if(individual_conserved_change_.size() != extensive_.size() ||
		change_ratios.size() != extensive_.size())
		return;
	double const change_fraction = IndividualWakeChangeFraction();
	unsigned long long woken = 0;
	double largest_ratio = 0;
	size_t largest_id = 0;
	for(size_t global = 0; global < extensive_.size(); ++global)
	{
		if(context.isActive(global))
			continue;
		double const ratio = IndividualConservedChangeRatio(individual_conserved_change_[global]);
		if(!(ratio > change_fraction))
			continue;
		change_ratios[global] = std::max(change_ratios[global], ratio);
		individual_change_wake_accounting_.Issue(individual_conserved_change_[global]);
		++woken;
		if(ratio > largest_ratio)
		{
			largest_ratio = ratio;
			largest_id = cells_[global].ID;
		}
	}
	ReportIndividualConservedGuard("change_wakes", woken, largest_ratio,
		largest_id, context.event_tick);
}

void HDSim3D::timeAdvanceLagrangian1D(
	const ComputationalCell3D* left_external,
	const ComputationalCell3D* right_external)
{
	MarkIndividualMeshState(this, false);
	last_source_step_timing_ = SourceStepTiming();
	last_mesh_build_timing_ = MeshBuildTiming();
	RefreshSphericalShellGeometry("timeAdvanceLagrangian1D entry");
	MEMORY_PROFILE_SCOPE("hydro timeAdvanceLagrangian1D");
#ifdef RICH_MPI
	this->exchange_chain_.Reset(tess_.GetPointNo());
#endif // RICH_MPI
	const double time = pt_.getTime();
	vector<Vector3D> &point_vel = this->point_vel_scratch_;
	vector<Vector3D> &face_vel = this->face_vel_scratch_;
	face_vel_build_generation_ = kNoFaceVelocityGeneration;
	vector<Conserved3D> &fluxes = this->fluxes_scratch_;
	vector<Conserved3D> &mid_extensives = this->mid_extensives_scratch_;
	std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > &face_values = this->face_values_scratch_;
	point_vel.clear();
	face_vel.clear();
	fluxes.clear();

	std::pair<Vector3D, Vector3D> orig_box = tess_.GetBoxCoordinates();
	Vector3D orig_ll = orig_box.first;
	Vector3D orig_ur = orig_box.second;
	Hllc3D hllc_local;

	std::pair<std::vector<size_t>, std::vector<size_t> > xfaces = FindXBoundaryFaces(tess_);
	std::vector<size_t>& left_faces = xfaces.first;
	std::vector<size_t>& right_faces = xfaces.second;

	// ---- Phase A: predictor at time t ----
	pm_(tess_, cells_, time, point_vel);
#ifdef RICH_MPI
	Vector3D vdummy;
	MPI_exchange_data(tess_, point_vel, true);
#endif

	CalcFaceVelocities(tess_, point_vel, face_vel);
	SetBoundaryFaceVelocities(left_faces, tess_, cells_, eos_, hllc_local, left_external, face_vel);
	SetBoundaryFaceVelocities(right_faces, tess_, cells_, eos_, hllc_local, right_external, face_vel);
	double dt = tsc_(tess_, cells_, eos_, face_vel, time);
	pm_.ApplyFix(tess_, cells_, time, dt, point_vel);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, point_vel, true);
#endif
	CalcFaceVelocities(tess_, point_vel, face_vel);
	SetBoundaryFaceVelocities(left_faces, tess_, cells_, eos_, hllc_local, left_external, face_vel);
	SetBoundaryFaceVelocities(right_faces, tess_, cells_, eos_, hllc_local, right_external, face_vel);
	if (auto* cfl = dynamic_cast<CourantFriedrichsLewy*>(&tsc_))
		cfl->SetPointVelocities(&point_vel);
	else if (auto* cfl1d = dynamic_cast<CFL1D*>(&tsc_))
		cfl1d->SetPointVelocities(&point_vel);
	dt = tsc_(tess_, cells_, eos_, face_vel, time);

	fc_.Calculate(fluxes, tess_, face_vel, cells_, extensive_, eos_, time, dt, face_values);

	double vx_left_A = OverrideBoundaryFluxes(
		left_faces, tess_, cells_, eos_, hllc_local, left_external, fluxes, face_vel);
	double vx_right_A = OverrideBoundaryFluxes(
		right_faces, tess_, cells_, eos_, hllc_local, right_external, fluxes, face_vel);
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &vx_left_A, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &vx_right_A, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

	mid_extensives = extensive_;
	eu_(fluxes, tess_, dt, cells_, mid_extensives, time, face_vel, point_vel, face_values);
	auto t1 = get_time();
	double const first_source_start = StepDiagnosticWallTime();
	source_(tess_, cells_, fluxes, point_vel, time, dt, mid_extensives);
	last_source_step_timing_.first_seconds +=
		StepDiagnosticWallTime() - first_source_start;
	++last_source_step_timing_.calls;
	auto t2 = get_time();
	DisplayTime(t1, t2, "Source time ");

	// if (pt_.getCycle() % 10 == 0 && pm_.MovedPoints())
	// {
		// vector<Vector3D>& mesh = tess_.accessMeshPoints();
		// mesh.resize(tess_.GetPointNo());
		// vector<size_t> order = HilbertOrder3D(mesh);
		// size_t Nlocal = order.size();
		// ApplyPermutation(mesh, order);
		// mid_extensives.resize(Nlocal);
		// ApplyPermutation(mid_extensives, order);
		// extensive_.resize(Nlocal);
		// ApplyPermutation(extensive_, order);
		// cells_.resize(Nlocal);
		// ApplyPermutation(cells_, order);
		// point_vel.resize(Nlocal);
		// ApplyPermutation(point_vel, order);
// #ifdef RICH_MPI
		// tess_.PreparePoints(mesh, order);
// #endif
	// }

	if (pm_.MovedPoints())
		MovePoints(tess_, point_vel, dt);
	Vector3D new_ll = orig_ll;
	Vector3D new_ur = orig_ur;
	new_ll.x += vx_left_A * dt;
	new_ur.x += vx_right_A * dt;
#ifdef RICH_MPI
	{
		MeshBuildTimer mesh_build_timer(last_mesh_build_timing_);
		SetBoxAndRebuild(tess_, new_ll, new_ur, this->tessellation_points_scratch_, this->exchange_chain_);
	}
#else
	{
		MeshBuildTimer mesh_build_timer(last_mesh_build_timing_);
		SetBoxAndRebuild(tess_, new_ll, new_ur, this->tessellation_points_scratch_);
	}
#endif
	t1 = get_time();
	t2 = get_time();

#ifdef RICH_MPI
	MPI_exchange_data(tess_, mid_extensives, false);
	MPI_exchange_data(tess_, extensive_, false);
	MPI_exchange_data(tess_, cells_, false);
	MPI_exchange_data(tess_, point_vel, false);
	MPI_exchange_data(tess_, point_vel, true);
#endif

	cu_(cells_, eos_, tess_, mid_extensives);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif

	// ---- Phase B: corrector at time t + dt ----
	std::pair<std::vector<size_t>, std::vector<size_t> > xfaces_B = FindXBoundaryFaces(tess_);
	std::vector<size_t>& left_faces_B = xfaces_B.first;
	std::vector<size_t>& right_faces_B = xfaces_B.second;

	CalcFaceVelocities(tess_, point_vel, face_vel);
	SetBoundaryFaceVelocities(left_faces_B, tess_, cells_, eos_, hllc_local, left_external, face_vel);
	SetBoundaryFaceVelocities(right_faces_B, tess_, cells_, eos_, hllc_local, right_external, face_vel);
	fc_.Calculate(fluxes, tess_, face_vel, cells_, mid_extensives, eos_, time + dt, dt, face_values);

	double vx_left_B = OverrideBoundaryFluxes(left_faces_B, tess_, cells_, eos_, hllc_local, left_external, fluxes, face_vel);
	double vx_right_B = OverrideBoundaryFluxes(right_faces_B, tess_, cells_, eos_, hllc_local, right_external, fluxes, face_vel);
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &vx_left_B, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	MPI_Allreduce(MPI_IN_PLACE, &vx_right_B, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

	t1 = get_time();
	double const second_source_start = StepDiagnosticWallTime();
	source_(tess_, cells_, fluxes, point_vel, time + dt, dt, mid_extensives);
	last_source_step_timing_.second_seconds +=
		StepDiagnosticWallTime() - second_source_start;
	++last_source_step_timing_.calls;
	t2 = get_time();
	DisplayTime(t1, t2, "Second source time ");
	eu_(fluxes, tess_, dt, cells_, mid_extensives, time + dt, face_vel, point_vel, face_values);
	ExtensiveAvg(extensive_, mid_extensives);

	Vector3D final_ll = orig_ll;
	Vector3D final_ur = orig_ur;
	final_ll.x += 0.5 * (vx_left_A + vx_left_B) * dt;
	final_ur.x += 0.5 * (vx_right_A + vx_right_B) * dt;
#ifdef RICH_MPI
	{
		MeshBuildTimer mesh_build_timer(last_mesh_build_timing_);
		SetBoxAndRebuild(tess_, final_ll, final_ur, this->tessellation_points_scratch_, this->exchange_chain_);
	}
#else
	{
		MeshBuildTimer mesh_build_timer(last_mesh_build_timing_);
		SetBoxAndRebuild(tess_, final_ll, final_ur, this->tessellation_points_scratch_);
	}
#endif

#ifdef RICH_MPI
	MPI_exchange_data(tess_, extensive_, false);
	MPI_exchange_data(tess_, cells_, false);
#endif

	cu_(cells_, eos_, tess_, extensive_);
	StampGlobalCellTimeStep(tess_, cells_, dt);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif
}

void HDSim3D::timeAdvance(void)
{
	MarkIndividualMeshState(this, false);
	RefreshSphericalShellGeometry("timeAdvance entry");
	MEMORY_PROFILE_SCOPE("hydro timeAdvance");
	MEMORY_DEBUG_PRINT("hydro1: start");
#ifdef RICH_MPI
	this->exchange_chain_.Reset(tess_.GetPointNo());
#endif // RICH_MPI
	const double time = pt_.getTime();

	vector<Vector3D> &point_vel = this->point_vel_scratch_;
	vector<Vector3D> &face_vel = this->face_vel_scratch_;
	face_vel_build_generation_ = kNoFaceVelocityGeneration;
	vector<Conserved3D> &fluxes = this->fluxes_scratch_;
	std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > &face_values = this->face_values_scratch_;
	point_vel.clear();
	face_vel.clear();
	fluxes.clear();
	pm_(tess_, cells_, time, point_vel);
#ifdef RICH_MPI
	Vector3D vdummy;
	MPI_exchange_data(tess_, point_vel, true);
#endif
	CalcFaceVelocities(tess_, point_vel, face_vel);
	const double dt = tsc_(tess_, cells_, eos_, face_vel, time);
	pm_.ApplyFix(tess_, cells_, time, dt, point_vel);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, point_vel, true);
#endif
	CalcFaceVelocities(tess_, point_vel, face_vel);
	fc_.Calculate(fluxes, tess_, face_vel, cells_, extensive_, eos_, time, dt, face_values);
	source_(tess_, cells_, fluxes, point_vel, time, dt, extensive_);
	eu_(fluxes, tess_, dt, cells_, extensive_, time, face_vel, point_vel, face_values);
	if(pm_.MovedPoints())
	{
	MovePoints(tess_, point_vel, dt);
	#ifdef RICH_MPI
		UpdateTessellation(tess_, point_vel, dt, this->exchange_chain_, this->tessellation_points_scratch_);
	#else // RICH_MPI
		UpdateTessellation(tess_, point_vel, dt, this->tessellation_points_scratch_);
	#endif // RICH_MPI
	RefreshSphericalShellGeometry("timeAdvance mesh build", true);

	#ifdef RICH_MPI
	// Keep relevant points
	ComputationalCell3D cdummy;
	Conserved3D edummy;
	MPI_exchange_data(tess_, extensive_, false);
	MPI_exchange_data(tess_, cells_, false);
#endif
	}
	cu_(cells_, eos_, tess_, extensive_);
	StampGlobalCellTimeStep(tess_, cells_, dt);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif
	MEMORY_DEBUG_PRINT("hydro1: end");
}


void HDSim3D::timeAdvance3(void)
{
	MarkIndividualMeshState(this, false);
	RefreshSphericalShellGeometry("timeAdvance3 entry");
	MEMORY_PROFILE_SCOPE("hydro timeAdvance3");
	MEMORY_DEBUG_PRINT("hydro3: start");
#ifdef RICH_MPI
	this->exchange_chain_.Reset(tess_.GetPointNo());
#endif // RICH_MPI
	const double time = pt_.getTime();

	vector<Vector3D> &point_vel = this->point_vel_scratch_;
	vector<Vector3D> &face_vel = this->face_vel_scratch_;
	face_vel_build_generation_ = kNoFaceVelocityGeneration;
	vector<Vector3D> &oldpoints = this->oldpoints_scratch_;
	vector<Conserved3D> &fluxes = this->fluxes_scratch_;
	vector<Conserved3D> &mid_extensives = this->mid_extensives_scratch_;
	vector<Conserved3D> &u1 = this->u1_scratch_;
	vector<Conserved3D> &u2 = this->u2_scratch_;
	std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > &face_values = this->face_values_scratch_;
	point_vel.clear();
	face_vel.clear();
	fluxes.clear();
	pm_(tess_, cells_, time, point_vel);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, point_vel, true);
#endif

	CalcFaceVelocities(tess_, point_vel, face_vel);
	double dt = tsc_(tess_, cells_, eos_, face_vel, time);
	pm_.ApplyFix(tess_, cells_, time, dt, point_vel);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, point_vel, true);
#endif
	CalcFaceVelocities(tess_, point_vel, face_vel);
	dt = tsc_(tess_, cells_, eos_, face_vel, time);
	fc_.Calculate(fluxes, tess_, face_vel, cells_, extensive_, eos_, time, 0.5 * dt, face_values);
	mid_extensives = extensive_;
	eu_(fluxes, tess_, 0.5 * dt, cells_, mid_extensives, time, face_vel, point_vel, face_values);
	source_(tess_, cells_, fluxes, point_vel, time, 0.5 * dt, mid_extensives);

	// if (pt_.getCycle() % 10 == 0)
	// {
		// vector<Vector3D>& mesh = tess_.accessMeshPoints();
		// mesh.resize(tess_.GetPointNo());
		// vector<size_t> order = HilbertOrder3D(mesh);
		// size_t Nlocal = order.size();
		// ApplyPermutation(mesh, order);
		// mid_extensives.resize(Nlocal);
		// ApplyPermutation(mid_extensives, order);
		// extensive_.resize(Nlocal);
		// ApplyPermutation(extensive_, order);
		// cells_.resize(Nlocal);
		// ApplyPermutation(cells_, order);
		// point_vel.resize(Nlocal);
		// ApplyPermutation(point_vel, order);
	// }
	oldpoints = tess_.accessMeshPoints();
	oldpoints.resize(tess_.GetPointNo());
	MovePoints(tess_, point_vel, dt * 0.5);
	#ifdef RICH_MPI
		UpdateTessellation(tess_, point_vel, 0.5 * dt, this->exchange_chain_, this->tessellation_points_scratch_);
	#else // RICH_MPI
		UpdateTessellation(tess_, point_vel, 0.5 * dt, this->tessellation_points_scratch_);
	#endif // RICH_MPI
	RefreshSphericalShellGeometry("timeAdvance3 first mesh build", true);
#ifdef RICH_MPI
	// Keep relevant points
	MPI_exchange_data(tess_, mid_extensives, false);
	MPI_exchange_data(tess_, extensive_, false);
	MPI_exchange_data(tess_, cells_, false);
	MPI_exchange_data(tess_, point_vel, false);
	//MPI_exchange_data(tess_, du1, false);
	MPI_exchange_data(tess_, oldpoints, false);
	MPI_exchange_data(tess_, point_vel, true);
#endif
	u1 = mid_extensives;
	cu_(cells_, eos_, tess_, mid_extensives);


#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif

	CalcFaceVelocities(tess_, point_vel, face_vel);
	fc_.Calculate(fluxes, tess_, face_vel, cells_, mid_extensives, eos_, time + 0.5 * dt, 2 * dt, face_values);
	//mid_extensives = extensive_;
	source_(tess_, cells_, fluxes, point_vel, time + 0.5 * dt, 2 * dt,  mid_extensives);
	eu_(fluxes, tess_, 2 * dt, cells_, mid_extensives, time + 0.5 * dt, face_vel, point_vel, face_values);
	mid_extensives = mid_extensives - 3 * (u1 - extensive_);

	#ifdef RICH_MPI
		UpdateTessellation(tess_, point_vel, dt, this->exchange_chain_, this->tessellation_points_scratch_, &oldpoints);
	#else // RICH_MPI
		UpdateTessellation(tess_, point_vel, dt, this->tessellation_points_scratch_, &oldpoints);
	#endif // RICH_MPI
	RefreshSphericalShellGeometry("timeAdvance3 second mesh build", true);
#ifdef RICH_MPI
	// Keep relevant points
	MPI_exchange_data(tess_, mid_extensives, false);
	MPI_exchange_data(tess_, u1, false);
	//MPI_exchange_data(tess_, du2, false);
	MPI_exchange_data(tess_, extensive_, false);
	MPI_exchange_data(tess_, cells_, false);
	MPI_exchange_data(tess_, point_vel, false);
	MPI_exchange_data(tess_, point_vel, true);
#endif
	u2 = mid_extensives;
	cu_(cells_, eos_, tess_, mid_extensives);


#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif
	CalcFaceVelocities(tess_, point_vel, face_vel);
	fc_.Calculate(fluxes, tess_, face_vel, cells_, mid_extensives, eos_, time + dt, dt / 6, face_values);
	source_(tess_, cells_, fluxes, point_vel, time + dt, dt / 6,  mid_extensives);
	eu_(fluxes, tess_, dt / 6, cells_, mid_extensives, time + dt, face_vel, point_vel, face_values);
	extensive_ = mid_extensives - (1.0 / 3.0) * (2 * u2 + extensive_) + u1;
	cu_(cells_, eos_, tess_, extensive_);
	StampGlobalCellTimeStep(tess_, cells_, dt);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif
	MEMORY_DEBUG_PRINT("hydro3: end");
}

void HDSim3D::timeAdvance33(void)
{
	MarkIndividualMeshState(this, false);
	RefreshSphericalShellGeometry("timeAdvance33 entry");
	MEMORY_PROFILE_SCOPE("hydro timeAdvance33");
	MEMORY_DEBUG_PRINT("hydro33: start");
#ifdef RICH_MPI
	this->exchange_chain_.Reset(tess_.GetPointNo());
#endif // RICH_MPI
	const double time = pt_.getTime();

	vector<Vector3D> &point_vel = this->point_vel_scratch_;
	vector<Vector3D> &face_vel = this->face_vel_scratch_;
	face_vel_build_generation_ = kNoFaceVelocityGeneration;
	vector<Vector3D> &oldpoints = this->oldpoints_scratch_;
	vector<Conserved3D> &fluxes = this->fluxes_scratch_;
	vector<Conserved3D> &mid_extensives = this->mid_extensives_scratch_;
	std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > &face_values = this->face_values_scratch_;
	point_vel.clear();
	face_vel.clear();
	fluxes.clear();
	pm_(tess_, cells_, time, point_vel);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, point_vel, true);
#endif

	CalcFaceVelocities(tess_, point_vel, face_vel);
	double dt = tsc_(tess_, cells_, eos_, face_vel, time);
	pm_.ApplyFix(tess_, cells_, time, dt, point_vel);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, point_vel, true);
#endif
	CalcFaceVelocities(tess_, point_vel, face_vel);
	dt = tsc_(tess_, cells_, eos_, face_vel, time);
	fc_.Calculate(fluxes, tess_, face_vel, cells_, extensive_, eos_, time, dt, face_values);
	mid_extensives = extensive_;
	eu_(fluxes, tess_, dt, cells_, mid_extensives, time, face_vel, point_vel, face_values);
	source_(tess_, cells_, fluxes, point_vel, time, dt, mid_extensives);

	// if (pt_.getCycle() % 10 == 0)
	// {
		// vector<Vector3D>& mesh = tess_.accessMeshPoints();
		// mesh.resize(tess_.GetPointNo());
		// vector<size_t> order = HilbertOrder3D(mesh);
		// size_t Nlocal = order.size();
		// ApplyPermutation(mesh, order);
		// mid_extensives.resize(Nlocal);
		// ApplyPermutation(mid_extensives, order);
		// extensive_.resize(Nlocal);
		// ApplyPermutation(extensive_, order);
		// cells_.resize(Nlocal);
		// ApplyPermutation(cells_, order);
		// point_vel.resize(Nlocal);
		// ApplyPermutation(point_vel, order);
	// }
	oldpoints = tess_.accessMeshPoints();
	oldpoints.resize(tess_.GetPointNo());
	MovePoints(tess_, point_vel, dt);
	#ifdef RICH_MPI
		UpdateTessellation(tess_, point_vel, dt, this->exchange_chain_, this->tessellation_points_scratch_);
	#else // RICH_MPI
		UpdateTessellation(tess_, point_vel, dt, this->tessellation_points_scratch_);
	#endif // RICH_MPI
	RefreshSphericalShellGeometry("timeAdvance33 first mesh build", true);
#ifdef RICH_MPI
	// Keep relevant points
	MPI_exchange_data(tess_, mid_extensives, false);
	MPI_exchange_data(tess_, extensive_, false);
	MPI_exchange_data(tess_, cells_, false);
	MPI_exchange_data(tess_, point_vel, false);
	MPI_exchange_data(tess_, oldpoints, false);
	MPI_exchange_data(tess_, point_vel, true);
#endif
	cu_(cells_, eos_, tess_, mid_extensives);


#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif

	CalcFaceVelocities(tess_, point_vel, face_vel);
	fc_.Calculate(fluxes, tess_, face_vel, cells_, mid_extensives, eos_, time + dt, dt, face_values);
	//mid_extensives = extensive_;
	source_(tess_, cells_, fluxes, point_vel, time + dt, dt, mid_extensives);
	eu_(fluxes, tess_, dt, cells_, mid_extensives, time + dt, face_vel, point_vel, face_values);
	mid_extensives = 0.25 * mid_extensives + 0.75 * extensive_;

	#ifdef RICH_MPI
		UpdateTessellation(tess_, point_vel, dt / 2, this->exchange_chain_, this->tessellation_points_scratch_, &oldpoints);
	#else // RICH_MPI
		UpdateTessellation(tess_, point_vel, dt / 2, this->tessellation_points_scratch_, &oldpoints);
	#endif // RICH_MPI
	RefreshSphericalShellGeometry("timeAdvance33 second mesh build", true);
#ifdef RICH_MPI
	// Keep relevant points
	MPI_exchange_data(tess_, mid_extensives, false);
	MPI_exchange_data(tess_, extensive_, false);
	MPI_exchange_data(tess_, oldpoints, false);
	MPI_exchange_data(tess_, cells_, false);
	MPI_exchange_data(tess_, point_vel, false);
	MPI_exchange_data(tess_, point_vel, true);
#endif
	cu_(cells_, eos_, tess_, mid_extensives);


#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif
	CalcFaceVelocities(tess_, point_vel, face_vel);
	fc_.Calculate(fluxes, tess_, face_vel, cells_, mid_extensives, eos_, time + 0.5 * dt, dt, face_values);
	source_(tess_, cells_, fluxes, point_vel, time + 0.5 * dt, dt, mid_extensives);
	eu_(fluxes, tess_, dt, cells_, mid_extensives, time + 0.5 * dt, face_vel, point_vel, face_values);
	extensive_ = 0.33333333333333333333333 * (2 * mid_extensives + extensive_);

	#ifdef RICH_MPI
		UpdateTessellation(tess_, point_vel, dt, this->exchange_chain_, this->tessellation_points_scratch_, &oldpoints);
	#else // RICH_MPI
		UpdateTessellation(tess_, point_vel, dt, this->tessellation_points_scratch_, &oldpoints);
	#endif // RICH_MPI
	RefreshSphericalShellGeometry("timeAdvance33 third mesh build", true);

#ifdef RICH_MPI
	// Keep relevant points
	MPI_exchange_data(tess_, extensive_, false);
	MPI_exchange_data(tess_, cells_, false);
#endif

	cu_(cells_, eos_, tess_, extensive_);
	StampGlobalCellTimeStep(tess_, cells_, dt);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif
	MEMORY_DEBUG_PRINT("hydro33: end");
}

void HDSim3D::timeAdvance32(void)
{
	MarkIndividualMeshState(this, false);
	RefreshSphericalShellGeometry("timeAdvance32 entry");
	MEMORY_PROFILE_SCOPE("hydro timeAdvance32");
	MEMORY_DEBUG_PRINT("hydro32: start");
#ifdef RICH_MPI
	this->exchange_chain_.Reset(tess_.GetPointNo());
#endif // RICH_MPI
	const double time = pt_.getTime();

	vector<Vector3D> &point_vel = this->point_vel_scratch_;
	vector<Vector3D> &face_vel = this->face_vel_scratch_;
	face_vel_build_generation_ = kNoFaceVelocityGeneration;
	vector<Conserved3D> &fluxes = this->fluxes_scratch_;
	vector<Conserved3D> &mid_extensives = this->mid_extensives_scratch_;
	vector<Conserved3D> &u1 = this->u1_scratch_;
	std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > &face_values = this->face_values_scratch_;
	point_vel.clear();
	face_vel.clear();
	fluxes.clear();
	pm_(tess_, cells_, time, point_vel);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, point_vel, true);
#endif

	CalcFaceVelocities(tess_, point_vel, face_vel);
	double dt = tsc_(tess_, cells_, eos_, face_vel, time);
	pm_.ApplyFix(tess_, cells_, time, dt, point_vel);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, point_vel, true);
#endif
	CalcFaceVelocities(tess_, point_vel, face_vel);
	dt = tsc_(tess_, cells_, eos_, face_vel, time);
	fc_.Calculate(fluxes, tess_, face_vel, cells_, extensive_, eos_, time, 0.5 * dt, face_values);
	mid_extensives = extensive_;
	eu_(fluxes, tess_, dt, cells_, mid_extensives, time, face_vel, point_vel, face_values);
	source_(tess_, cells_, fluxes, point_vel, time, dt, mid_extensives);

	// if (pt_.getCycle() % 10 == 0)
	// {
		// vector<Vector3D>& mesh = tess_.accessMeshPoints();
		// mesh.resize(tess_.GetPointNo());
		// vector<size_t> order = HilbertOrder3D(mesh);
		// size_t Nlocal = order.size();
		// ApplyPermutation(mesh, order);
		// mid_extensives.resize(Nlocal);
		// ApplyPermutation(mid_extensives, order);
		// extensive_.resize(Nlocal);
		// ApplyPermutation(extensive_, order);
		// cells_.resize(Nlocal);
		// ApplyPermutation(cells_, order);
		// point_vel.resize(Nlocal);
		// ApplyPermutation(point_vel, order);
	// }
	MovePoints(tess_, point_vel, dt);

	#ifdef RICH_MPI
		UpdateTessellation(tess_, point_vel, dt, this->exchange_chain_, this->tessellation_points_scratch_);
	#else // RICH_MPI
		UpdateTessellation(tess_, point_vel, dt, this->tessellation_points_scratch_);
	#endif // RICH_MPI
	RefreshSphericalShellGeometry("timeAdvance32 mesh build", true);

	#ifdef RICH_MPI
	// Keep relevant points
	MPI_exchange_data(tess_, mid_extensives, false);
	MPI_exchange_data(tess_, extensive_, false);
	MPI_exchange_data(tess_, cells_, false);
	MPI_exchange_data(tess_, point_vel, false);
	MPI_exchange_data(tess_, point_vel, true);
#endif
	u1 = mid_extensives;
	cu_(cells_, eos_, tess_, mid_extensives);

#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif

	CalcFaceVelocities(tess_, point_vel, face_vel);
	fc_.Calculate(fluxes, tess_, face_vel, cells_, mid_extensives, eos_, time + dt, dt, face_values);
	source_(tess_, cells_, fluxes, point_vel, time + dt, dt, mid_extensives);
	eu_(fluxes, tess_, dt, cells_, mid_extensives, time + dt, face_vel, point_vel, face_values);
	mid_extensives = 0.5 * (mid_extensives + extensive_);
	cu_(cells_, eos_, tess_, mid_extensives);

#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif
	CalcFaceVelocities(tess_, point_vel, face_vel);
	fc_.Calculate(fluxes, tess_, face_vel, cells_, mid_extensives, eos_, time + dt, dt, face_values);
	source_(tess_, cells_, fluxes, point_vel, time + dt, dt, mid_extensives);
	eu_(fluxes, tess_, dt, cells_, mid_extensives, time + dt, face_vel, point_vel, face_values);
	//extensive_ = 0.333333333333333333*(extensive_ + u1 + mid_extensives);
	extensive_ = 0.333333333333333333 * (extensive_ + u1 + mid_extensives);
	cu_(cells_, eos_, tess_, extensive_);
	StampGlobalCellTimeStep(tess_, cells_, dt);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif
	MEMORY_DEBUG_PRINT("hydro32: end");
}

void HDSim3D::timeAdvance4(void)
{
	MarkIndividualMeshState(this, false);
	RefreshSphericalShellGeometry("timeAdvance4 entry");
	MEMORY_PROFILE_SCOPE("hydro timeAdvance4");
	MEMORY_DEBUG_PRINT("hydro4: start");
#ifdef RICH_MPI
	this->exchange_chain_.Reset(tess_.GetPointNo());
#endif // RICH_MPI
	const double time = pt_.getTime();

	vector<Vector3D> &point_vel = this->point_vel_scratch_;
	vector<Vector3D> &face_vel = this->face_vel_scratch_;
	face_vel_build_generation_ = kNoFaceVelocityGeneration;
	vector<Vector3D> &oldpoints = this->oldpoints_scratch_;
	vector<Conserved3D> &fluxes = this->fluxes_scratch_;
	vector<Conserved3D> &mid_extensives = this->mid_extensives_scratch_;
	vector<Conserved3D> &du1 = this->u1_scratch_;
	vector<Conserved3D> &du2 = this->u2_scratch_;
	vector<Conserved3D> &du3 = this->u3_scratch_;
	std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > &face_values = this->face_values_scratch_;
	point_vel.clear();
	face_vel.clear();
	fluxes.clear();
	pm_(tess_, cells_, time, point_vel);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, point_vel, true);
#endif

	CalcFaceVelocities(tess_, point_vel, face_vel);
	double dt = tsc_(tess_, cells_, eos_, face_vel, time);
	pm_.ApplyFix(tess_, cells_, time, dt, point_vel);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, point_vel, true);
#endif
	CalcFaceVelocities(tess_, point_vel, face_vel);
	dt = tsc_(tess_, cells_, eos_, face_vel, time);
	fc_.Calculate(fluxes, tess_, face_vel, cells_, extensive_, eos_, time, 0.5 * dt, face_values);
	mid_extensives = extensive_;
	eu_(fluxes, tess_, 0.5 * dt, cells_, mid_extensives, time, face_vel, point_vel, face_values);
	source_(tess_, cells_, fluxes, point_vel, time, 0.5 * dt, mid_extensives);

	// if (pt_.getCycle() % 10 == 0)
	// {
		// vector<Vector3D>& mesh = tess_.accessMeshPoints();
		// mesh.resize(tess_.GetPointNo());
		// vector<size_t> order = HilbertOrder3D(mesh);
		// size_t Nlocal = order.size();
		// ApplyPermutation(mesh, order);
		// mid_extensives.resize(Nlocal);
		// ApplyPermutation(mid_extensives, order);
		// extensive_.resize(Nlocal);
		// ApplyPermutation(extensive_, order);
		// cells_.resize(Nlocal);
		// ApplyPermutation(cells_, order);
		// point_vel.resize(Nlocal);
		// ApplyPermutation(point_vel, order);
	// }
	oldpoints = tess_.accessMeshPoints();
	oldpoints.resize(tess_.GetPointNo());
	MovePoints(tess_, point_vel, dt * 0.5);
	#ifdef RICH_MPI
		UpdateTessellation(tess_, point_vel, 0.5 * dt, this->exchange_chain_, this->tessellation_points_scratch_);
	#else // RICH_MPI
		UpdateTessellation(tess_, point_vel, 0.5 * dt, this->tessellation_points_scratch_);
	#endif // RICH_MPI
	RefreshSphericalShellGeometry("timeAdvance4 first mesh build", true);

#ifdef RICH_MPI
	// Keep relevant points
	MPI_exchange_data(tess_, mid_extensives, false);
	MPI_exchange_data(tess_, extensive_, false);
	MPI_exchange_data(tess_, cells_, false);
	MPI_exchange_data(tess_, point_vel, false);
	//MPI_exchange_data(tess_, du1, false);
	MPI_exchange_data(tess_, oldpoints, false);
	MPI_exchange_data(tess_, point_vel, true);
#endif
	cu_(cells_, eos_, tess_, mid_extensives);
	du1 = mid_extensives - extensive_;

#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif

	CalcFaceVelocities(tess_, point_vel, face_vel);
	fc_.Calculate(fluxes, tess_, face_vel, cells_, mid_extensives, eos_, time + 0.5 * dt, 0.5 * dt, face_values);
	//mid_extensives = extensive_;
	source_(tess_, cells_, fluxes, point_vel, time + 0.5 * dt, 0.5 * dt, mid_extensives);
	mid_extensives = mid_extensives - du1;
	eu_(fluxes, tess_, 0.5 * dt, cells_, mid_extensives, time + 0.5 * dt, face_vel, point_vel, face_values);
	cu_(cells_, eos_, tess_, mid_extensives);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif
	du2 = mid_extensives - extensive_;

	fc_.Calculate(fluxes, tess_, face_vel, cells_, mid_extensives, eos_, time + 0.5 * dt, dt, face_values);
	source_(tess_, cells_, fluxes, point_vel, time + 0.5 * dt, dt, mid_extensives);
	mid_extensives = mid_extensives - du2;
	eu_(fluxes, tess_, dt, cells_, mid_extensives, time + 0.5 * dt, face_vel, point_vel, face_values);

	#ifdef RICH_MPI
		UpdateTessellation(tess_, point_vel, dt, this->exchange_chain_, this->tessellation_points_scratch_, &oldpoints);
	#else // RICH_MPI
		UpdateTessellation(tess_, point_vel, dt, this->tessellation_points_scratch_, &oldpoints);
	#endif // RICH_MPI
	RefreshSphericalShellGeometry("timeAdvance4 second mesh build", true);

#ifdef RICH_MPI
	// Keep relevant points
	MPI_exchange_data(tess_, mid_extensives, false);
	MPI_exchange_data(tess_, du1, false);
	MPI_exchange_data(tess_, du2, false);
	//MPI_exchange_data(tess_, du3, false);
	MPI_exchange_data(tess_, extensive_, false);
	MPI_exchange_data(tess_, cells_, false);
	MPI_exchange_data(tess_, point_vel, false);
	MPI_exchange_data(tess_, point_vel, true);
#endif
	cu_(cells_, eos_, tess_, mid_extensives);
	du3 = mid_extensives - extensive_;

#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif
	CalcFaceVelocities(tess_, point_vel, face_vel);
	fc_.Calculate(fluxes, tess_, face_vel, cells_, mid_extensives, eos_, time + dt, dt / 6, face_values);
	source_(tess_, cells_, fluxes, point_vel, time + dt, dt / 6,  mid_extensives);
	mid_extensives = mid_extensives - du3;
	eu_(fluxes, tess_, dt / 6, cells_, mid_extensives, time + dt, face_vel, point_vel, face_values);
	extensive_ = mid_extensives + (1.0 / 6.0) * (2 * du1 + 4 * du2 + 2 * du3);
	cu_(cells_, eos_, tess_, extensive_);
	StampGlobalCellTimeStep(tess_, cells_, dt);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif
	MEMORY_DEBUG_PRINT("hydro4: end");
}

const Tessellation3D& HDSim3D::getTessellation(void) const
{
	return tess_;
}

const vector<ComputationalCell3D>& HDSim3D::getCells(void) const
{
	return cells_;
}

double HDSim3D::getTime(void) const
{
	return pt_.getTime();
}

size_t HDSim3D::getCycle(void) const
{
	return static_cast<size_t>(pt_.getCycle());
}
