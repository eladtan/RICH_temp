#include "hdsim_3d.hpp"
#include "newtonian/three_dimensional/simulation/RuntimeLog.hpp"
#include "CourantFriedrichsLewy.hpp"
#include "CFL1D.hpp"
#include "misc/memory_debug.hpp"
#include "misc/memory_profile.hpp"
#include "misc/mpi_wait_profiler.hpp"
#ifdef RICH_MPI
#include <MeshDecomposer3D/load_balancing/HilbertLoadBalancer.hpp>
#endif
#include "3D/tessellation/voronoi/exception/MadVoroException.hpp"
#include "3D/tessellation/voronoi/range/ClosestRanksMode.hpp"
#include "3D/tessellation/Voronoi3D.hpp"
#include "newtonian/three_dimensional/simulation/ActiveMeshView.hpp"
#include "newtonian/three_dimensional/default_extensive_updater.hpp"
#include "newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "newtonian/three_dimensional/RoundCells3D.hpp"
#include "spherical_symmetry/SphericalShellProjector3D.hpp"
#include <algorithm>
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
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>


namespace
{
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

	// Runtime request for full-versus-partial geometry parity.  The scheduler
	// option `verify_partial_build` is fixed at setup and restored from a
	// checkpoint, so a restart probe cannot switch it on; this honours the
	// documented environment switch at the point of use instead.
	bool VerifyPartialBuildRequested()
	{
		static StrictBooleanEnvironment const parsed =
			ReadStrictBooleanEnvironment("RICH_VERIFY_PARTIAL_BUILD");
		if(!parsed.valid)
			throw std::invalid_argument(
				"RICH_VERIFY_PARTIAL_BUILD must be a strict boolean");
		return parsed.value;
	}

	// RICH_INDIVIDUAL_REEXPAND_VERIFY (debug, strict boolean): after a closure
	// that kept its mesh through re-expansion, rebuild the same targets, as the
	// path without re-expansion would, compare the two meshes before physics
	// runs, and continue on the rebuilt one.
	bool ReexpandVerifyRequested()
	{
		// First read at a collective point (a closure every rank agreed was
		// closed after re-expansion), and it selects collectives, so it must agree.
		static bool const value = []()
		{
			StrictBooleanEnvironment const parsed =
				ReadStrictBooleanEnvironment("RICH_INDIVIDUAL_REEXPAND_VERIFY");
			int code[2] = {parsed.valid ? (parsed.value ? 1 : 0) : -1, 0};
			code[1] = -code[0];
#ifdef RICH_MPI
			MPI_Allreduce(MPI_IN_PLACE, code, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
			if(code[0] < 0 || code[0] != -code[1])
				throw std::invalid_argument(
					"RICH_INDIVIDUAL_REEXPAND_VERIFY must be one strict boolean on every rank");
			return code[0] == 1;
		}();
		return value;
	}

	// Default-on switch: unset or a true spelling enables, a false spelling
	// disables, anything else is rejected.
	bool ReadDefaultOnBooleanEnvironment(char const* name)
	{
		char const* const value = std::getenv(name);
		if(value == nullptr || value[0] == '\0')
			return true;
		StrictBooleanEnvironment const parsed =
			ReadStrictBooleanEnvironment(name);
		if(!parsed.valid)
			throw std::invalid_argument(
				std::string(name) + " must be a strict boolean");
		return parsed.value;
	}

	enum class IndividualEventMeshReuseMode
	{
		Off = 0,
		Selected = 1,
		Shadow = 2,
		Conflict = 3,
		Invalid = 4
	};

	char const* IndividualEventMeshReuseModeName(
		IndividualEventMeshReuseMode mode)
	{
		switch(mode)
		{
		case IndividualEventMeshReuseMode::Off:
			return "off";
		case IndividualEventMeshReuseMode::Selected:
			return "selected";
		case IndividualEventMeshReuseMode::Shadow:
			return "shadow";
		case IndividualEventMeshReuseMode::Conflict:
			return "conflict";
		case IndividualEventMeshReuseMode::Invalid:
			return "invalid";
		}
		return "invalid";
	}

	struct IndividualEventMeshReuseValidationState
	{
		size_t epoch = 0;
		size_t cached_epoch = std::numeric_limits<size_t>::max();
		vector<size_t> canonical_ids;
		size_t attempts = 0;
		size_t selected_hits = 0;
		size_t shadow_checks = 0;
		size_t failed_closed = 0;
	};

	std::unordered_map<HDSim3D const*, IndividualEventMeshReuseValidationState>&
	IndividualEventMeshReuseValidationStates()
	{
		static std::unordered_map<HDSim3D const*,
			IndividualEventMeshReuseValidationState> states;
		return states;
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

	// Per rank: the wall seconds of each phase, their total, the active and
	// canonical cell counts, the seconds spent inside MPI calls in each phase
	// (mpi_wait_profiler), and whether that profiler is on.
	constexpr size_t individual_hydro_phase_count = 13;
	constexpr size_t individual_hydro_total_index = individual_hydro_phase_count;
	constexpr size_t individual_hydro_active_index = individual_hydro_phase_count + 1;
	constexpr size_t individual_hydro_canonical_index = individual_hydro_phase_count + 2;
	constexpr size_t individual_hydro_mpi_index = individual_hydro_phase_count + 3;
	constexpr size_t individual_hydro_profiled_index =
		individual_hydro_mpi_index + individual_hydro_phase_count;
	constexpr size_t individual_hydro_record_count = individual_hydro_profiled_index + 1;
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
			<< " total_max=" << statistic(individual_hydro_total_index, 1.0);
		// Busy time (wall minus MPI) per phase, when every rank profiled MPI.
		bool profiled = true;
		for(int source_rank = 0; source_rank < rank_count; ++source_rank)
			profiled = profiled && gathered[static_cast<size_t>(source_rank) *
				individual_hydro_record_count + individual_hydro_profiled_index] != 0;
		if(profiled)
			for(size_t phase = 0; phase < individual_hydro_phase_count; ++phase)
			{
				double busy_sum = 0;
				double busy_max = 0;
				double mpi_min = std::numeric_limits<double>::infinity();
				for(int source_rank = 0; source_rank < rank_count; ++source_rank)
				{
					size_t const offset = static_cast<size_t>(source_rank) *
						individual_hydro_record_count;
					double const mpi = gathered[offset + individual_hydro_mpi_index + phase];
					double const busy = gathered[offset + phase] - mpi;
					busy_sum += busy;
					busy_max = std::max(busy_max, busy);
					mpi_min = std::min(mpi_min, mpi);
				}
				std::cout << " " << names[phase] << "_busy_mean=" << busy_sum / rank_count
					<< " " << names[phase] << "_busy_max=" << busy_max
					<< " " << names[phase] << "_mpi_min=" << mpi_min;
			}
		std::cout << std::endl;
    }

    // RICH_D2_TIMERS: one rank's record of an individual event's hydro passes.  The first HydroD2TimerCount entries
    // are wall seconds, the rest counts.
    enum HydroD2Field : size_t
    {
        HydroD2Recover = 0, HydroD2FinalUpdate, HydroD2FluxSlopes, HydroD2PointMotion, HydroD2ApplyFix,
        HydroD2Extensive, HydroD2Snapshot, HydroD2Accounting, HydroD2Validation, HydroD2Targets, HydroD2Active,
        HydroD2Canonical, HydroD2Forwarded, HydroD2FixKicked, HydroD2FixSlowed, HydroD2FixSent, HydroD2FieldCount
    };
    constexpr size_t HydroD2TimerCount = HydroD2Targets;
    using HydroD2Record = std::array<double, HydroD2FieldCount>;

    // Rank 0 prints one RICH_D2_HYDRO line: per timer the slowest rank's seconds, the rank mean and the slowest rank;
    // cell_update is recover + final_update and point_motion_total is point_motion + apply_fix, per rank.  Targets
    // are the owned cells of the event mesh, active the cells whose interval closes.  One MPI_Gather.
    void ReportHydroD2(HydroD2Record const& LocalRecord, std::uint64_t EventTick, int LogForwardMode)
    {
        static std::array<char const*, HydroD2TimerCount> const Names = {{"recover", "final_update", "flux_slopes",
            "point_motion", "apply_fix", "extensive_update", "snapshot", "accounting", "validation"}};
        int Rank = 0;
        int RankCount = 1;
#ifdef RICH_MPI
        MPI_Comm_rank(MPI_COMM_WORLD, &Rank);
        MPI_Comm_size(MPI_COMM_WORLD, &RankCount);
#endif
        std::vector<double> Gathered;
        if(Rank == 0)
            Gathered.resize(static_cast<size_t>(RankCount) * HydroD2FieldCount);
#ifdef RICH_MPI
        MPI_Gather(LocalRecord.data(), static_cast<int>(HydroD2FieldCount), MPI_DOUBLE, Rank == 0 ? Gathered.data() :
            nullptr, static_cast<int>(HydroD2FieldCount), MPI_DOUBLE, 0, MPI_COMM_WORLD);
#else
        Gathered.assign(LocalRecord.begin(), LocalRecord.end());
#endif
        if(Rank != 0)
            return;
        auto const Field = [&Gathered](int SourceRank, size_t Index)
        {
            return Gathered[static_cast<size_t>(SourceRank) * HydroD2FieldCount + Index];
        };
        std::ostringstream Line;
        Line << std::setprecision(6) << "RICH_D2_HYDRO event_tick=" << EventTick << " ranks=" << RankCount
            << " log_forward=" << LogForwardMode;
        auto const Timer = [&](char const* Name, size_t First, size_t Second)
        {
            double Maximum = -1;
            double Sum = 0;
            int Argmax = 0;
            for(int SourceRank = 0; SourceRank < RankCount; ++SourceRank)
            {
                double const Value = Field(SourceRank, First) + (Second < HydroD2TimerCount ? Field(SourceRank,
                    Second) : 0.0);
                Sum += Value;
                if(Value > Maximum)
                {
                    Maximum = Value;
                    Argmax = SourceRank;
                }
            }
            Line << ' ' << Name << "_max=" << Maximum << ' ' << Name << "_mean=" << Sum / RankCount << ' ' << Name
                << "_argmax=" << Argmax << ' ' << Name << "_argmax_targets="
                << static_cast<unsigned long long>(Field(Argmax, HydroD2Targets));
        };
        Timer("cell_update", HydroD2Recover, HydroD2FinalUpdate);
        Timer("point_motion_total", HydroD2PointMotion, HydroD2ApplyFix);
        for(size_t Index = 0; Index < HydroD2TimerCount; ++Index)
            Timer(Names[Index], Index, HydroD2TimerCount);
        unsigned long long TargetSum = 0;
        unsigned long long ActiveSum = 0;
        unsigned long long CanonicalSum = 0;
        unsigned long long ZeroActiveTargets = 0;
        unsigned long long ForwardedRanks = 0;
        unsigned long long TargetMax = 0;
        int TargetArgmax = 0;
        double RatioMax = 0;
        int RatioArgmax = -1;
        for(int SourceRank = 0; SourceRank < RankCount; ++SourceRank)
        {
            auto const Targets = static_cast<unsigned long long>(Field(SourceRank, HydroD2Targets));
            auto const Active = static_cast<unsigned long long>(Field(SourceRank, HydroD2Active));
            TargetSum += Targets;
            ActiveSum += Active;
            CanonicalSum += static_cast<unsigned long long>(Field(SourceRank, HydroD2Canonical));
            ForwardedRanks += Field(SourceRank, HydroD2Forwarded) != 0 ? 1 : 0;
            if(Targets > TargetMax)
            {
                TargetMax = Targets;
                TargetArgmax = SourceRank;
            }
            if(Active == 0)
            {
                ZeroActiveTargets += Targets;
                continue;
            }
            double const Ratio = static_cast<double>(Targets) / static_cast<double>(Active);
            if(Ratio > RatioMax)
            {
                RatioMax = Ratio;
                RatioArgmax = SourceRank;
            }
        }
        Line << " targets_sum=" << TargetSum << " active_sum=" << ActiveSum << " canonical_sum=" << CanonicalSum
            << " targets_per_active=" << (ActiveSum > 0 ? static_cast<double>(TargetSum) / ActiveSum : 0.0)
            << " rank_targets_per_active_max=" << RatioMax << " rank_targets_per_active_argmax=" << RatioArgmax
            << " targets_max=" << TargetMax << " targets_argmax=" << TargetArgmax
            << " zero_active_rank_targets=" << ZeroActiveTargets << " forwarded_ranks=" << ForwardedRanks;
        // RICH_INDIVIDUAL_HYDRO_TARGET_PASSES: targets the RoundCells passes kicked, slowed and sent (0 when off),
        // summed, and on the rank with the most targets.
        unsigned long long FixCounts[3] = {0, 0, 0};
        for(int SourceRank = 0; SourceRank < RankCount; ++SourceRank)
            for(size_t Index = 0; Index < 3; ++Index)
                FixCounts[Index] += static_cast<unsigned long long>(Field(SourceRank, HydroD2FixKicked + Index));
        Line << " fix_kicked_sum=" << FixCounts[0] << " fix_slowed_sum=" << FixCounts[1] << " fix_sent_sum="
            << FixCounts[2] << " fix_kicked_at_targets_argmax="
            << static_cast<unsigned long long>(Field(TargetArgmax, HydroD2FixKicked));
        std::cout << Line.str() << std::endl;
    }

    bool SameDoubleBits(double First, double Second)
    {
        return std::memcmp(&First, &Second, sizeof(double)) == 0;
    }

    // B1 verify (RICH_INDIVIDUAL_EXTENSIVE_LOG_FORWARD=2).  Accumulating the conserved change from the forwarded log
    // equals the snapshot comparison when the log names each canonical cell at most once, with its pre-flux mass,
    // energy and thermal energy bit for bit, and every cell it omits kept those three values bit for bit.  One
    // reduction of the counts; rank 0 prints them.  On a difference the lowest rank that found one prints its first
    // example and every rank throws.
    template <class PreFluxState>
    void VerifyForwardedCanonicalWrites(std::vector<IndividualCanonicalWrite> const* Writes,
        std::vector<PreFluxState> const& PreFlux, vector<Conserved3D> const& Extensives, size_t CanonicalCount,
        std::uint64_t EventTick)
    {
        // Canonical cells checked, log entries, cells whose snapshot differs from the result, mismatches.
        unsigned long long Counts[4] = {static_cast<unsigned long long>(CanonicalCount), 0, 0, 0};
        std::ostringstream Example;
        Example << std::setprecision(17);
        auto const NoteMismatch = [&](char const* Kind, size_t Index)
        {
            if(Counts[3]++ != 0)
                return;
            Example << " kind=" << Kind << " canonical_index=" << Index;
            if(Index < CanonicalCount)
                Example << " snapshot_mass=" << PreFlux[Index].Mass << " snapshot_energy=" << PreFlux[Index].Energy
                    << " snapshot_thermal=" << PreFlux[Index].InternalEnergy << " mass=" << Extensives[Index].mass
                    << " energy=" << Extensives[Index].energy << " thermal=" << Extensives[Index].internal_energy;
        };
        if(Writes == nullptr)
            NoteMismatch("no_log", CanonicalCount);
        else
        {
            std::vector<unsigned char> Logged(CanonicalCount, 0);
            Counts[1] = Writes->size();
            for(IndividualCanonicalWrite const& Write : *Writes)
            {
                size_t const Index = Write.CanonicalIndex;
                if(Index >= CanonicalCount || Logged[Index] != 0)
                {
                    NoteMismatch(Index >= CanonicalCount ? "log_index_out_of_range" : "log_duplicate", Index);
                    continue;
                }
                Logged[Index] = 1;
                if(!SameDoubleBits(Write.Mass, PreFlux[Index].Mass) || !SameDoubleBits(Write.Energy,
                    PreFlux[Index].Energy) || !SameDoubleBits(Write.InternalEnergy, PreFlux[Index].InternalEnergy))
                    NoteMismatch("log_value", Index);
            }
            for(size_t Index = 0; Index < CanonicalCount; ++Index)
            {
                bool const Changed = !SameDoubleBits(PreFlux[Index].Mass, Extensives[Index].mass) ||
                    !SameDoubleBits(PreFlux[Index].Energy, Extensives[Index].energy) ||
                    !SameDoubleBits(PreFlux[Index].InternalEnergy, Extensives[Index].internal_energy);
                if(Changed)
                    ++Counts[2];
                if(Changed && Logged[Index] == 0)
                    NoteMismatch("unlogged_change", Index);
            }
        }
        unsigned long long const LocalMismatches = Counts[3];
        int Rank = 0;
        int RankCount = 1;
#ifdef RICH_MPI
        MPI_Comm_rank(MPI_COMM_WORLD, &Rank);
        MPI_Comm_size(MPI_COMM_WORLD, &RankCount);
        MPI_Allreduce(MPI_IN_PLACE, Counts, 4, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
        if(Rank == 0)
            std::cout << "RICH_B1_VERIFY event_tick=" << EventTick << " canonical=" << Counts[0] << " logged="
                << Counts[1] << " changed=" << Counts[2] << " mismatches=" << Counts[3] << std::endl;
        if(Counts[3] == 0)
            return;
        int FirstRank = LocalMismatches != 0 ? Rank : RankCount;
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &FirstRank, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
        if(Rank == FirstRank)
            std::cerr << "RICH_B1_VERIFY_MISMATCH event_tick=" << EventTick << " rank=" << Rank << " local="
                << LocalMismatches << Example.str() << std::endl;
        throw std::runtime_error("RICH_INDIVIDUAL_EXTENSIVE_LOG_FORWARD=2: the forwarded canonical write log differs "
            "from the pre-flux snapshot (" + std::to_string(Counts[3]) + " mismatches)");
	}

    bool SameConservedBits(Conserved3D const& First, Conserved3D const& Second)
    {
        bool Same = SameDoubleBits(First.mass, Second.mass) && SameDoubleBits(First.momentum.x, Second.momentum.x) &&
            SameDoubleBits(First.momentum.y, Second.momentum.y) && SameDoubleBits(First.momentum.z,
            Second.momentum.z) && SameDoubleBits(First.energy, Second.energy) && SameDoubleBits(First.internal_energy,
            Second.internal_energy) && SameDoubleBits(First.Erad, Second.Erad) && SameDoubleBits(First.Erad_dt,
            Second.Erad_dt) && SameDoubleBits(First.Erad_dt_dt, Second.Erad_dt_dt) && First.Eg.size() ==
            Second.Eg.size();
        for(size_t Group = 0; Same && Group < First.Eg.size(); ++Group)
            Same = SameDoubleBits(First.Eg[Group], Second.Eg[Group]);
        for(size_t Tracer = 0; Same && Tracer < First.tracers.size(); ++Tracer)
            Same = SameDoubleBits(First.tracers[Tracer], Second.tracers[Tracer]);
        return Same;
    }

    // B9 verify (RICH_INDIVIDUAL_ALL_ACTIVE_IDENTITY=2): the identity transaction's work and canonical extensives
    // must equal the s48 transaction's bit for bit.  One reduction; rank 0 prints the counts; on a difference the
    // lowest rank that found one prints its first example and every rank throws.
    void VerifyIdentityTransaction(vector<Conserved3D> const& IdentityWork, vector<Conserved3D> const& Work,
        vector<Conserved3D> const& IdentityCanonical, vector<Conserved3D> const& Canonical, std::uint64_t EventTick)
    {
        unsigned long long Counts[2] = {static_cast<unsigned long long>(Work.size() + Canonical.size()), 0};
        std::ostringstream Example;
        Example << std::setprecision(17);
        auto const Compare = [&](char const* Kind, vector<Conserved3D> const& First, vector<Conserved3D> const& Second)
        {
            if(First.size() != Second.size()) {
                if(Counts[1]++ == 0)
                    Example << " kind=" << Kind << "_size identity=" << First.size() << " s48=" << Second.size();
                return;
            }
            for(size_t Index = 0; Index < First.size(); ++Index)
                if(!SameConservedBits(First[Index], Second[Index]) && Counts[1]++ == 0)
                    Example << " kind=" << Kind << " index=" << Index << " identity_mass=" << First[Index].mass
                        << " s48_mass=" << Second[Index].mass << " identity_energy=" << First[Index].energy
                        << " s48_energy=" << Second[Index].energy;
        };
        Compare("work", IdentityWork, Work);
        Compare("canonical", IdentityCanonical, Canonical);
        unsigned long long const LocalMismatches = Counts[1];
        int Rank = 0;
        int RankCount = 1;
#ifdef RICH_MPI
        MPI_Comm_rank(MPI_COMM_WORLD, &Rank);
        MPI_Comm_size(MPI_COMM_WORLD, &RankCount);
        MPI_Allreduce(MPI_IN_PLACE, Counts, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
        if(Rank == 0)
            std::cout << "RICH_B9_VERIFY event_tick=" << EventTick << " checked=" << Counts[0] << " mismatches="
                << Counts[1] << std::endl;
        if(Counts[1] == 0)
            return;
        int FirstRank = LocalMismatches != 0 ? Rank : RankCount;
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &FirstRank, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
        if(Rank == FirstRank)
            std::cerr << "RICH_B9_VERIFY_MISMATCH event_tick=" << EventTick << " rank=" << Rank << " local="
                << LocalMismatches << Example.str() << std::endl;
        throw std::runtime_error("RICH_INDIVIDUAL_ALL_ACTIVE_IDENTITY=2: the identity transaction differs from the s48 "
            "transaction (" + std::to_string(Counts[1]) + " mismatches)");
    }

    // RICH_INDIVIDUAL_HYDRO_SYNC_FAST (unset, 0, 1 or 2; default 0), strict, read once and agreed across ranks.
    //   0  original sync and suggestion paths;
    //   1  packed 1-exchange context remap, drop duplicate local_cells/point_vel syncs, active-incident face
    //      velocities, owned-only active gather and indexed guard-floor cache in suggestIndividualTimeSteps, and
    //      fused guard reporting collectives;
    //   2  verify fast vs original bit-for-bit, keep original results, collectively abort on mismatch.
    int IndividualHydroSyncFastMode(void)
    {
        static int const Mode = []()
        {
            char const* const Name = "RICH_INDIVIDUAL_HYDRO_SYNC_FAST";
            char const* const Value = std::getenv(Name);
            std::string const Text = Value == nullptr ? "" : Value;
            int Local = -1;
            if(Text.empty())
                Local = 0;
            else if(Text.size() == 1 && Text[0] >= '0' && Text[0] <= '2')
                Local = Text[0] - '0';
            int Extrema[2] = {Local, -Local};
#ifdef RICH_MPI
            MPI_Allreduce(MPI_IN_PLACE, Extrema, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
            if(Extrema[0] != -Extrema[1])
                throw std::invalid_argument(std::string(Name) +
                    " differs across MPI ranks or is invalid on some rank");
            if(Extrema[0] < 0)
                throw std::invalid_argument(std::string(Name) + " must be 0, 1 or 2");
            return Extrema[0];
        }();
        return Mode;
    }

    bool SameVectorBits(Vector3D const& First, Vector3D const& Second)
    {
        return SameDoubleBits(First.x, Second.x) &&
            SameDoubleBits(First.y, Second.y) &&
            SameDoubleBits(First.z, Second.z);
    }

    bool SameCellBits(ComputationalCell3D const& First, ComputationalCell3D const& Second)
    {
        bool Same = First.ID == Second.ID &&
            SameDoubleBits(First.density, Second.density) &&
            SameDoubleBits(First.pressure, Second.pressure) &&
            SameDoubleBits(First.internal_energy, Second.internal_energy) &&
            SameDoubleBits(First.temperature, Second.temperature) &&
            SameVectorBits(First.velocity, Second.velocity) &&
            SameDoubleBits(First.dt, Second.dt) &&
            SameDoubleBits(First.Erad, Second.Erad) &&
            SameDoubleBits(First.Erad_dt, Second.Erad_dt) &&
            SameDoubleBits(First.Erad_dt_dt, Second.Erad_dt_dt) &&
            SameDoubleBits(First.cs, Second.cs) &&
            First.Eg.size() == Second.Eg.size();
        for(size_t Group = 0; Same && Group < First.Eg.size(); ++Group)
            Same = SameDoubleBits(First.Eg[Group], Second.Eg[Group]);
        for(size_t Tracer = 0; Same && Tracer < First.tracers.size(); ++Tracer)
            Same = SameDoubleBits(First.tracers[Tracer], Second.tracers[Tracer]);
        for(size_t Sticker = 0; Same && Sticker < First.stickers.size(); ++Sticker)
            Same = First.stickers[Sticker] == Second.stickers[Sticker];
        return Same;
    }

    void CompareRemappedContext(IndividualStepContext const& Fast,
        IndividualStepContext const& Ref, char const* Stage,
        unsigned long long& Mismatches, std::ostringstream& Example)
    {
        auto const Note = [&](char const* Field, size_t Index)
        {
            if(Mismatches++ == 0)
                Example << " stage=" << Stage << " field=" << Field << " index=" << Index;
        };
        if(Fast.active_indices != Ref.active_indices)
            Note("active_indices", Fast.active_indices.size());
        if(Fast.active_mask != Ref.active_mask)
            Note("active_mask", Fast.active_mask.size());
        if(Fast.cell_time_steps.size() != Ref.cell_time_steps.size())
            Note("cell_time_steps_size", Fast.cell_time_steps.size());
        else
            for(size_t i = 0; i < Fast.cell_time_steps.size(); ++i)
                if(!SameDoubleBits(Fast.cell_time_steps[i], Ref.cell_time_steps[i]))
                    Note("cell_time_steps", i);
        if(Fast.cell_time_bins != Ref.cell_time_bins)
            Note("cell_time_bins", Fast.cell_time_bins.size());
        if(Fast.primitive_ticks != Ref.primitive_ticks)
            Note("primitive_ticks", Fast.primitive_ticks.size());
        if(Fast.point_velocities.size() != Ref.point_velocities.size())
            Note("point_velocities_size", Fast.point_velocities.size());
        else
            for(size_t i = 0; i < Fast.point_velocities.size(); ++i)
                if(!SameVectorBits(Fast.point_velocities[i], Ref.point_velocities[i]))
                    Note("point_velocities", i);
        if(Fast.cached_accelerations.size() != Ref.cached_accelerations.size())
            Note("cached_accelerations_size", Fast.cached_accelerations.size());
        else
            for(size_t i = 0; i < Fast.cached_accelerations.size(); ++i)
                if(!SameVectorBits(Fast.cached_accelerations[i], Ref.cached_accelerations[i]))
                    Note("cached_accelerations", i);
        if(Fast.gravity_half_kick_pending != Ref.gravity_half_kick_pending)
            Note("gravity_half_kick_pending", Fast.gravity_half_kick_pending.size());
    }

    void ReportHydroSyncVerify(unsigned long long LocalMismatches,
        std::string const& LocalExample, char const* Stage, std::uint64_t EventTick)
    {
        unsigned long long GlobalMismatches = LocalMismatches;
        int Rank = 0;
        int RankCount = 1;
#ifdef RICH_MPI
        MPI_Comm_rank(MPI_COMM_WORLD, &Rank);
        MPI_Comm_size(MPI_COMM_WORLD, &RankCount);
        MPI_Allreduce(MPI_IN_PLACE, &GlobalMismatches, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
            MPI_COMM_WORLD);
#endif
        static unsigned long long VerifyChecks = 0;
        ++VerifyChecks;
        if(Rank == 0 && (VerifyChecks == 1 || VerifyChecks % 100 == 0 || GlobalMismatches != 0))
            std::cout << "RICH_HYDRO_VERIFY switch=RICH_INDIVIDUAL_HYDRO_SYNC_FAST checks="
                << VerifyChecks << " mismatches=" << GlobalMismatches << std::endl;
        if(GlobalMismatches == 0)
            return;
        int FirstRank = LocalMismatches != 0 ? Rank : RankCount;
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &FirstRank, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
        if(Rank == FirstRank)
            std::cerr << "RICH_HYDRO_VERIFY_MISMATCH switch=RICH_INDIVIDUAL_HYDRO_SYNC_FAST"
                << " stage=" << Stage << " event_tick=" << EventTick
                << " rank=" << Rank << " local=" << LocalMismatches
                << LocalExample << std::endl;
        throw std::runtime_error(
            "RICH_INDIVIDUAL_HYDRO_SYNC_FAST=2: fast hydro sync path differs from reference (" +
            std::to_string(GlobalMismatches) + " mismatches in " + std::string(Stage) + ")");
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

	// Individual-mode experiment switches, agreed across ranks in one
	// collective on first use (from the event mesh build, the hydro time-step
	// suggestion or the synchronized limits, which every rank reaches in the
	// same order):
	// - RICH_INDIVIDUAL_PARTIAL_BUILD_FRACTION overrides the scheduler's
	//   closure threshold (a rank whose partial target exceeds this fraction of
	//   its owned cells makes the build full; option default 0.5), so partial
	//   builds above the default can be measured.  A number in (0, 1].
	// - RICH_INDIVIDUAL_GUARD_FLOOR: apply (unset, 1, on, true, yes, apply),
	//   report, or off (0, off, false, no); see IndividualGuardFloor.
	// - RICH_INDIVIDUAL_CLOSURE_REEXPAND: strict boolean, default off; see the
	//   closure loop in build_event_mesh_impl.
	// - RICH_INDIVIDUAL_ADJACENCY_SEED_SHELLS: auto (default), 2 or 3 shells seeded
	//   from the adjacency cache before a partial build.
	// - RICH_INDIVIDUAL_PARTIAL_THRESHOLD_ADAPTIVE: strict boolean, default off;
	//   the per-rank closure threshold follows the measured build costs
	//   (UpdateIndividualPartialCostModel); an explicit
	//   RICH_INDIVIDUAL_PARTIAL_BUILD_FRACTION takes precedence.
	enum class IndividualGuardFloorSetting { off = 0, report = 1, apply = 2 };

	struct IndividualExperimentSettings
	{
		double partial_build_fraction;
		IndividualGuardFloorSetting guard_floor;
		bool closure_reexpand;
		int seed_shells;
		bool adaptive_threshold;
	};

	IndividualExperimentSettings const& AgreedIndividualExperimentSettings()
	{
		static IndividualExperimentSettings const settings = []()
		{
			char const* const value = std::getenv("RICH_INDIVIDUAL_PARTIAL_BUILD_FRACTION");
			double fraction = 0;
			if(value != nullptr && value[0] != '\0')
			{
				char* end = nullptr;
				fraction = std::strtod(value, &end);
				if(end == value || *end != '\0' || !std::isfinite(fraction) ||
					!(fraction > 0) || !(fraction <= 1))
					fraction = -1;
			}
			char const* const floor_value = std::getenv("RICH_INDIVIDUAL_GUARD_FLOOR");
			std::string const floor_text = floor_value == nullptr ? "" : floor_value;
			double floor_mode = -1;
			if(floor_text.empty() || floor_text == "1" || floor_text == "on" ||
			   floor_text == "true" || floor_text == "yes" || floor_text == "apply")
				floor_mode = 2;
			else if(floor_text == "report")
				floor_mode = 1;
			else if(floor_text == "0" || floor_text == "off" || floor_text == "false" ||
			   floor_text == "no")
				floor_mode = 0;
			StrictBooleanEnvironment const reexpand =
				ReadStrictBooleanEnvironment("RICH_INDIVIDUAL_CLOSURE_REEXPAND");
			double const reexpand_mode = !reexpand.valid ? -1.0 : (reexpand.value ? 1.0 : 0.0);
			char const* const shells_value =
				std::getenv("RICH_INDIVIDUAL_ADJACENCY_SEED_SHELLS");
			std::string const shells_text = shells_value == nullptr ? "" : shells_value;
			// 0: automatic (see build_event_mesh_impl).
			double const shells = shells_text.empty() || shells_text == "auto" ? 0.0 :
				(shells_text == "2" ? 2.0 : (shells_text == "3" ? 3.0 : -1.0));
			StrictBooleanEnvironment const adaptive =
				ReadStrictBooleanEnvironment("RICH_INDIVIDUAL_PARTIAL_THRESHOLD_ADAPTIVE");
			double const adaptive_mode = !adaptive.valid ? -1.0 : (adaptive.value ? 1.0 : 0.0);
			double extrema[10] = {fraction, -fraction, floor_mode, -floor_mode,
				reexpand_mode, -reexpand_mode, shells, -shells, adaptive_mode, -adaptive_mode};
#ifdef RICH_MPI
			MPI_Allreduce(MPI_IN_PLACE, extrema, 10, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
			if(extrema[8] != -extrema[9])
				throw std::invalid_argument(
					"RICH_INDIVIDUAL_PARTIAL_THRESHOLD_ADAPTIVE differs across MPI ranks");
			if(extrema[8] < 0)
				throw std::invalid_argument(
					"RICH_INDIVIDUAL_PARTIAL_THRESHOLD_ADAPTIVE must be a strict boolean");
			if(extrema[6] != -extrema[7])
				throw std::invalid_argument(
					"RICH_INDIVIDUAL_ADJACENCY_SEED_SHELLS differs across MPI ranks");
			if(extrema[6] < 0)
				throw std::invalid_argument(
					"RICH_INDIVIDUAL_ADJACENCY_SEED_SHELLS must be auto, 2 or 3");
			if(extrema[4] != -extrema[5])
				throw std::invalid_argument(
					"RICH_INDIVIDUAL_CLOSURE_REEXPAND differs across MPI ranks");
			if(extrema[4] < 0)
				throw std::invalid_argument(
					"RICH_INDIVIDUAL_CLOSURE_REEXPAND must be a strict boolean");
			if(extrema[0] != -extrema[1])
				throw std::invalid_argument(
					"RICH_INDIVIDUAL_PARTIAL_BUILD_FRACTION differs across MPI ranks");
			if(extrema[2] != -extrema[3])
				throw std::invalid_argument(
					"RICH_INDIVIDUAL_GUARD_FLOOR differs across MPI ranks");
			if(extrema[0] < 0)
				throw std::invalid_argument(
					"RICH_INDIVIDUAL_PARTIAL_BUILD_FRACTION must be a number in (0, 1]");
			if(extrema[2] < 0)
				throw std::invalid_argument(
					"RICH_INDIVIDUAL_GUARD_FLOOR must be off, report or apply");
			return IndividualExperimentSettings{extrema[0],
				static_cast<IndividualGuardFloorSetting>(static_cast<int>(extrema[2])),
				extrema[4] > 0, static_cast<int>(extrema[6]), extrema[8] > 0};
		}();
		return settings;
	}

	// MADVORO_CLOSEST_RANKS_RESTRICTED: 0 (default) dense closest-rank lookup on a point's first large ghost round,
	// 1 restricted to the ranks the query intersects, 2 both with a collective check that they agree bit for bit
	// (MadVoro ClosestRanksMode.hpp). Agreed once over MPI_COMM_WORLD by the first HDSim3D, then set process-wide in
	// MadVoro, so builds on any communicator use the same agreed value.
	void AgreeClosestRanksRestrictedMode()
	{
		static bool agreed = false;
		if(agreed)
			return;
		char const* const value = std::getenv("MADVORO_CLOSEST_RANKS_RESTRICTED");
		std::string const text = value == nullptr ? "" : value;
		int mode = -1;
		if(text.empty() || text == "0")
			mode = 0;
		else if(text == "1")
			mode = 1;
		else if(text == "2")
			mode = 2;
		int extrema[2] = {mode, -mode};
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, extrema, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
		if(extrema[0] != -extrema[1])
			throw std::invalid_argument("MADVORO_CLOSEST_RANKS_RESTRICTED differs across MPI ranks");
		if(extrema[0] < 0)
			throw std::invalid_argument("MADVORO_CLOSEST_RANKS_RESTRICTED must be 0, 1 or 2");
		MadVoro::SetClosestRanksRestrictedMode(extrema[0]);
		agreed = true;
		int rank = 0;
#ifdef RICH_MPI
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
		if(rank == 0)
			std::cout << "MADVORO_CLOSEST_RANKS_RESTRICTED mode=" << extrema[0] << std::endl;
	}

	int ParseTernaryModeEnv(char const* name)
	{
		char const* const value = std::getenv(name);
		std::string const text = value == nullptr ? "" : value;
		if(text.empty() || text == "0")
			return 0;
		if(text == "1")
			return 1;
		if(text == "2")
			return 2;
		return -1;
	}

	void AgreeMadVoroWave2BModes()
	{
		static bool agreed = false;
		if(agreed)
			return;
		static char const* const names[4] = {
			"MADVORO_FLAT_LOCAL_TREE",
			"MADVORO_FLAT_ROUTING",
			"MADVORO_DELAUNAY_FAST",
			"MADVORO_VORONOI_FAST"
		};
		int extrema[8];
		for(int i = 0; i < 4; ++i)
		{
			int const mode = ParseTernaryModeEnv(names[i]);
			extrema[2 * i] = mode;
			extrema[2 * i + 1] = -mode;
		}
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, extrema, 8, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
		for(int i = 0; i < 4; ++i)
		{
			if(extrema[2 * i] != -extrema[2 * i + 1])
				throw std::invalid_argument(std::string(names[i]) + " differs across MPI ranks");
			if(extrema[2 * i] < 0)
				throw std::invalid_argument(std::string(names[i]) + " must be 0, 1 or 2");
		}
		MadVoro::SetFlatLocalTreeMode(extrema[0]);
		MadVoro::SetFlatRoutingMode(extrema[2]);
		MadVoro::SetDelaunayFastMode(extrema[4]);
		MadVoro::SetVoronoiFastMode(extrema[6]);
		agreed = true;
		int rank = 0;
#ifdef RICH_MPI
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
		if(rank == 0)
			std::cout << "MADVORO_WAVE2B modes: MADVORO_FLAT_LOCAL_TREE=" << extrema[0]
				<< " MADVORO_FLAT_ROUTING=" << extrema[2]
				<< " MADVORO_DELAUNAY_FAST=" << extrema[4]
				<< " MADVORO_VORONOI_FAST=" << extrema[6] << std::endl;
	}

	bool IsMadVoroVerifyError(std::runtime_error const& error)
	{
		char const* const text = error.what();
		std::size_t const prefix_len = std::strlen(MadVoro::Exception::VerifyMismatchPrefix);
		return text != nullptr &&
			std::strncmp(text, MadVoro::Exception::VerifyMismatchPrefix, prefix_len) == 0;
	}

	double IndividualPartialBuildFraction(double configured)
	{
		double const override_value =
			AgreedIndividualExperimentSettings().partial_build_fraction;
		return override_value > 0 ? override_value : configured;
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
		// Seconds of partial-mesh diagnostics inside the call (RICH_INDIVIDUAL_MESH_TRACE >= 1; 0 otherwise), taken
		// out of the closure residual.
		double DiagnosticSeconds = 0;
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

	void ReportIndividualMeshBuild(IndividualMeshBuildRecord const& record,
		char const* stage, double threshold_fraction, size_t canonical_count,
		size_t active_count, double seconds)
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
		// untimed full/parity-path mappings when those run (full_seconds is reported separately).  Diagnostic seconds
		// (RICH_INDIVIDUAL_MESH_TRACE; zero when it is off) are taken out of it.
		split[IndividualMeshBuildRecord::madvoro_stages] = record.partial_seconds - madvoro_sum;
		split[IndividualMeshBuildRecord::madvoro_stages + 1] = record.mapping_seconds;
		split[IndividualMeshBuildRecord::madvoro_stages + 2] =
			seconds - record.partial_seconds - record.full_seconds - record.mapping_seconds - record.DiagnosticSeconds;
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

    // ---------------------------------------------------------------------------------------------------------------
    // Partial-mesh diagnostics (RICH_INDIVIDUAL_MESH_TRACE: 0 off, 1 aggregates, 2 adds per-rank detail).
    //
    // Read only with RICH_INDIVIDUAL_PERF_TRACE=1 and agreed in the reduction that agrees that flag
    // (timeAdvanceIndividual).  Level 0 runs none of this: no allocation, clock read, MPI call or stored value; each
    // hook in the build tests a null pointer.  Levels 1-2 keep per partial attempt the MadVoro ghost-loop trace (when
    // the MadVoro interface is compiled in), the stage seconds, the attempt wall and the closure waits; the provenance
    // of the seed layers and the cause of every target addition; the shadow drain of deferred built promotions; and
    // the target utility.  Every diagnostic collective is an extra call that all ranks, empty ones included, enter
    // at the same point after the work it observes; nothing it computes reaches a decision, a message or a value of
    // the simulation.  Nothing runs inside MadVoro's query loop: the trace is read after each build returns.
    // ---------------------------------------------------------------------------------------------------------------

    // RICH_INDIVIDUAL_MESH_TRACE: unset, empty or 0 -> 0; 1 -> 1; 2 -> 2; anything else -> -1 (invalid).
    int ReadIndividualMeshTraceLevel() {
        char const* const Value = std::getenv("RICH_INDIVIDUAL_MESH_TRACE");
        if(Value == nullptr || Value[0] == '\0' || std::strcmp(Value, "0") == 0)
            return 0;
        if(std::strcmp(Value, "1") == 0)
            return 1;
        if(std::strcmp(Value, "2") == 0)
            return 2;
        return -1;
    }

    // Attempt k of a build is kept in slot min(k, 4) - 1.
    constexpr size_t MeshDiagSlots = 4;

    // Rank-local seconds and counts per attempt slot.  The first seven are the MadVoro stages, as
    // IndividualMeshBuildRecord::stage_seconds.
    enum MeshDiagRichValue : size_t {
        RichGhostRounds = 7, RichWall, RichWaitSync, RichWaitExchange, RichWaitAgree, RichMpiBuild, RichMpiClosure,
        RichTarget, RichAdditions, RichDiagnostic, RichWaitTotal, RichValueCount
    };
    static_assert(RichGhostRounds == IndividualMeshBuildRecord::madvoro_stages, "stage slots");
    char const* const MeshDiagRichNames[RichValueCount] = {"prepare", "delaunay", "tree", "radii", "range", "ghosts",
        "voronoi", "ghost_rounds", "wall", "wait_sync", "wait_exchange", "wait_agree", "mpi_build", "mpi_closure",
        "target", "additions", "diag", "wait_total"};

    // Why a target cell was missing from the seeded target, in precedence order.
    enum class MeshAdditionCause : unsigned char {
        DeferredBuiltPromotion = 0, UnbuiltPromotion, Migration, Amr, StaleOwner, RemoteSupportSkipped,
        MotionBeyondSeed, Unresolved, Count
    };
    constexpr size_t MeshCauseCount = static_cast<size_t>(MeshAdditionCause::Count);
    char const* const MeshCauseNames[MeshCauseCount] = {"deferred_built", "unbuilt_promotion", "migration", "amr",
        "stale_owner", "remote_support_skipped", "motion", "unresolved"};

    // Integer counts per attempt slot: the causes, then these.
    enum MeshDiagCountValue : size_t {
        CountSiteLocal = MeshCauseCount, CountSiteRemote, CountSiteSupport, CountPromotionRemote,
        CountPromotionDeferred, CountPromotionUnbuilt, CountShadowRan, CountShadowSize, CountAdditions,
        CountInPreviousShadow, CountValueCount
    };
    char const* const MeshDiagCountNames[CountValueCount - MeshCauseCount] = {"local", "remote", "support",
        "prom_remote", "prom_deferred", "prom_unbuilt", "shadow", "shadow_size", "add", "in_prev_shadow"};

    // Seed provenance per layer (depth one, second shell, third shell): sources, sources without a valid record
    // (of which released wholesale, of which without a record after AMR), local neighbour entries (new, already
    // seeded, ID not found here), entries sent to their recorded owner and entries with an invalid owner, and at the
    // receiving owner: requests, new, already seeded, ID not found; last, the cells the layer seeded.
    enum MeshSeedCount : size_t {
        SeedSources = 0, SeedInvalidRecord, SeedInvalidReleased, SeedInvalidAmr, SeedLocalNew, SeedLocalAlready,
        SeedLocalMiss, SeedRemoteSent, SeedBadOwner, SeedOwnerReceived, SeedOwnerNew, SeedOwnerAlready,
        SeedOwnerMiss, SeedShellCells, SeedCountValues
    };
    char const* const MeshSeedNames[SeedCountValues] = {"src", "invalid", "invalid_released", "invalid_amr",
        "local_new", "local_already", "local_miss", "sent", "bad_owner", "recv", "found_new", "found_already",
        "miss_at_owner", "cells"};
    constexpr size_t MeshSeedLayers = 3;

    // IndividualAdjacencyRecord::MissingReason of an empty record (set only at RICH_INDIVIDUAL_MESH_TRACE >= 1):
    // released with the whole cache (rebalance, or never recorded since the start), or new at an AMR realignment.
    constexpr unsigned char RecordMissingUnknown = 0;
    constexpr unsigned char RecordMissingReleased = 1;
    constexpr unsigned char RecordMissingAfterAmr = 2;

    // Facts about the cell whose expansion added a target cell, found on that cell's rank.
    constexpr unsigned SourceDeferredBuilt = 1u << 0;
    constexpr unsigned SourceUnbuiltPromotion = 1u << 1;
    constexpr unsigned SourceRecordReleased = 1u << 2;
    constexpr unsigned SourceRecordInvalid = 1u << 3;
    constexpr unsigned SourceRecordStaleLocal = 1u << 4;
    constexpr unsigned SourceRecordHasTarget = 1u << 5;
    constexpr unsigned SourceOwnerMismatch = 1u << 6;
    constexpr unsigned SourceAddedAtDepthOne = 1u << 7;
    constexpr unsigned SourceRecordOwnerRemote = 1u << 8;
    constexpr unsigned SourceUnknown = 1u << 9;

    // Per-cell facts during one build (earlier attempts of the same build).
    constexpr unsigned char CellAddedAtDepthOne = 1;
    constexpr unsigned char CellUnbuiltPromotion = 2;
    constexpr unsigned char CellDeferredBuilt = 4;

    // Precedence: deferred built promotion; unbuilt promotion without cached supports; record emptied by
    // migration; record missing or stale after AMR; stale owner; remote cached support skipped; motion beyond the
    // seed; unresolved.
    MeshAdditionCause ClassifyMeshAddition(unsigned Flags, bool InPreviousShadow, bool TargetNewAfterAmr,
        unsigned char Depth) {
        if(InPreviousShadow || (Flags & SourceDeferredBuilt) != 0)
            return MeshAdditionCause::DeferredBuiltPromotion;
        if((Flags & SourceUnknown) != 0)
            return MeshAdditionCause::Unresolved;
        if((Flags & SourceUnbuiltPromotion) != 0)
            return MeshAdditionCause::UnbuiltPromotion;
        if((Flags & SourceRecordReleased) != 0)
            return MeshAdditionCause::Migration;
        bool const HasTarget = (Flags & SourceRecordHasTarget) != 0;
        if((Flags & SourceRecordInvalid) != 0 ||
           (!HasTarget && ((Flags & SourceRecordStaleLocal) != 0 || TargetNewAfterAmr)))
            return MeshAdditionCause::Amr;
        if(HasTarget && (Flags & SourceOwnerMismatch) != 0)
            return MeshAdditionCause::StaleOwner;
        if(Depth == 2 && HasTarget && (Flags & SourceAddedAtDepthOne) != 0 && (Flags & SourceRecordOwnerRemote) != 0)
            return MeshAdditionCause::RemoteSupportSkipped;
        if(!HasTarget)
            return MeshAdditionCause::MotionBeyondSeed;
        return MeshAdditionCause::Unresolved;
    }

    // Seed provenance of one timeAdvanceIndividual call (shared by its builds).
    struct IndividualMeshSeedDiagnostics {
        unsigned long long Layers[MeshSeedLayers][SeedCountValues] = {};
        unsigned long long HaloCells = 0;
        // Per canonical cell: 0 active, 1 depth-one layer or previous halo, 2 second shell, 3 third shell, 255 not
        // seeded.
        std::vector<unsigned char> Shell;
    };

    template<class RecordVector>
    void MarkMissingAdjacencyRecords(RecordVector& Records, bool CacheWasEmpty) {
        for(auto& Record : Records)
            if(Record.cell_id == std::numeric_limits<size_t>::max() && Record.MissingReason == RecordMissingUnknown)
                Record.MissingReason = CacheWasEmpty ? RecordMissingReleased : RecordMissingAfterAmr;
    }

    struct MeshAdditionEntry {
        size_t Global = 0;
        size_t SourceId = std::numeric_limits<size_t>::max();
        size_t RequestIndex = 0;
        size_t Parent = std::numeric_limits<size_t>::max();
        unsigned SourceFlags = SourceUnknown;
        int SourceRank = -1;
        int AttemptedOwner = -1;
        unsigned char Depth = 0;
        // 0 local expansion, 1 remote request, 2 batched cached support.
        unsigned char Site = 0;
        MeshAdditionCause Cause = MeshAdditionCause::Unresolved;
    };

    // MadVoro partial-build trace (Voronoi3D::SetPartialBuildTraceLevel / GetPartialBuildTrace), when compiled in.
    template<class Engine, class = void>
    struct HasPartialBuildTrace : std::false_type {};
    template<class Engine>
    struct HasPartialBuildTrace<Engine, std::void_t<decltype(std::declval<Engine&>().SetPartialBuildTraceLevel(0)),
        decltype(std::declval<Engine const&>().GetPartialBuildTrace().Attempts)>> : std::true_type {};

    struct MadVoroAttemptCopy {
        std::vector<double> Prepare;
        std::vector<std::vector<double> > Rounds;
    };

    struct MadVoroTraceNames {
        std::vector<std::string> Prepare;
        std::vector<std::string> Round;
        bool HavePrepare = false;
        bool HaveRound = false;
    };

    MadVoroTraceNames& MeshDiagTraceNames() {
        static MadVoroTraceNames Names;
        return Names;
    }

    template<class Engine>
    void SetMadVoroTraceLevel(Engine& Voronoi, int Level) {
        if constexpr(HasPartialBuildTrace<Engine>::value)
            Voronoi.SetPartialBuildTraceLevel(Level);
        else {
            (void)Voronoi;
            (void)Level;
        }
    }

    // Appends the attempts of the last BuildPartiallyParallel call (one per call), at most four per build; the names
    // are kept once per rank, and a value count that differs from them marks the trace inconsistent.
    template<class Engine>
    void CopyMadVoroTrace(Engine const& Voronoi, std::vector<MadVoroAttemptCopy>& Out, MadVoroTraceNames& Names,
        bool& Inconsistent) {
        if constexpr(HasPartialBuildTrace<Engine>::value) {
            for(auto const& Attempt : Voronoi.GetPartialBuildTrace().Attempts) {
                if(Out.size() >= MeshDiagSlots)
                    return;
                if(!Names.HavePrepare) {
                    for(auto const& Item : Attempt.Prepare)
                        Names.Prepare.push_back(Item.first);
                    Names.HavePrepare = true;
                }
                MadVoroAttemptCopy Copy;
                Inconsistent = Inconsistent || Attempt.Prepare.size() != Names.Prepare.size();
                Copy.Prepare.reserve(Attempt.Prepare.size());
                for(auto const& Item : Attempt.Prepare)
                    Copy.Prepare.push_back(Item.second);
                Copy.Rounds.reserve(Attempt.Rounds.size());
                for(auto const& Round : Attempt.Rounds) {
                    if(!Names.HaveRound) {
                        for(auto const& Item : Round.Values)
                            Names.Round.push_back(Item.first);
                        Names.HaveRound = true;
                    }
                    Inconsistent = Inconsistent || Round.Values.size() != Names.Round.size();
                    std::vector<double> Values;
                    Values.reserve(Round.Values.size());
                    for(auto const& Item : Round.Values)
                        Values.push_back(Item.second);
                    Copy.Rounds.push_back(std::move(Values));
                }
                Out.push_back(std::move(Copy));
            }
        } else {
            (void)Voronoi;
            (void)Out;
            (void)Names;
            (void)Inconsistent;
        }
    }

    MadVoro::Voronoi3D<Vector3D>* MadVoroEngineOf(Tessellation3D& Tess) {
        Voronoi3D* const Wrapper = dynamic_cast<Voronoi3D*>(&Tess);
        return Wrapper == nullptr ? nullptr : &Wrapper->engine();
    }

    // FNV-1a over the trace names, to check once that every rank reports the same names in the same order.
    std::uint64_t MeshDiagNamesHash(MadVoroTraceNames const& Names) {
        std::uint64_t Hash = 1469598103934665603ull;
        auto Mix = [&Hash](std::string const& Text) {
            for(char Character : Text) {
                Hash ^= static_cast<unsigned char>(Character);
                Hash *= 1099511628211ull;
            }
            Hash ^= 0x1f;
            Hash *= 1099511628211ull;
        };
        for(std::string const& Name : Names.Prepare)
            Mix(Name);
        Mix("#");
        for(std::string const& Name : Names.Round)
            Mix(Name);
        return Hash;
    }

    // A MadVoro digest (an integer below 2^53 held in a double) as an integer.
    std::uint64_t MeshDiagDigestInteger(double Value) {
        return Value >= 0 && Value < 18446744073709551616.0 ? static_cast<std::uint64_t>(Value) : 0;
    }

    // A rank's digest mixed with its rank, so that the XOR over ranks depends on which rank holds what (equal digests
    // on two ranks do not cancel).
    unsigned long long MeshDiagDigestBits(double Value, int RankIndex) {
        std::uint64_t const Bits = MeshDiagDigestInteger(Value);
        std::uint64_t Mixed = Bits ^ (0x9E3779B97F4A7C15ull * static_cast<std::uint64_t>(RankIndex + 1));
        Mixed = (Mixed ^ (Mixed >> 30)) * 0xBF58476D1CE4E5B9ull;
        Mixed = (Mixed ^ (Mixed >> 27)) * 0x94D049BB133111EBull;
        return static_cast<unsigned long long>(Mixed ^ (Mixed >> 31));
    }

    std::string MeshDiagHex(unsigned long long Value) {
        std::ostringstream Text;
        Text << "0x" << std::hex << std::setw(16) << std::setfill('0') << Value;
        return Text.str();
    }

    // Rank-local state of one event-mesh build.
    struct IndividualMeshDiagnostics {
        IndividualMeshDiagnostics(size_t CanonicalCount, int TraceLevel, int RankIndex, int Ranks,
            std::vector<ComputationalCell3D> const& CellList)
            : Level(TraceLevel), Rank(RankIndex), RankCount(Ranks), Cells(CellList), CellFlags(CanonicalCount, 0),
              RemoteTags(static_cast<size_t>(Ranks)) {}

        int Level;
        int Rank;
        int RankCount;
        std::vector<ComputationalCell3D> const& Cells;
        // Regular partial attempts so far (the current one while it runs); verification rebuilds are not counted.
        size_t Attempt = 0;
        bool ClosureReexpand = false;
        double Rich[MeshDiagSlots][RichValueCount] = {};
        unsigned long long Counts[MeshDiagSlots][CountValueCount] = {};
        // Third-shell seeds in the closed target, of which needed by a depth <= 1 cell; depth-two targets, of which
        // without a depth <= 1 neighbour.
        unsigned long long Utility[4] = {};
        double DiagnosticSeconds = 0;
        double AttemptStart = 0;
        double FullSecondsAtStart = 0;
        double DiagnosticAtStart = 0;
        double MpiBuildStart = 0;
        double MpiAfterBuild = 0;
        bool BuildSucceeded = false;
        std::vector<unsigned char> CellFlags;
        std::unordered_map<size_t, size_t> const* IdIndex = nullptr;
        std::vector<size_t> CanonicalIds;
        // Stable ID of every point of the current attempt's mesh (owned targets, supports and remote ghosts).
        std::vector<size_t> GhostIds;
        std::vector<signed char> StaleLocalState;
        // D_k (canonical index -> shallowest depth): cells the read-only expansion of the built promotions that
        // attempt k left unexpanded would have added on this rank; previous = attempt k - 1.
        std::unordered_map<size_t, unsigned char> PreviousShadow;
        std::unordered_map<size_t, unsigned char> CurrentShadow;
        std::vector<MeshAdditionEntry> Pending;
        size_t LastPrimary = std::numeric_limits<size_t>::max();
        // Per owner, for each remote request that can be an addition there: request pair index, flags | (attempted
        // owner + 1) << 32, source stable ID.
        std::vector<std::vector<size_t> > RemoteTags;
        bool HaveExample = false;
        size_t ExampleAttempt = 0;
        unsigned long long ExampleCount = 0;
        // attempt, site, cause, added ID, source ID, depth, owner, source rank, attempted owner + 1
        unsigned long long Example[9] = {};
        std::vector<MadVoroAttemptCopy> Trace;
        bool TraceInconsistent = false;

        size_t Slot() const {
            return std::min(std::max<size_t>(Attempt, 1), MeshDiagSlots) - 1;
        }

        void AddDiagnostic(double Seconds) {
            DiagnosticSeconds += Seconds;
            Rich[Slot()][RichDiagnostic] += Seconds;
        }

        // Wall of the attempt that ends now, without the full builds and diagnostics inside it.
        void CloseAttempt(double Now, double FullSeconds) {
            if(Attempt == 0)
                return;
            double* const Values = Rich[Slot()];
            Values[RichWall] += Now - AttemptStart - (FullSeconds - FullSecondsAtStart) -
                (DiagnosticSeconds - DiagnosticAtStart);
            if(BuildSucceeded)
                Values[RichMpiClosure] += mpi_wait_profiler::Seconds() - MpiAfterBuild;
            BuildSucceeded = false;
        }

        void BeginAttempt(Tessellation3D& Tess, double FullSeconds, size_t TargetSize) {
            double const Now = IndividualHydroWallTime();
            CloseAttempt(Now, FullSeconds);
            ++Attempt;
            AttemptStart = Now;
            FullSecondsAtStart = FullSeconds;
            DiagnosticAtStart = DiagnosticSeconds;
            PreviousShadow.swap(CurrentShadow);
            CurrentShadow.clear();
            Rich[Slot()][RichTarget] = static_cast<double>(TargetSize);
#ifdef RICH_MPI
            if(MadVoro::Voronoi3D<Vector3D>* const Engine = MadVoroEngineOf(Tess))
                SetMadVoroTraceLevel(*Engine, Level);
#else
            (void)Tess;
#endif
            MpiBuildStart = mpi_wait_profiler::Seconds();
        }

        // Called where the attempt's stage seconds are summed into the record (no allocation, cannot throw).
        void AddAttemptStages(std::array<double, 7> const& Stages, size_t Rounds) {
            double* const Values = Rich[Slot()];
            for(size_t Stage = 0; Stage < Stages.size(); ++Stage)
                Values[Stage] += Stages[Stage];
            Values[RichGhostRounds] += static_cast<double>(Rounds);
        }

        // After the attempt's BuildPartiallyParallel returned or threw: copy the trace, switch tracing off.
        void FinishAttemptBuild(Tessellation3D& Tess, bool Failed) {
            double const Start = IndividualHydroWallTime();
            double const MpiNow = mpi_wait_profiler::Seconds();
            Rich[Slot()][RichMpiBuild] += MpiNow - MpiBuildStart;
            MpiAfterBuild = MpiNow;
            BuildSucceeded = !Failed;
#ifdef RICH_MPI
            if(MadVoro::Voronoi3D<Vector3D>* const Engine = MadVoroEngineOf(Tess)) {
                if(!Failed)
                    CopyMadVoroTrace(*Engine, Trace, MeshDiagTraceNames(), TraceInconsistent);
                SetMadVoroTraceLevel(*Engine, 0);
            }
#else
            (void)Tess;
#endif
            AddDiagnostic(IndividualHydroWallTime() - Start);
        }

        void AddWait(MeshDiagRichValue Item, double Seconds) {
            Rich[Slot()][Item] += Seconds;
        }

        // The stable ID of every mesh point of this attempt (remote ghosts from their owners).  Collective.
        template<class View>
        void SyncGhostIds(Tessellation3D const& Tess, View const& MeshView, size_t CanonicalCount) {
            double const Start = IndividualHydroWallTime();
            if(CanonicalIds.size() != CanonicalCount) {
                CanonicalIds.resize(CanonicalCount);
                for(size_t Global = 0; Global < CanonicalCount; ++Global)
                    CanonicalIds[Global] = Cells[Global].ID;
            }
            size_t const Owned = std::min(MeshView.localSize(), Tess.GetPointNo());
            GhostIds.assign(Tess.GetPointNo(), std::numeric_limits<size_t>::max());
            for(size_t Local = 0; Local < Owned; ++Local)
                GhostIds[Local] = CanonicalIds[MeshView.localToGlobal(Local)];
            Tess.SyncPartialBuildDataReadOnly(GhostIds, CanonicalIds);
            AddDiagnostic(IndividualHydroWallTime() - Start);
        }

        template<class Record>
        bool StaleLocal(size_t Source, Record const& SourceRecord) {
            if(IdIndex == nullptr || Source >= CellFlags.size())
                return false;
            if(StaleLocalState.size() != CellFlags.size())
                StaleLocalState.assign(CellFlags.size(), -1);
            if(StaleLocalState[Source] < 0) {
                bool Stale = false;
                for(size_t Entry = 0; Entry < SourceRecord.neighbor_ids.size() && !Stale; ++Entry)
                    Stale = SourceRecord.neighbor_owners[Entry] == Rank &&
                        IdIndex->find(SourceRecord.neighbor_ids[Entry]) == IdIndex->end();
                StaleLocalState[Source] = Stale ? 1 : 0;
            }
            return StaleLocalState[Source] == 1;
        }

        // Facts about the expanding cell Source for a target cell with stable ID TargetId owned by TargetOwner.
        template<class RecordVector>
        unsigned SourceFlags(RecordVector const& Records, size_t Source, size_t TargetId, int TargetOwner,
            int& AttemptedOwner) {
            AttemptedOwner = -1;
            unsigned Flags = 0;
            unsigned char const Cell = Source < CellFlags.size() ? CellFlags[Source] : 0;
            if((Cell & CellDeferredBuilt) != 0)
                Flags |= SourceDeferredBuilt;
            if((Cell & CellUnbuiltPromotion) != 0)
                Flags |= SourceUnbuiltPromotion;
            if((Cell & CellAddedAtDepthOne) != 0)
                Flags |= SourceAddedAtDepthOne;
            if(Source >= Records.size() || Source >= Cells.size() || Records[Source].cell_id != Cells[Source].ID ||
               Records[Source].neighbor_ids.size() != Records[Source].neighbor_owners.size()) {
                Flags |= SourceRecordInvalid;
                if(Source < Records.size() && Records[Source].cell_id == std::numeric_limits<size_t>::max() &&
                   Records[Source].MissingReason == RecordMissingReleased)
                    Flags |= SourceRecordReleased;
                return Flags;
            }
            auto const& Record = Records[Source];
            bool Found = false;
            for(size_t Entry = 0; Entry < Record.neighbor_ids.size(); ++Entry)
                if(Record.neighbor_ids[Entry] == TargetId) {
                    Found = true;
                    AttemptedOwner = Record.neighbor_owners[Entry];
                    break;
                }
            if(Found) {
                Flags |= SourceRecordHasTarget;
                if(AttemptedOwner != TargetOwner)
                    Flags |= SourceOwnerMismatch;
                if(AttemptedOwner != Rank)
                    Flags |= SourceRecordOwnerRemote;
            } else if(StaleLocal(Source, Record))
                Flags |= SourceRecordStaleLocal;
            return Flags;
        }

        void PushPrimary(MeshAdditionEntry const& Entry) {
            if(Entry.Depth < 2 && Entry.Global < CellFlags.size())
                CellFlags[Entry.Global] |= CellAddedAtDepthOne;
            LastPrimary = Pending.size();
            Pending.push_back(Entry);
        }

        // Addition at the local expansion of Source (H: the frontier loop).
        template<class RecordVector>
        void RecordLocalAddition(RecordVector const& Records, size_t Global, unsigned char Depth, size_t Source) {
            MeshAdditionEntry Entry;
            Entry.Global = Global;
            Entry.Depth = Depth;
            Entry.Site = 0;
            Entry.SourceRank = Rank;
            Entry.SourceId = Source < Cells.size() ? Cells[Source].ID : std::numeric_limits<size_t>::max();
            Entry.SourceFlags = SourceFlags(Records, Source, Cells[Global].ID, Rank, Entry.AttemptedOwner);
            PushPrimary(Entry);
        }

        // Addition on a remote request; its source facts arrive with the tag exchange after the round.
        void RecordRemoteAddition(size_t Global, unsigned char Depth, int SourceRankIndex, size_t RequestIndex) {
            MeshAdditionEntry Entry;
            Entry.Global = Global;
            Entry.Depth = Depth;
            Entry.Site = 1;
            Entry.SourceRank = SourceRankIndex;
            Entry.RequestIndex = RequestIndex;
            PushPrimary(Entry);
        }

        // Batched cached support of the depth-one addition recorded last.
        void RecordSupportAddition(size_t Global) {
            MeshAdditionEntry Entry;
            Entry.Global = Global;
            Entry.Depth = 2;
            Entry.Site = 2;
            Entry.SourceRank = Rank;
            Entry.Parent = LastPrimary;
            if(LastPrimary < Pending.size())
                Entry.SourceId = Cells[Pending[LastPrimary].Global].ID;
            Pending.push_back(Entry);
        }

        void RecordPromotion(size_t Global, bool Remote, bool Built, unsigned char NewDepth) {
            if(Remote)
                ++Counts[Slot()][CountPromotionRemote];
            if(!Built && NewDepth < 2 && Global < CellFlags.size()) {
                CellFlags[Global] |= CellUnbuiltPromotion;
                ++Counts[Slot()][CountPromotionUnbuilt];
            }
        }

        // A request for remote ghost Ghost (owned by GhostOwner, not in its owner's target) from the expansion of
        // Source, sent as pair PairIndex to Owner.
        template<class RecordVector>
        void TagRemoteRequest(RecordVector const& Records, size_t Owner, size_t PairIndex, size_t Source, size_t Ghost,
            int GhostOwner) {
            size_t const TargetId = Ghost < GhostIds.size() ? GhostIds[Ghost] : std::numeric_limits<size_t>::max();
            int AttemptedOwner = -1;
            unsigned const Flags = TargetId == std::numeric_limits<size_t>::max() ? SourceUnknown :
                SourceFlags(Records, Source, TargetId, GhostOwner, AttemptedOwner);
            std::vector<size_t>& Tags = RemoteTags.at(Owner);
            Tags.push_back(PairIndex);
            Tags.push_back(static_cast<size_t>(Flags) | (static_cast<size_t>(AttemptedOwner + 1) << 32));
            Tags.push_back(Source < Cells.size() ? Cells[Source].ID : std::numeric_limits<size_t>::max());
        }

        // After a closure round: one exchange of the request tags (every rank), then the cause of every addition
        // of the round.  Collective.
        template<class RecordVector>
        void ExchangeTagsAndClassify(RecordVector const& Records) {
            double const Start = IndividualHydroWallTime();
#ifdef RICH_MPI
            std::vector<std::vector<size_t> > const Incoming = MPI_Exchange_all_to_all(RemoteTags, MPI_COMM_WORLD);
#else
            std::vector<std::vector<size_t> > const Incoming(RemoteTags.size());
#endif
            for(std::vector<size_t>& Tags : RemoteTags)
                Tags.clear();
            size_t const SlotIndex = Slot();
            for(size_t EntryIndex = 0; EntryIndex < Pending.size(); ++EntryIndex) {
                MeshAdditionEntry& Entry = Pending[EntryIndex];
                if(Entry.Site == 1 && Entry.SourceRank >= 0 &&
                   static_cast<size_t>(Entry.SourceRank) < Incoming.size()) {
                    std::vector<size_t> const& Tags = Incoming[static_cast<size_t>(Entry.SourceRank)];
                    size_t Low = 0;
                    size_t High = Tags.size() / 3;
                    while(Low < High) {
                        size_t const Middle = (Low + High) / 2;
                        if(Tags[3 * Middle] < Entry.RequestIndex)
                            Low = Middle + 1;
                        else
                            High = Middle;
                    }
                    if(Low < Tags.size() / 3 && Tags[3 * Low] == Entry.RequestIndex) {
                        Entry.SourceFlags = static_cast<unsigned>(Tags[3 * Low + 1] & 0xffffffffull);
                        Entry.AttemptedOwner = static_cast<int>(Tags[3 * Low + 1] >> 32) - 1;
                        Entry.SourceId = Tags[3 * Low + 2];
                    }
                }
                auto const Shadow = PreviousShadow.find(Entry.Global);
                bool const InShadow = Shadow != PreviousShadow.end() && Shadow->second <= Entry.Depth;
                bool const TargetNew = Entry.Global < Records.size() &&
                    Records[Entry.Global].cell_id == std::numeric_limits<size_t>::max() &&
                    Records[Entry.Global].MissingReason == RecordMissingAfterAmr;
                if(Entry.Site == 2 && Entry.Parent < EntryIndex)
                    Entry.Cause = InShadow ? MeshAdditionCause::DeferredBuiltPromotion : Pending[Entry.Parent].Cause;
                else
                    Entry.Cause = ClassifyMeshAddition(Entry.SourceFlags, InShadow, TargetNew, Entry.Depth);
                unsigned long long* const SlotCounts = Counts[SlotIndex];
                ++SlotCounts[static_cast<size_t>(Entry.Cause)];
                ++SlotCounts[CountSiteLocal + Entry.Site];
                ++SlotCounts[CountAdditions];
                if(InShadow)
                    ++SlotCounts[CountInPreviousShadow];
                Rich[SlotIndex][RichAdditions] += 1;
                if(!HaveExample || Attempt > ExampleAttempt) {
                    HaveExample = true;
                    ExampleAttempt = Attempt;
                    ExampleCount = 0;
                    Example[0] = Attempt;
                    Example[1] = Entry.Site;
                    Example[2] = static_cast<unsigned long long>(Entry.Cause);
                    Example[3] = Entry.Global < Cells.size() ? Cells[Entry.Global].ID : 0;
                    Example[4] = Entry.SourceId;
                    Example[5] = Entry.Depth;
                    Example[6] = static_cast<unsigned long long>(Rank);
                    Example[7] = static_cast<unsigned long long>(Entry.SourceRank < 0 ? 0 : Entry.SourceRank);
                    Example[8] = static_cast<unsigned long long>(Entry.AttemptedOwner + 1);
                }
                if(Attempt == ExampleAttempt)
                    ++ExampleCount;
            }
            Pending.clear();
            LastPrimary = std::numeric_limits<size_t>::max();
            AddDiagnostic(IndividualHydroWallTime() - Start);
        }

        // Target utility on the closed mesh: depths of remote ghosts from their owners, then the third-shell seeds a
        // depth <= 1 cell touches and the depth-two targets no depth <= 1 cell touches.  Collective.
        template<class View>
        void TargetUtility(Tessellation3D const& Tess, View const& MeshView, std::vector<unsigned char> const& Depth,
            std::vector<unsigned char> const* Shell, size_t CanonicalCount) {
            double const Start = IndividualHydroWallTime();
            size_t const Owned = std::min(MeshView.localSize(), Tess.GetPointNo());
            std::vector<unsigned char> MeshDepth(Tess.GetPointNo(), 255);
            for(size_t Local = 0; Local < Owned; ++Local)
                MeshDepth[Local] = Depth[MeshView.localToGlobal(Local)];
            Tess.SyncPartialBuildDataReadOnly(MeshDepth, Depth);
            std::vector<size_t> Neighbors;
            for(size_t Local = 0; Local < Owned; ++Local) {
                size_t const Global = MeshView.localToGlobal(Local);
                bool const ThirdShell = Shell != nullptr && Global < Shell->size() && (*Shell)[Global] == 3;
                if(!ThirdShell && Depth[Global] != 2)
                    continue;
                unsigned char Nearest = 255;
                Tess.GetNeighbors(Local, Neighbors);
                for(size_t Neighbor : Neighbors) {
                    size_t const NeighborGlobal = MeshView.meshLocalToGlobal(Neighbor);
                    unsigned char const NeighborDepth = NeighborGlobal < CanonicalCount ? Depth[NeighborGlobal] :
                        (Neighbor < MeshDepth.size() ? MeshDepth[Neighbor] : static_cast<unsigned char>(255));
                    Nearest = std::min(Nearest, NeighborDepth);
                }
                if(ThirdShell) {
                    ++Utility[0];
                    if(Depth[Global] <= 1 || Nearest <= 1)
                        ++Utility[1];
                }
                if(Depth[Global] == 2) {
                    ++Utility[2];
                    if(Nearest > 1)
                        ++Utility[3];
                }
            }
            AddDiagnostic(IndividualHydroWallTime() - Start);
        }
    };

    // Run-wide state: build counter, MadVoro name check, rank-0 values per event class (INDIVIDUAL_MESH_WINDOW,
    // name=sum/mean/p95/max) and, at level 2, every rank's detail of the slowest build of the current window.
    constexpr size_t MeshWindowQuantities = 7;
    char const* const MeshWindowNames[MeshWindowQuantities] = {"wall", "partial", "ghosts", "rounds", "closure",
        "avoidable", "diag"};
    constexpr size_t MeshDiagWindowBuilds = 100;

    // Numerator / Denominator when Denominator > 0, else Fallback.  The divisor is never zero: the TDE drivers enable
    // FE_DIVBYZERO | FE_INVALID traps and the compiler evaluates a guarded division before its guard.  Not inlined and
    // never called under a guard on Denominator: a caller's guard would let the compiler drop the substitute divisor.
    [[gnu::noinline]] double MeshDiagRatio(double Numerator, double Denominator, double Fallback) {
        double const Divisor = Denominator > 0 ? Denominator : 1.0;
        double const Ratio = Numerator / Divisor;
        return Denominator > 0 ? Ratio : Fallback;
    }

    struct MeshDiagRunState {
        size_t Builds = 0;
        // 0 not yet checked, 1 same names on every rank, -1 unavailable or different.
        int NamesState = 0;
        bool RankZero = false;
        std::map<std::string, std::array<std::vector<double>, MeshWindowQuantities> > Classes;
        size_t WindowBuilds = 0;
        double WindowSlowest = -1;
        size_t WindowSlowestBuild = 0;
        std::uint64_t WindowSlowestTick = 0;
        std::string WindowSlowestMesh;
        std::vector<double> WindowDetail;
        size_t DetailAttempts = 0;

        void PrintWindow(char const* Scope) const {
            for(auto const& Class : Classes) {
                std::ostringstream Line;
                Line << std::setprecision(5) << "INDIVIDUAL_MESH_WINDOW scope=" << Scope << " builds=" << Builds
                     << " class=" << Class.first << " count=" << Class.second[0].size();
                for(size_t Quantity = 0; Quantity < MeshWindowQuantities; ++Quantity) {
                    std::vector<double> Values = Class.second[Quantity];
                    double Sum = 0;
                    for(double Value : Values)
                        Sum += Value;
                    std::sort(Values.begin(), Values.end());
                    double const Mean = MeshDiagRatio(Sum, static_cast<double>(Values.size()), 0.0);
                    double const P95 = Values.empty() ? 0.0 : Values[std::min(Values.size() - 1,
                        static_cast<size_t>(std::ceil(0.95 * static_cast<double>(Values.size()))) - 1)];
                    double const Maximum = Values.empty() ? 0.0 : Values.back();
                    Line << " " << MeshWindowNames[Quantity] << "=" << Sum << "/" << Mean << "/" << P95 << "/"
                         << Maximum;
                }
                std::cout << Line.str() << std::endl;
            }
        }

        ~MeshDiagRunState() {
            if(RankZero && Builds > 0)
                PrintWindow("end_of_run");
        }
    };

    MeshDiagRunState& MeshDiagState() {
        static MeshDiagRunState State;
        return State;
    }

    struct MeshDiagValueRank {
        double Value;
        int Rank;
    };

    // After every event-mesh build at RICH_INDIVIDUAL_MESH_TRACE >= 1; every rank calls it, once per build, after
    // ReportIndividualMeshBuild.  Reductions only (MAXLOC to choose the largest-target, least-slack and busiest ranks
    // and the representative addition; MAX and SUM of the per-attempt values; SUM of the counts; XOR of the
    // digests; at level 2 a gather every 100 builds).  Rank 0 prints INDIVIDUAL_MESH_GHOST_ROUNDS and
    // INDIVIDUAL_MESH_CAUSES for builds with a partial attempt, and INDIVIDUAL_MESH_WINDOW every 100 builds.
    void ReportIndividualMeshDiagnostics(IndividualMeshDiagnostics& Diag, IndividualMeshBuildRecord const& Record,
        IndividualMeshSeedDiagnostics const* Seed, char const* Stage, double Seconds, std::uint64_t EventTick) {
        MeshDiagRunState& State = MeshDiagState();
        int const RankIndex = Diag.Rank;
        int const Ranks = Diag.RankCount;
        State.RankZero = RankIndex == 0;
        size_t const Build = ++State.Builds;
        std::string const StageText(Stage);
        std::string const Mesh = StageText.find("first-half") == std::string::npos ? "event" :
            (StageText.find("shadow") == std::string::npos ? "first_half" : "first_half_shadow");
        MadVoroTraceNames const& Names = MeshDiagTraceNames();

        // MadVoro names: checked once across ranks; the block is left out while unchecked or if they differ.
        if(State.NamesState == 0) {
            if(!HasPartialBuildTrace<MadVoro::Voronoi3D<Vector3D> >::value)
                State.NamesState = -1;
            else {
                bool const HaveNames = Names.HavePrepare && Names.HaveRound;
                std::uint64_t const Hash = HaveNames ? MeshDiagNamesHash(Names) : 0;
                unsigned long long Check[3] = {Hash, ~Hash, HaveNames ? 0ull : 1ull};
#ifdef RICH_MPI
                MPI_Allreduce(MPI_IN_PLACE, Check, 3, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
#endif
                if(Check[2] == 0) {
                    State.NamesState = Check[0] == ~Check[1] ? 1 : -1;
                    if(State.NamesState < 0 && RankIndex == 0)
                        std::cout << "INDIVIDUAL_MESH_GHOST_ROUNDS warning=madvoro_trace_names_differ_across_ranks"
                                  << std::endl;
                }
            }
        }
        bool const UseTrace = State.NamesState == 1;
        size_t const PrepareCount = UseTrace ? Names.Prepare.size() : 0;
        size_t const RoundCount = UseTrace ? Names.Round.size() : 0;
        // Traced attempts, inconsistency, rounds per traced attempt: agreed by MAX.
        int Shape[2 + MeshDiagSlots] = {};
        if(UseTrace) {
            Shape[0] = static_cast<int>(Diag.Trace.size());
            Shape[1] = Diag.TraceInconsistent ? 1 : 0;
            for(size_t Attempt = 0; Attempt < Diag.Trace.size() && Attempt < MeshDiagSlots; ++Attempt)
                Shape[2 + Attempt] = static_cast<int>(Diag.Trace[Attempt].Rounds.size());
#ifdef RICH_MPI
            MPI_Allreduce(MPI_IN_PLACE, Shape, static_cast<int>(2 + MeshDiagSlots), MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
        }
        bool const TraceUsable = UseTrace && Shape[1] == 0;
        size_t const TracedAttempts = TraceUsable ? std::min(static_cast<size_t>(Shape[0]), MeshDiagSlots) : 0;

        // MadVoro fields (PartialBuildTrace.hpp, impl_meshdiag_madvoro.md): digests (names ending "_digest") are
        // combined as integers, never averaged; exposed wait is the listed waits and barriers plus the idle drain
        // estimated from the sampled passes, drain_s * sampled_empty_s / (sampled_empty_s + sampled_productive_s), per
        // batch kind; the idle estimate needs 30 drain samples per executed batch (samples / *_batch_run).
        auto IndexOf = [](std::vector<std::string> const& List, std::string const& Name) {
            auto const Found = std::find(List.begin(), List.end(), Name);
            return Found == List.end() ? std::numeric_limits<size_t>::max() :
                static_cast<size_t>(Found - List.begin());
        };
        std::vector<unsigned char> PrepareWait(PrepareCount, 0);
        std::vector<unsigned char> PrepareDigest(PrepareCount, 0);
        std::vector<unsigned char> RoundWait(RoundCount, 0);
        std::vector<size_t> DigestPositions;
        for(size_t Item = 0; Item < PrepareCount; ++Item) {
            std::string const& Name = Names.Prepare[Item];
            PrepareDigest[Item] = Name.size() >= 7 && Name.compare(Name.size() - 7, 7, "_digest") == 0 ? 1 : 0;
            if(PrepareDigest[Item] != 0)
                DigestPositions.push_back(Item);
        }
        for(char const* Name : {"prep_reduce_wait_s", "ghost_entry_vote_wait_s", "vor_centroid_sync_barrier_s",
                "vor_volume_exchange_barrier_s"}) {
            size_t const Item = IndexOf(Names.Prepare, Name);
            if(Item < PrepareCount)
                PrepareWait[Item] = 1;
        }
        for(char const* Name : {"vote_wait_s", "small_ctor_barrier_s", "big_ctor_barrier_s", "small_teardown_s",
                "big_teardown_s", "small_final_barrier_s", "big_final_barrier_s"}) {
            size_t const Item = IndexOf(Names.Round, Name);
            if(Item < RoundCount)
                RoundWait[Item] = 1;
        }
        // Per batch kind (small, big): drain_s, sampled empty seconds, sampled productive seconds, sampled empty and
        // productive passes, drain passes, executed batches.
        size_t Drain[2][7];
        bool DrainFieldsFound = UseTrace;
        for(size_t Kind = 0; Kind < 2; ++Kind) {
            std::string const Prefix = Kind == 0 ? "small_" : "big_";
            char const* const Fields[7] = {"drain_s", "drain_sampled_empty_s", "drain_sampled_productive_s",
                "drain_sampled_empty", "drain_sampled_productive", "drain_polls", "batch_run"};
            for(size_t Field = 0; Field < 7; ++Field) {
                Drain[Kind][Field] = IndexOf(Names.Round, Prefix + Fields[Field]);
                DrainFieldsFound = DrainFieldsFound && Drain[Kind][Field] < RoundCount;
            }
        }
        // Derived per round: exposed wait, idle drain, drain samples per executed batch (the smaller kind; a huge
        // value when no batch ran) and drain sampling coverage (sampled / passes, 0 without passes).
        constexpr size_t RoundDerived = 4;
        constexpr double NoBatches = 1e300;

        // Flat per-rank values: the per-slot block, then per traced attempt the prepare values, their wait sum, and
        // per round the values and the derived ones.
        size_t const RichLength = MeshDiagSlots * RichValueCount;
        std::vector<size_t> AttemptOffset(TracedAttempts + 1, RichLength);
        for(size_t Attempt = 0; Attempt < TracedAttempts; ++Attempt)
            AttemptOffset[Attempt + 1] = AttemptOffset[Attempt] + PrepareCount + 1 +
                static_cast<size_t>(Shape[2 + Attempt]) * (RoundCount + RoundDerived);
        size_t const Length = AttemptOffset[TracedAttempts];
        std::vector<double> Local(Length, 0.0);
        double MadVoroWait[MeshDiagSlots] = {};
        for(size_t Attempt = 0; Attempt < TracedAttempts && Attempt < Diag.Trace.size(); ++Attempt) {
            MadVoroAttemptCopy const& Copy = Diag.Trace[Attempt];
            size_t const Offset = AttemptOffset[Attempt];
            double PrepareWaitSum = 0;
            for(size_t Item = 0; Item < PrepareCount && Item < Copy.Prepare.size(); ++Item) {
                if(PrepareDigest[Item] != 0)
                    continue;
                Local[Offset + Item] = Copy.Prepare[Item];
                if(PrepareWait[Item] != 0)
                    PrepareWaitSum += Copy.Prepare[Item];
            }
            Local[Offset + PrepareCount] = PrepareWaitSum;
            MadVoroWait[Attempt] += PrepareWaitSum;
            size_t const Rounds = static_cast<size_t>(Shape[2 + Attempt]);
            for(size_t Round = 0; Round < Rounds && Round < Copy.Rounds.size(); ++Round) {
                std::vector<double> const& Values = Copy.Rounds[Round];
                if(Values.size() < RoundCount)
                    continue;
                size_t const RoundOffset = Offset + PrepareCount + 1 + Round * (RoundCount + RoundDerived);
                double WaitSum = 0;
                for(size_t Item = 0; Item < RoundCount; ++Item) {
                    Local[RoundOffset + Item] = Values[Item];
                    if(RoundWait[Item] != 0)
                        WaitSum += Values[Item];
                }
                double IdleDrain = 0;
                double SamplesPerBatch = NoBatches;
                double Sampled = 0;
                double Passes = 0;
                if(DrainFieldsFound)
                    for(size_t Kind = 0; Kind < 2; ++Kind) {
                        double const SampledSeconds = Values[Drain[Kind][1]] + Values[Drain[Kind][2]];
                        double const DrainProduct = Values[Drain[Kind][0]] * Values[Drain[Kind][1]];
                        IdleDrain += MeshDiagRatio(DrainProduct, SampledSeconds, 0.0);
                        double const KindSampled = Values[Drain[Kind][3]] + Values[Drain[Kind][4]];
                        SamplesPerBatch = std::min(SamplesPerBatch,
                            MeshDiagRatio(KindSampled, Values[Drain[Kind][6]], NoBatches));
                        Sampled += KindSampled;
                        Passes += Values[Drain[Kind][5]];
                    }
                Local[RoundOffset + RoundCount] = WaitSum + IdleDrain;
                Local[RoundOffset + RoundCount + 1] = IdleDrain;
                Local[RoundOffset + RoundCount + 2] = SamplesPerBatch;
                Local[RoundOffset + RoundCount + 3] = MeshDiagRatio(Sampled, Passes, 0.0);
                MadVoroWait[Attempt] += WaitSum + IdleDrain;
            }
        }
        double TotalWait = 0;
        for(size_t Slot = 0; Slot < MeshDiagSlots; ++Slot) {
            double* const Values = Diag.Rich[Slot];
            Values[RichWaitTotal] = Values[RichWaitSync] + Values[RichWaitExchange] + Values[RichWaitAgree] +
                MadVoroWait[Slot];
            TotalWait += Values[RichWaitTotal];
            std::copy(Values, Values + RichValueCount,
                Local.begin() + static_cast<std::ptrdiff_t>(Slot * RichValueCount));
        }

        // Largest final target, least total wait, busiest rank (the H:560 sum, same terms and order) and the
        // representative addition (latest attempt with additions, then most additions in it).
        MeshDiagValueRank Chosen[4] = {
            {static_cast<double>(Record.final_target), RankIndex},
            {-TotalWait, RankIndex},
            {Record.stage_seconds[1] + Record.stage_seconds[2] + Record.stage_seconds[3] + Record.stage_seconds[6],
                RankIndex},
            {Diag.HaveExample ? static_cast<double>(Diag.ExampleAttempt) * 4294967296.0 +
                static_cast<double>(std::min<unsigned long long>(Diag.ExampleCount, 4294967295ull)) : -1.0,
                RankIndex}};
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, Chosen, 4, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
#endif
        int const TargetRank = Chosen[0].Rank;
        int const SlackRank = Chosen[1].Rank;
        int const BusyRank = Chosen[2].Rank;
        int const ExampleRank = Chosen[3].Value >= 0 ? Chosen[3].Rank : -1;

        // Maxima (and minima as negated maxima) on every rank; sums and the three chosen ranks' values on rank 0.
        constexpr size_t ExtraCount = 7;
        double const Closure = Seconds - Record.partial_seconds - Record.full_seconds - Record.mapping_seconds -
            Record.DiagnosticSeconds;
        double const Extras[ExtraCount] = {Seconds, Record.partial_seconds, Record.full_seconds,
            Record.DiagnosticSeconds, Closure, Record.stage_seconds[5], Record.ghost_rounds};
        std::vector<double> Maxima(2 * Length + ExtraCount);
        for(size_t Item = 0; Item < Length; ++Item) {
            Maxima[Item] = Local[Item];
            Maxima[Length + Item] = -Local[Item];
        }
        std::copy(Extras, Extras + ExtraCount, Maxima.begin() + static_cast<std::ptrdiff_t>(2 * Length));
        std::vector<double> Sums(4 * Length, 0.0);
        for(size_t Item = 0; Item < Length; ++Item) {
            Sums[Item] = Local[Item];
            if(RankIndex == TargetRank)
                Sums[Length + Item] = Local[Item];
            if(RankIndex == SlackRank)
                Sums[2 * Length + Item] = Local[Item];
            if(RankIndex == BusyRank)
                Sums[3 * Length + Item] = Local[Item];
        }
        constexpr size_t CountLength = MeshDiagSlots * CountValueCount;
        constexpr size_t SeedLength = MeshSeedLayers * SeedCountValues + 1;
        constexpr size_t UtilityOffset = CountLength + SeedLength;
        constexpr size_t ExampleOffset = UtilityOffset + 4;
        std::vector<unsigned long long> Integers(ExampleOffset + 9, 0);
        std::copy(&Diag.Counts[0][0], &Diag.Counts[0][0] + CountLength, Integers.begin());
        if(Seed != nullptr) {
            std::copy(&Seed->Layers[0][0], &Seed->Layers[0][0] + MeshSeedLayers * SeedCountValues,
                Integers.begin() + static_cast<std::ptrdiff_t>(CountLength));
            Integers[CountLength + MeshSeedLayers * SeedCountValues] = Seed->HaloCells;
        }
        std::copy(Diag.Utility, Diag.Utility + 4, Integers.begin() + static_cast<std::ptrdiff_t>(UtilityOffset));
        if(RankIndex == ExampleRank)
            std::copy(Diag.Example, Diag.Example + 9, Integers.begin() + static_cast<std::ptrdiff_t>(ExampleOffset));
        std::vector<unsigned long long> Digests(TracedAttempts * DigestPositions.size(), 0);
        for(size_t Attempt = 0; Attempt < TracedAttempts && Attempt < Diag.Trace.size(); ++Attempt)
            for(size_t Item = 0; Item < DigestPositions.size(); ++Item)
                if(DigestPositions[Item] < Diag.Trace[Attempt].Prepare.size())
                    Digests[Attempt * DigestPositions.size() + Item] =
                        MeshDiagDigestBits(Diag.Trace[Attempt].Prepare[DigestPositions[Item]], RankIndex);
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, Maxima.data(), static_cast<int>(Maxima.size()), MPI_DOUBLE, MPI_MAX,
            MPI_COMM_WORLD);
        bool const Root = RankIndex == 0;
        if(!Sums.empty())
            MPI_Reduce(Root ? MPI_IN_PLACE : Sums.data(), Root ? Sums.data() : nullptr, static_cast<int>(Sums.size()),
                MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(Root ? MPI_IN_PLACE : Integers.data(), Root ? Integers.data() : nullptr,
            static_cast<int>(Integers.size()), MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        if(!Digests.empty())
            MPI_Reduce(Root ? MPI_IN_PLACE : Digests.data(), Root ? Digests.data() : nullptr,
                static_cast<int>(Digests.size()), MPI_UNSIGNED_LONG_LONG, MPI_BXOR, 0, MPI_COMM_WORLD);
#endif
        double const SecondsMax = Maxima[2 * Length];

        // Level 2: keep this rank's detail if this is the slowest build of the window (agreed: SecondsMax is a
        // MAX over ranks); every 100 builds rank 0 gathers and prints it.
        if(Diag.Level >= 2) {
            ++State.WindowBuilds;
            if(SecondsMax > State.WindowSlowest) {
                State.WindowSlowest = SecondsMax;
                State.WindowSlowestBuild = Build;
                State.WindowSlowestTick = EventTick;
                State.WindowSlowestMesh = Mesh;
                State.DetailAttempts = TracedAttempts;
                std::vector<double>& Detail = State.WindowDetail;
                Detail.assign(Local.begin(), Local.begin() + static_cast<std::ptrdiff_t>(RichLength));
                for(size_t Item = 0; Item < CountLength; ++Item)
                    Detail.push_back(static_cast<double>((&Diag.Counts[0][0])[Item]));
                for(size_t Item = 0; Item + 1 < SeedLength; ++Item)
                    Detail.push_back(Seed != nullptr ? static_cast<double>((&Seed->Layers[0][0])[Item]) : 0.0);
                Detail.push_back(Seed != nullptr ? static_cast<double>(Seed->HaloCells) : 0.0);
                for(size_t Item = 0; Item < 4; ++Item)
                    Detail.push_back(static_cast<double>(Diag.Utility[Item]));
                for(size_t Attempt = 0; Attempt < TracedAttempts; ++Attempt) {
                    size_t const Offset = AttemptOffset[Attempt];
                    for(size_t Item = 0; Item <= PrepareCount; ++Item) {
                        bool const Digest = Item < PrepareCount && PrepareDigest[Item] != 0;
                        Detail.push_back(Digest && Attempt < Diag.Trace.size() &&
                            Item < Diag.Trace[Attempt].Prepare.size() ? Diag.Trace[Attempt].Prepare[Item] :
                            Local[Offset + Item]);
                    }
                    size_t const Rounds = static_cast<size_t>(Shape[2 + Attempt]);
                    // Sums over the rounds of the values, the exposed wait and the idle drain.
                    for(size_t Item = 0; Item < RoundCount + 2; ++Item) {
                        double Sum = 0;
                        for(size_t Round = 0; Round < Rounds; ++Round)
                            Sum += Local[Offset + PrepareCount + 1 + Round * (RoundCount + RoundDerived) + Item];
                        Detail.push_back(Sum);
                    }
                }
            }
            if(State.WindowBuilds >= MeshDiagWindowBuilds) {
                size_t const DetailLength = State.WindowDetail.size();
                std::vector<double> All(RankIndex == 0 ? DetailLength * static_cast<size_t>(Ranks) : 0);
#ifdef RICH_MPI
                MPI_Gather(State.WindowDetail.data(), static_cast<int>(DetailLength), MPI_DOUBLE,
                    RankIndex == 0 ? All.data() : nullptr, static_cast<int>(DetailLength), MPI_DOUBLE, 0,
                    MPI_COMM_WORLD);
#else
                All = State.WindowDetail;
#endif
                if(RankIndex == 0)
                    for(int Source = 0; Source < Ranks; ++Source) {
                        double const* const Values = All.data() + static_cast<size_t>(Source) * DetailLength;
                        std::ostringstream Line;
                        Line << std::setprecision(4) << "INDIVIDUAL_MESH_RANK_DETAIL window_end=" << Build
                             << " build=" << State.WindowSlowestBuild << " event_tick=" << State.WindowSlowestTick
                             << " mesh=" << State.WindowSlowestMesh << " seconds_max=" << State.WindowSlowest
                             << " rank=" << Source;
                        for(size_t Slot = 0; Slot < MeshDiagSlots; ++Slot) {
                            Line << " rich_a" << Slot + 1 << "=";
                            for(size_t Item = 0; Item < RichValueCount; ++Item)
                                Line << (Item > 0 ? "," : "") << MeshDiagRichNames[Item] << ":"
                                     << Values[Slot * RichValueCount + Item];
                        }
                        size_t Offset = RichLength;
                        for(size_t Slot = 0; Slot < MeshDiagSlots; ++Slot) {
                            Line << " counts_a" << Slot + 1 << "=";
                            for(size_t Item = 0; Item < CountValueCount; ++Item)
                                Line << (Item > 0 ? "," : "") << (Item < MeshCauseCount ? MeshCauseNames[Item] :
                                    MeshDiagCountNames[Item - MeshCauseCount]) << ":"
                                     << static_cast<unsigned long long>(Values[Offset + Slot * CountValueCount + Item]);
                        }
                        Offset += CountLength;
                        for(size_t Layer = 0; Layer < MeshSeedLayers; ++Layer) {
                            Line << " seed_l" << Layer + 1 << "=";
                            for(size_t Item = 0; Item < SeedCountValues; ++Item)
                                Line << (Item > 0 ? "," : "") << MeshSeedNames[Item] << ":"
                                     << static_cast<unsigned long long>(
                                            Values[Offset + Layer * SeedCountValues + Item]);
                        }
                        Offset += SeedLength;
                        Line << " seed_halo=" << static_cast<unsigned long long>(Values[Offset - 1]);
                        Line << " utility=shell3_seeds:" << static_cast<unsigned long long>(Values[Offset])
                             << ",shell3_needed:" << static_cast<unsigned long long>(Values[Offset + 1])
                             << ",depth2:" << static_cast<unsigned long long>(Values[Offset + 2])
                             << ",depth2_unneeded:" << static_cast<unsigned long long>(Values[Offset + 3]);
                        Offset += 4;
                        for(size_t Attempt = 0; Attempt < State.DetailAttempts; ++Attempt) {
                            Line << " madvoro_a" << Attempt + 1 << "=";
                            for(size_t Item = 0; Item <= PrepareCount; ++Item) {
                                Line << (Item > 0 ? "," : "")
                                     << (Item < PrepareCount ? Names.Prepare[Item] : std::string("prepare_wait"))
                                     << ":";
                                if(Item < PrepareCount && PrepareDigest[Item] != 0)
                                    Line << MeshDiagHex(MeshDiagDigestInteger(Values[Offset + Item]));
                                else
                                    Line << Values[Offset + Item];
                            }
                            Offset += PrepareCount + 1;
                            for(size_t Item = 0; Item < RoundCount + 2; ++Item)
                                Line << "," << (Item < RoundCount ? Names.Round[Item] :
                                    std::string(Item == RoundCount ? "exposed_wait" : "idle_drain")) << "_rounds:"
                                     << Values[Offset + Item];
                            Offset += RoundCount + 2;
                        }
                        std::cout << Line.str() << std::endl;
                    }
                State.WindowBuilds = 0;
                State.WindowSlowest = -1;
                State.WindowDetail.clear();
            }
        }
        if(RankIndex != 0)
            return;

        // Shadow drain verdict: attempt k + 2 was avoidable when the shadow ran at attempt k, attempt k + 1 added
        // cells (so it triggered attempt k + 2), all of them lie in D_k, and nothing else could have triggered it
        // (without re-expansion a remote promotion also rebuilds).  Priced at attempt k + 2's own wall (max).
        size_t const Attempts = Diag.Attempt;
        auto CountOf = [&Integers](size_t AttemptNumber, size_t Item) {
            return Integers[(AttemptNumber - 1) * CountValueCount + Item];
        };
        size_t AvoidableAttempts = 0;
        double AvoidableSeconds = 0;
        std::string AvoidableAt;
        for(size_t K = 1; K + 2 <= std::min(Attempts, MeshDiagSlots); ++K) {
            unsigned long long const Added = CountOf(K + 1, CountAdditions);
            bool const OtherTrigger = !Diag.ClosureReexpand && CountOf(K + 1, CountPromotionRemote) > 0;
            if(CountOf(K, CountShadowRan) > 0 && Added > 0 && CountOf(K + 1, CountInPreviousShadow) == Added &&
               !OtherTrigger) {
                ++AvoidableAttempts;
                AvoidableSeconds += Maxima[(K + 1) * RichValueCount + RichWall];
                AvoidableAt += (AvoidableAt.empty() ? "" : ",") + std::to_string(K + 2);
            }
        }

        std::string const Result(Record.result);
        std::string const Reason(Record.reason);
        std::string const Class = Mesh + "_" + (Result == "partial" ?
            "p" + std::to_string(std::min(Attempts, MeshDiagSlots)) :
            (Reason.find("threshold") != std::string::npos ? std::string("full_threshold") : std::string("full")));
        auto& ClassValues = State.Classes[Class];
        double const WindowValues[MeshWindowQuantities] = {SecondsMax, Maxima[2 * Length + 1],
            Maxima[2 * Length + 5], Maxima[2 * Length + 6], Maxima[2 * Length + 4], AvoidableSeconds,
            Maxima[2 * Length + 3]};
        for(size_t Quantity = 0; Quantity < MeshWindowQuantities; ++Quantity)
            ClassValues[Quantity].push_back(WindowValues[Quantity]);

        if(Attempts > 0) {
            // min/mean/max/T/S/B (T largest target, S least slack, B busiest rank); one number when all six agree.
            auto Six = [&](std::ostringstream& Line, size_t Index) {
                double const Values[6] = {-Maxima[Length + Index], Sums[Index] / static_cast<double>(Ranks),
                    Maxima[Index], Sums[Length + Index], Sums[2 * Length + Index], Sums[3 * Length + Index]};
                if(std::all_of(Values + 1, Values + 6, [&Values](double Value) { return Value == Values[0]; })) {
                    Line << Values[0];
                    return;
                }
                Line << Values[0] << "/" << Values[1] << "/" << Values[2] << "/" << Values[3] << "/" << Values[4] << "/"
                     << Values[5];
            };
            for(size_t Slot = 0; Slot < std::min(Attempts, MeshDiagSlots); ++Slot) {
                bool const Traced = Slot < TracedAttempts;
                size_t const Rounds = static_cast<size_t>(Maxima[Slot * RichValueCount + RichGhostRounds]);
                size_t const TracedRounds = Traced ? static_cast<size_t>(Shape[2 + Slot]) : 0;
                std::ostringstream Line;
                Line << std::setprecision(4) << "INDIVIDUAL_MESH_GHOST_ROUNDS build=" << Build << " event_tick="
                     << EventTick << " mesh=" << Mesh << " attempt=" << Slot + 1
                     << (Slot + 1 == MeshDiagSlots && Attempts > MeshDiagSlots ? "+" : "")
                     << " round=summary rank_target=" << TargetRank << " rank_least_slack=" << SlackRank
                     << " rank_busiest=" << BusyRank << " traced=" << (Traced ? 1 : 0) << " rounds=" << Rounds
                     << " traced_rounds=" << TracedRounds << " coverage="
                     << MeshDiagRatio(static_cast<double>(std::min(TracedRounds, Rounds)), static_cast<double>(Rounds),
                         1.0)
                     << " rich=";
                for(size_t Item = 0; Item < RichValueCount; ++Item) {
                    Line << (Item > 0 ? "," : "") << MeshDiagRichNames[Item] << ":";
                    Six(Line, Slot * RichValueCount + Item);
                }
                if(Traced) {
                    size_t const Offset = AttemptOffset[Slot];
                    Line << " prepare=";
                    for(size_t Item = 0; Item < PrepareCount; ++Item) {
                        if(PrepareDigest[Item] != 0)
                            continue;
                        Line << Names.Prepare[Item] << ":";
                        Six(Line, Offset + Item);
                        Line << ",";
                    }
                    Line << "prepare_wait:";
                    Six(Line, Offset + PrepareCount);
                    if(!DigestPositions.empty()) {
                        Line << " digests=";
                        for(size_t Item = 0; Item < DigestPositions.size(); ++Item)
                            Line << (Item > 0 ? "," : "") << Names.Prepare[DigestPositions[Item]] << ":"
                                 << MeshDiagHex(Digests[Slot * DigestPositions.size() + Item]);
                    }
                }
                std::cout << Line.str() << std::endl;
                for(size_t Round = 0; Round < TracedRounds; ++Round) {
                    size_t const RoundOffset = AttemptOffset[Slot] + PrepareCount + 1 +
                        Round * (RoundCount + RoundDerived);
                    std::ostringstream RoundLine;
                    RoundLine << std::setprecision(4) << "INDIVIDUAL_MESH_GHOST_ROUNDS build=" << Build
                              << " event_tick=" << EventTick << " mesh=" << Mesh << " attempt=" << Slot + 1
                              << " round=" << Round + 1 << " exposed_wait=";
                    Six(RoundLine, RoundOffset + RoundCount);
                    RoundLine << " idle_drain=";
                    Six(RoundLine, RoundOffset + RoundCount + 1);
                    // Fewest drain samples per executed batch on any rank that ran a batch; the idle estimate is
                    // unavailable below 30.
                    double const SamplesMin = -Maxima[Length + RoundOffset + RoundCount + 2];
                    RoundLine << " drain_samples_per_batch_min=";
                    if(SamplesMin >= NoBatches)
                        RoundLine << "none idle_estimate=no_batches";
                    else
                        RoundLine << SamplesMin << " idle_estimate=" << (SamplesMin >= 30 ? "ok" : "unavailable");
                    RoundLine << " drain_coverage=";
                    Six(RoundLine, RoundOffset + RoundCount + 3);
                    RoundLine << " values=";
                    for(size_t Item = 0; Item < RoundCount; ++Item) {
                        RoundLine << (Item > 0 ? "," : "") << Names.Round[Item] << ":";
                        Six(RoundLine, RoundOffset + Item);
                    }
                    std::cout << RoundLine.str() << std::endl;
                }
            }

            std::ostringstream Line;
            Line << std::setprecision(4) << "INDIVIDUAL_MESH_CAUSES build=" << Build << " event_tick=" << EventTick
                 << " mesh=" << Mesh << " result=" << Result << " attempts=" << Attempts
                 << " reexpand=" << (Diag.ClosureReexpand ? 1 : 0);
            for(size_t Slot = 0; Slot < std::min(Attempts, MeshDiagSlots); ++Slot) {
                Line << " a" << Slot + 1 << "=add:" << Integers[Slot * CountValueCount + CountAdditions];
                for(size_t Item = 0; Item < CountValueCount; ++Item) {
                    if(Item == CountAdditions)
                        continue;
                    unsigned long long const Value = Integers[Slot * CountValueCount + Item];
                    // Every rank counts the shadow drain it entered: printed as a flag.
                    Line << "," << (Item < MeshCauseCount ? MeshCauseNames[Item] :
                        MeshDiagCountNames[Item - MeshCauseCount]) << ":"
                         << (Item == CountShadowRan ? (Value > 0 ? 1ull : 0ull) : Value);
                }
            }
            Line << " avoidable_attempts=" << AvoidableAttempts << " avoidable_seconds=" << AvoidableSeconds
                 << " avoidable_at=" << (AvoidableAt.empty() ? std::string("none") : AvoidableAt);
            if(Seed != nullptr) {
                for(size_t Layer = 0; Layer < MeshSeedLayers; ++Layer) {
                    Line << " seed_l" << Layer + 1 << "=";
                    for(size_t Item = 0; Item < SeedCountValues; ++Item)
                        Line << (Item > 0 ? "," : "") << MeshSeedNames[Item] << ":"
                             << Integers[CountLength + Layer * SeedCountValues + Item];
                }
                Line << " seed_halo=" << Integers[CountLength + MeshSeedLayers * SeedCountValues];
            } else
                Line << " seed=none";
            Line << " utility=shell3_seeds:" << Integers[UtilityOffset] << ",shell3_needed:"
                 << Integers[UtilityOffset + 1] << ",depth2:" << Integers[UtilityOffset + 2] << ",depth2_unneeded:"
                 << Integers[UtilityOffset + 3];
            if(ExampleRank >= 0) {
                unsigned long long const* const Example = Integers.data() + ExampleOffset;
                static char const* const SiteNames[3] = {"local", "remote", "support"};
                Line << " example=attempt:" << Example[0] << ",site:" << SiteNames[std::min<unsigned long long>(
                    Example[1], 2)] << ",cause:" << MeshCauseNames[std::min<unsigned long long>(Example[2],
                    MeshCauseCount - 1)] << ",added_id:" << Example[3] << ",depth:" << Example[5] << ",owner:"
                     << Example[6] << ",src_id:" << Example[4] << ",src_rank:" << Example[7] << ",attempted_owner:"
                     << static_cast<long long>(Example[8]) - 1 << ",rank_additions:"
                     << static_cast<unsigned long long>(std::fmod(Chosen[3].Value, 4294967296.0));
            } else
                Line << " example=none";
            std::cout << Line.str() << std::endl;
        }
        if(Build % MeshDiagWindowBuilds == 0)
            State.PrintWindow("cumulative");
    }

	// Adaptive per-rank closure threshold.  After every event-mesh build: the
	// max over ranks of the partial-attempt and full-build times and of the
	// target fraction (one MPI_MAX), then exponentially weighted updates
	// (factor 0.9, about ten builds of memory) of a linear fit of the time per
	// partial attempt against the largest per-rank target fraction f, of the
	// attempts per partial build, and of the full-build time.  The threshold is
	// the f at which attempts x (a + b f) equals the full-build time, clamped
	// to [0.05, 1]; it moves with the measured costs both ways.  Not counted:
	// the cheaper downstream work on a partial mesh (~0.2 s per TDE event
	// measured), which makes the rule favour full builds.  Collective.
	template<class Model>
	void UpdateIndividualPartialCostModel(Model& model,
		IndividualMeshBuildRecord const& record, size_t canonical_count,
		double threshold, std::uint64_t event_tick)
	{
		double const owned = std::max(1.0, static_cast<double>(canonical_count));
		double maxima[3] = {record.partial_seconds, record.full_seconds,
			static_cast<double>(record.final_target) / owned};
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, maxima, 3, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
		constexpr double decay = 0.9;
		bool const partial = std::strcmp(record.result, "partial") == 0;
		if(record.attempts > 0 && maxima[0] > 0)
		{
			double const x = maxima[2];
			double const y = maxima[0] / static_cast<double>(record.attempts);
			model.w = decay * model.w + 1;
			model.x = decay * model.x + x;
			model.xx = decay * model.xx + x * x;
			model.y = decay * model.y + y;
			model.xy = decay * model.xy + x * y;
			model.attempts = decay * model.attempts +
				static_cast<double>(record.attempts);
			model.attempts_w = decay * model.attempts_w + 1;
			++model.partial_samples;
		}
		if(!partial && maxima[1] > 0)
		{
			model.full = decay * model.full + maxima[1];
			model.full_w = decay * model.full_w + 1;
			++model.full_samples;
		}
		if(model.partial_samples < 4 || model.full_samples < 2)
			return;
		double const full_cost = model.full / model.full_w;
		double const attempts = model.attempts / model.attempts_w;
		double const denominator = model.w * model.xx - model.x * model.x;
		double const slope = denominator > 1e-12 * model.w * model.w ?
			(model.w * model.xy - model.x * model.y) / denominator : 0;
		double const intercept = (model.y - slope * model.x) / model.w;
		double fraction = 1.0;
		if(slope > 0)
			fraction = (full_cost / attempts - intercept) / slope;
		else if(attempts * intercept > full_cost)
			fraction = 0.05;
		fraction = std::min(1.0, std::max(0.05, fraction));
		double const previous = model.fraction > 0 ? model.fraction : threshold;
		model.fraction = fraction;
		int rank = 0;
#ifdef RICH_MPI
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
		if(rank == 0 && std::abs(fraction - previous) > 0.02)
		{
			std::ostringstream line;
			line << std::setprecision(6) << "INDIVIDUAL_PARTIAL_THRESHOLD event_tick="
				<< event_tick << " fraction=" << fraction << " previous=" << previous
				<< " per_attempt_intercept=" << intercept << " per_attempt_slope=" << slope
				<< " attempts=" << attempts << " full_cost=" << full_cost
				<< " partial_samples=" << model.partial_samples
				<< " full_samples=" << model.full_samples;
			std::cout << line.str() << std::endl;
		}
	}

	bool HasPositiveThermalMargin(Conserved3D const& state,
		double mass_threshold)
	{
		if (!(state.mass > 0.0) || !(state.mass > mass_threshold) ||
			!std::isfinite(state.mass) ||
			!std::isfinite(state.energy) ||
			!std::isfinite(abs(state.momentum)))
			return false;
		double const kinetic_energy =
			ScalarProd(state.momentum, state.momentum) /
			(2.0 * state.mass);
		double const internal_energy = state.energy - kinetic_energy;
		double const energy_scale =
			std::max(std::abs(state.energy), std::abs(kinetic_energy));
		return internal_energy > 1e-12 * energy_scale &&
			std::isfinite(internal_energy);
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

	// Cells named in RICH_INDIVIDUAL_TRACE_CELL_IDS (comma-separated stable
	// IDs), sorted; empty when unset.  The value must agree on every rank: the
	// trace gathers to rank 0 at every event while it is non-empty.
	std::vector<std::size_t> const& IndividualTraceCellIds()
	{
		static std::vector<std::size_t> const ids = []()
		{
			std::vector<std::size_t> parsed;
			char const* const value = std::getenv("RICH_INDIVIDUAL_TRACE_CELL_IDS");
			if(value == nullptr || value[0] == '\0')
				return parsed;
			std::string const text(value);
			std::size_t begin = 0;
			while(begin <= text.size())
			{
				std::size_t const end = std::min(text.find(',', begin), text.size());
				std::string const token = text.substr(begin, end - begin);
				if(token.empty() || token.find_first_not_of("0123456789") != std::string::npos)
					throw std::invalid_argument(
						"RICH_INDIVIDUAL_TRACE_CELL_IDS must be a comma-separated list of cell IDs");
				parsed.push_back(static_cast<std::size_t>(std::stoull(token)));
				begin = end + 1;
			}
			std::sort(parsed.begin(), parsed.end());
			parsed.erase(std::unique(parsed.begin(), parsed.end()), parsed.end());
			return parsed;
		}();
		return ids;
	}

	// Collective: every rank passes its records (possibly empty); rank 0
	// prints them in rank order.
	void EmitIndividualCellTrace(std::string const& local_records)
	{
#ifdef RICH_MPI
		int rank = 0;
		int size = 1;
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
		MPI_Comm_size(MPI_COMM_WORLD, &size);
		int const length = static_cast<int>(local_records.size());
		std::vector<int> lengths(rank == 0 ? size : 0);
		MPI_Gather(&length, 1, MPI_INT, lengths.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
		std::vector<int> offsets;
		std::vector<char> gathered;
		if(rank == 0)
		{
			offsets.assign(size, 0);
			for(int peer = 1; peer < size; ++peer)
				offsets[peer] = offsets[peer - 1] + lengths[peer - 1];
			gathered.resize(static_cast<std::size_t>(offsets.back() + lengths.back()));
		}
		MPI_Gatherv(local_records.data(), length, MPI_CHAR, gathered.data(),
			lengths.data(), offsets.data(), MPI_CHAR, 0, MPI_COMM_WORLD);
		if(rank == 0 && !gathered.empty())
			std::cout.write(gathered.data(), static_cast<std::streamsize>(gathered.size()));
		if(rank == 0)
			std::cout << std::flush;
#else
		std::cout << local_records << std::flush;
#endif
	}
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

void InvalidateIndividualEventMeshReuseValidation(HDSim3D const& simulation)
{
	IndividualEventMeshReuseValidationState& state =
		IndividualEventMeshReuseValidationStates()[&simulation];
	++state.epoch;
	state.cached_epoch = std::numeric_limits<size_t>::max();
	state.canonical_ids.clear();
}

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
	spherical_shell_geometry_ = spherical_shell_projector_ ?
		spherical_shell_projector_->GetShellGeometry() : nullptr;
	spherical_perturbation_flux_calculator_ =
		spherical_shell_projector_ ? &perturbation_flux_calculator : nullptr;
	RefreshSphericalShellGeometry("initial mesh", true);
}

void HDSim3D::RefreshSphericalShellGeometry(
	char const* update_name,
	bool always_report)
{
	if (!spherical_shell_geometry_)
		return;
	bool const mesh_changed = spherical_shell_geometry_->Update(tess_);
	if (!always_report && !mesh_changed)
		return;
#ifdef RICH_MPI
	int rank = -1;
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	if (rank != 0)
		return;
#endif
	std::cout << "Spherical shell update (" << update_name << "): "
		<< spherical_shell_geometry_->GetShellRadii().size()
		<< " shells" << std::endl;
}

FluxCalculator3D const&
HDSim3D::GetSphericalPerturbationFluxCalculator(void) const
{
	if (!spherical_perturbation_flux_calculator_)
		throw UniversalError(
			"Spherical symmetry requires a perturbation flux calculator");
	return *spherical_perturbation_flux_calculator_;
}

FluxCalculator3D const& HDSim3D::GetFullStateFluxCalculator(void) const
{
	return spherical_shell_projector_ ?
		GetSphericalPerturbationFluxCalculator() : fc_;
}

void HDSim3D::ApplySphericalBackgroundCorrection(
	vector<ComputationalCell3D> const& stage_input_cells,
	vector<Conserved3D> const& stage_input_extensives,
	vector<Vector3D> const& face_velocities,
	vector<Vector3D> const& point_velocities,
	double time,
	double dt,
	bool source_before_extensive_update,
	vector<Conserved3D>& full_candidate)
{
	if (!spherical_shell_projector_)
		return;

	size_t const local_count = tess_.GetPointNo();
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
			scale += std::abs(background_extensives[i].tracers[tracer]);
			deviation += std::abs(stage_input_extensives[i].tracers[tracer] -
				background_extensives[i].tracers[tracer]);
		}
		maximum_background_deviation =
			std::max(maximum_background_deviation,
				deviation / std::max(scale, 1e-300));
	}
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &maximum_background_deviation, 1,
		MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
	bool const symmetric_to_roundoff =
		maximum_background_deviation <= 1e-12;
	vector<ComputationalCell3D> background_cells = stage_input_cells;
	background_extensives.resize(local_count);
	background_cells.resize(local_count);
	cu_(background_cells, eos_, tess_, background_extensives);
#ifdef RICH_MPI
	MPI_exchange_data(tess_, background_extensives, true);
	MPI_exchange_data(tess_, background_cells, true);
#endif

	vector<Conserved3D> background_fluxes;
	std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> >
		background_face_values;
	fc_.Calculate(background_fluxes, tess_, face_velocities,
		background_cells, background_extensives, eos_, time, dt,
		background_face_values);

	vector<Conserved3D> background_candidate = background_extensives;
	if (source_before_extensive_update) {
		double const source_start = StepDiagnosticWallTime();
		source_(tess_, background_cells, background_fluxes, point_velocities,
			time, dt, background_candidate);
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
		source_(tess_, background_cells, background_fluxes, point_velocities,
			time, dt, background_candidate);
		last_source_step_timing_.first_seconds +=
			StepDiagnosticWallTime() - source_start;
		++last_source_step_timing_.calls;
	}

	vector<Conserved3D> background_rate = background_candidate;
	for (size_t i = 0; i < local_count; ++i)
		background_rate[i] -= background_extensives[i];
	vector<Conserved3D> projected_background_rate;
	spherical_shell_projector_->ProjectRates(tess_,
		background_rate, projected_background_rate);

	// Evolve a nonspherical state with the ordinary 3-D operator and only
	// replace the angular error of the spherical-background contribution:
	// P L_S(PU) + L(U) - L_S(PU).
	if (!symmetric_to_roundoff)
		++spherical_perturbation_evaluation_count_;

	for (size_t i = 0; i < local_count; ++i) {
		if (symmetric_to_roundoff) {
			full_candidate[i] = background_extensives[i] +
				projected_background_rate[i];
		}
		else {
			Conserved3D const full_rate =
				full_candidate[i] - stage_input_extensives[i];
			full_candidate[i] = stage_input_extensives[i] +
				projected_background_rate[i] +
				(full_rate - background_rate[i]);
		}
		if (full_candidate[i].mass > 0)
			full_candidate[i].internal_energy =
				full_candidate[i].energy -
				ScalarProd(full_candidate[i].momentum,
					full_candidate[i].momentum) /
				(2.0 * full_candidate[i].mass);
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
	AgreeClosestRanksRestrictedMode();
	AgreeMadVoroWave2BModes();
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

namespace
{
	void CalcFaceVelocities(Tessellation3D const& tess, vector<Vector3D> const& point_vel, vector<Vector3D>& res)
	{
		size_t N = tess.GetTotalFacesNumber();
		res.resize(N);
		for (size_t i = 0; i < N; ++i)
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
		}
	}

	void CalcActiveIncidentFaceVelocities(Tessellation3D const& tess,
		vector<Vector3D> const& point_vel,
		vector<unsigned char> const& active_mask,
		vector<Vector3D>& res)
	{
		size_t const N = tess.GetTotalFacesNumber();
		size_t const MaskSize = active_mask.size();
		res.resize(N);
		for(size_t i = 0; i < N; ++i)
		{
			if(tess.BoundaryFace(i))
			{
				res[i] = Vector3D();
				continue;
			}
			auto const& Neighbors = tess.GetFaceNeighbors(i);
			bool const Active =
				(Neighbors.first < MaskSize && active_mask[Neighbors.first] != 0) ||
				(Neighbors.second < MaskSize && active_mask[Neighbors.second] != 0);
			if(!Active)
			{
				res[i] = Vector3D();
				continue;
			}
			res[i] = tess.CalcFaceVelocity(i, point_vel[Neighbors.first],
				point_vel[Neighbors.second]);
		}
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
		res.assign(N, Vector3D());
		for(size_t const Local : active_indices)
		{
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
		}
	}

	void MovePoints(Tessellation3D& tess, std::vector<Vector3D> const& point_vel, double const dt)
	{
		size_t const N = tess.GetPointNo();
		std::vector<Vector3D>& points = tess.accessMeshPoints();
		for(size_t i = 0; i < N; ++i)
			points[i] += point_vel[i] * dt;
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
		for (size_t i = 0; i < N; ++i)
		{
			res[i] += other[i];
			res[i] *= 0.5;
			double kinetic = 0.5 * ScalarProd(res[i].momentum, res[i].momentum) / res[i].mass;
    		res[i].internal_energy = res[i].energy - kinetic;
		}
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
				vacuum_state.internal_energy = eos.dp2e(vacuum_state.density,
					vacuum_state.pressure, cell.tracers, ComputationalCell3D::tracerNames);
				std::pair<double, double> ustar_pstar = hllc.GetUstarPstar(
					cell, vacuum_state, eos, outward_normal);
				contact_speed = ustar_pstar.first;
			}
			else
			{
				std::pair<double, double> ustar_pstar = hllc.GetUstarPstar(
					cells[interior], *external_state, eos, outward_normal);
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
				vacuum_state.internal_energy = eos.dp2e(vacuum_state.density,
					vacuum_state.pressure, cell.tracers, ComputationalCell3D::tracerNames);
				std::pair<double, double> ustar_pstar = hllc.GetUstarPstar(
					cell, vacuum_state, eos, outward_normal);
				contact_speed = ustar_pstar.first;
				fluxes[fi] = Conserved3D();
			}
			else
			{
				std::pair<double, double> ustar_pstar = hllc.GetUstarPstar(
					cells[interior], *external_state, eos, outward_normal);
				contact_speed = ustar_pstar.first;
				Vector3D fv = contact_speed * outward_normal;
				RotateSolveBack3D(outward_normal, cells[interior], *external_state,
					fv, hllc, fluxes[fi], eos);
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
		chain.Exchange(tess.GetSentProcs(), tess.GetSentPoints(),
			tess.GetSelfIndex());
	#else
		tess.Build(points_scratch);
	#endif
	}
}

void HDSim3D::PrepareIndividualEntryPointVelocities(double next_time_step)
{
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
	face_values.clear();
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
	mid_extensives = extensive_;
	eu_(fluxes, tess_, dt, cells_, mid_extensives, time,
		face_vel, point_vel, face_values);
	MEMORY_DEBUG_PRINT("hydro: after extensive update");
	t1 = get_time();
	double const first_source_start = StepDiagnosticWallTime();
	source_(tess_, cells_, fluxes, point_vel, time, dt,
		mid_extensives);
	last_source_step_timing_.first_seconds +=
		StepDiagnosticWallTime() - first_source_start;
	++last_source_step_timing_.calls;
	t2 = get_time();
	DisplayTime(t1, t2, "Source time ");
	ApplySphericalBackgroundCorrection(cells_, extensive_, face_vel,
		point_vel, time, dt, false, mid_extensives);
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
	vector<Conserved3D> const stage_two_input_extensives = mid_extensives;
	GetFullStateFluxCalculator().Calculate(
		fluxes, tess_, face_vel, cells_,
		mid_extensives, eos_, time + dt, dt, face_values);
	t1 = get_time();
	double const second_source_start = StepDiagnosticWallTime();
	source_(tess_, cells_, fluxes, point_vel, time + dt, dt,
		mid_extensives);
	last_source_step_timing_.second_seconds +=
		StepDiagnosticWallTime() - second_source_start;
	++last_source_step_timing_.calls;
	t2 = get_time();
	DisplayTime(t1, t2, "Second source time ");
	eu_(fluxes, tess_, dt, cells_, mid_extensives, time + dt,
		face_vel, point_vel, face_values);
	ApplySphericalBackgroundCorrection(cells_,
		stage_two_input_extensives, face_vel, point_vel,
		time + dt, dt, true, mid_extensives);
	ExtensiveAvg(extensive_, mid_extensives);
cu_(cells_, eos_, tess_, extensive_);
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
	MEMORY_PROFILE_SCOPE("hydro timeAdvanceIndividual");
	// Agreed across ranks before any rank rejects it: the flag gates
	// collectives (the phase and mesh-build reports).
	// RICH_INDIVIDUAL_MESH_TRACE (0, 1 or 2, partial-mesh diagnostics) is read only when the flag is on and is agreed
	// in the same single reduction: -1 invalid flag, -2 invalid mesh trace, 0 off, otherwise 1 + mesh trace level.
	static int const phase_trace_agreed = []()
	{
		StrictBooleanEnvironment const parsed =
			ReadStrictBooleanEnvironment("RICH_INDIVIDUAL_PERF_TRACE");
		int Code = !parsed.valid ? -1 : (parsed.value ? 1 : 0);
		if(Code == 1) {
			int const MeshLevel = ReadIndividualMeshTraceLevel();
			Code = MeshLevel < 0 ? -2 : 1 + MeshLevel;
		}
		return static_cast<int>(AgreedIndividualValue(Code,
			"RICH_INDIVIDUAL_PERF_TRACE or RICH_INDIVIDUAL_MESH_TRACE"));
	}();
	if(phase_trace_agreed == -2)
		throw std::invalid_argument("RICH_INDIVIDUAL_MESH_TRACE must be 0, 1 or 2");
	if(phase_trace_agreed < 0)
		throw std::invalid_argument(
			"RICH_INDIVIDUAL_PERF_TRACE must be a strict boolean");
	bool const phase_trace = phase_trace_agreed != 0;
	int const MeshTraceLevel = phase_trace_agreed > 1 ? phase_trace_agreed - 1 : 0;
	IndividualHydroPhaseRecord phase_record = {{}};
	double phase_start = phase_trace ? IndividualHydroWallTime() : 0;
	double phase_mpi_start = phase_trace ? mpi_wait_profiler::Seconds() : 0;
	auto finish_phase = [&](size_t phase)
	{
		if(!phase_trace)
			return;
		double const finish = IndividualHydroWallTime();
		double const mpi_finish = mpi_wait_profiler::Seconds();
		phase_record.at(phase) += finish - phase_start;
		phase_record.at(individual_hydro_mpi_index + phase) += mpi_finish - phase_mpi_start;
		phase_start = finish;
		phase_mpi_start = mpi_finish;
	};
    // RICH_D2_TIMERS: per-pass seconds of this event (RICH_D2_HYDRO).  Agreed on every rank (collective on first use);
    // with it off no clock is read.
    bool const D2Timers = HydroD2TimersEnabled();
    HydroD2Record D2Record = {{}};
    auto const D2Now = [D2Timers]() { return D2Timers ? IndividualHydroWallTime() : 0.0; };
    auto const D2Add = [D2Timers, &D2Record](HydroD2Field Field, double Start)
    {
        if(D2Timers)
            D2Record[Field] += IndividualHydroWallTime() - Start;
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

	bool const globally_all_active = all_ranks(
		context.active_indices.size() == canonical_count &&
		std::all_of(context.active_mask.begin(), context.active_mask.end(),
			[](unsigned char value) { return value != 0; }));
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
				catch(MadVoro::Exception::MadVoroVerifyError const&)
				{
					// Thrown by every rank together; never a reason for a fallback build.
					throw;
				}
				catch(std::runtime_error const& error)
				{
					if(IsMadVoroVerifyError(error))
						throw;
					restore_failed = true;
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

	// Adjacency cache and two-shell seeding of the partial target.  Recording
	// is rank-local; seeding exchanges requests, so the switch is collective.
	static bool const adjacency_seed_flag =
		ReadDefaultOnBooleanEnvironment("RICH_INDIVIDUAL_ADJACENCY_SEED");
	bool const adjacency_cache_enabled = all_ranks(adjacency_seed_flag);
	bool const adjacency_seed_enabled =
		partial_requested && adjacency_cache_enabled;
	// RICH_INDIVIDUAL_CLOSURE_BATCH_SUPPORTS (default on, 0 = off): a cell the
	// closure check adds at depth one brings its cached local neighbours in as
	// depth-two supports in the same batch.  Without it the next build finds
	// them missing and rebuilds once more: late TDE partial builds took three
	// attempts, two of them addition rebuilds (job 10222763).  The cache stays
	// a predictor; the closure check after each build still decides.
	static bool const batch_supports_flag =
		ReadDefaultOnBooleanEnvironment("RICH_INDIVIDUAL_CLOSURE_BATCH_SUPPORTS");
	bool const batch_supports = adjacency_seed_enabled && all_ranks(batch_supports_flag);
	vector<size_t> seed;
	vector<size_t> seed_depth_two;
	vector<size_t> warm_target;
	// Seed provenance for the partial-mesh diagnostics (RICH_INDIVIDUAL_MESH_TRACE >= 1); null otherwise.
	std::unique_ptr<IndividualMeshSeedDiagnostics> SeedDiagStorage;
	if(MeshTraceLevel >= 1 && partial_requested)
		SeedDiagStorage.reset(new IndividualMeshSeedDiagnostics());
	IndividualMeshSeedDiagnostics* const SeedDiag = SeedDiagStorage.get();
	size_t SeedDiagLayer = 0;
	size_t SeedDiagTwoShell = 0;
	if(partial_requested)
	{
	seed = context.active_indices;
	vector<unsigned char> seeded(canonical_count, 0);
	for(size_t global : seed)
		seeded.at(global) = 1;
	// Warm-start distributed closure from the last accepted target set.  Keep
	// this separate from the current reconstruction seed: cached geometric
	// support must not be promoted to a depth-one stencil cell.  Stable IDs make
	// the cache safe across local reordering and AMR; removed IDs are ignored.
	// The accepted target contains its own warm start, so this set can only
	// grow from one event to the next until a full build clears it; after a
	// large active set, events with a handful of active cells then rebuild
	// nearly the whole mesh as a "partial" target (7-9 s each, job 10199567).
	// With the adjacency seed supplying the two-cell shell directly, the warm
	// start is not needed for closure and is left out.
	if(partial_requested && !individual_mesh_target_ids_.empty() &&
	   !adjacency_seed_enabled)
	{
		std::unordered_map<size_t, size_t> current_index_by_id;
		current_index_by_id.reserve(canonical_count);
		for(size_t global = 0; global < canonical_count; ++global)
			current_index_by_id.emplace(cells_[global].ID, global);
		for(size_t id : individual_mesh_target_ids_)
		{
			auto const found = current_index_by_id.find(id);
			if(found != current_index_by_id.end() && !seeded[found->second])
				warm_target.push_back(found->second);
		}
	}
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
			for(size_t face = 0; face < tess_.GetTotalFacesNumber(); ++face)
			{
				auto const neighbors = tess_.GetFaceNeighbors(face);
				if(!previous_context->isActive(neighbors.first) &&
				   !previous_context->isActive(neighbors.second))
					continue;
				for(size_t local : {neighbors.first, neighbors.second})
				{
					if(local >= tess_.GetPointNo())
						continue;
					size_t const global = previous_view->localToGlobal(local);
					if(global < canonical_count && !seeded[global])
					{
						seeded[global] = 1;
						seed.push_back(global);
					}
				}
			}
		}
	}
	if(adjacency_seed_enabled)
	{
		// Two-shell seed from the adjacency cache.  The closure loop after a
		// build expands active cells to depth one and those to depth two, and
		// rebuilds whenever it adds a cell; seeding both shells up front makes
		// the first build the last one in the common case.  Local neighbours
		// are resolved by stable ID; remote ones are requested from their
		// owner, one sparse exchange per depth.  The cache is a predictor
		// only: the closure check after the build still decides.
		bool const AdjacencyWasEmpty = SeedDiag != nullptr && individual_adjacency_.empty();
		if(individual_adjacency_realign_pending_)
			RealignRecordsById(individual_adjacency_, cells_, canonical_count);
		individual_adjacency_realign_pending_ = false;
		if(individual_adjacency_.size() != canonical_count)
			individual_adjacency_.assign(canonical_count,
				IndividualAdjacencyRecord());
		if(SeedDiag != nullptr)
			MarkMissingAdjacencyRecords(individual_adjacency_, AdjacencyWasEmpty);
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
		auto expand = [&](vector<size_t> const& sources,
			vector<unsigned char>& mark, vector<size_t>& shell,
			vector<vector<size_t> >& remote)
		{
			if(SeedDiag != nullptr)
				SeedDiag->Layers[SeedDiagLayer][SeedSources] += sources.size();
			for(size_t global : sources)
			{
				if(!record_valid(global)) {
					if(SeedDiag != nullptr) {
						unsigned long long* const Counts = SeedDiag->Layers[SeedDiagLayer];
						unsigned char const Missing = individual_adjacency_[global].MissingReason;
						bool const Empty = individual_adjacency_[global].cell_id == std::numeric_limits<size_t>::max();
						++Counts[SeedInvalidRecord];
						Counts[SeedInvalidReleased] += Empty && Missing == RecordMissingReleased ? 1 : 0;
						Counts[SeedInvalidAmr] += Empty && Missing == RecordMissingAfterAmr ? 1 : 0;
					}
					continue;
				}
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
						   seeded[found->second] || mark[found->second]) {
							if(SeedDiag != nullptr)
								++SeedDiag->Layers[SeedDiagLayer][found == index_by_id.end() ? SeedLocalMiss :
									SeedLocalAlready];
							continue;
						}
						mark[found->second] = 1;
						shell.push_back(found->second);
						if(SeedDiag != nullptr)
							++SeedDiag->Layers[SeedDiagLayer][SeedLocalNew];
					}
					else if(owner >= 0 && owner < rank_count) {
						remote[static_cast<size_t>(owner)].push_back(
							record.neighbor_ids[entry]);
						if(SeedDiag != nullptr)
							++SeedDiag->Layers[SeedDiagLayer][SeedRemoteSent];
					}
					else if(SeedDiag != nullptr)
						++SeedDiag->Layers[SeedDiagLayer][SeedBadOwner];
				}
			}
		};
		auto receive = [&](vector<vector<size_t> > const& incoming,
			vector<unsigned char>& mark, vector<size_t>& shell)
		{
			for(auto const& requests : incoming) {
				if(SeedDiag != nullptr)
					SeedDiag->Layers[SeedDiagLayer][SeedOwnerReceived] += requests.size();
				for(size_t id : requests)
				{
					auto const found = index_by_id.find(id);
					if(found == index_by_id.end() ||
					   seeded[found->second] || mark[found->second]) {
						if(SeedDiag != nullptr)
							++SeedDiag->Layers[SeedDiagLayer][found == index_by_id.end() ? SeedOwnerMiss :
								SeedOwnerAlready];
						continue;
					}
					mark[found->second] = 1;
					shell.push_back(found->second);
					if(SeedDiag != nullptr)
						++SeedDiag->Layers[SeedDiagLayer][SeedOwnerNew];
				}
			}
		};
		// Depth one: face neighbours of the active cells.  `seeded` already
		// marks the active cells and the previous-halo seed.
		vector<size_t> depth_one;
		vector<vector<size_t> > remote_requests(
			static_cast<size_t>(rank_count));
		if(SeedDiag != nullptr)
			SeedDiag->HaloCells = seed.size() - context.active_indices.size();
		SeedDiagLayer = 0;
		expand(context.active_indices, seeded, depth_one, remote_requests);
#ifdef RICH_MPI
		receive(MPI_Exchange_all_to_all(remote_requests, MPI_COMM_WORLD),
			seeded, depth_one);
#endif
		if(SeedDiag != nullptr)
			SeedDiag->Layers[0][SeedShellCells] = depth_one.size();
		seed.insert(seed.end(), depth_one.begin(), depth_one.end());
		// Depth two: neighbours of every depth-one cell, the previous-halo
		// seed included since the last mesh knew it as depth one.
		vector<size_t> depth_one_sources;
		depth_one_sources.reserve(seed.size());
		for(size_t global : seed)
			if(!context.isActive(global))
				depth_one_sources.push_back(global);
		for(auto& requests : remote_requests)
			requests.clear();
		SeedDiagLayer = 1;
		expand(depth_one_sources, depth_two_seeded, seed_depth_two,
			remote_requests);
#ifdef RICH_MPI
		receive(MPI_Exchange_all_to_all(remote_requests, MPI_COMM_WORLD),
			depth_two_seeded, seed_depth_two);
#endif
		if(SeedDiag != nullptr) {
			SeedDiagTwoShell = seed_depth_two.size();
			SeedDiag->Layers[1][SeedShellCells] = seed_depth_two.size();
		}
		// Optional third shell (RICH_INDIVIDUAL_ADJACENCY_SEED_SHELLS=3): the
		// neighbours the cache records for the depth-two cells, seeded as
		// depth two (supports, not expanded by the closure loop).  The cells
		// the closure loop adds after a build are neighbours that appeared since
		// the cache was recorded, typically former second neighbours; on the
		// TDE they were ~1% of the target yet cost two rebuilds per build.
		// Automatic: three shells under segmented Hilbert ownership, two
		// otherwise.  Measured on the TDE (256 ranks): the third shell cut
		// partial-build attempts but made builds full more often under one
		// range per rank (wall unchanged), and saved 4 % when the partition
		// spreads the active cells (per-rank fractions stay low).  The
		// partition is replicated, so every rank decides alike.
		int seed_shells = AgreedIndividualExperimentSettings().seed_shells;
		if(seed_shells == 0)
		{
			seed_shells = 2;
#ifdef RICH_MPI
			std::shared_ptr<HilbertLoadBalancer<Vector3D>> const hilbert =
				std::dynamic_pointer_cast<HilbertLoadBalancer<Vector3D>>(
					tess_.GetLoadBalancer());
			if(hilbert && !hilbert->positionalOwnership())
				seed_shells = 3;
#endif
		}
		if(seed_shells >= 3)
		{
			vector<size_t> const depth_two_sources = seed_depth_two;
			for(auto& requests : remote_requests)
				requests.clear();
			SeedDiagLayer = 2;
			expand(depth_two_sources, depth_two_seeded, seed_depth_two,
				remote_requests);
#ifdef RICH_MPI
			receive(MPI_Exchange_all_to_all(remote_requests, MPI_COMM_WORLD),
				depth_two_seeded, seed_depth_two);
#endif
			if(SeedDiag != nullptr)
				SeedDiag->Layers[2][SeedShellCells] = seed_depth_two.size() - SeedDiagTwoShell;
		}
	}
	// Seed layer of every seeded cell, for the target utility of the diagnostics.
	if(SeedDiag != nullptr) {
		SeedDiag->Shell.assign(canonical_count, 255);
		for(size_t Global : seed)
			SeedDiag->Shell.at(Global) = context.isActive(Global) ? 0 : 1;
		for(size_t Index = 0; Index < seed_depth_two.size(); ++Index)
			SeedDiag->Shell.at(seed_depth_two[Index]) = Index < SeedDiagTwoShell ? 2 : 3;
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
	// Adaptive per-rank closure threshold: the fraction at which a partial
	// build is predicted to cost as much as a full one (see
	// UpdateIndividualPartialCostModel); the configured value until the model
	// has samples, and never with an explicit override.
	IndividualExperimentSettings const& experiment = AgreedIndividualExperimentSettings();
	bool const adaptive_threshold =
		experiment.adaptive_threshold && !(experiment.partial_build_fraction > 0);
	bool const mesh_timing = mesh_trace || adaptive_threshold;
	double const configured_build_fraction =
		IndividualPartialBuildFraction(context.partial_build_fraction);
	double const partial_build_fraction =
		adaptive_threshold && individual_partial_cost_.fraction > 0 ?
		individual_partial_cost_.fraction : configured_build_fraction;
	IndividualMeshBuildRecord mesh_record;
	// Partial-mesh diagnostics of the build in progress (RICH_INDIVIDUAL_MESH_TRACE >= 1); null otherwise, and every
	// hook below tests it.
	IndividualMeshDiagnostics* MeshDiag = nullptr;
	// Set for the event-mesh build when RequestIndividualFullEventMesh was called (same on every rank).
	bool full_event_mesh_requested = false;
	auto build_event_mesh_impl = [&](vector<Vector3D> const& points,
		vector<size_t> const& initial_seed, vector<size_t> const& depth_two_seed,
		vector<size_t>& cached_target,
		char const* stage, bool force_full) -> ActiveMeshView
	{
		auto full_build = [&](char const* reason) -> ActiveMeshView
		{
			individual_mesh_target_ids_.clear();
			cached_target.clear();
			mesh_record.result = "full";
			mesh_record.reason = reason;
			double const full_start = mesh_timing ? IndividualHydroWallTime() : 0;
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
			if(mesh_timing)
				mesh_record.full_seconds += IndividualHydroWallTime() - full_start;
			auto const finish = get_time();
			DisplayTime(start, finish, string("Individual full Voronoi build (") + reason + ") ");
			RefreshSphericalShellGeometry(stage, true);
			return ActiveMeshView(tess_, canonical_count);
		};

		if(force_full)
			return full_build("event mesh reuse shadow reference");
		if(!partial_requested)
			return full_build("policy or source requires full geometry");
		if(full_event_mesh_requested)
			return full_build("requested after migration");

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

		// The closure threshold decides whether a full build is cheaper than
		// the partial one.  It is judged per rank on purpose: a partial build
		// whose target covers most of one rank's cells costs that rank about
		// as much as a full build (its ghost search dominates), and every rank
		// waits for it.  Judging the fraction on the whole mesh instead was
		// measured worse (job 10199567 against 10199440: 366 s against 146 s
		// over the same 24 events), so that variant stays behind a switch.
		static bool const per_rank_threshold = []()
		{
			StrictBooleanEnvironment const parsed = ReadStrictBooleanEnvironment(
				"RICH_INDIVIDUAL_PARTIAL_THRESHOLD_GLOBAL");
			if(!parsed.valid)
				throw std::invalid_argument(
					"RICH_INDIVIDUAL_PARTIAL_THRESHOLD_GLOBAL must be a strict boolean");
			return !parsed.value;
		}();
		size_t const full_threshold = static_cast<size_t>(
			partial_build_fraction * static_cast<double>(canonical_count));
		auto exceeds_threshold = [&](size_t local_target) -> bool
		{
			if(per_rank_threshold)
				return any_rank(local_target > full_threshold);
			unsigned long long counts[2] = {
				static_cast<unsigned long long>(local_target),
				static_cast<unsigned long long>(canonical_count)};
#ifdef RICH_MPI
			MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPI_UNSIGNED_LONG_LONG,
				MPI_SUM, MPI_COMM_WORLD);
#endif
			return static_cast<double>(counts[0]) >
				partial_build_fraction * static_cast<double>(counts[1]);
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
		for(;;)
		{
			bool partial_build_failed = false;
			string partial_build_error;
			++mesh_record.attempts;
			// The re-expansion check applies to this attempt's closure only.
			size_t const reexpansions_at_attempt = mesh_record.reexpansions;
			if(MeshDiag != nullptr)
				MeshDiag->BeginAttempt(tess_, mesh_record.full_seconds, target.size());
			double const partial_start = mesh_timing ? IndividualHydroWallTime() : 0;
			try
			{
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
					// Per attempt as well (diagnostics; no allocation, cannot throw).
					if(MeshDiag != nullptr)
						MeshDiag->AddAttemptStages(stages, voronoi->engine().GetLastGhostIterations());
				}
#endif
			}
			catch(MadVoro::Exception::MadVoroVerifyError const&)
			{
				// Thrown by every rank together; never a reason for a fallback build.
				throw;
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
			catch(std::runtime_error const& error)
			{
				if(IsMadVoroVerifyError(error))
					throw;
				partial_build_failed = true;
				partial_build_error = error.what();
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
			// The MadVoro trace of this attempt, read after the build returned (outside the timed build).
			if(MeshDiag != nullptr)
				MeshDiag->FinishAttemptBuild(tess_, partial_build_failed);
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
			// The cached local neighbours of a new depth-one cell, as depth-two
			// supports (RICH_INDIVIDUAL_CLOSURE_BATCH_SUPPORTS).  The ID lookup
			// (declared before the attempt loop) is built on first use.
			auto add_cached_supports = [&](size_t global)
			{
				if(!batch_supports || global >= individual_adjacency_.size())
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
					if(MeshDiag != nullptr)
						MeshDiag->RecordSupportAddition(found->second);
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
			double const SyncStart = MeshDiag != nullptr ? IndividualHydroWallTime() : 0;
			tess_.SyncPartialBuildData(mesh_owner_indices, canonical_indices);
			vector<unsigned char> canonical_target = included;
			vector<unsigned char> mesh_target(tess_.GetPointNo(), 0);
			for(size_t local = 0; local < view.localSize(); ++local)
				mesh_target[local] = included[view.localToGlobal(local)];
			tess_.SyncPartialBuildData(mesh_target, canonical_target);
			if(MeshDiag != nullptr) {
				MeshDiag->AddWait(RichWaitSync, IndividualHydroWallTime() - SyncStart);
				MeshDiag->SyncGhostIds(tess_, view, canonical_count);
			}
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
				individual_closure_probe_->closure_reexpand >= 0 ? individual_closure_probe_->closure_reexpand != 0 :
				AgreedIndividualExperimentSettings().closure_reexpand;
			if(MeshDiag != nullptr)
				MeshDiag->ClosureReexpand = closure_reexpand;
#endif
			// Expansion rounds on this mesh.  A depth decrease requested by
			// another rank for a cell already built here needs only that cell's
			// neighbours on this mesh, not a new build: with
			// RICH_INDIVIDUAL_CLOSURE_REEXPAND the round repeats until no rank
			// changes a depth, and the mesh is rebuilt only if some rank added
			// a target cell.  Every continuation decision is collective.
#ifdef RICH_MPI
			vector<size_t> remote_depth_frontier;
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
				if(local >= tess_.GetPointNo())
					continue;
				tess_.GetNeighbors(local, neighbors);
				for(size_t neighbor : neighbors)
				{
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
						       ActiveMeshView::invalidIndex())
						{
							size_t const owner = static_cast<size_t>(
								ghost_owner[neighbor]);
							remote_requests[owner].push_back(
								mesh_owner_indices[neighbor]);
							remote_requests[owner].push_back(
								static_cast<size_t>(neighbor_depth));
							// Source facts for a request that can be an addition at its owner.
							if(MeshDiag != nullptr && neighbor < mesh_target.size() && mesh_target[neighbor] == 0)
								MeshDiag->TagRemoteRequest(individual_adjacency_, owner,
									remote_requests[owner].size() / 2 - 1, global, neighbor, ghost_owner[neighbor]);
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
						if(MeshDiag != nullptr)
							MeshDiag->RecordLocalAddition(individual_adjacency_, neighbor_global, neighbor_depth,
								global);
						if(neighbor_depth < 2)
							add_cached_supports(neighbor_global);
					}
					else if(neighbor_depth < depth[neighbor_global])
					{
						++mesh_record.closureRound()[5];
						depth[neighbor_global] = neighbor_depth;
						if(MeshDiag != nullptr)
							MeshDiag->RecordPromotion(neighbor_global, false, view.containsGlobal(neighbor_global),
								neighbor_depth);
						if(neighbor_depth < 2 && view.containsGlobal(neighbor_global))
							frontier.push_back(neighbor_global);
					}
				}
			}

#ifdef RICH_MPI
			double const ExchangeStart = MeshDiag != nullptr ? IndividualHydroWallTime() : 0;
			vector<vector<size_t> > const incoming_requests =
				MPI_Exchange_all_to_all(remote_requests, MPI_COMM_WORLD);
			if(MeshDiag != nullptr)
				MeshDiag->AddWait(RichWaitExchange, IndividualHydroWallTime() - ExchangeStart);
			bool remote_request_valid =
				incoming_requests.size() == static_cast<size_t>(rank_count);
			for(auto const& requests : incoming_requests)
			{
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
						if(MeshDiag != nullptr)
							MeshDiag->RecordRemoteAddition(global, new_depth,
								static_cast<int>(&requests - incoming_requests.data()), request / 2);
						if(new_depth < 2)
							add_cached_supports(global);
					}
					else if(new_depth < depth[global])
					{
						++mesh_record.closureRound()[6];
						if(MeshDiag != nullptr)
							MeshDiag->RecordPromotion(global, true, view.containsGlobal(global), new_depth);
						if(individual_closure_probe_ != nullptr)
							++individual_closure_probe_->remote_promotions;
						depth[global] = new_depth;
						closure_changed = true;
						remote_depth_frontier.push_back(global);
					}
				}
			}
			double const ValidAgreeStart = MeshDiag != nullptr ? IndividualHydroWallTime() : 0;
			bool const RemoteRequestsValid = all_ranks(remote_request_valid);
			if(MeshDiag != nullptr)
				MeshDiag->AddWait(RichWaitAgree, IndividualHydroWallTime() - ValidAgreeStart);
			if(!RemoteRequestsValid)
				return full_build("remote closure request invariant");
			// The cause of every addition of this round: one tag exchange that every rank enters.
			if(MeshDiag != nullptr)
				MeshDiag->ExchangeTagsAndClassify(individual_adjacency_);
			double const VetoAgreeStart = MeshDiag != nullptr ? IndividualHydroWallTime() : 0;
			bool const ReexpandOnThisMesh = closure_reexpand && !any_rank(!additions.empty()) &&
				any_rank(!remote_depth_frontier.empty());
			if(MeshDiag != nullptr)
				MeshDiag->AddWait(RichWaitAgree, IndividualHydroWallTime() - VetoAgreeStart);
			if(ReexpandOnThisMesh)
			{
				++mesh_record.reexpansions;
				if(individual_closure_probe_ != nullptr)
					individual_closure_probe_->promoted_at_continue.push_back(remote_depth_frontier);
				for(size_t global : remote_depth_frontier)
					if(depth[global] < 2 && view.containsGlobal(global))
						frontier.push_back(global);
				remote_depth_frontier.clear();
				for(auto& requests : remote_requests)
					requests.clear();
				closure_changed = false;
				continue;
			}
			// Shadow drain (diagnostics).  Built cells promoted by remote requests and left unexpanded by this
			// attempt (the re-expansion veto, or no re-expansion) are marked deferred.  When some rank added a target
			// cell and some rank holds such cells, every rank expands them read-only on this mesh (overlay maps;
			// included, depth, additions and the requests are untouched) and enters one exchange: D_k, the cells
			// their expansion would have added, with the cached local supports the closure batches.
			if(MeshDiag != nullptr) {
				double const ShadowStart = IndividualHydroWallTime();
				vector<size_t> ShadowStack;
				for(size_t Global : remote_depth_frontier)
					if(depth[Global] < 2 && view.containsGlobal(Global) && expanded_depth[Global] > depth[Global])
						ShadowStack.push_back(Global);
				std::sort(ShadowStack.begin(), ShadowStack.end());
				ShadowStack.erase(std::unique(ShadowStack.begin(), ShadowStack.end()), ShadowStack.end());
				for(size_t Global : ShadowStack)
					MeshDiag->CellFlags[Global] |= CellDeferredBuilt;
				MeshDiag->Counts[MeshDiag->Slot()][CountPromotionDeferred] += ShadowStack.size();
				int ShadowTrigger[2] = {additions.empty() ? 0 : 1, ShadowStack.empty() ? 0 : 1};
				MPI_Allreduce(MPI_IN_PLACE, ShadowTrigger, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
				if(ShadowTrigger[0] != 0 && ShadowTrigger[1] != 0) {
					std::unordered_map<size_t, unsigned char> ShadowDepth;
					std::unordered_map<size_t, unsigned char> ShadowExpanded;
					vector<vector<size_t> > ShadowRequests(static_cast<size_t>(rank_count));
					vector<size_t> ShadowNeighbors;
					std::unordered_map<size_t, unsigned char>& Shadow = MeshDiag->CurrentShadow;
					auto InTarget = [&](size_t Cell) {
						return included[Cell] != 0 || ShadowDepth.count(Cell) != 0;
					};
					auto DepthOf = [&](size_t Cell) -> unsigned char {
						auto const Found = ShadowDepth.find(Cell);
						return Found != ShadowDepth.end() ? Found->second : depth[Cell];
					};
					// A shadow addition, or a shallower depth for one.
					auto Remember = [&](size_t Cell, unsigned char CellDepth) {
						ShadowDepth[Cell] = CellDepth;
						auto const Inserted = Shadow.emplace(Cell, CellDepth);
						if(!Inserted.second && CellDepth < Inserted.first->second)
							Inserted.first->second = CellDepth;
					};
					// A new shadow addition with the cached local supports add_cached_supports would batch.
					auto ShadowAdd = [&](size_t Cell, unsigned char CellDepth) {
						Remember(Cell, CellDepth);
						if(CellDepth >= 2 || !batch_supports || MeshDiag->IdIndex == nullptr ||
						   Cell >= individual_adjacency_.size())
							return;
						IndividualAdjacencyRecord const& Record = individual_adjacency_[Cell];
						if(Record.cell_id != cells_[Cell].ID ||
						   Record.neighbor_ids.size() != Record.neighbor_owners.size())
							return;
						for(size_t Entry = 0; Entry < Record.neighbor_ids.size(); ++Entry) {
							if(Record.neighbor_owners[Entry] != rank)
								continue;
							auto const Found = MeshDiag->IdIndex->find(Record.neighbor_ids[Entry]);
							if(Found != MeshDiag->IdIndex->end() && !InTarget(Found->second))
								Remember(Found->second, 2);
						}
					};
					while(!ShadowStack.empty()) {
						size_t const Global = ShadowStack.back();
						ShadowStack.pop_back();
						unsigned char const Depth = DepthOf(Global);
						if(Depth >= 2 || !view.containsGlobal(Global))
							continue;
						auto const Done = ShadowExpanded.find(Global);
						unsigned char const Expanded = Done != ShadowExpanded.end() ?
							std::min(Done->second, expanded_depth[Global]) : expanded_depth[Global];
						if(Expanded <= Depth)
							continue;
						ShadowExpanded[Global] = Depth;
						size_t const Local = view.globalToLocal(Global);
						if(Local >= tess_.GetPointNo())
							continue;
						tess_.GetNeighbors(Local, ShadowNeighbors);
						for(size_t Neighbor : ShadowNeighbors) {
							size_t const NeighborGlobal = view.meshLocalToGlobal(Neighbor);
							unsigned char const NeighborDepth = static_cast<unsigned char>(Depth + 1);
							if(NeighborGlobal >= canonical_count) {
								if(Neighbor < ghost_owner.size() && ghost_owner[Neighbor] >= 0 &&
								   ghost_owner[Neighbor] != rank && Neighbor < mesh_owner_indices.size() &&
								   mesh_owner_indices[Neighbor] != ActiveMeshView::invalidIndex()) {
									vector<size_t>& Requests =
										ShadowRequests[static_cast<size_t>(ghost_owner[Neighbor])];
									Requests.push_back(mesh_owner_indices[Neighbor]);
									Requests.push_back(NeighborDepth);
								}
								continue;
							}
							if(!InTarget(NeighborGlobal))
								ShadowAdd(NeighborGlobal, NeighborDepth);
							else if(NeighborDepth < DepthOf(NeighborGlobal)) {
								if(included[NeighborGlobal] == 0)
									Remember(NeighborGlobal, NeighborDepth);
								else
									ShadowDepth[NeighborGlobal] = NeighborDepth;
								if(NeighborDepth < 2 && view.containsGlobal(NeighborGlobal))
									ShadowStack.push_back(NeighborGlobal);
							}
						}
					}
					vector<vector<size_t> > const ShadowIncoming =
						MPI_Exchange_all_to_all(ShadowRequests, MPI_COMM_WORLD);
					for(vector<size_t> const& Requests : ShadowIncoming)
						for(size_t Request = 0; Request + 1 < Requests.size(); Request += 2) {
							size_t const Cell = Requests[Request];
							if(Cell >= canonical_count || Requests[Request + 1] > 2)
								continue;
							unsigned char const CellDepth = static_cast<unsigned char>(Requests[Request + 1]);
							if(!InTarget(Cell))
								ShadowAdd(Cell, CellDepth);
							else if(included[Cell] == 0 && CellDepth < DepthOf(Cell))
								Remember(Cell, CellDepth);
						}
					++MeshDiag->Counts[MeshDiag->Slot()][CountShadowRan];
					MeshDiag->Counts[MeshDiag->Slot()][CountShadowSize] = Shadow.size();
				}
				MeshDiag->AddDiagnostic(IndividualHydroWallTime() - ShadowStart);
			}
#else
			if(MeshDiag != nullptr)
				MeshDiag->ExchangeTagsAndClassify(individual_adjacency_);
#endif
			break;
			}
			closure_changed = closure_changed || !additions.empty();
			if(!additions.empty())
				mesh_record.closureRound()[9] = 1;

			double const ChangeAgreeStart = MeshDiag != nullptr ? IndividualHydroWallTime() : 0;
			bool const AnyClosureChange = any_rank(closure_changed);
			if(MeshDiag != nullptr)
				MeshDiag->AddWait(RichWaitAgree, IndividualHydroWallTime() - ChangeAgreeStart);
			if(!AnyClosureChange)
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
				double const ClosedAgreeStart = MeshDiag != nullptr ? IndividualHydroWallTime() : 0;
				bool const globally_closed = all_ranks(closed);
				if(MeshDiag != nullptr) {
					MeshDiag->AddWait(RichWaitAgree, IndividualHydroWallTime() - ClosedAgreeStart);
					// Target utility on the closed mesh (every rank: globally_closed is agreed).
					if(globally_closed)
						MeshDiag->TargetUtility(tess_, view, depth, SeedDiag != nullptr ? &SeedDiag->Shell : nullptr,
							canonical_count);
				}
				if(globally_closed && individual_closure_probe_ != nullptr)
				{
					individual_closure_probe_->final_depth = depth;
					individual_closure_probe_->final_target = target;
				}
#ifdef RICH_MPI
				// The verify setting is read only when re-expansion happened (its first read is collective).
				auto const reexpand_verify = [this]()
				{
					return individual_closure_probe_ != nullptr && individual_closure_probe_->reexpand_verify >= 0 ?
						individual_closure_probe_->reexpand_verify != 0 : ReexpandVerifyRequested();
				};
				if(globally_closed && mesh_record.reexpansions > reexpansions_at_attempt && reexpand_verify())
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
					catch(MadVoro::Exception::MadVoroVerifyError const&)
					{
						throw;
					}
					catch(std::runtime_error const& error)
					{
						if(IsMadVoroVerifyError(error))
							throw;
						rebuild_failed = true;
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
					catch(MadVoro::Exception::MadVoroVerifyError const&)
					{
						throw;
					}
					catch(std::runtime_error const& error)
					{
						if(IsMadVoroVerifyError(error))
							throw;
						rebuild_failed = true;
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
		char const* stage, bool force_full) -> ActiveMeshView
	{
		mesh_record = IndividualMeshBuildRecord();
		std::unique_ptr<IndividualMeshDiagnostics> MeshDiagStorage;
		if(MeshTraceLevel >= 1) {
			int DiagRank = 0;
			int DiagRanks = 1;
#ifdef RICH_MPI
			MPI_Comm_rank(MPI_COMM_WORLD, &DiagRank);
			MPI_Comm_size(MPI_COMM_WORLD, &DiagRanks);
#endif
			MeshDiagStorage.reset(new IndividualMeshDiagnostics(canonical_count, MeshTraceLevel, DiagRank, DiagRanks,
				cells_));
			if(adjacency_cache_enabled) {
				CanonicalIdIndex& DiagIds = SharedCanonicalIdIndex();
				DiagIds.Refresh(cells_, canonical_count);
				MeshDiagStorage->IdIndex = &DiagIds.Map();
			}
		}
		MeshDiag = MeshDiagStorage.get();
		double const start = mesh_trace ? IndividualHydroWallTime() : 0;
		ActiveMeshView view = build_event_mesh_impl(points, initial_seed,
			depth_two_seed, cached_target, stage, force_full);
		double const BuildSeconds = mesh_trace ? IndividualHydroWallTime() - start : 0;
		if(MeshDiag != nullptr) {
			MeshDiag->CloseAttempt(IndividualHydroWallTime(), mesh_record.full_seconds);
			mesh_record.DiagnosticSeconds = MeshDiag->DiagnosticSeconds;
		}
		if(mesh_trace)
			ReportIndividualMeshBuild(mesh_record, stage, partial_build_fraction,
				canonical_count, context.active_indices.size(),
				BuildSeconds);
		// Partial-mesh diagnostics: reductions after the build, entered by every rank.
		if(MeshDiag != nullptr)
			ReportIndividualMeshDiagnostics(*MeshDiag, mesh_record, SeedDiag, stage, BuildSeconds, context.event_tick);
		MeshDiag = nullptr;
		if(adaptive_threshold)
			UpdateIndividualPartialCostModel(individual_partial_cost_, mesh_record,
				canonical_count, partial_build_fraction, context.event_tick);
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
			"individual closure test", false);
		probe.attempts = mesh_record.attempts;
		probe.reexpansions = mesh_record.reexpansions;
		probe.result = mesh_record.result == nullptr ? "" : mesh_record.result;
		probe.reason = mesh_record.reason == nullptr ? "" : mesh_record.reason;
		return;
	}

	StrictBooleanEnvironment const selected_flag =
		ReadStrictBooleanEnvironment("RICH_INDIVIDUAL_REUSE_EVENT_MESH");
	StrictBooleanEnvironment const shadow_flag =
		ReadStrictBooleanEnvironment("RICH_INDIVIDUAL_REUSE_EVENT_MESH_SHADOW");
	IndividualEventMeshReuseMode local_reuse_mode =
		IndividualEventMeshReuseMode::Off;
	if(!selected_flag.valid || !shadow_flag.valid)
		local_reuse_mode = IndividualEventMeshReuseMode::Invalid;
	else if(selected_flag.value && shadow_flag.value)
		local_reuse_mode = IndividualEventMeshReuseMode::Conflict;
	else if(selected_flag.value)
		local_reuse_mode = IndividualEventMeshReuseMode::Selected;
	else if(shadow_flag.value)
		local_reuse_mode = IndividualEventMeshReuseMode::Shadow;

	int reuse_mode_extrema[2] = {
		static_cast<int>(local_reuse_mode),
		-static_cast<int>(local_reuse_mode)};
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, reuse_mode_extrema, 2, MPI_INT, MPI_MAX,
		MPI_COMM_WORLD);
#endif
	int const minimum_reuse_mode = -reuse_mode_extrema[1];
	int const maximum_reuse_mode = reuse_mode_extrema[0];
	bool const reuse_mode_consistent =
		minimum_reuse_mode == maximum_reuse_mode;
	IndividualEventMeshReuseMode const reuse_mode = reuse_mode_consistent ?
		static_cast<IndividualEventMeshReuseMode>(minimum_reuse_mode) :
		IndividualEventMeshReuseMode::Invalid;
	bool const reuse_gate_requested = reuse_mode_consistent &&
		(reuse_mode == IndividualEventMeshReuseMode::Selected ||
		 reuse_mode == IndividualEventMeshReuseMode::Shadow);

	IndividualEventMeshReuseValidationState* reuse_state = nullptr;
	if(reuse_gate_requested)
	{
		reuse_state = &IndividualEventMeshReuseValidationStates()[this];
		++reuse_state->attempts;
	}
	bool local_cache_state_failure = false;
	bool local_mapping_failure = false;
	bool local_epoch_failure = false;
	unsigned long long local_id_mismatches = 0;
	unsigned long long local_coordinate_mismatches = 0;
	std::unique_ptr<ActiveMeshView> reusable_view;
	if(reuse_gate_requested)
	{
		local_cache_state_failure = !individual_event_mesh_reusable_ ||
			!individual_mesh_target_ids_.empty() ||
			tess_.GetPointNo() != canonical_count;
		local_epoch_failure = reuse_state->cached_epoch != reuse_state->epoch;
		if(reuse_state->canonical_ids.size() != canonical_count)
			local_id_mismatches = 1;
		else
			for(size_t global = 0; global < canonical_count; ++global)
				if(reuse_state->canonical_ids[global] != cells_[global].ID)
					++local_id_mismatches;
		if(!local_cache_state_failure)
		{
			try
			{
				reusable_view.reset(new ActiveMeshView(tess_, canonical_count));
				if(reusable_view->localSize() != canonical_count ||
				   reusable_view->globalSize() != canonical_count)
					local_mapping_failure = true;
				for(size_t local = 0;
					!local_mapping_failure && local < reusable_view->localSize(); ++local)
				{
					size_t const global = reusable_view->localToGlobal(local);
					if(global >= canonical_count ||
					   !reusable_view->containsGlobal(global) ||
					   reusable_view->globalToLocal(global) != local)
					{
						local_mapping_failure = true;
						break;
					}
					Vector3D const& cached = tess_.GetMeshPoint(local);
					Vector3D const& expected = all_points[global];
					if(cached.x != expected.x || cached.y != expected.y ||
					   cached.z != expected.z)
						++local_coordinate_mismatches;
				}
			}
			catch(...)
			{
				local_mapping_failure = true;
				reusable_view.reset();
			}
		}
	}
	bool const local_reusable_event_mesh = reuse_gate_requested &&
		!local_cache_state_failure && !local_mapping_failure &&
		!local_epoch_failure && local_id_mismatches == 0 &&
		local_coordinate_mismatches == 0 && reusable_view.get() != nullptr;
	// Eligibility and mode are collective: every rank either reuses the cached
	// full mesh or every rank follows the ordinary rebuilding path.
	bool const reuse_event_mesh = reuse_gate_requested &&
		!any_rank(!local_reusable_event_mesh);
	bool shadow_attempted = false;
	bool shadow_geometry_matches = false;
	// The mesh at the interval-start generator positions exists to serve the
	// first-half source phase; the fluxes use the event mesh only.  A
	// conservative force whose first half is a kick from cached
	// accelerations does not need it, so when every rank's source can run
	// from cache the build is skipped: it was half of every event's mesh
	// work.  A cell without a pending kick (first event, cleared cache,
	// centre-sink reset) makes every rank build as before, and any
	// event-mesh reuse experiment keeps the original path.
	static bool const first_half_from_cache_flag =
		ReadDefaultOnBooleanEnvironment("RICH_INDIVIDUAL_FIRST_HALF_FROM_CACHE");
	bool const first_half_from_cache =
		minimum_reuse_mode ==
			static_cast<int>(IndividualEventMeshReuseMode::Off) &&
		maximum_reuse_mode ==
			static_cast<int>(IndividualEventMeshReuseMode::Off) &&
		!any_rank(!first_half_from_cache_flag ||
			source_.IndividualFirstHalfNeedsGeometry(context));
	finish_phase(0);
	int const SyncFastMode = IndividualHydroSyncFastMode();
	unsigned long long LocalSyncVerifyMismatches = 0;
	std::ostringstream LocalSyncVerifyExample;
	LocalSyncVerifyExample << std::setprecision(17);
	vector<ComputationalCell3D> local_cells;
	vector<Conserved3D> local_extensives;
	const double event_dt = context.event_time - context.previous_event_time;
	if(first_half_from_cache)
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
	ActiveMeshView first_view = [&]() -> ActiveMeshView
	{
		if(!reuse_event_mesh)
			return build_event_mesh(all_points, seed, seed_depth_two, warm_target,
				"timeAdvanceIndividual first-half mesh", false);
		if(reuse_mode == IndividualEventMeshReuseMode::Shadow)
		{
			shadow_attempted = true;
			vector<IndividualCellGeometry> cached_geometry;
			bool local_capture_failure = false;
			try
			{
				vector<size_t> canonical_indices(canonical_count);
				std::iota(canonical_indices.begin(), canonical_indices.end(), 0);
					cached_geometry = CaptureSelectedGeometry(tess_, *reusable_view,
					canonical_indices, canonical_count);
			}
			catch(...)
			{
				local_capture_failure = true;
			}
			bool const capture_failure = any_rank(local_capture_failure);
			ActiveMeshView rebuilt = build_event_mesh(all_points, seed, seed_depth_two, warm_target,
				"timeAdvanceIndividual first-half mesh shadow", true);
			if(!capture_failure)
			{
				bool local_geometry_matches = false;
				try
				{
					local_geometry_matches = ActiveGeometryMatches(cached_geometry,
						tess_, rebuilt, canonical_count, false);
				}
				catch(...)
				{
					local_geometry_matches = false;
				}
				shadow_geometry_matches = all_ranks(local_geometry_matches);
			}
			return rebuilt;
		}
		auto const start = get_time();
		ActiveMeshView result = std::move(*reusable_view);
		auto const finish = get_time();
		DisplayTime(start, finish,
			"Individual full Voronoi reuse (previous event mesh) ");
		return result;
	}();
	finish_phase(1);
	bool const gate_failed_closed = !reuse_mode_consistent ||
		reuse_mode == IndividualEventMeshReuseMode::Conflict ||
		reuse_mode == IndividualEventMeshReuseMode::Invalid ||
		(reuse_gate_requested && !reuse_event_mesh) ||
		(shadow_attempted && !shadow_geometry_matches);
	if(reuse_state != nullptr)
	{
		if(reuse_mode == IndividualEventMeshReuseMode::Selected && reuse_event_mesh)
			++reuse_state->selected_hits;
		if(shadow_attempted)
			++reuse_state->shadow_checks;
		if(gate_failed_closed)
			++reuse_state->failed_closed;
	}
	if(minimum_reuse_mode != static_cast<int>(IndividualEventMeshReuseMode::Off) ||
	   maximum_reuse_mode != static_cast<int>(IndividualEventMeshReuseMode::Off))
	{
		unsigned long long aggregate[6] = {
			local_reusable_event_mesh ? 1ULL : 0ULL,
			local_cache_state_failure ? 1ULL : 0ULL,
			local_mapping_failure ? 1ULL : 0ULL,
			local_epoch_failure ? 1ULL : 0ULL,
			local_id_mismatches,
			local_coordinate_mismatches};
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, aggregate, 6, MPI_UNSIGNED_LONG_LONG,
			MPI_SUM, MPI_COMM_WORLD);
		int rank = 0;
		int rank_count = 1;
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
		MPI_Comm_size(MPI_COMM_WORLD, &rank_count);
#else
		int const rank = 0;
		int const rank_count = 1;
#endif
		if(rank == 0)
		{
			char const* const mode_name = reuse_mode_consistent ?
				IndividualEventMeshReuseModeName(reuse_mode) : "inconsistent";
			std::cout << "INDIVIDUAL_EVENT_MESH_REUSE mode=" << mode_name
				<< " ranks=" << rank_count
				<< " eligible_ranks=" << aggregate[0]
				<< " cache_state_failures=" << aggregate[1]
				<< " mapping_failures=" << aggregate[2]
				<< " epoch_failures=" << aggregate[3]
				<< " id_mismatches=" << aggregate[4]
				<< " coordinate_mismatches=" << aggregate[5]
				<< " selected="
				<< (reuse_mode == IndividualEventMeshReuseMode::Selected &&
					reuse_event_mesh ? 1 : 0)
				<< " shadow_checked=" << (shadow_attempted ? 1 : 0)
				<< " shadow_match="
				<< (shadow_attempted ? (shadow_geometry_matches ? 1 : 0) : -1)
				<< " failed_closed=" << (gate_failed_closed ? 1 : 0);
			if(reuse_state != nullptr)
				std::cout << " attempts_total=" << reuse_state->attempts
					<< " selected_total=" << reuse_state->selected_hits
					<< " shadow_total=" << reuse_state->shadow_checks
					<< " failed_closed_total=" << reuse_state->failed_closed;
			std::cout << std::endl;
		}
	}
		for(size_t local = 0; local < first_view.localSize(); ++local)
		{
			size_t const global = first_view.localToGlobal(local);
			if(context.isActive(global))
				individual_centroids_[global] = tess_.GetCellCM(local);
		}
	context.gravity_source_points = individual_centroids_;
	IndividualStepContext first_context = SyncFastMode == 1 ?
		first_view.RemapContextPacked(context) : first_view.remapContext(context);
	if(SyncFastMode == 2)
	{
		IndividualStepContext const PackedFirstContext =
			first_view.RemapContextPacked(context);
		CompareRemappedContext(PackedFirstContext, first_context, "first_half_context",
			LocalSyncVerifyMismatches, LocalSyncVerifyExample);
	}
	first_view.gatherOwnedInto(cells_, local_cells);
	first_view.gatherOwnedInto(extensive_, local_extensives);
	if(SyncFastMode == 1)
	{
		tess_.SyncPartialBuildDataReadOnly(local_cells, cells_);
		tess_.SyncPartialBuildDataReadOnly(local_extensives, extensive_);
	}
	else
	{
		tess_.SyncPartialBuildData(local_cells, cells_);
		tess_.SyncPartialBuildData(local_extensives, extensive_);
	}
	finish_phase(2);
	fluxes.assign(tess_.GetTotalFacesNumber(), Conserved3D());
	point_vel.clear();
	face_vel.clear();
	// face_values is not cleared here: ConditionActionFlux1::CalculateIndividualPass clears it unless
	// RICH_INDIVIDUAL_FLUX_PASSES keeps the inactive faces' entries.
	// Each face interval is one explicit midpoint step.  The state, the
	// generator velocity and the geometry of a cell that closes its interval
	// at this event are all taken from the interval start: the primitive is
	// the one stamped at the last activation (the reconstruction extrapolates
	// it to the face midpoint), the face velocity is the one that moved the
	// generators, and primitives are recovered only after this event's fluxes
	// and sources have been applied.  Recovering active primitives here, or
	// recomputing their velocity before the fluxes, paired an end-of-interval
	// state or velocity with a start-of-interval stamp and geometry; the
	// mismatch removed mass that no face ever swept.  Here the first-half
	// source terms see the velocities currently moving the generators.
	if(SyncFastMode == 1)
		point_vel = first_context.point_velocities;
	else
	{
		first_view.gatherOwnedInto(context.point_velocities, point_vel);
		// The targets were just gathered from the canonical velocities, so a full
		// sync would only write them back unchanged into a discarded copy.
		tess_.SyncPartialBuildDataReadOnly(point_vel, context.point_velocities);
		if(SyncFastMode == 2)
		{
			if(first_context.point_velocities.size() != point_vel.size())
			{
				if(LocalSyncVerifyMismatches++ == 0)
					LocalSyncVerifyExample << " stage=first_half_point_vel field=size fast="
						<< first_context.point_velocities.size() << " ref=" << point_vel.size();
			}
			else
				for(size_t i = 0; i < point_vel.size(); ++i)
					if(!SameVectorBits(first_context.point_velocities[i], point_vel[i]) &&
					   LocalSyncVerifyMismatches++ == 0)
						LocalSyncVerifyExample << " stage=first_half_point_vel index=" << i;
		}
	}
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
	context.gravity_source_points = individual_centroids_;
	auto const prediction_finish = get_time();
	DisplayTime(prediction_start, prediction_finish, "Individual generator prediction ");
	finish_phase(4);

	full_event_mesh_requested = individual_full_event_mesh_requested_;
	individual_full_event_mesh_requested_ = false;
	ActiveMeshView event_view = build_event_mesh(all_points, seed, seed_depth_two, warm_target,
		"timeAdvanceIndividual event mesh", false);
	full_event_mesh_requested = false;
		for(size_t local = 0; local < event_view.localSize(); ++local)
		{
			size_t const global = event_view.localToGlobal(local);
			if(context.isActive(global))
				individual_centroids_[global] = tess_.GetCellCM(local);
		}
	context.gravity_source_points = individual_centroids_;
	finish_phase(5);
	IndividualStepContext local_context = SyncFastMode == 1 ?
		event_view.RemapContextPacked(context) : event_view.remapContext(context);
	if(SyncFastMode == 2)
	{
		IndividualStepContext const PackedEventContext =
			event_view.RemapContextPacked(context);
		CompareRemappedContext(PackedEventContext, local_context, "event_context",
			LocalSyncVerifyMismatches, LocalSyncVerifyExample);
	}
	event_view.gatherOwnedInto(cells_, local_cells);
	event_view.gatherOwnedInto(extensive_, local_extensives);
	if(SyncFastMode == 1)
	{
		tess_.SyncPartialBuildDataReadOnly(local_cells, cells_);
		tess_.SyncPartialBuildDataReadOnly(local_extensives, extensive_);
	}
	else
	{
		tess_.SyncPartialBuildData(local_cells, cells_);
		tess_.SyncPartialBuildData(local_extensives, extensive_);
	}
	vector<ComputationalCell3D> FirstSyncedEventCells;
	if(SyncFastMode == 2)
		FirstSyncedEventCells = local_cells;
	if(adjacency_cache_enabled)
	{
		// Record the face neighbours of every owned cell in this event mesh
		// by stable ID.  Local supports map through the view; remote ghosts
		// carry their owner's ID in the synced primitive copy.  A full build
		// refreshes every cell; a partial one refreshes its targets.
		bool const AdjacencyWasEmpty = MeshTraceLevel >= 1 && individual_adjacency_.empty();
		if(individual_adjacency_realign_pending_)
			RealignRecordsById(individual_adjacency_, cells_, canonical_count);
		individual_adjacency_realign_pending_ = false;
		if(individual_adjacency_.size() != canonical_count)
			individual_adjacency_.assign(canonical_count,
				IndividualAdjacencyRecord());
		if(MeshTraceLevel >= 1)
			MarkMissingAdjacencyRecords(individual_adjacency_, AdjacencyWasEmpty);
		size_t const mesh_size = tess_.getMeshPoints().size();
		vector<int> ghost_owner(mesh_size, -1);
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
		vector<size_t> neighbors;
		for(size_t local = 0; local < event_view.localSize(); ++local)
		{
			size_t const global = event_view.localToGlobal(local);
			if(global >= canonical_count)
				continue;
			IndividualAdjacencyRecord& record = individual_adjacency_[global];
			record.cell_id = cells_[global].ID;
			record.neighbor_ids.clear();
			record.neighbor_owners.clear();
			tess_.GetNeighbors(local, neighbors);
			for(size_t neighbor : neighbors)
			{
				if(neighbor >= mesh_size || tess_.IsPointOutsideBox(neighbor))
					continue;
				size_t const neighbor_global =
					event_view.meshLocalToGlobal(neighbor);
				if(neighbor_global < canonical_count)
				{
					record.neighbor_ids.push_back(cells_[neighbor_global].ID);
					record.neighbor_owners.push_back(rank);
					continue;
				}
				int const owner = ghost_owner[neighbor];
				if(owner < 0 || owner == rank || neighbor >= local_cells.size())
					continue;
				record.neighbor_ids.push_back(local_cells[neighbor].ID);
				record.neighbor_owners.push_back(owner);
			}
		}
	}
	if(SyncFastMode == 1)
		point_vel = local_context.point_velocities;
	else
	{
		event_view.gatherOwnedInto(context.point_velocities, point_vel);
		// A full sync through a copy would write the gathered targets back
		// unchanged and copy the result over context.point_velocities.
		tess_.SyncPartialBuildDataReadOnly(point_vel, context.point_velocities);
		if(SyncFastMode == 2)
		{
			if(local_context.point_velocities.size() != point_vel.size())
			{
				if(LocalSyncVerifyMismatches++ == 0)
					LocalSyncVerifyExample << " stage=event_point_vel field=size fast="
						<< local_context.point_velocities.size() << " ref=" << point_vel.size();
			}
			else
				for(size_t i = 0; i < point_vel.size(); ++i)
					if(!SameVectorBits(local_context.point_velocities[i], point_vel[i]) &&
					   LocalSyncVerifyMismatches++ == 0)
						LocalSyncVerifyExample << " stage=event_point_vel index=" << i;
		}
	}
	finish_phase(6);

	fluxes.assign(tess_.GetTotalFacesNumber(), Conserved3D());
	// face_values: cleared by CalculateIndividualPass unless RICH_INDIVIDUAL_FLUX_PASSES keeps its entries.
	// Slopes and cell centres must come from the same primitive on every rank.
	// Both are the frozen interval-start primitives here; recovery follows
	// the flux update below.
	if(SyncFastMode != 1)
	{
		tess_.SyncPartialBuildData(local_cells, cells_);
		if(SyncFastMode == 2)
		{
			if(FirstSyncedEventCells.size() != local_cells.size())
			{
				if(LocalSyncVerifyMismatches++ == 0)
					LocalSyncVerifyExample << " stage=event_cells_dup field=size first="
						<< FirstSyncedEventCells.size() << " second=" << local_cells.size();
			}
			else
				for(size_t i = 0; i < local_cells.size(); ++i)
					if(!SameCellBits(FirstSyncedEventCells[i], local_cells[i]) &&
					   LocalSyncVerifyMismatches++ == 0)
						LocalSyncVerifyExample << " stage=event_cells_dup index=" << i;
			vector<ComputationalCell3D>().swap(FirstSyncedEventCells);
		}
	}
	bool const UseActiveIncidentFaceVel =
		dynamic_cast<ConditionActionFlux1 const*>(&GetFullStateFluxCalculator()) != nullptr;
	if(SyncFastMode == 1 && UseActiveIncidentFaceVel &&
	   local_context.active_indices.size() < event_view.localSize())
		CalcActiveIncidentFaceVelocities(tess_, point_vel, local_context.active_mask, face_vel);
	else
	{
		CalcFaceVelocities(tess_, point_vel, face_vel);
		if(SyncFastMode == 2 && UseActiveIncidentFaceVel)
		{
			vector<Vector3D> FastFaceVel;
			CalcActiveIncidentFaceVelocities(tess_, point_vel, local_context.active_mask, FastFaceVel);
			size_t const MaskSize = local_context.active_mask.size();
			if(FastFaceVel.size() != face_vel.size())
			{
				if(LocalSyncVerifyMismatches++ == 0)
					LocalSyncVerifyExample << " stage=pre_flux_face_vel field=size fast="
						<< FastFaceVel.size() << " ref=" << face_vel.size();
			}
			else
				for(size_t f = 0; f < face_vel.size(); ++f)
				{
					auto const& Neighbors = tess_.GetFaceNeighbors(f);
					bool const Active = tess_.BoundaryFace(f) ||
						(Neighbors.first < MaskSize && local_context.active_mask[Neighbors.first] != 0) ||
						(Neighbors.second < MaskSize && local_context.active_mask[Neighbors.second] != 0);
					if(Active && !SameVectorBits(FastFaceVel[f], face_vel[f]) &&
					   LocalSyncVerifyMismatches++ == 0)
						LocalSyncVerifyExample << " stage=pre_flux_face_vel face=" << f;
				}
		}
	}
	if(auto* cfl = dynamic_cast<CourantFriedrichsLewy*>(&tsc_))
		cfl->SetPointVelocities(&point_vel);
	else if(auto* cfl1d = dynamic_cast<CFL1D*>(&tsc_))
		cfl1d->SetPointVelocities(&point_vel);
	finish_phase(7);
    double D2Start = D2Now();
	GetFullStateFluxCalculator().CalculateIndividual(fluxes, tess_, face_vel,
		local_cells, local_extensives, eos_, local_context, face_values);
    D2Add(HydroD2FluxSlopes, D2Start);
	finish_phase(8);
	// Conserved-change accounting: the canonical extensives before and after
	// this event's flux update give every touched cell's net change, active or
	// passive, local or received.  suggestIndividualTimeSteps turns the mass
	// lost over an interval into a timestep limit; suggestIndividualChangeWakes
	// wakes a passive cell whose content changed by more than a set fraction.
	// Only mass, energy and thermal energy enter it, so only they are kept.
	// The default extensive updater logs every canonical cell it writes with
	// these values from before the write, and validates every canonical state
	// before writing: a cell absent from its log kept a finite pre-flux state,
	// for which the full comparison finds no change.  With that updater the log
	// replaces the owned-size snapshot and comparison.
    // RICH_INDIVIDUAL_EXTENSIVE_LOG_FORWARD (B1): 0 keeps this rule; 1 uses the
    // log of any updater that offers a complete one (IndividualCanonicalWriteLog,
    // such as ConditionExtensiveUpdater3D without conditions); 2 takes the
    // snapshot as 0 does and compares that log with it bit for bit.
    // ForwardsCanonicalWrites returns the same on every rank and may be
    // collective on its first call, so every rank calls it.
    int const LogForwardMode = IndividualExtensiveLogForwardMode();
    IndividualCanonicalWriteLog const* const WriteLog = LogForwardMode == 0 ? nullptr :
        dynamic_cast<IndividualCanonicalWriteLog const*>(&eu_);
    bool const LogForwardable = WriteLog != nullptr && WriteLog->ForwardsCanonicalWrites();
    bool const ChangeAccountingSized = individual_conserved_change_.size() == canonical_count;
	DefaultExtensiveUpdater const* const LoggingUpdater =
		LogForwardMode == 0 && individual_conserved_change_.size() == canonical_count ?
		(typeid(eu_) == typeid(DefaultExtensiveUpdater) ?
			static_cast<DefaultExtensiveUpdater const*>(&eu_) : nullptr) : nullptr;
    IndividualCanonicalWriteLog const* const ForwardedLog =
        LogForwardMode == 1 && LogForwardable && ChangeAccountingSized ? WriteLog : nullptr;
    // Collective (VerifyForwardedCanonicalWrites reduces), so it must not depend on the rank-local accounting size;
    // mode 2 always takes the snapshot, so every rank can compare.
    bool const VerifyForwardedLog = LogForwardMode == 2 && LogForwardable;
	vector<IndividualPreFluxState>& pre_flux = individual_pre_flux_extensives_scratch_;
    D2Start = D2Now();
	if(LoggingUpdater == nullptr && ForwardedLog == nullptr)
	{
		pre_flux.resize(canonical_count);
		for(size_t global = 0; global < canonical_count; ++global)
			pre_flux[global] = IndividualPreFluxState{extensive_[global].mass,
				extensive_[global].energy, extensive_[global].internal_energy};
	}
    D2Add(HydroD2Snapshot, D2Start);
    // RICH_INDIVIDUAL_ALL_ACTIVE_IDENTITY (B9): on an event where every rank is all-active and its event mesh holds
    // the canonical cells in order, the extensive updater may run its identity transaction.  The condition is agreed
    // in one reduction, only when the switch is on; the guard returns the updater to the s48 transaction on every exit.
    int const IdentityMode = IndividualAllActiveIdentityMode();
    IndividualCanonicalWriteLog const* IdentityUpdater = nullptr;
    if(IdentityMode != 0) {
        std::vector<size_t> const& LocalToGlobal = event_view.localToGlobalMapping();
        bool LocalIdentity = event_view.localSize() == canonical_count &&
            local_context.active_indices.size() == canonical_count;
        for(size_t Local = 0; LocalIdentity && Local < LocalToGlobal.size(); ++Local)
            LocalIdentity = LocalToGlobal[Local] == Local;
        if(all_ranks(LocalIdentity)) {
            IdentityUpdater = dynamic_cast<IndividualCanonicalWriteLog const*>(&eu_);
            if(IdentityUpdater != nullptr && !IdentityUpdater->SetAllActiveIdentity(0))
                IdentityUpdater = nullptr;
        }
    }
    struct IdentityGuard {
        IndividualCanonicalWriteLog const* Updater;
        ~IdentityGuard() {
            if(Updater != nullptr)
                Updater->SetAllActiveIdentity(0);
        }
    } const IdentityReset{IdentityUpdater};
    D2Start = D2Now();
    if(IdentityUpdater != nullptr && IdentityMode == 2) {
        // Identity transaction with the conservation check on copies, then the s48 transaction, whose result is kept.
        vector<Conserved3D> IdentityWork = local_extensives;
        vector<Conserved3D> IdentityCanonical = extensive_;
        IdentityUpdater->SetAllActiveIdentity(2);
        eu_.UpdateIndividual(fluxes, tess_, local_context, local_cells, IdentityWork, context.event_time, face_vel,
            point_vel, face_values, &cells_, &IdentityCanonical);
        IdentityUpdater->SetAllActiveIdentity(0);
        eu_.UpdateIndividual(fluxes, tess_, local_context, local_cells, local_extensives, context.event_time, face_vel,
            point_vel, face_values, &cells_, &extensive_);
        VerifyIdentityTransaction(IdentityWork, local_extensives, IdentityCanonical, extensive_, context.event_tick);
    }
    else {
        if(IdentityUpdater != nullptr)
            IdentityUpdater->SetAllActiveIdentity(1);
	eu_.UpdateIndividual(fluxes, tess_, local_context, local_cells, local_extensives,
		context.event_time, face_vel, point_vel, face_values, &cells_, &extensive_);
        if(IdentityUpdater != nullptr)
            IdentityUpdater->SetAllActiveIdentity(0);
    }
    D2Add(HydroD2Extensive, D2Start);
    if(D2Timers)
    {
        auto const* const ValidationLog = dynamic_cast<IndividualCanonicalWriteLog const*>(&eu_);
        D2Record[HydroD2Validation] = ValidationLog != nullptr ? ValidationLog->LastValidationSeconds() : 0.0;
        D2Record[HydroD2Forwarded] = LoggingUpdater != nullptr || ForwardedLog != nullptr ? 1.0 : 0.0;
    }
    if(VerifyForwardedLog) {
        VerifyForwardedCanonicalWrites(WriteLog->LastForwardedCanonicalWrites(), pre_flux, extensive_,
            canonical_count, context.event_tick);
    }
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
		for(size_t global = 0; global < canonical_count; ++global)
			if(context.isActive(global))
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
    D2Start = D2Now();
	if(LoggingUpdater != nullptr)
	{
		// Each written cell appears once and the per-cell sums are independent,
		// so the order of the log does not matter.
		if(!LoggingUpdater->LastCanonicalWritesComplete())
			throw std::logic_error(
				"Individual conserved-change accounting: the extensive updater left no canonical write log");
		for(auto const& Write : LoggingUpdater->GetLastCanonicalWrites())
			AccumulateChange(Write.CanonicalIndex, Write.Mass, Write.Energy, Write.InternalEnergy);
	}
    else if(ForwardedLog != nullptr)
    {
        // As above: each written cell appears once (mode 2 checks it), so the
        // order of the log does not matter.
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
    D2Add(HydroD2Accounting, D2Start);
	if(local_context.gravity_source_masses.size() != extensive_.size())
		throw std::logic_error(
			"Individual gravity source mass cache has the wrong canonical size");
	for(size_t global = 0; global < extensive_.size(); ++global)
		local_context.gravity_source_masses[global] = extensive_[global].mass;
	// Second-half source terms may depend on primitive fields; recover them
	// from the flux-updated extensive state before source evaluation.
#ifdef RICH_MPI
	if(entropy_fix_enabled)
		tess_.SyncPartialBuildData(local_extensives, extensive_);
#endif
    D2Start = D2Now();
	cu_.UpdateIndividual(local_cells, eos_, tess_, local_extensives, local_context);
    D2Add(HydroD2Recover, D2Start);
	finish_phase(9);
	// The elapsed intervals are closed.  Choose the velocities that move the
	// generators of the cells activated here through their coming interval,
	// from the recovered primitives and the event-mesh geometry.  The same
	// velocities close that interval's fluxes at its end.
	{
		event_view.scatterOwned(local_cells, cells_);
		vector<Vector3D> next_point_velocities;
        D2Start = D2Now();
		pm_(tess_, local_cells, context.event_time, next_point_velocities);
        D2Add(HydroD2PointMotion, D2Start);
		bool const event_mesh_is_partial = any_rank(
			event_view.localSize() != canonical_count);
        // RICH_INDIVIDUAL_ACTIVE_HILBERT_TARGET_PLAN: the final event-mesh targets, for the ownership planner (no
        // build follows).  Only when Simulation asked for them; nothing here changes the step.
        if(context.event_target_record != nullptr) {
            IndividualEventTargetRecord& TargetRecord = *context.event_target_record;
            TargetRecord.MeshPartial = event_mesh_is_partial;
            if(event_mesh_is_partial)
                TargetRecord.Targets = event_view.localToGlobalMapping();
            else
                TargetRecord.Targets.clear();
            TargetRecord.Recorded = true;
        }
        // RICH_INDIVIDUAL_HYDRO_TARGET_PASSES (B10): RoundCells3D receives the active targets, whose velocities are
        // the only ones read below; the guard clears the list on every exit.  Agreed on every rank (collective on
        // first use), and the motion's type is the same on every rank.
        int const TargetPassesMode = IndividualHydroTargetPassesMode();
        RoundCells3D const* const RoundCellsMotion = TargetPassesMode != 0 ?
            dynamic_cast<RoundCells3D const*>(&pm_) : nullptr;
        struct ActiveTargetsGuard {
            RoundCells3D const* Motion;
            ~ActiveTargetsGuard() {
                if(Motion != nullptr)
                    Motion->SetIndividualActiveTargets(nullptr);
            }
        } const ActiveTargetsReset{RoundCellsMotion};
        if(RoundCellsMotion != nullptr)
            RoundCellsMotion->SetIndividualActiveTargets(&local_context.active_indices);
        D2Start = D2Now();
		if(event_mesh_is_partial)
		{
			vector<Vector3D> all_next_velocities = context.point_velocities;
			pm_.ApplyFixIndividual(tess_, local_cells, cells_,
				context.event_time, event_dt, next_point_velocities,
				all_next_velocities);
		}
		else
			pm_.ApplyFix(tess_, local_cells, context.event_time, event_dt,
				next_point_velocities);
        D2Add(HydroD2ApplyFix, D2Start);
        if(D2Timers && RoundCellsMotion != nullptr) {
            RoundCells3D::TargetPassCounts const& FixCounts = RoundCellsMotion->LastTargetPassCounts();
            D2Record[HydroD2FixKicked] = static_cast<double>(FixCounts.Kicked);
            D2Record[HydroD2FixSlowed] = static_cast<double>(FixCounts.Slowed);
            D2Record[HydroD2FixSent] = static_cast<double>(FixCounts.Sent);
        }
		// Cell trace: the velocity that moved each traced generator through the
		// interval closing here, captured before this event replaces it.
		std::vector<std::size_t> const& trace_ids = IndividualTraceCellIds();
		std::vector<std::pair<size_t, Vector3D>> traced_closed;
		if(!trace_ids.empty())
			for(size_t local = 0; local < event_view.localSize(); ++local)
			{
				size_t const global = event_view.localToGlobal(local);
				if(global < canonical_count && std::binary_search(trace_ids.begin(),
					trace_ids.end(), static_cast<std::size_t>(cells_[global].ID)))
					traced_closed.emplace_back(local, context.point_velocities.at(global));
			}
		// Only cells whose interval begins at this event replace their cached
		// velocity; passive closure cells keep the velocity of their own interval.
		for(size_t local : local_context.active_indices)
		{
			if(local >= next_point_velocities.size())
				throw std::logic_error(
					"Individual point-velocity update is outside the event mesh");
			context.point_velocities.at(event_view.localToGlobal(local)) =
				next_point_velocities[local];
		}
		event_view.gatherOwnedInto(context.point_velocities, point_vel);
		tess_.SyncPartialBuildDataReadOnly(point_vel, context.point_velocities);
		// Timestep limits are evaluated from these face velocities.
		if(SyncFastMode == 1 && local_context.active_indices.size() < event_view.localSize())
			CalcOwnedActiveFaceVelocities(tess_, point_vel, local_context.active_indices,
				local_context.active_mask, face_vel);
		else
		{
			CalcFaceVelocities(tess_, point_vel, face_vel);
			if(SyncFastMode == 2)
			{
				vector<Vector3D> FastPostFaceVel;
				CalcOwnedActiveFaceVelocities(tess_, point_vel, local_context.active_indices,
					local_context.active_mask, FastPostFaceVel);
				if(FastPostFaceVel.size() != face_vel.size())
				{
					if(LocalSyncVerifyMismatches++ == 0)
						LocalSyncVerifyExample << " stage=post_pm_face_vel field=size fast="
							<< FastPostFaceVel.size() << " ref=" << face_vel.size();
				}
				else
					for(size_t const Local : local_context.active_indices)
						for(size_t const Face : tess_.GetCellFaces(Local))
							if(!SameVectorBits(FastPostFaceVel[Face], face_vel[Face]) &&
							   LocalSyncVerifyMismatches++ == 0)
								LocalSyncVerifyExample << " stage=post_pm_face_vel face=" << Face;
			}
		}
		// Cell trace, geometry half: generator, centroid, the velocity that
		// moved it through the closed interval and the one installed now, and
		// every face neighbour's generator and installed velocity.  The limits
		// half is printed by suggestIndividualTimeSteps.
		if(!trace_ids.empty())
		{
			int trace_rank = 0;
			vector<int> trace_owner;
#ifdef RICH_MPI
			MPI_Comm_rank(MPI_COMM_WORLD, &trace_rank);
			if(!traced_closed.empty())
			{
				trace_owner.assign(tess_.getMeshPoints().size(), -1);
				auto const& duplicate_ranks = tess_.GetDuplicatedProcs();
				auto const& ghost_indices = tess_.GetGhostIndeces();
				for(size_t peer = 0; peer < ghost_indices.size() &&
					peer < duplicate_ranks.size(); ++peer)
					for(size_t ghost : ghost_indices[peer])
						if(ghost < trace_owner.size())
							trace_owner[ghost] = duplicate_ranks[peer];
			}
#endif
			auto const xyz = [](std::ostream& out, Vector3D const& value)
			{
				out << value.x << ',' << value.y << ',' << value.z;
			};
			std::ostringstream records;
			records << std::setprecision(12);
			for(auto const& traced : traced_closed)
			{
				size_t const local = traced.first;
				size_t const global = event_view.localToGlobal(local);
				Vector3D const& r = tess_.GetMeshPoint(local);
				Vector3D const& s = tess_.GetCellCM(local);
				double const width = tess_.GetWidth(local);
				Vector3D const& w = point_vel.at(local);
				records << "INDIVIDUAL_CELL_TRACE event_tick=" << context.event_tick
					<< " previous_event_tick=" << context.previous_event_tick
					<< " event_time=" << context.event_time
					<< " cell_id=" << cells_[global].ID << " rank=" << trace_rank
					<< " active=" << (context.isActive(global) ? 1 : 0)
					<< " bin=" << (global < context.cell_time_bins.size() ?
						static_cast<int>(context.cell_time_bins[global]) : -1)
					<< " cell_dt=" << context.cellTimeStep(global)
					<< " primitive_tick=" << (global < context.primitive_ticks.size() ?
						context.primitive_ticks[global] : 0)
					<< " r=";
				xyz(records, r);
				records << " centroid=";
				xyz(records, s);
				records << " width=" << width << " volume=" << tess_.GetVolume(local)
					<< " d_over_width=" << fastabs(s - r) / width << " v=";
				xyz(records, local_cells.at(local).velocity);
				records << " w_closed=";
				xyz(records, traced.second);
				records << " w_next=";
				xyz(records, w);
				records << '\n';
				for(size_t const face : tess_.GetCellFaces(local))
				{
					auto const& sides = tess_.GetFaceNeighbors(face);
					size_t const other = sides.first == local ? sides.second : sides.first;
					records << "INDIVIDUAL_CELL_TRACE_FACE event_tick=" << context.event_tick
						<< " cell_id=" << cells_[global].ID << " face_area=" << tess_.GetArea(face);
					if(tess_.BoundaryFace(face) || tess_.IsPointOutsideBox(other) ||
						other >= local_cells.size() || other >= point_vel.size())
					{
						records << " boundary=1\n";
						continue;
					}
					Vector3D const& r_other = tess_.GetMeshPoint(other);
					Vector3D const& w_other = point_vel[other];
					double const separation = fastabs(r_other - r);
					// Same-rank cells outside the partial target map to a
					// canonical index like owned ones; remote ghosts carry
					// their owner from the exchange metadata.
					size_t const other_global = event_view.meshLocalToGlobal(other);
					bool const other_local = other_global < canonical_count;
					int const owner = other_local ? trace_rank :
						(other < trace_owner.size() ? trace_owner[other] : -1);
					records << " neighbor_id=" << (other_local ?
							cells_[other_global].ID : local_cells[other].ID)
						<< " neighbor_owner=" << owner << " r_neighbor=";
					xyz(records, r_other);
					records << " w_neighbor=";
					xyz(records, w_other);
					records << " separation=" << separation
						<< " relative_speed=" << fastabs(w - w_other)
						<< " approach_speed=" << (separation > 0 ?
							ScalarProd(w - w_other, r_other - r) / separation : 0.0)
						<< '\n';
				}
			}
			EmitIndividualCellTrace(records.str());
		}
	}
	finish_phase(10);
	double const second_source_start = StepDiagnosticWallTime();
	source_.ApplyIndividual(tess_, local_cells, fluxes, point_vel,
		context.event_time, local_context, IndividualSourcePhase::SecondHalf,
		local_extensives);
	last_source_step_timing_.second_seconds +=
		StepDiagnosticWallTime() - second_source_start;
	++last_source_step_timing_.calls;
	for(size_t local = 0; local < event_view.localSize(); ++local)
	{
		size_t const global = event_view.localToGlobal(local);
		context.cached_accelerations[global] = local_context.cached_accelerations[local];
		context.gravity_half_kick_pending[global] =
			local_context.gravity_half_kick_pending[local];
	}
	finish_phase(11);
#ifdef RICH_MPI
	if(entropy_fix_enabled)
		tess_.SyncPartialBuildData(local_extensives, extensive_);
#endif
    D2Start = D2Now();
	cu_.UpdateIndividual(local_cells, eos_, tess_, local_extensives, local_context);
    D2Add(HydroD2FinalUpdate, D2Start);
	event_view.scatterOwned(local_cells, cells_);
	event_view.scatterOwned(local_extensives, extensive_);
	// all_points is not used after this point.
	individual_points_.swap(all_points);
	individual_event_mesh_reusable_ =
		event_view.localSize() == canonical_count &&
		individual_mesh_target_ids_.empty();
	if(reuse_state != nullptr)
	{
		if(individual_event_mesh_reusable_)
		{
			reuse_state->canonical_ids.resize(canonical_count);
			for(size_t global = 0; global < canonical_count; ++global)
				reuse_state->canonical_ids[global] = cells_[global].ID;
			reuse_state->cached_epoch = reuse_state->epoch;
		}
		else
		{
			reuse_state->canonical_ids.clear();
			reuse_state->cached_epoch = std::numeric_limits<size_t>::max();
		}
	}
	finish_phase(12);
	if(SyncFastMode == 2)
		ReportHydroSyncVerify(LocalSyncVerifyMismatches, LocalSyncVerifyExample.str(),
			"timeAdvanceIndividual", context.event_tick);
	if(phase_trace)
	{
		phase_record[individual_hydro_total_index] = std::accumulate(
			phase_record.begin(),
			phase_record.begin() + individual_hydro_phase_count, 0.0);
		phase_record[individual_hydro_active_index] =
			static_cast<double>(context.active_indices.size());
		phase_record[individual_hydro_canonical_index] =
			static_cast<double>(canonical_count);
		phase_record[individual_hydro_profiled_index] =
			mpi_wait_profiler::Enabled() ? 1.0 : 0.0;
		ReportIndividualHydroPhaseTiming(phase_record);
	}
    if(D2Timers)
    {
        D2Record[HydroD2Targets] = static_cast<double>(event_view.localSize());
        D2Record[HydroD2Active] = static_cast<double>(local_context.active_indices.size());
        D2Record[HydroD2Canonical] = static_cast<double>(canonical_count);
        ReportHydroD2(D2Record, context.event_tick, LogForwardMode);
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
		std::uint64_t event_tick, unsigned long long* out_count = nullptr)
	{
		unsigned long long count = local_count;
		int rank = 0;
#ifdef RICH_MPI
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
		MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
			MPI_COMM_WORLD);
#endif
		if(out_count != nullptr)
			*out_count = count;
		if(count == 0 || rank != 0)
			return;
		std::cout << "INDIVIDUAL_CONSERVED_GUARD event_tick=" << event_tick
			<< ' ' << kind << '=' << count;
		if(RuntimeLogDetailed() && local_count > 0)
			std::cout << std::setprecision(6) << " rank0_example_cell=" << local_id
				<< " ratio=" << local_extreme;
		std::cout << std::endl;
	}

	// Accuracy of the conserved-change wake: the change ratio a woken cell has
	// accumulated when it activates, against twice the wake fraction.  Censored
	// samples lost their accumulators before activating.  Collective.
	void ReportIndividualChangeWakeActivation(IndividualChangeWakeAccounting::Tally const& local,
		unsigned long long outstanding, double limit, std::uint64_t event_tick,
		unsigned long long* out_counts = nullptr, double* out_largest = nullptr)
	{
		unsigned long long counts[7] = {local.issued, local.sampled, local.sampled_above,
			local.censored, local.censored_above, local.sampled_after_issue_above, outstanding};
		double largest[4] = {local.sampled_largest, local.censored_largest, local.issued_largest,
			local.sampled_after_issue_largest};
		int rank = 0;
#ifdef RICH_MPI
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
		MPI_Allreduce(MPI_IN_PLACE, counts, 7, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE, largest, 4, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
		if(out_counts != nullptr)
			std::copy(counts, counts + 7, out_counts);
		if(out_largest != nullptr)
			std::copy(largest, largest + 4, out_largest);
		if((counts[0] == 0 && counts[1] == 0 && counts[3] == 0) || rank != 0)
			return;
		// issued/sampled/censored are per event; outstanding is the current count, so over a run
		// sum(issued) = sum(sampled) + sum(censored) + final outstanding.
		std::cout << "INDIVIDUAL_CHANGE_WAKE_ACTIVATION event_tick=" << event_tick
			<< " issued=" << counts[0] << " samples=" << counts[1] << " above_limit=" << counts[2]
			<< " censored=" << counts[3] << " censored_above_limit=" << counts[4]
			<< " after_issue_above_limit=" << counts[5] << " outstanding=" << counts[6]
			<< std::setprecision(6) << " largest_ratio=" << largest[0]
			<< " censored_largest_ratio=" << largest[1] << " issued_largest_ratio=" << largest[2]
			<< " after_issue_largest_ratio=" << largest[3] << " limit=" << limit;
		if(RuntimeLogDetailed() && local.sampled > 0)
			std::cout << " rank0_example_cell=" << local.sampled_largest_id
				<< " rank0_ratio=" << local.sampled_largest;
		std::cout << std::endl;
	}

	// Guard floor (RICH_INDIVIDUAL_GUARD_FLOOR, applied by default since
	// 2026-09-25: on the TDE the thermal-loss guard held near-vacuum cells at
	// the central sink's edge at 0.02-0.05 of the global step, and the floor
	// gave 4.4x the individual throughput with a state closer to the global
	// run's (guard-floor A/B/G from snap_full_54; the crash-50107 restart passed
	// with it, the drift guard never below the floor there).  The floor is the
	// smallest hydro/source limit (CFL and source term, not radiation's cap)
	// over the owned cells, each cached from the
	// cell's latest activation or synchronized evaluation: the hydro part of
	// the step a global step would take, except that inactive cells contribute
	// the limit of their interval start (not refreshed) and cells without an
	// entry on this rank (new AMR children, migrated cells, until activated)
	// contribute nothing; the report gives how many owned cells have an entry,
	// not their age.  "report" counts the mesh-drift,
	// mass-loss and thermal-loss limits below it; "apply" also raises them to
	// it.  Agreed across ranks with the other experiment switches.
	struct IndividualGuardFloorMode
	{
		bool apply;
		bool report;
	};

	IndividualGuardFloorMode IndividualGuardFloor()
	{
		IndividualGuardFloorSetting const setting =
			AgreedIndividualExperimentSettings().guard_floor;
		return IndividualGuardFloorMode{setting == IndividualGuardFloorSetting::apply,
			setting != IndividualGuardFloorSetting::off};
	}

	// Guard limits below the floor in one event (applied or not) and the
	// deepest one: kind 0 drift, 1 mass loss, 2 thermal loss.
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

	// Rank-0 record per event: the floor, whether it was applied, the cells
	// the floor's cache covers, the guard limits below it by kind, and the
	// deepest one (MINLOC of limit/floor, broadcast from its rank).
	void ReportIndividualGuardFloor(IndividualGuardFloorTally const& tally,
		double floor, bool applied, unsigned long long covered,
		unsigned long long owned, std::uint64_t event_tick,
		unsigned long long* out_counts = nullptr, double* out_ratio = nullptr)
	{
		unsigned long long counts[5] = {tally.below[0], tally.below[1], tally.below[2],
			covered, owned};
		unsigned long long id = tally.id;
		double record[9];
		std::copy(tally.record, tally.record + 9, record);
		int rank = 0;
#ifdef RICH_MPI
		MPI_Comm_rank(MPI_COMM_WORLD, &rank);
		struct
		{
			double value;
			int rank;
		} deepest = {tally.ratio, rank};
		MPI_Allreduce(MPI_IN_PLACE, counts, 5, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
			MPI_COMM_WORLD);
		MPI_Allreduce(MPI_IN_PLACE, &deepest, 1, MPI_DOUBLE_INT, MPI_MINLOC,
			MPI_COMM_WORLD);
		MPI_Bcast(record, 9, MPI_DOUBLE, deepest.rank, MPI_COMM_WORLD);
		MPI_Bcast(&id, 1, MPI_UNSIGNED_LONG_LONG, deepest.rank, MPI_COMM_WORLD);
		double const ratio = deepest.value;
#else
		double const ratio = tally.ratio;
#endif
		if(out_counts != nullptr)
			std::copy(counts, counts + 5, out_counts);
		if(out_ratio != nullptr)
			*out_ratio = ratio;
		// Printed only for events with a guard limit below the floor (it runs
		// on every event now that the floor is applied by default).
		if(rank != 0 || counts[0] + counts[1] + counts[2] == 0)
			return;
		static char const* const names[3] = {"drift", "mass", "thermal"};
		int const kind = static_cast<int>(record[0]);
		std::ostringstream line;
		line << std::setprecision(6) << "INDIVIDUAL_GUARD_FLOOR event_tick=" << event_tick
			<< " floor=" << floor << " applied=" << (applied ? 1 : 0)
			<< " covered=" << counts[3] << " owned=" << counts[4]
			<< " below_drift=" << counts[0] << " below_mass=" << counts[1]
			<< " below_thermal=" << counts[2];
		if(counts[0] + counts[1] + counts[2] > 0 && kind >= 0 && kind < 3)
			line << " deepest_ratio=" << ratio
				<< " example_id=" << id
				<< " example_reason=" << names[kind]
				<< " example_guard_limit=" << record[1]
				<< " example_hydro_limit=" << record[2]
				<< " example_position=" << record[3] << ',' << record[4] << ',' << record[5]
				<< " example_density=" << record[6]
				<< " example_speed=" << record[7]
				<< " example_pressure=" << record[8];
		std::cout << line.str() << std::endl;
	}

	struct FusedGuardReportValues
	{
		unsigned long long Counts[16] = {};
		double WakeLargest[4] = {};
		double FloorDeepestRatio = std::numeric_limits<double>::infinity();
	};

	// Fused counterpart of the six ReportIndividual* reductions in
	// suggestIndividualTimeSteps (RICH_INDIVIDUAL_HYDRO_SYNC_FAST): one 16-ull
	// MPI_Allreduce(SUM), plus wake MAX and floor MINLOC/Bcast only when their
	// global counts are nonzero.  Emits the exact same rank-0 output lines.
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
		std::uint64_t EventTick, bool PrintOutput,
		FusedGuardReportValues* OutValues = nullptr)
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
			if(!PrintOutput || GlobalCount == 0 || Rank != 0)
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
			if(PrintOutput && Rank == 0)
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
			if(PrintOutput && Rank == 0)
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

		if(OutValues != nullptr)
		{
			std::copy(Counts, Counts + 16, OutValues->Counts);
			std::copy(WakeLargest, WakeLargest + 4, OutValues->WakeLargest);
			OutValues->FloorDeepestRatio = FloorRatio;
		}
	}
}

void HDSim3D::suggestIndividualTimeSteps(const IndividualStepContext& context,
	vector<double>& time_step_limits) const
{
	int const SyncFastMode = IndividualHydroSyncFastMode();
	unsigned long long LocalVerifyMismatches = 0;
	std::ostringstream LocalVerifyExample;
	LocalVerifyExample << std::setprecision(17);
	ActiveMeshView const view(tess_, context.active_mask.size());
	IndividualStepContext local_context;
	vector<double> local_limits(tess_.GetPointNo(),
		std::numeric_limits<double>::infinity());
	if(SyncFastMode == 1)
	{
		local_context = view.RemapOwnedActiveOnly(context);
		vector<ComputationalCell3D> local_cells(view.localSize());
		for(size_t const local : local_context.active_indices)
			local_cells[local] = cells_.at(view.localToGlobal(local));
		tsc_.SuggestIndividualTimeSteps(tess_, local_cells, eos_, face_vel_scratch_,
			context.event_time, local_context, local_limits);
	}
	else
	{
		local_context = view.remapContext(context, false);
		vector<ComputationalCell3D> local_cells = view.gatherOwned(cells_);
		// The targets were just gathered from cells_, so a full sync would only
		// write them back unchanged into a discarded owned-size copy.
		tess_.SyncPartialBuildDataReadOnly(local_cells, cells_);
		tsc_.SuggestIndividualTimeSteps(tess_, local_cells, eos_, face_vel_scratch_,
			context.event_time, local_context, local_limits);
		if(SyncFastMode == 2)
		{
			IndividualStepContext const FastContext = view.RemapOwnedActiveOnly(context);
			vector<ComputationalCell3D> FastCells(view.localSize());
			for(size_t const Local : FastContext.active_indices)
				FastCells[Local] = cells_.at(view.localToGlobal(Local));
			vector<double> FastLimits(tess_.GetPointNo(),
				std::numeric_limits<double>::infinity());
			tsc_.SuggestIndividualTimeSteps(tess_, FastCells, eos_, face_vel_scratch_,
				context.event_time, FastContext, FastLimits);
			if(FastContext.active_indices != local_context.active_indices)
			{
				if(LocalVerifyMismatches++ == 0)
					LocalVerifyExample << " field=active_indices fast="
						<< FastContext.active_indices.size() << " ref="
						<< local_context.active_indices.size();
			}
			else
				for(size_t const Local : local_context.active_indices)
					if(!SameDoubleBits(FastLimits[Local], local_limits[Local]) &&
					   LocalVerifyMismatches++ == 0)
						LocalVerifyExample << " field=local_limit local=" << Local
							<< " fast=" << FastLimits[Local] << " ref=" << local_limits[Local];
		}
	}
	if(individual_limit_reason_.size() != extensive_.size())
		individual_limit_reason_.assign(extensive_.size(), 0);
	for(size_t const local : local_context.active_indices)
	{
		size_t const global = view.localToGlobal(local);
		individual_limit_reason_.at(global) = 0;
		if(local_limits.at(local) < time_step_limits.at(global))
			individual_limit_reason_.at(global) = 1;
		time_step_limits.at(global) = std::min(
			time_step_limits.at(global), local_limits.at(local));
	}
	// Guard floor (see IndividualGuardFloor): the smallest cached hydro/source
	// limit over the owned cells.  One MPI_MIN per event, only when the floor
	// is applied or reported.
	IndividualGuardFloorMode const floor_mode = IndividualGuardFloor();
	double guard_floor = std::numeric_limits<double>::infinity();
	unsigned long long floor_covered = 0;
	if(floor_mode.report)
	{
		auto const RunIndexedGuardFloor = [&](double& OutFloor, unsigned long long& OutCovered)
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
				if(std::isfinite(hydro_limit) && hydro_limit > 0)
					IndividualHydroLimitValues_[view.localToGlobal(local)] = hydro_limit;
			}
			OutFloor = std::numeric_limits<double>::infinity();
			OutCovered = 0;
			for(double const Value : IndividualHydroLimitValues_)
			{
				if(std::isfinite(Value))
				{
					OutFloor = std::min(OutFloor, Value);
					++OutCovered;
				}
			}
#ifdef RICH_MPI
			MPI_Allreduce(MPI_IN_PLACE, &OutFloor, 1, MPI_DOUBLE, MPI_MIN,
				MPI_COMM_WORLD);
#endif
		};
		if(SyncFastMode == 1)
			RunIndexedGuardFloor(guard_floor, floor_covered);
		else
		{
			double FastGuardFloor = std::numeric_limits<double>::infinity();
			unsigned long long FastFloorCovered = 0;
			if(SyncFastMode == 2)
				RunIndexedGuardFloor(FastGuardFloor, FastFloorCovered);
			for(size_t const local : local_context.active_indices)
			{
				double const hydro_limit = local_limits.at(local);
				if(std::isfinite(hydro_limit) && hydro_limit > 0)
					individual_hydro_limit_by_id_[cells_.at(view.localToGlobal(local)).ID] =
						hydro_limit;
			}
			// Drop cells that no longer exist (AMR removal, migration).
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
			for(ComputationalCell3D const& cell : cells_)
			{
				auto const found = individual_hydro_limit_by_id_.find(cell.ID);
				if(found != individual_hydro_limit_by_id_.end())
				{
					guard_floor = std::min(guard_floor, found->second);
					++floor_covered;
				}
			}
#ifdef RICH_MPI
			MPI_Allreduce(MPI_IN_PLACE, &guard_floor, 1, MPI_DOUBLE, MPI_MIN,
				MPI_COMM_WORLD);
#endif
			if(SyncFastMode == 2)
			{
				if(!SameDoubleBits(FastGuardFloor, guard_floor) &&
				   LocalVerifyMismatches++ == 0)
					LocalVerifyExample << " field=guard_floor fast=" << FastGuardFloor
						<< " ref=" << guard_floor;
				if(FastFloorCovered != floor_covered && LocalVerifyMismatches++ == 0)
					LocalVerifyExample << " field=floor_covered fast=" << FastFloorCovered
						<< " ref=" << floor_covered;
			}
		}
	}
	// Kept for drivers that need the global-step reference between events
	// (GetIndividualGlobalStepReference); the same value on every rank.
	individual_global_step_reference_ =
		std::isfinite(guard_floor) && guard_floor > 0 ? guard_floor : 0;
	bool const apply_floor = floor_mode.apply && std::isfinite(guard_floor) &&
		guard_floor > 0;
	IndividualGuardFloorTally floor_tally;
	// A guard limit below the floor and binding: counted, and raised to the
	// floor when it is applied.
	auto floor_guard = [&](int kind, double& limit, size_t global)
	{
		if(!floor_mode.report || !std::isfinite(guard_floor) ||
		   !(limit < guard_floor) || !(limit < time_step_limits.at(global)))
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
		floor_tally.note(kind, limit, guard_floor, hydro_limit, cells_[global].ID,
			position, cells_[global]);
		if(apply_floor)
			limit = guard_floor;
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
	for(size_t const local : local_context.active_indices)
	{
		if(local >= local_point_velocities.size())
			continue;
		Vector3D const& point_velocity = local_point_velocities[local];
		Vector3D const& point = tess_.GetMeshPoint(local);
		double limit = std::numeric_limits<double>::infinity();
		auto const& faces = tess_.GetCellFaces(local);
		for(size_t const face : faces)
		{
			if(tess_.BoundaryFace(face))
				continue;
			auto const& neighbors = tess_.GetFaceNeighbors(face);
			size_t const other = neighbors.first == local ?
				neighbors.second : neighbors.first;
			if(other >= local_point_velocities.size())
				continue;
			Vector3D const separation = point - tess_.GetMeshPoint(other);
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
		size_t const global = view.localToGlobal(local);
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
	}
	unsigned long long RefGuardCounts[16] = {};
	if(SyncFastMode != 1)
		ReportIndividualConservedGuard("mesh_drift_limited", drift_limited,
			drift_tightest, drift_id, context.event_tick, &RefGuardCounts[0]);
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
	if(SyncFastMode != 1)
		ReportIndividualConservedGuard("step_overruns", overruns, worst_overrun,
			overrun_id, context.event_tick, &RefGuardCounts[1]);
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
	struct TracedLimits
	{
		size_t global;
		double hydro;
		double drift_time;
		double mass;
		double thermal;
	};
	std::vector<std::size_t> const& trace_ids = IndividualTraceCellIds();
	std::vector<TracedLimits> traced_limits;
	if(!trace_ids.empty())
		for(size_t const local : local_context.active_indices)
		{
			size_t const global = view.localToGlobal(local);
			if(global >= cells_.size() || !std::binary_search(trace_ids.begin(),
				trace_ids.end(), static_cast<std::size_t>(cells_[global].ID)))
				continue;
			TracedLimits traced{global, local_limits.at(local),
				std::numeric_limits<double>::infinity(),
				std::numeric_limits<double>::infinity(),
				std::numeric_limits<double>::infinity()};
			if(local < local_point_velocities.size())
				for(size_t const face : tess_.GetCellFaces(local))
				{
					if(tess_.BoundaryFace(face))
						continue;
					auto const& sides = tess_.GetFaceNeighbors(face);
					size_t const other = sides.first == local ? sides.second : sides.first;
					if(other >= local_point_velocities.size())
						continue;
					double const drift = fastabs(local_point_velocities[local] -
						local_point_velocities[other]);
					double const distance = fastabs(tess_.GetMeshPoint(local) -
						tess_.GetMeshPoint(other));
					if(drift > 0 && distance > 0)
						traced.drift_time = std::min(traced.drift_time, distance / drift);
				}
			if(global < individual_conserved_change_.size())
			{
				IndividualConservedChange const& change = individual_conserved_change_[global];
				double const interval = context.cellTimeStep(global);
				if(change.mass_loss > 0 && interval > 0 && extensive_[global].mass > 0 &&
					std::isfinite(change.mass_loss))
					traced.mass = loss_fraction * extensive_[global].mass * interval /
						change.mass_loss;
				if(change.thermal_loss > 0 && interval > 0 &&
					extensive_[global].internal_energy > 0 &&
					std::isfinite(change.thermal_loss))
					traced.thermal = thermal_fraction * extensive_[global].internal_energy *
						interval / change.thermal_loss;
			}
			traced_limits.push_back(traced);
		}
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
	if(SyncFastMode == 1)
	{
		ReportIndividualGuardsFused(
			drift_limited, drift_tightest, drift_id,
			overruns, worst_overrun, overrun_id,
			individual_change_wake_accounting_.GetTally(),
			WakeOutstanding, wake_ratio_limit,
			limited, tightest_ratio, tightest_id,
			thermal_limited, thermal_tightest, thermal_id,
			floor_mode.report, floor_tally, guard_floor, apply_floor,
			floor_covered, static_cast<unsigned long long>(cells_.size()),
			context.event_tick, true);
		individual_change_wake_accounting_.ClearTally();
	}
	else
	{
		double RefWakeLargest[4] = {};
		double RefFloorRatio = std::numeric_limits<double>::infinity();
		IndividualChangeWakeAccounting::Tally const SavedWakeTally =
			individual_change_wake_accounting_.GetTally();
		ReportIndividualChangeWakeActivation(SavedWakeTally,
			WakeOutstanding, wake_ratio_limit, context.event_tick,
			&RefGuardCounts[2], RefWakeLargest);
		individual_change_wake_accounting_.ClearTally();
		ReportIndividualConservedGuard("mass_limited", limited, tightest_ratio,
			tightest_id, context.event_tick, &RefGuardCounts[9]);
		ReportIndividualConservedGuard("thermal_limited", thermal_limited,
			thermal_tightest, thermal_id, context.event_tick, &RefGuardCounts[10]);
		if(floor_mode.report)
			ReportIndividualGuardFloor(floor_tally, guard_floor, apply_floor,
				floor_covered, static_cast<unsigned long long>(cells_.size()),
				context.event_tick, &RefGuardCounts[11], &RefFloorRatio);
		if(SyncFastMode == 2)
		{
			FusedGuardReportValues FusedOut;
			ReportIndividualGuardsFused(
				drift_limited, drift_tightest, drift_id,
				overruns, worst_overrun, overrun_id,
				SavedWakeTally, WakeOutstanding, wake_ratio_limit,
				limited, tightest_ratio, tightest_id,
				thermal_limited, thermal_tightest, thermal_id,
				floor_mode.report, floor_tally, guard_floor, apply_floor,
				floor_covered, static_cast<unsigned long long>(cells_.size()),
				context.event_tick, false, &FusedOut);
			for(size_t Index = 0; Index < 16; ++Index)
				if(FusedOut.Counts[Index] != RefGuardCounts[Index] &&
				   LocalVerifyMismatches++ == 0)
					LocalVerifyExample << " field=report_count index=" << Index
						<< " fast=" << FusedOut.Counts[Index]
						<< " ref=" << RefGuardCounts[Index];
			if(RefGuardCounts[2] != 0 || RefGuardCounts[3] != 0 || RefGuardCounts[5] != 0)
				for(size_t Index = 0; Index < 4; ++Index)
					if(!SameDoubleBits(FusedOut.WakeLargest[Index], RefWakeLargest[Index]) &&
					   LocalVerifyMismatches++ == 0)
						LocalVerifyExample << " field=wake_largest index=" << Index
							<< " fast=" << FusedOut.WakeLargest[Index]
							<< " ref=" << RefWakeLargest[Index];
			if(floor_mode.report &&
			   RefGuardCounts[11] + RefGuardCounts[12] + RefGuardCounts[13] > 0 &&
			   !SameDoubleBits(FusedOut.FloorDeepestRatio, RefFloorRatio) &&
			   LocalVerifyMismatches++ == 0)
				LocalVerifyExample << " field=floor_ratio fast=" << FusedOut.FloorDeepestRatio
					<< " ref=" << RefFloorRatio;
			ReportHydroSyncVerify(LocalVerifyMismatches, LocalVerifyExample.str(),
				"suggestIndividualTimeSteps", context.event_tick);
		}
	}
	for(size_t const global : context.active_indices)
		if(global < individual_limit_at_activation_.size())
			individual_limit_at_activation_[global] =
				time_step_limits.at(global);
	if(!trace_ids.empty())
	{
		std::ostringstream records;
		records << std::setprecision(12);
		for(TracedLimits const& traced : traced_limits)
			records << "INDIVIDUAL_CELL_TRACE_LIMITS event_tick=" << context.event_tick
				<< " cell_id=" << cells_[traced.global].ID
				<< " closed_interval=" << context.cellTimeStep(traced.global)
				<< " hydro_limit=" << traced.hydro
				<< " drift_time=" << traced.drift_time
				<< " drift_fraction=" << drift_fraction
				<< " mass_limit=" << traced.mass
				<< " thermal_limit=" << traced.thermal
				<< " hydro_step_limit=" << time_step_limits.at(traced.global) << '\n';
		EmitIndividualCellTrace(records.str());
	}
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
	cfl->CellTimeSteps(tess_, cells_, eos_, face_vel_scratch_, limits);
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
	for(size_t local = 0; local < N; ++local)
		limits[local] = std::min(limits[local],
			source_limits[local] * cfl->GetSourceCFL());
	// As suggestIndividualTimeSteps: a generator may close at most a fraction
	// of the distance to a face neighbour, with the same floor of four bins
	// below the cell's own limit.  New neighbours (at rest) change this bound.
	// Under RICH_INDIVIDUAL_GUARD_FLOOR it also stops at the smallest limit of
	// any cell, here exact since every cell's limit is at hand; these limits
	// also refresh the floor's cache.
	double const drift_fraction = IndividualMeshDriftFraction();
	IndividualGuardFloorMode const floor_mode = IndividualGuardFloor();
	if(floor_mode.report)
	{
		FlushIndividualHydroLimitCache();
		for(size_t local = 0; local < N; ++local)
			if(std::isfinite(limits[local]) && limits[local] > 0)
				individual_hydro_limit_by_id_[cells_[local].ID] = limits[local];
	}
	// Computed and counted whenever the floor is reported, applied only under
	// "apply", so both arms of an A/B run the same collectives.
	double guard_floor = 0;
	unsigned long long sync_below_floor = 0;
	if(floor_mode.report)
	{
		guard_floor = std::numeric_limits<double>::infinity();
		for(size_t local = 0; local < N; ++local)
			if(std::isfinite(limits[local]) && limits[local] > 0)
				guard_floor = std::min(guard_floor, limits[local]);
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, &guard_floor, 1, MPI_DOUBLE, MPI_MIN,
			MPI_COMM_WORLD);
#endif
		if(!std::isfinite(guard_floor))
			guard_floor = 0;
	}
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
				if(floor_mode.apply)
					limit = guard_floor;
			}
			limits[local] = std::min(limits[local], limit);
		}
	if(floor_mode.report)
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
				<< guard_floor << " applied=" << (floor_mode.apply ? 1 : 0)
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
	face_values.clear();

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

	double vx_left_B = OverrideBoundaryFluxes(
		left_faces_B, tess_, cells_, eos_, hllc_local, left_external, fluxes, face_vel);
	double vx_right_B = OverrideBoundaryFluxes(
		right_faces_B, tess_, cells_, eos_, hllc_local, right_external, fluxes, face_vel);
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
#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif
}

void HDSim3D::timeAdvance(void)
{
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
	face_values.clear();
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
#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif
	MEMORY_DEBUG_PRINT("hydro1: end");
}


void HDSim3D::timeAdvance3(void)
{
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
	face_values.clear();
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
#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif
	MEMORY_DEBUG_PRINT("hydro3: end");
}

void HDSim3D::timeAdvance33(void)
{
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
	face_values.clear();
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
#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif
	MEMORY_DEBUG_PRINT("hydro33: end");
}

void HDSim3D::timeAdvance32(void)
{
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
	face_values.clear();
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
#ifdef RICH_MPI
	MPI_exchange_data(tess_, cells_, true);
#endif
	MEMORY_DEBUG_PRINT("hydro32: end");
}

void HDSim3D::timeAdvance4(void)
{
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
	face_values.clear();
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
