#include "IndividualTimeStep.hpp"

#include <cstdlib>
#include <string>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <unordered_map>
#include <unordered_set>

#include "3D/tessellation/Tessellation3D.hpp"
#include "newtonian/three_dimensional/computational_cell.hpp"

#ifdef RICH_MPI
#include "mpi/mpi_commands.hpp"
#endif

namespace
{
    // RICH_INDIVIDUAL_MAX_BIN_SPREAD = K >= 0: no cell's bin may exceed the
    // anchor bin (initial_bin) by more than K, so no interval is longer than 2^K
    // anchor-bin intervals; -1 is off (the behaviour before 2026-09-27).  It was
    // first finest-bin + K, which let one pinned cell drag every cell down.  Default 2: on the TDE (jobs 10222210, 10222217) it cut the
    // overrun cell-events by 70 % and the worst interval/allowance to 2.0, and
    // brought the terminal state closer to the global run's, at about the same
    // speed as K = 4.  Collective on first use (commitEvent or restore, on
    // every rank); must agree.
    struct BinSpreadEnvConfig
    {
        bool configured = false;
        int value = 2;
    };

    BinSpreadEnvConfig const& MaximumBinSpreadEnv()
    {
        static BinSpreadEnvConfig const config = []()
        {
            char const* const value = std::getenv("RICH_INDIVIDUAL_MAX_BIN_SPREAD");
            bool const configured = value != nullptr && value[0] != '\0';
            int parsed = 2;
            if(configured)
            {
                char* end = nullptr;
                long const number = std::strtol(value, &end, 10);
                parsed = end != value && *end == '\0' && number >= -1 && number <= 64 ?
                    static_cast<int>(number) : -100;
            }
            int code[4] = {parsed, -parsed, configured ? 1 : 0, configured ? -1 : 0};
#ifdef RICH_MPI
            MPI_Allreduce(MPI_IN_PLACE, code, 4, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
            if(code[0] < -1 || code[0] != -code[1] || parsed < -1 || code[2] != -code[3])
                throw std::invalid_argument(
                    "RICH_INDIVIDUAL_MAX_BIN_SPREAD must be one integer in [-1, 64] on every rank");
            BinSpreadEnvConfig result;
            result.configured = code[2] != 0;
            result.value = parsed;
            return result;
        }();
        return config;
    }

    int MaximumBinSpread()
    {
        return MaximumBinSpreadEnv().value;
    }

    struct SchedulerRuntimeState
    {
        bool has_spread = false;
        int runtime_spread = 2;
        std::uint64_t last_overrun_cells = 0;
        double last_worst_overrun_ratio = 0.0;
    };

    struct SchedulerRuntimeRegistry
    {
        std::mutex mutex;
        std::unordered_map<IndividualTimeStepScheduler const*, SchedulerRuntimeState> entries;
        std::unordered_map<IndividualRadiationDefectAccounting const*, std::uint64_t> fallbacks;
    };

    SchedulerRuntimeRegistry& SchedulerRuntime()
    {
        // Intentionally immortal heap allocation avoids static destruction order UB.
        static SchedulerRuntimeRegistry* const registry = new SchedulerRuntimeRegistry();
        return *registry;
    }

    void EraseSchedulerRuntime(IndividualTimeStepScheduler const* const scheduler,
                               IndividualRadiationDefectAccounting const* const defect_key)
    {
        SchedulerRuntimeRegistry& registry = SchedulerRuntime();
        std::lock_guard<std::mutex> lock(registry.mutex);
        registry.entries.erase(scheduler);
        if(defect_key != nullptr)
            registry.fallbacks.erase(defect_key);
    }

    void CopySchedulerRuntime(IndividualTimeStepScheduler const* const source,
                              IndividualRadiationDefectAccounting const* const source_defect,
                              IndividualTimeStepScheduler const* const destination,
                              IndividualRadiationDefectAccounting const* const dest_defect)
    {
        if(source == destination)
            return;
        SchedulerRuntimeRegistry& registry = SchedulerRuntime();
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto const it = registry.entries.find(source);
        if(it != registry.entries.end())
            registry.entries[destination] = it->second;
        else
            registry.entries.erase(destination);
        if(source_defect != nullptr && dest_defect != nullptr)
        {
            auto const fb = registry.fallbacks.find(source_defect);
            if(fb != registry.fallbacks.end())
                registry.fallbacks[dest_defect] = fb->second;
            else
                registry.fallbacks.erase(dest_defect);
        }
    }

    void MoveSchedulerRuntime(IndividualTimeStepScheduler const* const source,
                              IndividualRadiationDefectAccounting const* const source_defect,
                              IndividualTimeStepScheduler const* const destination,
                              IndividualRadiationDefectAccounting const* const dest_defect)
    {
        if(source == destination)
            return;
        SchedulerRuntimeRegistry& registry = SchedulerRuntime();
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto const it = registry.entries.find(source);
        if(it != registry.entries.end())
        {
            registry.entries[destination] = it->second;
            registry.entries.erase(it);
        }
        else
            registry.entries.erase(destination);
        if(source_defect != nullptr && dest_defect != nullptr)
        {
            auto const fb = registry.fallbacks.find(source_defect);
            if(fb != registry.fallbacks.end())
            {
                registry.fallbacks[dest_defect] = fb->second;
                registry.fallbacks.erase(fb);
            }
            else
                registry.fallbacks.erase(dest_defect);
        }
    }

    void ClearSchedulerFallbacks(IndividualRadiationDefectAccounting const* const defect_key)
    {
        if(defect_key == nullptr)
            return;
        SchedulerRuntimeRegistry& registry = SchedulerRuntime();
        std::lock_guard<std::mutex> lock(registry.mutex);
        registry.fallbacks.erase(defect_key);
    }

    void RecordSchedulerOverrun(IndividualTimeStepScheduler const* const scheduler,
                                std::uint64_t const overrun_cells,
                                double const worst_ratio)
    {
        SchedulerRuntimeRegistry& registry = SchedulerRuntime();
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto it = registry.entries.find(scheduler);
        if(it == registry.entries.end() && overrun_cells == 0 && worst_ratio == 0.0)
            return;
        SchedulerRuntimeState& state = (it != registry.entries.end())
            ? it->second
            : registry.entries[scheduler];
        state.last_overrun_cells = overrun_cells;
        state.last_worst_overrun_ratio = worst_ratio;
    }

    int WorldRank()
    {
        int Rank = 0;
#ifdef RICH_MPI
        MPI_Comm_rank(MPI_COMM_WORLD, &Rank);
#endif
        return Rank;
    }

    // Tracked scheduler occupancy mismatch or corrupt count: this rank prints one example and aborts the job,
    // since the other ranks cannot know.
    [[noreturn]] void AbortScheduleCounts(std::string const& Message)
    {
        std::cerr << "Individual timestep scheduler counts mismatch rank=" << WorldRank() << " " << Message << std::endl;
#ifdef RICH_MPI
        MPI_Abort(MPI_COMM_WORLD, 97);
#endif
        throw std::logic_error("Individual timestep scheduler counts mismatch: " + Message);
    }

    // Rank-0 aggregate per event, one representative cell.  An interval that
    // outlasts its own bin's allowance is a scheduling defect, not a physical
    // estimate: no wake, clamp or overlay can lengthen an interval, only cut
    // it short.  A nonzero count means some cell was told to run finer and
    // kept its old, longer interval anyway.
    void ReportIndividualBinOverrun(unsigned long long local_count,
                                    double local_worst, std::size_t local_id,
                                    std::uint64_t event_tick,
                                    std::uint64_t& out_global_count,
                                    double& out_global_worst)
    {
        unsigned long long count = local_count;
        int rank = 0;
        struct { double value; int rank; } worst{local_worst, 0};
        std::size_t example = local_id;
#ifdef RICH_MPI
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        worst.rank = rank;
        MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                      MPI_COMM_WORLD);
        // The worst offender is rarely on rank 0, so carry it with its owner.
        MPI_Allreduce(MPI_IN_PLACE, &worst, 1, MPI_DOUBLE_INT, MPI_MAXLOC,
                      MPI_COMM_WORLD);
        unsigned long long example_value = static_cast<unsigned long long>(
            rank == worst.rank ? local_id : 0);
        MPI_Bcast(&example_value, 1, MPI_UNSIGNED_LONG_LONG, worst.rank,
                  MPI_COMM_WORLD);
        example = static_cast<std::size_t>(example_value);
#endif
        out_global_count = static_cast<std::uint64_t>(count);
        out_global_worst = count > 0 ? worst.value : 0.0;
        if(count == 0 || rank != 0)
            return;
        std::cout << std::setprecision(6)
                  << "INDIVIDUAL_BIN_OVERRUN event_tick=" << event_tick
                  << " cells=" << count
                  << " worst_interval_over_allowance=" << worst.value
                  << " worst_cell=" << example
                  << " worst_rank=" << worst.rank << std::endl;
    }
}


namespace
{
std::uint64_t checked_add(std::uint64_t left, std::uint64_t right)
{
    if(right > std::numeric_limits<std::uint64_t>::max() - left)
        throw std::overflow_error("Individual timestep timeline overflow");
    return left + right;
}

#ifdef RICH_MPI
struct NeighborBinRequest : public Serializable
{
    std::size_t cell_id = 0;
    std::uint8_t maximum_bin = 0;

    force_inline std::size_t dump(Serializer* serializer) const override
    {
        std::size_t bytes = 0;
        bytes += serializer->insert(cell_id);
        bytes += serializer->insert(maximum_bin);
        return bytes;
    }

    force_inline std::size_t load(const Serializer* serializer,
                                  std::size_t byte_offset) override
    {
        std::size_t bytes = 0;
        bytes += serializer->extract(cell_id, byte_offset + bytes);
        bytes += serializer->extract(maximum_bin, byte_offset + bytes);
        return bytes;
    }
};

struct AMRPendingBinRequest : public Serializable
{
    std::size_t source_cell_id = 0;
    std::size_t recipient_cell_id = 0;

    force_inline std::size_t dump(Serializer* serializer) const override
    {
        std::size_t bytes = 0;
        bytes += serializer->insert(source_cell_id);
        bytes += serializer->insert(recipient_cell_id);
        return bytes;
    }

    force_inline std::size_t load(const Serializer* serializer,
                                  std::size_t byte_offset) override
    {
        std::size_t bytes = 0;
        bytes += serializer->extract(source_cell_id, byte_offset + bytes);
        bytes += serializer->extract(recipient_cell_id, byte_offset + bytes);
        return bytes;
    }
};

struct AMRPendingBinResponse : public Serializable
{
    std::size_t recipient_cell_id = 0;
    std::uint8_t time_bin = 0;
    std::uint8_t pending_bin = std::numeric_limits<std::uint8_t>::max();
    double radiation_accuracy_limit = 0;

    force_inline std::size_t dump(Serializer* serializer) const override
    {
        std::size_t bytes = 0;
        bytes += serializer->insert(recipient_cell_id);
        bytes += serializer->insert(time_bin);
        bytes += serializer->insert(pending_bin);
        bytes += serializer->insert(radiation_accuracy_limit);
        return bytes;
    }

    force_inline std::size_t load(const Serializer* serializer,
                                  std::size_t byte_offset) override
    {
        std::size_t bytes = 0;
        bytes += serializer->extract(recipient_cell_id, byte_offset + bytes);
        bytes += serializer->extract(time_bin, byte_offset + bytes);
        bytes += serializer->extract(pending_bin, byte_offset + bytes);
        bytes += serializer->extract(radiation_accuracy_limit, byte_offset + bytes);
        return bytes;
    }
};

template<typename T>
std::vector<T> SyncCanonicalDataToMesh(
    const Tessellation3D& tess,
    const Tessellation3D::AllPointsMap& local_to_global,
    const std::vector<T>& canonical)
{
    std::vector<T> local(tess.getMeshPoints().size());
    bool mapping_valid = true;
    for(auto const& mapping : local_to_global)
    {
        if(mapping.first >= local.size() || mapping.second >= canonical.size())
        {
            mapping_valid = false;
            continue;
        }
        local[mapping.first] = canonical[mapping.second];
    }
    int mapping_valid_int = mapping_valid ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &mapping_valid_int, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    if(mapping_valid_int == 0)
        throw std::logic_error(
            "Individual timestep canonical-to-mesh map is invalid on at least one rank");
    std::vector<T> canonical_copy = canonical;
    tess.SyncPartialBuildData(local, canonical_copy);
    return local;
}

// One canonical cell in the first mesh sync of the fast closure: its stable ID, and its bin plus one (zero marks a
// mesh entry the sync did not fill).  Later iterations sync the bin byte alone.
struct FastClosureEntry
{
    std::size_t CellId;
    std::uint8_t Bin;
};

// One canonical cell in the first mesh sync of single-pass propagation.
struct FastSinglePassEntry
{
    std::size_t CellId = 0;
    std::uint8_t Bin = 0;
    std::uint8_t SourceBin = std::numeric_limits<std::uint8_t>::max();
    std::uint8_t Pad[6] = {0, 0, 0, 0, 0, 0};
};
static_assert(std::is_trivially_copyable<FastSinglePassEntry>::value,
              "FastSinglePassEntry must be trivially copyable");
static_assert(sizeof(FastSinglePassEntry) == sizeof(std::size_t) + 8,
              "FastSinglePassEntry must have no implicit padding");

struct NeighborBinRequestPod
{
    std::size_t CellId = 0;
    std::uint8_t MaximumBin = 0;
    std::uint8_t Pad[7] = {0, 0, 0, 0, 0, 0, 0};
};
static_assert(std::is_trivially_copyable<NeighborBinRequestPod>::value,
              "NeighborBinRequestPod must be trivially copyable");
static_assert(sizeof(NeighborBinRequestPod) == sizeof(std::size_t) + 8,
              "NeighborBinRequestPod must have no implicit padding");

constexpr int ClosureRequestCountTag = 18401;
constexpr int ClosureRequestDataTag = 18402;
constexpr int ClosureBinSyncTag = 18403;
constexpr int ClosurePairSyncTag = 18404;
#endif
}

#ifdef RICH_MPI
std::size_t CellTimeState::dump(Serializer* serializer) const
{
    std::size_t bytes = 0;
    bytes += serializer->insert(cell_id);
    bytes += serializer->insert(begin_tick);
    bytes += serializer->insert(end_tick);
    bytes += serializer->insert(last_primitive_tick);
    bytes += serializer->insert(time_bin);
    bytes += serializer->insert(pending_neighbor_bin);
    bytes += serializer->insert(point_velocity);
    bytes += serializer->insert(cached_acceleration);
    const std::uint8_t gravity_phase = gravity_half_kick_pending ? 1 : 0;
    bytes += serializer->insert(gravity_phase);
    bytes += serializer->insert(change_wake_pending);
    bytes += serializer->insert(change_wake_ratio);
    bytes += serializer->insert(radiation_accuracy_limit);
    return bytes;
}

std::size_t CellTimeState::load(const Serializer* serializer,
                                std::size_t byte_offset)
{
    std::size_t bytes = 0;
    bytes += serializer->extract(cell_id, byte_offset + bytes);
    bytes += serializer->extract(begin_tick, byte_offset + bytes);
    bytes += serializer->extract(end_tick, byte_offset + bytes);
    bytes += serializer->extract(last_primitive_tick, byte_offset + bytes);
    bytes += serializer->extract(time_bin, byte_offset + bytes);
    bytes += serializer->extract(pending_neighbor_bin, byte_offset + bytes);
    bytes += serializer->extract(point_velocity, byte_offset + bytes);
    bytes += serializer->extract(cached_acceleration, byte_offset + bytes);
    std::uint8_t gravity_phase = 0;
    bytes += serializer->extract(gravity_phase, byte_offset + bytes);
    gravity_half_kick_pending = gravity_phase != 0;
    bytes += serializer->extract(change_wake_pending, byte_offset + bytes);
    bytes += serializer->extract(change_wake_ratio, byte_offset + bytes);
    bytes += serializer->extract(radiation_accuracy_limit, byte_offset + bytes);
    return bytes;
}
#endif

bool AdvanceRadiationRepairWarning(
    RadiationRepairAccounting& accounting, double const injection_fraction)
{
    bool const warn = std::isfinite(injection_fraction) &&
        injection_fraction >= accounting.next_warning_fraction;
    if(!warn)
        return false;
    while(accounting.next_warning_fraction <= injection_fraction) {
        double const next = 2 * accounting.next_warning_fraction;
        if(!std::isfinite(next) || next <= accounting.next_warning_fraction) {
            accounting.next_warning_fraction =
                std::numeric_limits<double>::max();
            break;
        }
        accounting.next_warning_fraction = next;
    }
    return true;
}

bool IndividualStepContext::isActive(std::size_t index) const
{
    return index < active_mask.size() && active_mask[index] != 0;
}

double IndividualStepContext::cellTimeStep(std::size_t index) const
{
    if(index >= cell_time_steps.size())
        throw std::out_of_range("IndividualStepContext cell index is out of range");
    return cell_time_steps[index];
}

double IndividualStepContext::nominalCellTimeStep(std::size_t index) const
{
    if(index < cell_time_bins.size() &&
       time_quantum > 0 && std::isfinite(time_quantum))
        return std::ldexp(
            time_quantum, static_cast<int>(cell_time_bins[index]));
    return cellTimeStep(index);
}

double IndividualStepContext::faceTimeStep(std::size_t left, std::size_t right) const
{
    return std::min(cellTimeStep(left), cellTimeStep(right));
}

double IndividualStepContext::hydroFaceTimeStep(
    std::size_t left, std::size_t right) const
{
    if(!(time_quantum > 0 && std::isfinite(time_quantum)) ||
       primitive_ticks.size() != cell_time_steps.size() ||
       left >= primitive_ticks.size() || right >= primitive_ticks.size())
        throw std::invalid_argument(
            "Individual hydro face interval requires endpoint activation ticks");

    // Wakes can end an interval between the neighbor's normal bin boundaries.
    // min(cell_dt) would then repeat flux already applied at its last activation.
    std::uint64_t const last_face_tick =
        std::max(primitive_ticks[left], primitive_ticks[right]);
    if(last_face_tick >= event_tick)
        throw std::invalid_argument(
            "Individual hydro face interval must advance both endpoint ticks");
    return time_quantum * static_cast<double>(event_tick - last_face_tick);
}

std::uint64_t IndividualActiveTimeBinMask(
    IndividualStepContext const& context,
    std::vector<CellTimeState> const& states)
{
    if(context.active_mask.size() != states.size())
        throw std::invalid_argument(
            "Active-bin mask requires scheduler-aligned activity state");

    std::uint64_t result = 0;
    for(std::size_t const active : context.active_indices)
    {
        if(active >= states.size() || !context.isActive(active))
            throw std::out_of_range(
                "Active-bin mask contains an invalid active-cell index");
        std::uint8_t const time_bin = states[active].time_bin;
        if(time_bin > 62)
            throw std::out_of_range(
                "Active-bin mask cannot represent scheduler bins above 62");
        result |= std::uint64_t(1) << time_bin;
    }
    return result;
}

void NoteIndividualPartialMeshFallback(IndividualStepContext const& context)
{
    if(context.radiation_defect_accounting == nullptr)
        return;
    SchedulerRuntimeRegistry& registry = SchedulerRuntime();
    std::lock_guard<std::mutex> lock(registry.mutex);
    ++registry.fallbacks[context.radiation_defect_accounting];
}

std::uint64_t ConsumeIndividualPartialMeshFallbacks(
    IndividualTimeStepScheduler const& scheduler)
{
    IndividualRadiationDefectAccounting const* const key =
        &scheduler.radiationDefectAccounting();
    SchedulerRuntimeRegistry& registry = SchedulerRuntime();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto const it = registry.fallbacks.find(key);
    if(it == registry.fallbacks.end())
        return 0;
    std::uint64_t const count = it->second;
    registry.fallbacks.erase(it);
    return count;
}

IndividualTimeStepScheduler::IndividualTimeStepScheduler(IndividualTimeStepOptions options)
    : options_(options)
{
    if(options_.initial_bin > options_.maximum_bin)
        throw std::invalid_argument("Individual timestep initial bin exceeds maximum bin");
    if(options_.maximum_bin > 62)
        throw std::invalid_argument("Individual timestep maximum bin must not exceed 62");
    if(options_.full_source_sweep_interval_minimum_steps == 0)
        throw std::invalid_argument(
            "Individual full-source sweep interval must be positive");
    if(!(options_.partial_build_fraction > 0 && options_.partial_build_fraction <= 1))
        throw std::invalid_argument("Partial build fraction must be in (0, 1]");
}

IndividualTimeStepScheduler::~IndividualTimeStepScheduler(void)
{
    EraseSchedulerRuntime(this, &radiation_defect_accounting_);
}

IndividualTimeStepScheduler::IndividualTimeStepScheduler(
    IndividualTimeStepScheduler const& other)
    : minimum_occupied_bin_(other.minimum_occupied_bin_),
      merge_change_wakes_(other.merge_change_wakes_),
#ifdef RICH_MPI
      ClosureMeshCache(other.ClosureMeshCache),
#endif
      BinOccupancy(other.BinOccupancy),
      EndTickOccupancy(other.EndTickOccupancy),
      ChangeWakeIndices(other.ChangeWakeIndices),
      options_(other.options_),
      initialized_(other.initialized_),
      time_quantum_(other.time_quantum_),
      time_origin_(other.time_origin_),
      current_tick_(other.current_tick_),
      last_full_source_sweep_tick_(other.last_full_source_sweep_tick_),
      force_all_active_latched_(other.force_all_active_latched_),
      needs_full_neighbor_closure_(other.needs_full_neighbor_closure_),
      states_(other.states_),
      id_to_index_(other.id_to_index_),
      radiation_repair_accounting_(other.radiation_repair_accounting_),
      radiation_defect_accounting_(other.radiation_defect_accounting_)
{
    for(int c = 0; c < 4; ++c)
    {
        lowered_[c] = other.lowered_[c];
        lowered_overdue_[c] = other.lowered_overdue_[c];
        lowered_worst_ratio_[c] = other.lowered_worst_ratio_[c];
    }
    CopySchedulerRuntime(&other, &other.radiation_defect_accounting_,
                         this, &radiation_defect_accounting_);
}

IndividualTimeStepScheduler& IndividualTimeStepScheduler::operator=(
    IndividualTimeStepScheduler const& other)
{
    if(this == &other)
        return *this;
    minimum_occupied_bin_ = other.minimum_occupied_bin_;
    merge_change_wakes_ = other.merge_change_wakes_;
    for(int c = 0; c < 4; ++c)
    {
        lowered_[c] = other.lowered_[c];
        lowered_overdue_[c] = other.lowered_overdue_[c];
        lowered_worst_ratio_[c] = other.lowered_worst_ratio_[c];
    }
#ifdef RICH_MPI
    ClosureMeshCache = other.ClosureMeshCache;
#endif
    BinOccupancy = other.BinOccupancy;
    EndTickOccupancy = other.EndTickOccupancy;
    ChangeWakeIndices = other.ChangeWakeIndices;
    options_ = other.options_;
    initialized_ = other.initialized_;
    time_quantum_ = other.time_quantum_;
    time_origin_ = other.time_origin_;
    current_tick_ = other.current_tick_;
    last_full_source_sweep_tick_ = other.last_full_source_sweep_tick_;
    force_all_active_latched_ = other.force_all_active_latched_;
    needs_full_neighbor_closure_ = other.needs_full_neighbor_closure_;
    states_ = other.states_;
    id_to_index_ = other.id_to_index_;
    radiation_repair_accounting_ = other.radiation_repair_accounting_;
    radiation_defect_accounting_ = other.radiation_defect_accounting_;
    CopySchedulerRuntime(&other, &other.radiation_defect_accounting_,
                         this, &radiation_defect_accounting_);
    return *this;
}

IndividualTimeStepScheduler::IndividualTimeStepScheduler(
    IndividualTimeStepScheduler&& other)
    : minimum_occupied_bin_(other.minimum_occupied_bin_),
      merge_change_wakes_(other.merge_change_wakes_),
#ifdef RICH_MPI
      ClosureMeshCache(std::move(other.ClosureMeshCache)),
#endif
      BinOccupancy(other.BinOccupancy),
      EndTickOccupancy(std::move(other.EndTickOccupancy)),
      ChangeWakeIndices(std::move(other.ChangeWakeIndices)),
      options_(other.options_),
      initialized_(other.initialized_),
      time_quantum_(other.time_quantum_),
      time_origin_(other.time_origin_),
      current_tick_(other.current_tick_),
      last_full_source_sweep_tick_(other.last_full_source_sweep_tick_),
      force_all_active_latched_(other.force_all_active_latched_),
      needs_full_neighbor_closure_(other.needs_full_neighbor_closure_),
      states_(std::move(other.states_)),
      id_to_index_(std::move(other.id_to_index_)),
      radiation_repair_accounting_(std::move(other.radiation_repair_accounting_)),
      radiation_defect_accounting_(std::move(other.radiation_defect_accounting_))
{
    for(int c = 0; c < 4; ++c)
    {
        lowered_[c] = other.lowered_[c];
        lowered_overdue_[c] = other.lowered_overdue_[c];
        lowered_worst_ratio_[c] = other.lowered_worst_ratio_[c];
    }
    MoveSchedulerRuntime(&other, &other.radiation_defect_accounting_,
                         this, &radiation_defect_accounting_);
}

IndividualTimeStepScheduler& IndividualTimeStepScheduler::operator=(
    IndividualTimeStepScheduler&& other)
{
    if(this == &other)
        return *this;
    minimum_occupied_bin_ = other.minimum_occupied_bin_;
    merge_change_wakes_ = other.merge_change_wakes_;
    for(int c = 0; c < 4; ++c)
    {
        lowered_[c] = other.lowered_[c];
        lowered_overdue_[c] = other.lowered_overdue_[c];
        lowered_worst_ratio_[c] = other.lowered_worst_ratio_[c];
    }
#ifdef RICH_MPI
    ClosureMeshCache = std::move(other.ClosureMeshCache);
#endif
    BinOccupancy = other.BinOccupancy;
    EndTickOccupancy = std::move(other.EndTickOccupancy);
    ChangeWakeIndices = std::move(other.ChangeWakeIndices);
    options_ = other.options_;
    initialized_ = other.initialized_;
    time_quantum_ = other.time_quantum_;
    time_origin_ = other.time_origin_;
    current_tick_ = other.current_tick_;
    last_full_source_sweep_tick_ = other.last_full_source_sweep_tick_;
    force_all_active_latched_ = other.force_all_active_latched_;
    needs_full_neighbor_closure_ = other.needs_full_neighbor_closure_;
    states_ = std::move(other.states_);
    id_to_index_ = std::move(other.id_to_index_);
    radiation_repair_accounting_ = std::move(other.radiation_repair_accounting_);
    radiation_defect_accounting_ = std::move(other.radiation_defect_accounting_);
    MoveSchedulerRuntime(&other, &other.radiation_defect_accounting_,
                         this, &radiation_defect_accounting_);
    return *this;
}

void IndividualTimeStepScheduler::initialize(const std::vector<ComputationalCell3D> &cells,
                                             double current_time,
                                             double initial_time_step,
                                             double anchor_time_step)
{
    if(initialized_)
        throw std::logic_error("Individual timestep scheduler is already initialized");
    if(!(std::isfinite(initial_time_step) && initial_time_step > 0))
        throw std::invalid_argument("Individual timestep initialization requires a positive finite timestep");
    if(!(std::isfinite(anchor_time_step) && anchor_time_step >= 0))
        throw std::invalid_argument("Individual timestep anchor must be finite and nonnegative");
    if(anchor_time_step > 0 && options_.time_quantum > 0)
        throw std::invalid_argument("Individual timestep anchor conflicts with an explicit time quantum");
    double const anchor = anchor_time_step > 0 ? anchor_time_step : initial_time_step;

    time_quantum_ = options_.time_quantum;
    if(!(time_quantum_ > 0))
        time_quantum_ = std::ldexp(anchor, -static_cast<int>(options_.initial_bin));
    if(!(std::isfinite(time_quantum_) && time_quantum_ > 0))
        throw std::invalid_argument("Individual timestep quantum must be positive and finite");

    time_origin_ = current_time;
    current_tick_ = 0;
    last_full_source_sweep_tick_ = 0;
    states_.resize(cells.size());
    // The first interval may not exceed initial_time_step, the step every
    // cell's limits allowed: on its own grid that is initial_bin; on an anchor
    // grid, the coarsest bin within it (quantizeTimeStep throws below one
    // quantum).
    // On an anchor grid the first bin is also held under the bin-spread
    // ceiling (initial_bin + K); an unanchored start is initial_bin itself.
    // The anchor is collective, so MaximumBinSpread's first use is too.
    std::uint8_t start_bin = anchor_time_step > 0 ?
        quantizeTimeStep(initial_time_step) : options_.initial_bin;
    // An explicit quantum keeps initial_bin, but never a first interval
    // longer than initial_time_step (the entry generator velocities are fixed
    // for that step); a step below one quantum is rejected (quantizeTimeStep).
    if(!(anchor_time_step > 0) && options_.time_quantum > 0)
        start_bin = std::min(start_bin, quantizeTimeStep(initial_time_step));
    int const effective_spread = anchor_time_step > 0 ? effectiveMaximumBinSpread() : -1;
    if(anchor_time_step > 0 && effective_spread >= 0)
        start_bin = static_cast<std::uint8_t>(std::min<unsigned>(start_bin,
            std::min<unsigned>(options_.maximum_bin,
                static_cast<unsigned>(options_.initial_bin) + static_cast<unsigned>(effective_spread))));
    const std::uint64_t initial_ticks = ticksForBin(start_bin);
    for(std::size_t i = 0; i < cells.size(); ++i)
    {
        CellTimeState &state = states_[i];
        state.cell_id = cells[i].ID;
        state.begin_tick = 0;
        state.end_tick = initial_ticks;
        state.last_primitive_tick = 0;
        state.time_bin = start_bin;
        // Before the first commit refreshes it, the finest bin in use is the
        // one every cell starts in.  Leaving it at zero would send an overdue
        // cell to the tick after this one.
        minimum_occupied_bin_ = start_bin;
        state.pending_neighbor_bin =
            std::numeric_limits<std::uint8_t>::max();
        state.point_velocity = Vector3D();
        state.cached_acceleration = Vector3D();
        state.gravity_half_kick_pending = false;
        state.change_wake_pending = 0;
        state.change_wake_ratio = 0;
        state.radiation_accuracy_limit = 0;
    }
    rebuildIndex(cells);
    invalidateCachedClosureMesh();
    RecordSchedulerOverrun(this, 0, 0.0);
    ClearSchedulerFallbacks(&radiation_defect_accounting_);
    initialized_ = true;
}

IndividualStepContext IndividualTimeStepScheduler::prepareEvent(
    const std::vector<ComputationalCell3D> &cells) const
{
    if(!initialized_)
        throw std::logic_error("Individual timestep scheduler is not initialized");
    validateCells(cells);
    if(states_.empty())
        throw std::logic_error("Individual timestep scheduler has no cells");

    return prepareEvent(cells, nextEventTick());
}

IndividualStepContext IndividualTimeStepScheduler::prepareEvent(
    const std::vector<ComputationalCell3D> &cells,
    std::uint64_t event_tick) const
{
    return prepareEvent(cells, event_tick, false);
}

IndividualStepContext IndividualTimeStepScheduler::prepareEvent(
    const std::vector<ComputationalCell3D> &cells,
    std::uint64_t event_tick,
    bool force_all_active) const
{
    if(!initialized_)
        throw std::logic_error("Individual timestep scheduler is not initialized");
    validateCells(cells);
    if(event_tick <= current_tick_)
        throw std::logic_error("Individual timestep scheduler produced a non-advancing event");
    const std::uint64_t local_next = nextEventTick();
    if(event_tick > local_next)
        throw std::logic_error("Collective individual event skipped a local cell end tick");

    IndividualStepContext result;
    result.previous_event_tick = current_tick_;
    result.event_tick = event_tick;
    result.time_origin = time_origin_;
    result.previous_event_time = time_origin_ + time_quantum_ * static_cast<double>(current_tick_);
    result.event_time = time_origin_ + time_quantum_ * static_cast<double>(event_tick);
    result.time_quantum = time_quantum_;
    result.anchor_time_step = std::ldexp(time_quantum_, static_cast<int>(options_.initial_bin));
    result.mesh_build_policy = options_.mesh_build_policy;
    result.partial_build_fraction = options_.partial_build_fraction;
    result.verify_partial_build = options_.verify_partial_build;
    result.radiation_anchor_band = options_.radiation_anchor_band;
    result.radiation_entry_probe = options_.radiation_entry_probe;
    result.radiation_retry_limits_bins = options_.radiation_retry_limits_bins;
    result.radiation_repair_accounting = &radiation_repair_accounting_;
    result.radiation_defect_accounting = &radiation_defect_accounting_;
    result.active_mask.assign(states_.size(), 0);
    result.cell_time_steps.resize(states_.size());
    result.cell_time_bins.resize(states_.size());
    result.primitive_ticks.resize(states_.size());
    result.point_velocities.resize(states_.size());
    result.radiation_accuracy_limits.resize(states_.size());
    result.cached_accelerations.resize(states_.size());
    result.gravity_half_kick_pending.resize(states_.size());

    for(std::size_t i = 0; i < states_.size(); ++i)
    {
        const CellTimeState &state = states_[i];
        result.point_velocities[i] = state.point_velocity;
        result.radiation_accuracy_limits[i] = state.radiation_accuracy_limit;
        result.cached_accelerations[i] = state.cached_acceleration;
        result.gravity_half_kick_pending[i] = state.gravity_half_kick_pending ? 1 : 0;
        if(force_all_active &&
           !(state.begin_tick < event_tick && event_tick <= state.end_tick))
            throw std::logic_error(
                "Forced individual event lies outside a cell's scheduled interval");
        const std::uint64_t step_end_tick = force_all_active ?
            event_tick : state.end_tick;
        result.cell_time_steps[i] = time_quantum_ *
            static_cast<double>(step_end_tick - state.begin_tick);
        result.cell_time_bins[i] = state.time_bin;
        result.primitive_ticks[i] = state.last_primitive_tick;
        if(force_all_active || state.end_tick == event_tick)
        {
            result.active_indices.push_back(i);
            result.active_mask[i] = 1;
        }
    }
    return result;
}

void IndividualTimeStepScheduler::commitEvent(
    const IndividualStepContext &context,
    const Tessellation3D &tess,
    const std::vector<ComputationalCell3D> &cells,
    const std::vector<double> &time_step_limits,
    const std::vector<double> &signal_wake_deadlines,
    const std::vector<double> &change_wake_ratios)
{
    validateCells(cells);
    if(context.previous_event_tick != current_tick_)
        throw std::logic_error("Individual timestep event was prepared from stale scheduler state");
    if(time_step_limits.size() != states_.size())
        throw std::invalid_argument("Individual timestep limit vector has the wrong size");
    if(!signal_wake_deadlines.empty() &&
       signal_wake_deadlines.size() != states_.size())
        throw std::invalid_argument(
            "Individual signal-wake deadline vector has the wrong size");
    if(!change_wake_ratios.empty() && change_wake_ratios.size() != states_.size())
        throw std::invalid_argument("Individual change-wake vector has the wrong size");
    invalidateCachedClosureMesh();
    // Stored before the synchronized branch returns; finalizeChangeWakes
    // applies them once AMR and the load balance have set every endpoint.
    if(!change_wake_ratios.empty())
        for(std::size_t index = 0; index < states_.size(); ++index)
            if(!context.isActive(index) && change_wake_ratios[index] > 0)
            {
                if(states_[index].change_wake_pending == 0)
                    ChangeWakeIndices.push_back(index);
                states_[index].change_wake_pending = 1;
                states_[index].change_wake_ratio = change_wake_ratios[index];
            }
    if(context.point_velocities.size() == states_.size())
        for(std::size_t i = 0; i < states_.size(); ++i)
            states_[i].point_velocity = context.point_velocities[i];
    if(context.radiation_accuracy_limits.size() == states_.size())
        for(std::size_t i = 0; i < states_.size(); ++i)
            states_[i].radiation_accuracy_limit = context.radiation_accuracy_limits[i];
    if(context.cached_accelerations.size() == states_.size())
        for(std::size_t i = 0; i < states_.size(); ++i)
            states_[i].cached_acceleration = context.cached_accelerations[i];
    if(context.gravity_half_kick_pending.size() == states_.size())
        for(std::size_t i = 0; i < states_.size(); ++i)
            states_[i].gravity_half_kick_pending =
                context.gravity_half_kick_pending[i] != 0;

    std::uint8_t const no_pending_bin =
        std::numeric_limits<std::uint8_t>::max();
    std::vector<std::uint8_t> propagation_bins(
        states_.size(), no_pending_bin);

    if(options_.force_synchronized)
    {
        if(context.active_indices.size() != states_.size())
            throw std::logic_error(
                "Synchronized individual event did not activate every cell");
        double shared_limit = std::numeric_limits<double>::infinity();
        for(double limit : time_step_limits)
            shared_limit = std::min(shared_limit, limit);
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &shared_limit, 1, MPI_DOUBLE, MPI_MIN,
            MPI_COMM_WORLD);
#endif
        std::uint8_t shared_bin = options_.maximum_bin;
        if(!states_.empty())
            shared_bin = chooseNextBin(states_.front(), context.event_tick,
                shared_limit);
#ifdef RICH_MPI
        unsigned int shared_bin_value = shared_bin;
        MPI_Allreduce(MPI_IN_PLACE, &shared_bin_value, 1, MPI_UNSIGNED,
            MPI_MIN, MPI_COMM_WORLD);
        shared_bin = static_cast<std::uint8_t>(shared_bin_value);
#endif
        // The shared bin also stays under the bin-spread ceiling.
        int const effective_spread = effectiveMaximumBinSpread();
        if(effective_spread >= 0)
            shared_bin = static_cast<std::uint8_t>(std::min<unsigned>(shared_bin,
                std::min<unsigned>(options_.maximum_bin,
                    static_cast<unsigned>(options_.initial_bin) + static_cast<unsigned>(effective_spread))));
        for(CellTimeState& state : states_)
        {
            state.begin_tick = context.event_tick;
            state.last_primitive_tick = context.event_tick;
            state.time_bin = shared_bin;
            state.pending_neighbor_bin = no_pending_bin;
            state.end_tick = checked_add(context.event_tick,
                ticksForBin(shared_bin));
        }
        // Every state changed, so the tracked counts are rebuilt.
        RebuildScheduleCounts();
        // The shared bin is collective, so it is the finest bin in use.
        minimum_occupied_bin_ = shared_bin;
        needs_full_neighbor_closure_ = false;
        RecordSchedulerOverrun(this, 0, 0.0);
        current_tick_ = context.event_tick;
        return;
    }

    unsigned long long bin_overruns = 0;
    double worst_bin_overrun = 0;
    std::size_t worst_bin_overrun_id = 0;
    for(std::size_t index : context.active_indices)
    {
        if(index >= states_.size())
            throw std::out_of_range("Active individual timestep cell is out of range");
        CellTimeState &state = states_[index];
        std::uint8_t const completed_bin = state.time_bin;
        std::uint64_t const completed_ticks =
            context.event_tick - state.begin_tick;
        std::uint64_t const allowance = ticksForBin(completed_bin);
        if(completed_ticks > allowance && allowance > 0)
        {
            ++bin_overruns;
            double const ratio = static_cast<double>(completed_ticks) /
                static_cast<double>(allowance);
            if(ratio > worst_bin_overrun)
            {
                worst_bin_overrun = ratio;
                worst_bin_overrun_id = state.cell_id;
            }
        }
        bool const completed_nominal_interval =
            state.end_tick == context.event_tick &&
            context.event_tick - state.begin_tick >= ticksForBin(completed_bin);
        if(state.end_tick != context.event_tick)
        {
            if(state.begin_tick >= context.event_tick ||
               context.event_tick > state.end_tick)
                throw std::logic_error(
                    "Forced individual cell committed outside its scheduled interval");
        }
        // Wakes, aligned catch-up intervals, terminal clamps, and forced
        // all-active overlays may complete less than the retained physical
        // bin interval.  That scheduler interruption is not a timestep
        // estimate.  Preserve the bin here; chooseNextBin still applies any
        // genuinely smaller physical limit computed for this event.
        std::uint8_t const next_bin = chooseNextBin(
            state, context.event_tick, time_step_limits[index]);
        if(next_bin < completed_bin)
            propagation_bins[index] = next_bin;
        if(completed_nominal_interval &&
           state.pending_neighbor_bin != no_pending_bin)
        {
            propagation_bins[index] = std::min(
                propagation_bins[index], state.pending_neighbor_bin);
            state.pending_neighbor_bin = no_pending_bin;
        }
        std::uint64_t const traced_end = state.end_tick;
        state.begin_tick = context.event_tick;
        state.last_primitive_tick = context.event_tick;
        state.time_bin = next_bin;
        state.end_tick = nextAlignedTick(context.event_tick, state.time_bin);
        NoteScheduleChange(completed_bin, traced_end, state);
    }

    for(std::size_t index = 0; index < states_.size(); ++index)
    {
        if(context.isActive(index))
            continue;
        double const limit = time_step_limits[index];
        if(std::isinf(limit) && limit > 0)
            continue;
        std::uint8_t const limited_bin = quantizeTimeStep(limit);
        std::uint8_t const target_bin = std::min(
            states_[index].time_bin, limited_bin);
        std::uint64_t const limited_end = binnedEndTick(
            states_[index].begin_tick, context.event_tick, target_bin);
        if(limited_end < states_[index].end_tick)
        {
            std::uint8_t const old_bin = states_[index].time_bin;
            std::uint64_t const old_end = states_[index].end_tick;
            if(target_bin < old_bin)
                noteLowering(0, states_[index].begin_tick, context.event_tick, target_bin);
            states_[index].time_bin = target_bin;
            states_[index].end_tick = limited_end;
            NoteScheduleChange(old_bin, old_end, states_[index]);
            if(states_[index].time_bin < old_bin)
                propagation_bins[index] = states_[index].time_bin;
        }
    }

    // A signal arrival changes when a passive cell next becomes active, not
    // the physical timestep it should select after that interrupted update.
    // Keep time_bin unchanged so chooseNextBin starts from the pre-wake bin.
    if(!signal_wake_deadlines.empty())
        for(std::size_t index = 0; index < states_.size(); ++index)
        {
            if(context.isActive(index))
                continue;
            double const wake_interval = signal_wake_deadlines[index];
            if(std::isinf(wake_interval) && wake_interval > 0)
                continue;
            std::uint8_t const wake_bin = quantizeTimeStep(wake_interval);
            // Wake intervals are measured from this event. Aligning them to
            // the global bin grid could turn an interval of many ticks into a
            // one-tick wake when event_tick is just below a bin boundary.
            std::uint64_t const wake_ticks = ticksForBin(wake_bin);
            std::uint64_t const remaining_ticks =
                states_[index].end_tick - context.event_tick;
            if(wake_ticks < remaining_ticks)
            {
                std::uint64_t const old_end = states_[index].end_tick;
                states_[index].end_tick = checked_add(
                    context.event_tick, wake_ticks);
                NoteScheduleChange(states_[index].time_bin, old_end, states_[index]);
            }
        }

    std::uint64_t global_overrun_cells = 0;
    double global_worst_overrun = 0.0;
    ReportIndividualBinOverrun(bin_overruns, worst_bin_overrun,
                               worst_bin_overrun_id, context.event_tick,
                               global_overrun_cells, global_worst_overrun);
    RecordSchedulerOverrun(this, global_overrun_cells, global_worst_overrun);

    CommitEventPostWakeFast(tess, cells, context.event_tick, propagation_bins);
    current_tick_ = context.event_tick;
}

void IndividualTimeStepScheduler::applyBinSpreadCap(std::uint64_t const event_tick, bool const RefreshMinimum)
{
    int const effective_spread = effectiveMaximumBinSpread();
    if(effective_spread < 0)
        return;
    // A fixed ceiling, the anchor bin (initial_bin, m x the global CFL
    // suggestion) + K: every cell above it takes it with the begin-aware end
    // (binnedEndTick: an overdue cell ends at the next finest-bin tick).  A
    // common ceiling cannot widen any neighbour difference, so no closure
    // follows.  It is not tied to the finest bin: on the TDE continuation one
    // bin-26 cell (radiation retry limiter) held 8.9M cells at bin 28 under a
    // finest-bin + K cap (job 10222326, t ~ 30.35).  Cells may still take any
    // finer bin their limits or the closure require.  Collective when
    // RefreshMinimum is true (the minimum is refreshed for the begin-aware ends).
    if(RefreshMinimum)
        refreshMinimumOccupiedBin();
    unsigned const cap = std::min<unsigned>(options_.maximum_bin,
        static_cast<unsigned>(options_.initial_bin) + static_cast<unsigned>(effective_spread));
    // With tracked counts the loop below runs only when some state lies above the cap; for every other state it
    // does nothing.
    std::uint64_t AboveCap = 0;
    for(unsigned Bin = cap + 1; Bin < BinOccupancy.size(); ++Bin)
        AboveCap += BinOccupancy[Bin];
    if(AboveCap > 0)
        for(CellTimeState& state : states_)
        {
            if(state.time_bin <= cap)
                continue;
            std::uint8_t const capped = static_cast<std::uint8_t>(cap);
            noteLowering(3, state.begin_tick, event_tick, capped);
            unsigned const old_bin = state.time_bin;
            std::uint64_t const old_end = state.end_tick;
            state.time_bin = capped;
            state.end_tick = std::min(state.end_tick, binnedEndTick(state.begin_tick, event_tick, capped));
            NoteScheduleChange(static_cast<std::uint8_t>(old_bin), old_end, state);
        }
    // The ceiling can lower the minimum itself (every cell above it): if the
    // global minimum was above the cap, every cell was capped to it.
    minimum_occupied_bin_ = static_cast<std::uint8_t>(std::min<unsigned>(minimum_occupied_bin_, cap));
}

std::size_t IndividualTimeStepScheduler::clampToTerminalTick(
    std::uint64_t terminal_tick)
{
    if(!initialized_)
        throw std::logic_error(
            "Cannot clamp an uninitialized individual timestep scheduler");
    if(terminal_tick <= current_tick_)
        throw std::invalid_argument(
            "Individual timestep terminal tick must follow the current tick");

    std::size_t clamped = 0;
    for(CellTimeState& state : states_)
    {
        if(state.end_tick > terminal_tick)
        {
            std::uint64_t const OldEnd = state.end_tick;
            state.end_tick = terminal_tick;
            NoteScheduleChange(state.time_bin, OldEnd, state);
            ++clamped;
        }
    }
    return clamped;
}

double IndividualTimeStepScheduler::nextEventTimeStep(void) const
{
    if(!initialized_)
        return 0;
    const std::uint64_t next_tick = nextEventTick();
    if(next_tick == std::numeric_limits<std::uint64_t>::max())
        return std::numeric_limits<double>::infinity();
    if(next_tick <= current_tick_)
        return 0;
    return time_quantum_ * static_cast<double>(next_tick - current_tick_);
}

std::uint64_t IndividualTimeStepScheduler::nextEventTick(void) const
{
    if(!initialized_)
        return std::numeric_limits<std::uint64_t>::max();
    return EndTickOccupancy.empty() ? std::numeric_limits<std::uint64_t>::max() :
        EndTickOccupancy.begin()->first;
}

void IndividualTimeStepScheduler::setInitialPointVelocities(
    std::vector<std::pair<std::size_t, Vector3D> > const& velocities)
{
    if(!initialized_ || current_tick_ != 0)
        throw std::logic_error("Initial point velocities are set only on a fresh timeline");
    for(auto const& entry : velocities)
    {
        auto const found = id_to_index_.find(entry.first);
        if(found != id_to_index_.end())
            states_[found->second].point_velocity = entry.second;
    }
}

void IndividualTimeStepScheduler::resetTimeOrigin(double current_time)
{
    if(initialized_ && current_tick_ != 0)
        throw std::logic_error("Cannot reset an active individual timestep timeline");
    time_origin_ = current_time;
}

void IndividualTimeStepScheduler::rebuildIndex(const std::vector<ComputationalCell3D> &cells)
{
    if(states_.size() != cells.size())
        throw std::invalid_argument("Individual timestep state and cell counts differ");
    id_to_index_.clear();
    id_to_index_.reserve(cells.size());
    for(std::size_t i = 0; i < cells.size(); ++i)
    {
        if(!id_to_index_.emplace(cells[i].ID, i).second)
            throw std::invalid_argument("Duplicate cell ID in individual timestep scheduler");
        states_[i].cell_id = cells[i].ID;
    }
    // Every reorder of states_ (AMR remap, migration, domain growth, restore) ends here, so the tracked counts and
    // the change-wake indices are rebuilt for the new order.
    RebuildScheduleCounts();
    invalidateCachedClosureMesh();
}

void IndividualTimeStepScheduler::restore(
    const std::vector<ComputationalCell3D>& cells,
    double time_origin,
    double time_quantum,
    std::uint64_t current_tick,
    std::vector<CellTimeState> states,
    RadiationRepairAccounting repair_accounting,
    IndividualRadiationDefectAccounting defect_accounting,
    bool force_all_active_latched,
    std::uint64_t last_full_source_sweep_tick)
{
    if(initialized_)
        throw std::logic_error("Cannot restore over an initialized individual timestep scheduler");
    if(!(std::isfinite(time_origin) && std::isfinite(time_quantum) &&
         time_quantum > 0))
        throw std::invalid_argument("Invalid individual timestep restart clock");
    if(last_full_source_sweep_tick > current_tick)
        throw std::invalid_argument(
            "Individual full-source sweep tick exceeds restart time");
    if(states.size() != cells.size())
        throw std::invalid_argument("Individual timestep restart state count differs from cells");
    bool const residual_bias_vectors_valid =
        repair_accounting.residual_correction_signed_bias_by_group.size() ==
            repair_accounting.
                residual_correction_absolute_bias_by_group.size() &&
        std::all_of(
            repair_accounting.residual_correction_signed_bias_by_group.begin(),
            repair_accounting.residual_correction_signed_bias_by_group.end(),
            [](double const value) { return std::isfinite(value); }) &&
        std::all_of(
            repair_accounting.
                residual_correction_absolute_bias_by_group.begin(),
            repair_accounting.
                residual_correction_absolute_bias_by_group.end(),
            [](double const value)
            { return std::isfinite(value) && value >= 0; });
    if(!std::isfinite(repair_accounting.cumulative_injected_energy) ||
       repair_accounting.cumulative_injected_energy < 0 ||
       !std::isfinite(repair_accounting.maximum_relative_deficit) ||
       repair_accounting.maximum_relative_deficit < 0 ||
       !std::isfinite(repair_accounting.maximum_global_radiation_energy) ||
       repair_accounting.maximum_global_radiation_energy < 0 ||
       !std::isfinite(repair_accounting.next_warning_fraction) ||
       repair_accounting.next_warning_fraction < 1e-4 ||
       !std::isfinite(
           repair_accounting.residual_correction_signed_energy_bias) ||
       !std::isfinite(
           repair_accounting.residual_correction_absolute_energy_bias) ||
       repair_accounting.residual_correction_absolute_energy_bias < 0 ||
       !std::isfinite(
           repair_accounting.residual_correction_minimum_scale) ||
       repair_accounting.residual_correction_minimum_scale < 0 ||
       repair_accounting.residual_correction_minimum_scale > 1 ||
       !residual_bias_vectors_valid ||
       !std::isfinite(repair_accounting.
           residual_positive_floor_cumulative_injected_energy) ||
       repair_accounting.
           residual_positive_floor_cumulative_injected_energy < 0 ||
       !std::isfinite(repair_accounting.
           residual_positive_floor_maximum_cell_injection_ratio) ||
       repair_accounting.
           residual_positive_floor_maximum_cell_injection_ratio < 0 ||
       !std::isfinite(repair_accounting.
           residual_positive_floor_maximum_global_injection_ratio) ||
       repair_accounting.
           residual_positive_floor_maximum_global_injection_ratio < 0 ||
       !std::isfinite(repair_accounting.
           residual_positive_floor_maximum_post_true_residual_error) ||
       repair_accounting.
           residual_positive_floor_maximum_post_true_residual_error < 0 ||
       !std::isfinite(repair_accounting.
           residual_positive_floor_initial_global_radiation_energy) ||
       repair_accounting.
           residual_positive_floor_initial_global_radiation_energy < 0)
        throw std::invalid_argument(
            "Invalid individual timestep radiation repair accounting");

    long double const defect_balance_scale = std::max(
        std::abs(defect_accounting.cumulative_signed_extent),
        defect_accounting.cumulative_absolute_extent);
    long double const defect_balance_slack =
        64 * std::numeric_limits<long double>::epsilon() *
        defect_balance_scale;
    bool const defect_accounting_valid =
        defect_accounting.config_version == 3 &&
        std::isfinite(
            static_cast<double>(defect_accounting.cumulative_signed_extent)) &&
        std::isfinite(
            static_cast<double>(defect_accounting.cumulative_absolute_extent)) &&
        defect_accounting.cumulative_absolute_extent >= 0 &&
        std::abs(defect_accounting.cumulative_signed_extent) <=
            defect_accounting.cumulative_absolute_extent +
                defect_balance_slack &&
        std::isfinite(defect_accounting.initial_positive_global_extent) &&
        defect_accounting.initial_positive_global_extent >= 0 &&
        std::isfinite(defect_accounting.last_normalization_scale) &&
        defect_accounting.last_normalization_scale >= 0 &&
        std::isfinite(defect_accounting.maximum_event_absolute_fraction) &&
        defect_accounting.maximum_event_absolute_fraction >= 0 &&
        std::isfinite(defect_accounting.maximum_local_fraction) &&
        defect_accounting.maximum_local_fraction >= 0 &&
        std::isfinite(
            defect_accounting.maximum_local_tolerance_ratio) &&
        defect_accounting.maximum_local_tolerance_ratio >= 0 &&
        std::isfinite(defect_accounting.local_withdrawal_limit) &&
        defect_accounting.local_withdrawal_limit > 0 &&
        std::isfinite(defect_accounting.local_absolute_limit) &&
        defect_accounting.local_absolute_limit > 0 &&
        std::isfinite(defect_accounting.event_absolute_target) &&
        defect_accounting.event_absolute_target > 0 &&
        std::isfinite(defect_accounting.cumulative_signed_limit) &&
        defect_accounting.cumulative_signed_limit > 0 &&
        std::isfinite(defect_accounting.cumulative_absolute_limit) &&
        defect_accounting.cumulative_absolute_limit > 0 &&
        defect_accounting.cooldown_required_candidates > 0 &&
        std::isfinite(defect_accounting.cooldown_fraction_ceiling) &&
        defect_accounting.cooldown_fraction_ceiling > 0 &&
        defect_accounting.cooldown_fraction_ceiling <= 1;
    if(!defect_accounting_valid)
        throw std::invalid_argument(
            "Invalid individual timestep radiation defect accounting");
    for(std::size_t i = 0; i < states.size(); ++i)
    {
        if(states[i].cell_id != cells[i].ID)
            throw std::invalid_argument("Individual timestep restart IDs are not in canonical cell order");
        if(states[i].time_bin > options_.maximum_bin ||
           (states[i].pending_neighbor_bin !=
                std::numeric_limits<std::uint8_t>::max() &&
            states[i].pending_neighbor_bin > options_.maximum_bin) ||
           states[i].begin_tick > current_tick ||
           states[i].end_tick <= current_tick ||
           states[i].last_primitive_tick != states[i].begin_tick)
            throw std::invalid_argument("Invalid individual timestep restart tick/bin state");
    }
    time_origin_ = time_origin;
    time_quantum_ = time_quantum;
    current_tick_ = current_tick;
    last_full_source_sweep_tick_ = last_full_source_sweep_tick;
    states_ = std::move(states);
    radiation_repair_accounting_ = repair_accounting;
    radiation_defect_accounting_ = defect_accounting;
    setForceAllActiveLatched(force_all_active_latched);
    rebuildIndex(cells);
    // The restart does not store the finest occupied bin.  Left at its
    // default of 0, binnedEndTick would send every overdue cell to the tick
    // after this one during the closure that follows the restore.
    refreshMinimumOccupiedBin();
    // A checkpoint written without the cap (or with a larger one) is capped
    // before its first event.
    applyBinSpreadCap(current_tick_);
    RecordSchedulerOverrun(this, 0, 0.0);
    ClearSchedulerFallbacks(&radiation_defect_accounting_);
    needs_full_neighbor_closure_ = true;
    initialized_ = true;
}

int IndividualTimeStepScheduler::maximumBinSpread(void)
{
    return MaximumBinSpread();
}

bool IndividualTimeStepScheduler::maximumBinSpreadOverridden(void)
{
    return MaximumBinSpreadEnv().configured;
}

int IndividualTimeStepScheduler::effectiveMaximumBinSpread(void) const
{
    BinSpreadEnvConfig const& env = MaximumBinSpreadEnv();
    if(env.configured)
        return env.value;
    SchedulerRuntimeRegistry& registry = SchedulerRuntime();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto const it = registry.entries.find(this);
    if(it != registry.entries.end() && it->second.has_spread)
        return it->second.runtime_spread;
    return env.value;
}

void IndividualTimeStepScheduler::setRuntimeMaximumBinSpread(int const spread)
{
    if(spread < -1 || spread > 64)
        throw std::invalid_argument("Individual runtime bin spread must lie in [-1, 64]");
    if(MaximumBinSpreadEnv().configured)
        return;
    SchedulerRuntimeRegistry& registry = SchedulerRuntime();
    std::lock_guard<std::mutex> lock(registry.mutex);
    SchedulerRuntimeState& state = registry.entries[this];
    state.has_spread = true;
    state.runtime_spread = spread;
}

void IndividualTimeStepScheduler::applyCurrentBinSpreadCap(bool const refresh_minimum)
{
    if(!initialized_)
        return;
    applyBinSpreadCap(current_tick_, refresh_minimum);
}

void IndividualTimeStepScheduler::lastCommitBinOverrunStats(
    std::uint64_t& overrun_cells, double& worst_ratio) const
{
    overrun_cells = 0;
    worst_ratio = 0.0;
    SchedulerRuntimeRegistry& registry = SchedulerRuntime();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto const it = registry.entries.find(this);
    if(it != registry.entries.end())
    {
        overrun_cells = it->second.last_overrun_cells;
        worst_ratio = it->second.last_worst_overrun_ratio;
    }
}

void IndividualTimeStepScheduler::noteLowering(int const cause, std::uint64_t const begin_tick,
    std::uint64_t const event_tick, std::uint8_t const new_bin)
{
    ++lowered_[cause];
    std::uint64_t const allowance = ticksForBin(new_bin);
    std::uint64_t const elapsed = begin_tick < event_tick ? event_tick - begin_tick : 0;
    lowered_worst_ratio_[cause] = std::max(lowered_worst_ratio_[cause],
        static_cast<double>(elapsed) / static_cast<double>(allowance));
    if(elapsed >= allowance)
        ++lowered_overdue_[cause];
}

IndividualTimeStepScheduler::ChangeWakeFinalization
IndividualTimeStepScheduler::finalizeChangeWakes(bool const collect_statistics)
{
    ChangeWakeFinalization result;
    result.next_tick_before = nextEventTick();
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &result.next_tick_before, 1, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
#endif
    std::uint64_t const next_tick = result.next_tick_before;
    auto ApplyChangeWake = [&](CellTimeState& state)
    {
        ++result.applied;
        result.largest_ratio = std::max(result.largest_ratio, state.change_wake_ratio);
        if(next_tick < state.end_tick)
        {
            std::uint64_t const OldEnd = state.end_tick;
            state.end_tick = next_tick;
            NoteScheduleChange(state.time_bin, OldEnd, state);
            ++result.shortened;
        }
        state.change_wake_pending = 0;
        state.change_wake_ratio = 0;
    };
    // The tracked indices in ascending order.
    std::sort(ChangeWakeIndices.begin(), ChangeWakeIndices.end());
    ChangeWakeIndices.erase(std::unique(ChangeWakeIndices.begin(), ChangeWakeIndices.end()),
                            ChangeWakeIndices.end());
    for(std::size_t const Index : ChangeWakeIndices)
    {
        if(Index >= states_.size())
            AbortScheduleCounts("where=finalizeChangeWakes kind=wake_index index=" + std::to_string(Index) +
                " states=" + std::to_string(states_.size()));
        if(states_[Index].change_wake_pending != 0)
            ApplyChangeWake(states_[Index]);
    }
    ChangeWakeIndices.clear();
    // Every end tick is still at least next_tick and the old minimum is
    // untouched, so the next event is unchanged; the caller's own reduction
    // checks it.
    result.next_tick_after = result.next_tick_before;
    result.merge_wakes = merge_change_wakes_;
    merge_change_wakes_ = 0;
    for(int cause = 0; cause < 4; ++cause)
    {
        result.lowered[cause] = lowered_[cause];
        result.lowered_overdue[cause] = lowered_overdue_[cause];
        result.lowered_worst_ratio[cause] = lowered_worst_ratio_[cause];
        lowered_[cause] = 0;
        lowered_overdue_[cause] = 0;
        lowered_worst_ratio_[cause] = 0;
    }
#ifdef RICH_MPI
    if(collect_statistics)
    {
        std::uint64_t counts[3] = {result.applied, result.shortened, result.merge_wakes};
        MPI_Allreduce(MPI_IN_PLACE, counts, 3, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
        result.applied = counts[0];
        result.shortened = counts[1];
        result.merge_wakes = counts[2];
        MPI_Allreduce(MPI_IN_PLACE, &result.largest_ratio, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        std::uint64_t lowered[8];
        std::copy(result.lowered, result.lowered + 4, lowered);
        std::copy(result.lowered_overdue, result.lowered_overdue + 4, lowered + 4);
        MPI_Allreduce(MPI_IN_PLACE, lowered, 8, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
        std::copy(lowered, lowered + 4, result.lowered);
        std::copy(lowered + 4, lowered + 8, result.lowered_overdue);
        MPI_Allreduce(MPI_IN_PLACE, result.lowered_worst_ratio, 4, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    }
#else
    (void)collect_statistics;
#endif
    return result;
}

unsigned int IndividualTimeStepScheduler::LocalMinimumOccupiedBin(void) const
{
    // The lowest occupied bin, capped at maximum_bin.
    for(unsigned int Bin = 0; Bin < options_.maximum_bin; ++Bin)
        if(BinOccupancy[Bin] != 0)
            return Bin;
    return options_.maximum_bin;
}

void IndividualTimeStepScheduler::refreshMinimumOccupiedBin(void)
{
    unsigned int smallest = LocalMinimumOccupiedBin();
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &smallest, 1, MPI_UNSIGNED, MPI_MIN, MPI_COMM_WORLD);
#endif
    minimum_occupied_bin_ = static_cast<std::uint8_t>(smallest);
}

void IndividualTimeStepScheduler::recordFullSourceSweep(
    std::uint64_t const event_tick)
{
    if(!initialized_ || event_tick != current_tick_ ||
       event_tick <= last_full_source_sweep_tick_)
        throw std::logic_error(
            "Invalid individual full-source sweep completion tick");
    last_full_source_sweep_tick_ = event_tick;
}

void IndividualTimeStepScheduler::RebuildScheduleCounts(void)
{
    BinOccupancy.fill(0);
    EndTickOccupancy.clear();
    ChangeWakeIndices.clear();
    auto Hint = EndTickOccupancy.end();
    for(std::size_t Index = 0; Index < states_.size(); ++Index)
    {
        CellTimeState const& State = states_[Index];
        ++BinOccupancy[State.time_bin];
        // Neighbouring states usually share an end tick, so the last entry is the insertion hint.
        if(Hint != EndTickOccupancy.end() && Hint->first == State.end_tick)
            ++Hint->second;
        else
        {
            Hint = EndTickOccupancy.emplace(State.end_tick, 0).first;
            ++Hint->second;
        }
        if(State.change_wake_pending != 0)
            ChangeWakeIndices.push_back(Index);
    }
}

void IndividualTimeStepScheduler::NoteScheduleChange(std::uint8_t const OldBin, std::uint64_t const OldEnd,
    CellTimeState const& State)
{
    if(OldBin != State.time_bin)
    {
        if(BinOccupancy[OldBin] == 0)
            AbortScheduleCounts("where=NoteScheduleChange kind=bin_underflow bin=" + std::to_string(OldBin) +
                " cell_id=" + std::to_string(State.cell_id));
        --BinOccupancy[OldBin];
        ++BinOccupancy[State.time_bin];
    }
    if(OldEnd != State.end_tick)
    {
        auto const Old = EndTickOccupancy.find(OldEnd);
        if(Old == EndTickOccupancy.end() || Old->second == 0)
            AbortScheduleCounts("where=NoteScheduleChange kind=end_tick_underflow end_tick=" +
                std::to_string(OldEnd) + " cell_id=" + std::to_string(State.cell_id));
        if(--Old->second == 0)
            EndTickOccupancy.erase(Old);
        ++EndTickOccupancy[State.end_tick];
    }
}

void IndividualTimeStepScheduler::applyAMRChangeSet(
    const std::vector<ComputationalCell3D>& cells,
    const IndividualAMRChangeSet& changes,
    const Tessellation3D* tess)
{
    if(!initialized_)
        throw std::logic_error("Cannot remap AMR before individual timestep initialization");

    std::unordered_map<std::size_t, CellTimeState> old_states;
    old_states.reserve(states_.size());
    for(CellTimeState const& state : states_)
        old_states.emplace(state.cell_id, state);
    std::unordered_map<std::size_t, std::size_t> child_to_parent;
    child_to_parent.reserve(changes.child_parent_ids.size());
    for(auto const& entry : changes.child_parent_ids)
        if(!child_to_parent.emplace(entry.first, entry.second).second)
            throw std::invalid_argument("AMR change set contains a duplicate child ID");
    std::unordered_set<std::size_t> removed(
        changes.removed_cell_ids.begin(), changes.removed_cell_ids.end());

    std::vector<CellTimeState> remapped(cells.size());
    for(std::size_t i = 0; i < cells.size(); ++i)
    {
        std::size_t const id = cells[i].ID;
        auto existing = old_states.find(id);
        if(existing != old_states.end())
            remapped[i] = existing->second;
        else
        {
            auto parent_id = child_to_parent.find(id);
            if(parent_id == child_to_parent.end())
                throw std::invalid_argument("New AMR cell has no parent timestep state");
            auto parent = old_states.find(parent_id->second);
            if(parent == old_states.end())
                throw std::invalid_argument("AMR child references an unknown parent ID");
            remapped[i] = parent->second;
            remapped[i].cell_id = id;
        }
        if(removed.count(id) != 0)
            throw std::invalid_argument("AMR change set keeps an ID marked as removed");
    }

    std::unordered_map<std::size_t, std::size_t> remapped_index;
    remapped_index.reserve(remapped.size());
    for(std::size_t i = 0; i < remapped.size(); ++i)
        if(!remapped_index.emplace(remapped[i].cell_id, i).second)
            throw std::invalid_argument(
                "AMR result contains a duplicate stable cell ID");

    auto apply_merged_state = [&](std::size_t recipient_id,
                                  std::uint8_t source_bin,
                                  std::uint8_t pending_bin,
                                  double source_accuracy_limit)
    {
        auto const recipient = remapped_index.find(recipient_id);
        if(recipient == remapped_index.end())
            return false;
        CellTimeState& recipient_state = remapped[recipient->second];
        if(recipient_state.time_bin > source_bin)
        {
            noteLowering(2, recipient_state.begin_tick, current_tick_, source_bin);
            recipient_state.time_bin = source_bin;
            recipient_state.end_tick = std::min(
                recipient_state.end_tick,
                binnedEndTick(recipient_state.begin_tick, current_tick_,
                              source_bin));
        }
        recipient_state.pending_neighbor_bin = std::min(
            recipient_state.pending_neighbor_bin,
            pending_bin);
        // The recipient's interval now carries the donor's material: keep the
        // tighter pending radiation accuracy limit.
        if(source_accuracy_limit > 0 && (recipient_state.radiation_accuracy_limit <= 0 ||
           source_accuracy_limit < recipient_state.radiation_accuracy_limit))
            recipient_state.radiation_accuracy_limit = source_accuracy_limit;
        // A passive recipient has absorbed material its interval never saw;
        // like a conserved-change wake it ends at the next event.  An active
        // recipient has just opened its interval with the merged state.
        if(recipient_state.begin_tick < current_tick_)
        {
            merge_change_wakes_ += recipient_state.change_wake_pending == 0 ? 1 : 0;
            recipient_state.change_wake_pending = 1;
        }
        return true;
    };

#ifdef RICH_MPI
    int rank = 0;
    int rank_count = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &rank_count);
    bool merge_mapping_error = false;
    std::vector<std::vector<AMRPendingBinRequest> > outgoing_requests(
        static_cast<std::size_t>(rank_count));
    for(IndividualAMRChangeSet::MergeTarget const& target :
        changes.merge_targets)
    {
        if(target.source_rank < 0 || target.source_rank >= rank_count ||
           remapped_index.count(target.recipient_cell_id) == 0)
        {
            merge_mapping_error = true;
            continue;
        }
        if(target.source_rank == rank)
        {
            auto const source = old_states.find(target.removed_cell_id);
            if(source == old_states.end() ||
               removed.count(target.removed_cell_id) == 0 ||
               !apply_merged_state(
                   target.recipient_cell_id,
                   source->second.time_bin,
                   source->second.pending_neighbor_bin,
                   source->second.radiation_accuracy_limit))
                merge_mapping_error = true;
            continue;
        }
        AMRPendingBinRequest& request =
            outgoing_requests[static_cast<std::size_t>(
                target.source_rank)].emplace_back();
        request.source_cell_id = target.removed_cell_id;
        request.recipient_cell_id = target.recipient_cell_id;
    }

    const std::vector<std::vector<AMRPendingBinRequest> > incoming_requests =
        MPI_Exchange_all_to_all(outgoing_requests, MPI_COMM_WORLD);
    std::vector<std::vector<AMRPendingBinResponse> > outgoing_responses(
        static_cast<std::size_t>(rank_count));
    for(int requester = 0; requester < rank_count; ++requester)
        for(AMRPendingBinRequest const& request :
            incoming_requests[static_cast<std::size_t>(requester)])
        {
            auto const source = old_states.find(request.source_cell_id);
            if(source == old_states.end() ||
               removed.count(request.source_cell_id) == 0)
            {
                merge_mapping_error = true;
                continue;
            }
            AMRPendingBinResponse& response =
                outgoing_responses[static_cast<std::size_t>(
                    requester)].emplace_back();
            response.recipient_cell_id = request.recipient_cell_id;
            response.time_bin = source->second.time_bin;
            response.pending_bin =
                source->second.pending_neighbor_bin;
            response.radiation_accuracy_limit =
                source->second.radiation_accuracy_limit;
        }

    const std::vector<std::vector<AMRPendingBinResponse> >
        incoming_responses = MPI_Exchange_all_to_all(
            outgoing_responses, MPI_COMM_WORLD);
    for(auto const& rank_responses : incoming_responses)
        for(AMRPendingBinResponse const& response : rank_responses)
            if(!apply_merged_state(
                   response.recipient_cell_id, response.time_bin,
                   response.pending_bin, response.radiation_accuracy_limit))
                merge_mapping_error = true;

    int merge_mapping_valid = merge_mapping_error ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, &merge_mapping_valid, 1, MPI_INT,
                  MPI_MIN, MPI_COMM_WORLD);
    if(merge_mapping_valid == 0)
        throw std::logic_error(
            "AMR pending-bin merge mapping is inconsistent");
#else
    for(IndividualAMRChangeSet::MergeTarget const& target :
        changes.merge_targets)
    {
        auto const source = old_states.find(target.removed_cell_id);
        if(target.source_rank != 0 || source == old_states.end() ||
           removed.count(target.removed_cell_id) == 0 ||
           !apply_merged_state(
               target.recipient_cell_id,
               source->second.time_bin,
               source->second.pending_neighbor_bin,
               source->second.radiation_accuracy_limit))
            throw std::logic_error(
                "AMR pending-bin merge mapping is inconsistent");
    }
#endif

    states_ = std::move(remapped);
    rebuildIndex(cells);
    if(tess != nullptr)
    {
        std::vector<std::uint8_t> const no_sources(
            states_.size(), std::numeric_limits<std::uint8_t>::max());
        limitNeighborBins(*tess, cells, current_tick_, no_sources, true);
        needs_full_neighbor_closure_ = false;
    }
    else
        needs_full_neighbor_closure_ = true;
}

void IndividualTimeStepScheduler::enforceNeighborBinClosure(
    const Tessellation3D& tess,
    const std::vector<ComputationalCell3D>& cells)
{
    if(!initialized_)
        throw std::logic_error(
            "Cannot close neighbors for an uninitialized scheduler");
    std::vector<std::uint8_t> const no_sources(
        states_.size(), std::numeric_limits<std::uint8_t>::max());
    limitNeighborBins(tess, cells, current_tick_, no_sources, true);
    needs_full_neighbor_closure_ = false;
}

void IndividualTimeStepScheduler::invalidateCachedClosureMesh(void)
{
#ifdef RICH_MPI
    ClosureMeshCache.Valid = false;
#endif
}

CellTimeState IndividualTimeStepScheduler::synchronizedCellState(
    std::size_t const cell_id, std::uint8_t const bin) const
{
    if(!initialized_)
        throw std::logic_error(
            "Cannot create a cell state before individual timestep initialization");
    CellTimeState state;
    state.cell_id = cell_id;
    state.begin_tick = current_tick_;
    state.last_primitive_tick = current_tick_;
    state.time_bin = bin;
    state.end_tick = binnedEndTick(current_tick_, current_tick_, bin);
    state.pending_neighbor_bin = std::numeric_limits<std::uint8_t>::max();
    state.point_velocity = Vector3D();
    state.cached_acceleration = Vector3D();
    state.gravity_half_kick_pending = false;
    return state;
}

std::size_t IndividualTimeStepScheduler::limitSynchronizedBins(
    const std::vector<std::uint8_t>& maximum_bins)
{
    if(!initialized_)
        throw std::logic_error(
            "Cannot limit bins before individual timestep initialization");
    if(maximum_bins.size() != states_.size())
        throw std::invalid_argument(
            "Synchronized bin limits do not match the scheduler states");
    for(CellTimeState const& state : states_)
        if(state.begin_tick != current_tick_ ||
           state.last_primitive_tick != current_tick_)
            throw std::logic_error(
                "Synchronized bin limit requires every interval to open at the current tick");
    for(std::uint8_t const bin : maximum_bins)
        if(bin > options_.maximum_bin)
            throw std::out_of_range("Synchronized bin limit is out of range");
    std::size_t shortened = 0;
    if(options_.force_synchronized)
    {
        // One shared bin, as the synchronized commit keeps it: the tightest
        // of every current bin and every limit, on every rank.
        unsigned int shared = options_.maximum_bin;
        for(std::size_t i = 0; i < states_.size(); ++i)
            shared = std::min({shared,
                static_cast<unsigned int>(states_[i].time_bin),
                static_cast<unsigned int>(maximum_bins[i])});
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &shared, 1, MPI_UNSIGNED, MPI_MIN,
                      MPI_COMM_WORLD);
#endif
        std::uint8_t const shared_bin = static_cast<std::uint8_t>(shared);
        for(CellTimeState& state : states_)
        {
            if(state.time_bin != shared_bin)
                ++shortened;
            state.time_bin = shared_bin;
            state.pending_neighbor_bin =
                std::numeric_limits<std::uint8_t>::max();
            state.end_tick = checked_add(current_tick_, ticksForBin(shared_bin));
        }
        // Every state changed, so the tracked counts are rebuilt.
        RebuildScheduleCounts();
    }
    else
        for(std::size_t i = 0; i < states_.size(); ++i)
        {
            std::uint8_t const bin = maximum_bins[i];
            if(states_[i].time_bin <= bin)
                continue;
            std::uint8_t const OldBin = states_[i].time_bin;
            std::uint64_t const OldEnd = states_[i].end_tick;
            // The interval opened at this tick, so the new bin's aligned end
            // lies within its allowance (binnedEndTick's first branch).
            states_[i].time_bin = bin;
            states_[i].end_tick = binnedEndTick(current_tick_, current_tick_, bin);
            NoteScheduleChange(OldBin, OldEnd, states_[i]);
            ++shortened;
        }
    // As commitEvent: the finest bin any rank holds, and the spread cap.
    refreshMinimumOccupiedBin();
    applyBinSpreadCap(current_tick_);
    return shortened;
}

void IndividualTimeStepScheduler::invalidateCachedAccelerations(void)
{
    for(CellTimeState& state : states_)
    {
        state.cached_acceleration = Vector3D();
        state.gravity_half_kick_pending = false;
    }
}

std::uint64_t IndividualTimeStepScheduler::ticksForBin(std::uint8_t bin) const
{
    if(bin > options_.maximum_bin || bin > 62)
        throw std::out_of_range("Individual timestep bin is out of range");
    return std::uint64_t(1) << bin;
}

std::uint64_t IndividualTimeStepScheduler::nextAlignedTick(
    std::uint64_t event_tick, std::uint8_t bin) const
{
    const std::uint64_t interval = ticksForBin(bin);
    const std::uint64_t remainder = event_tick % interval;
    const std::uint64_t increment = remainder == 0 ? interval : interval - remainder;
    return checked_add(event_tick, increment);
}

std::uint64_t IndividualTimeStepScheduler::binnedEndTick(
    std::uint64_t begin_tick, std::uint64_t event_tick, std::uint8_t bin) const
{
    std::uint64_t end_tick = nextAlignedTick(event_tick, bin);
    std::uint64_t const allowance_end = checked_add(begin_tick, ticksForBin(bin));
    if(allowance_end > event_tick)
        return std::min(end_tick, allowance_end);
    // Already past the allowance when the request arrived: half of all
    // requests land here, because a cell asked to halve its bin is equally
    // likely to be in either half of its interval, and this is the half that
    // killed cell 715888 of job 10196266 - it carried bin 36 and ran a bin-37
    // interval to the end.  The cell cannot be pulled back before this event,
    // so send it to the next tick of the finest bin in use: those ticks
    // already carry events, so the cell joins one instead of forcing a new
    // one, and it stops sleeping as soon as the schedule allows.
    if(minimum_occupied_bin_ < bin)
        end_tick = std::min(end_tick,
                            nextAlignedTick(event_tick, minimum_occupied_bin_));
    return end_tick;
}

std::uint8_t IndividualTimeStepScheduler::quantizeTimeStep(double time_step) const
{
    if(!(std::isfinite(time_step) && time_step > 0))
    {
        if(std::isinf(time_step) && time_step > 0)
            return options_.maximum_bin;
        throw std::invalid_argument("Individual timestep limit must be positive and finite");
    }

    // Saturate before converting to ticks. Compare exponents and significands
    // so neither the maximum-bin interval nor time_step / time_quantum_ can
    // overflow when floating-point exceptions are enabled.
    int time_step_exponent = 0;
    int quantum_exponent = 0;
    const double time_step_significand =
        std::frexp(time_step, &time_step_exponent);
    const double quantum_significand =
        std::frexp(time_quantum_, &quantum_exponent);
    if(time_step_exponent < quantum_exponent ||
       (time_step_exponent == quantum_exponent &&
        time_step_significand < quantum_significand))
    {
        std::ostringstream message;
        message << std::setprecision(17)
                << "Individual timestep limit " << time_step
                << " is below the configured time quantum " << time_quantum_;
        throw std::runtime_error(message.str());
    }

    const int maximum_bin_exponent =
        quantum_exponent + static_cast<int>(options_.maximum_bin);
    if(time_step_exponent > maximum_bin_exponent ||
       (time_step_exponent == maximum_bin_exponent &&
        time_step_significand >= quantum_significand))
        return options_.maximum_bin;

    const double tick_limit = std::floor(time_step / time_quantum_);
    const std::uint64_t ticks = static_cast<std::uint64_t>(tick_limit);
    std::uint8_t bin = 0;
    while(bin < options_.maximum_bin && ticksForBin(static_cast<std::uint8_t>(bin + 1)) <= ticks)
        ++bin;
    return bin;
}

std::uint8_t IndividualTimeStepScheduler::chooseNextBin(const CellTimeState &state,
                                                        std::uint64_t event_tick,
                                                        double time_step_limit) const
{
    const std::uint8_t desired = quantizeTimeStep(time_step_limit);
    if(desired <= state.time_bin)
        return desired;
    if(state.time_bin >= options_.maximum_bin)
        return state.time_bin;

    const std::uint8_t candidate = static_cast<std::uint8_t>(state.time_bin + 1);
    const std::uint64_t candidate_ticks = ticksForBin(candidate);
    if(event_tick % candidate_ticks == 0)
        return candidate;
    return state.time_bin;
}

void IndividualTimeStepScheduler::validateCells(const std::vector<ComputationalCell3D> &cells) const
{
    if(cells.size() != states_.size())
        throw std::logic_error("Cell count changed without remapping individual timestep state");
    for(std::size_t i = 0; i < cells.size(); ++i)
        if(cells[i].ID != states_[i].cell_id)
            throw std::logic_error("Cell order changed without remapping individual timestep state");
}

void IndividualTimeStepScheduler::limitNeighborBins(
    const Tessellation3D &tess,
    const std::vector<ComputationalCell3D> &cells,
    std::uint64_t event_tick,
    const std::vector<std::uint8_t>& propagation_bins,
    bool full_closure)
{
#ifdef RICH_MPI
    if(full_closure)
        LimitNeighborBinsCommitFast(tess, cells, event_tick, propagation_bins, false);
    else
        LimitNeighborBinsSinglePassFast(tess, cells, event_tick, propagation_bins, false);
#else
    std::uint8_t const no_source =
        std::numeric_limits<std::uint8_t>::max();
    if(cells.size() != states_.size() ||
       propagation_bins.size() != states_.size())
        throw std::logic_error(
            "Individual timestep neighbor limiter state size mismatch");
    for(std::uint8_t const source_bin : propagation_bins)
        if(source_bin != no_source && source_bin > options_.maximum_bin)
            throw std::logic_error(
                "Individual timestep neighbor propagation bin is invalid");
    if(states_.empty())
        return;

    std::vector<std::size_t> neighbors;
    Tessellation3D::AllPointsMap const& local_to_global =
        tess.GetIndicesInAllPoints();
    bool keep_iterating = true;
    unsigned iteration = 0;
    while(keep_iterating)
    {
        if(full_closure &&
           iteration++ > static_cast<unsigned>(options_.maximum_bin) + 2)
            throw std::logic_error(
                "Individual timestep neighbor-bin closure failed to converge");

        std::vector<std::uint8_t> snapshot_bins(states_.size());
        std::vector<std::uint8_t> snapshot_sources(states_.size(), no_source);
        for(std::size_t i = 0; i < states_.size(); ++i)
        {
            snapshot_bins[i] = states_[i].time_bin;
            snapshot_sources[i] =
                full_closure ? states_[i].time_bin : propagation_bins[i];
        }

        std::vector<std::uint8_t> requested_bins(states_.size(), no_source);
        for(std::size_t local_i = 0; local_i < tess.GetPointNo(); ++local_i)
        {
            auto const mapped_i = local_to_global.find(local_i);
            if(mapped_i == local_to_global.end() ||
               mapped_i->second >= states_.size())
                continue;
            std::size_t const i = mapped_i->second;

            neighbors.clear();
            tess.GetNeighbors(local_i, neighbors);
            for(std::size_t local_neighbor : neighbors)
            {
                auto const mapped_neighbor =
                    local_to_global.find(local_neighbor);
                if(mapped_neighbor == local_to_global.end() ||
                   mapped_neighbor->second >= states_.size())
                    continue;
                std::size_t const neighbor = mapped_neighbor->second;

                if(snapshot_sources[neighbor] != no_source)
                {
                    unsigned const limited = std::min<unsigned>(
                        options_.maximum_bin,
                        static_cast<unsigned>(snapshot_sources[neighbor]) +
                            options_.maximum_neighbor_bin_difference);
                    std::uint8_t const limited_bin =
                        static_cast<std::uint8_t>(limited);
                    if(snapshot_bins[i] > limited_bin)
                        requested_bins[i] =
                            std::min(requested_bins[i], limited_bin);
                }
                if(snapshot_sources[i] != no_source)
                {
                    unsigned const limited = std::min<unsigned>(
                        options_.maximum_bin,
                        static_cast<unsigned>(snapshot_sources[i]) +
                            options_.maximum_neighbor_bin_difference);
                    std::uint8_t const limited_bin =
                        static_cast<std::uint8_t>(limited);
                    if(snapshot_bins[neighbor] > limited_bin)
                        requested_bins[neighbor] = std::min(
                            requested_bins[neighbor], limited_bin);
                }
            }
        }

        bool changed = false;
        for(std::size_t i = 0; i < states_.size(); ++i)
        {
            std::uint8_t const requested_bin = requested_bins[i];
            if(requested_bin == no_source ||
               states_[i].time_bin <= requested_bin)
                continue;
            std::uint8_t const OldBin = states_[i].time_bin;
            std::uint64_t const OldEnd = states_[i].end_tick;
            states_[i].time_bin = requested_bin;
            states_[i].end_tick = std::min(
                states_[i].end_tick,
                binnedEndTick(states_[i].begin_tick, event_tick,
                              requested_bin));
            NoteScheduleChange(OldBin, OldEnd, states_[i]);
            if(!full_closure)
                states_[i].pending_neighbor_bin = std::min(
                    states_[i].pending_neighbor_bin, requested_bin);
            changed = true;
        }
        keep_iterating = full_closure && changed;
    }
#endif
}

#ifdef RICH_MPI
bool IndividualTimeStepScheduler::ClosureMeshMatches(const Tessellation3D& Tess, std::uint64_t const EventTick) const
{
    std::vector<Vector3D> const& Points = Tess.getMeshPoints();
    Vector3D const* const PointsData = Points.empty() ? nullptr : Points.data();
    return ClosureMeshCache.Valid &&
           ClosureMeshCache.TessPtr == &Tess &&
           ClosureMeshCache.EventTick == EventTick &&
           ClosureMeshCache.StateCount == states_.size() &&
           ClosureMeshCache.TargetCount == Tess.GetPointNo() &&
           ClosureMeshCache.MeshSize == Points.size() &&
           ClosureMeshCache.TotalFaces == Tess.GetTotalFacesNumber() &&
           ClosureMeshCache.LocalToGlobalSize == Tess.GetIndicesInAllPoints().size() &&
           ClosureMeshCache.DuplicatedProcsSize == Tess.GetDuplicatedProcs().size() &&
           ClosureMeshCache.MeshPointsData == PointsData;
}

void IndividualTimeStepScheduler::SyncPeerBytes(CachedClosureMesh const& Mesh,
                                                const std::vector<std::uint8_t>& CanonicalBytes,
                                                std::vector<std::uint8_t>& MeshBytes)
{
    MeshBytes.assign(Mesh.MeshSize, 0);
    for(auto const& Entry : Mesh.LocalMappings)
        MeshBytes[Entry.first] = CanonicalBytes[Entry.second];
    if(Mesh.PeerExchangeSafe)
    {
        std::size_t const PeerCount = Mesh.DuplicatedProcs.size();
        std::vector<std::vector<std::uint8_t> > SendBuf(PeerCount);
        std::vector<std::vector<std::uint8_t> > RecvBuf(PeerCount);
        std::vector<MPI_Request> Reqs;
        Reqs.reserve(2 * PeerCount);
        for(std::size_t p = 0; p < PeerCount; ++p)
        {
            if(Mesh.GhostIndices[p].empty())
                continue;
            RecvBuf[p].resize(Mesh.GhostIndices[p].size());
            Reqs.emplace_back();
            MPI_Irecv(RecvBuf[p].data(), static_cast<int>(RecvBuf[p].size()), MPI_UINT8_T,
                      Mesh.DuplicatedProcs[p], ClosureBinSyncTag, MPI_COMM_WORLD, &Reqs.back());
        }
        for(std::size_t p = 0; p < PeerCount; ++p)
        {
            if(Mesh.DuplicatedCanonical[p].empty())
                continue;
            SendBuf[p].resize(Mesh.DuplicatedCanonical[p].size());
            for(std::size_t j = 0; j < SendBuf[p].size(); ++j)
                SendBuf[p][j] = CanonicalBytes[Mesh.DuplicatedCanonical[p][j]];
            Reqs.emplace_back();
            MPI_Isend(SendBuf[p].data(), static_cast<int>(SendBuf[p].size()), MPI_UINT8_T,
                      Mesh.DuplicatedProcs[p], ClosureBinSyncTag, MPI_COMM_WORLD, &Reqs.back());
        }
        if(!Reqs.empty())
            MPI_Waitall(static_cast<int>(Reqs.size()), Reqs.data(), MPI_STATUSES_IGNORE);
        for(std::size_t p = 0; p < PeerCount; ++p)
            for(std::size_t j = 0; j < RecvBuf[p].size(); ++j)
                MeshBytes[Mesh.GhostIndices[p][j]] = RecvBuf[p][j];
    }
    else
    {
        std::vector<std::vector<std::uint8_t> > const Incoming =
            MPI_exchange_data_indexed(Mesh.DuplicatedProcs, CanonicalBytes, Mesh.DuplicatedCanonical);
        for(std::size_t p = 0; p < Incoming.size(); ++p)
            for(std::size_t j = 0; j < Incoming[p].size(); ++j)
                MeshBytes[Mesh.GhostIndices.at(p).at(j)] = Incoming[p][j];
    }
}

void IndividualTimeStepScheduler::SyncPeerBytePairs(CachedClosureMesh const& Mesh,
                                                    const std::vector<std::uint8_t>& CanonicalBins,
                                                    const std::vector<std::uint8_t>& CanonicalSources,
                                                    std::vector<std::uint8_t>& MeshBins,
                                                    std::vector<std::uint8_t>& MeshSources)
{
    std::uint8_t const NoSource = std::numeric_limits<std::uint8_t>::max();
    MeshBins.assign(Mesh.MeshSize, 0);
    MeshSources.assign(Mesh.MeshSize, NoSource);
    for(auto const& Entry : Mesh.LocalMappings)
    {
        MeshBins[Entry.first] = CanonicalBins[Entry.second];
        MeshSources[Entry.first] = CanonicalSources[Entry.second];
    }
    if(Mesh.PeerExchangeSafe)
    {
        std::size_t const PeerCount = Mesh.DuplicatedProcs.size();
        std::vector<std::vector<std::uint8_t> > SendBuf(PeerCount);
        std::vector<std::vector<std::uint8_t> > RecvBuf(PeerCount);
        std::vector<MPI_Request> Reqs;
        Reqs.reserve(2 * PeerCount);
        for(std::size_t p = 0; p < PeerCount; ++p)
        {
            if(Mesh.GhostIndices[p].empty())
                continue;
            RecvBuf[p].resize(2 * Mesh.GhostIndices[p].size());
            Reqs.emplace_back();
            MPI_Irecv(RecvBuf[p].data(), static_cast<int>(RecvBuf[p].size()), MPI_UINT8_T,
                      Mesh.DuplicatedProcs[p], ClosurePairSyncTag, MPI_COMM_WORLD, &Reqs.back());
        }
        for(std::size_t p = 0; p < PeerCount; ++p)
        {
            if(Mesh.DuplicatedCanonical[p].empty())
                continue;
            std::size_t const Count = Mesh.DuplicatedCanonical[p].size();
            SendBuf[p].resize(2 * Count);
            for(std::size_t j = 0; j < Count; ++j)
            {
                std::size_t const CanonicalIdx = Mesh.DuplicatedCanonical[p][j];
                SendBuf[p][2 * j] = CanonicalBins[CanonicalIdx];
                SendBuf[p][2 * j + 1] = CanonicalSources[CanonicalIdx];
            }
            Reqs.emplace_back();
            MPI_Isend(SendBuf[p].data(), static_cast<int>(SendBuf[p].size()), MPI_UINT8_T,
                      Mesh.DuplicatedProcs[p], ClosurePairSyncTag, MPI_COMM_WORLD, &Reqs.back());
        }
        if(!Reqs.empty())
            MPI_Waitall(static_cast<int>(Reqs.size()), Reqs.data(), MPI_STATUSES_IGNORE);
        for(std::size_t p = 0; p < PeerCount; ++p)
        {
            std::size_t const Count = Mesh.GhostIndices[p].size();
            for(std::size_t j = 0; j < Count; ++j)
            {
                std::size_t const Ghost = Mesh.GhostIndices[p][j];
                MeshBins[Ghost] = RecvBuf[p][2 * j];
                MeshSources[Ghost] = RecvBuf[p][2 * j + 1];
            }
        }
    }
    else
    {
        struct BinPair
        {
            std::uint8_t Bin;
            std::uint8_t Source;
        };
        std::vector<BinPair> CanonicalPairs(CanonicalBins.size());
        for(std::size_t i = 0; i < CanonicalBins.size(); ++i)
        {
            CanonicalPairs[i].Bin = CanonicalBins[i];
            CanonicalPairs[i].Source = CanonicalSources[i];
        }
        std::vector<std::vector<BinPair> > const Incoming =
            MPI_exchange_data_indexed(Mesh.DuplicatedProcs, CanonicalPairs, Mesh.DuplicatedCanonical);
        for(std::size_t p = 0; p < Incoming.size(); ++p)
            for(std::size_t j = 0; j < Incoming[p].size(); ++j)
            {
                std::size_t const Ghost = Mesh.GhostIndices.at(p).at(j);
                MeshBins[Ghost] = Incoming[p][j].Bin;
                MeshSources[Ghost] = Incoming[p][j].Source;
            }
    }
}

bool IndividualTimeStepScheduler::EnsureCachedClosureMesh(const Tessellation3D& Tess, std::uint64_t const EventTick,
                                                          const std::vector<std::uint8_t>& CanonicalBins,
                                                          const std::vector<std::uint8_t>* SourceBins,
                                                          std::vector<std::uint8_t>& MeshBins,
                                                          std::vector<std::uint8_t>* MeshSourceBins,
                                                          bool const AssumeCacheCold)
{
    bool CacheHit = false;
    if(!AssumeCacheCold)
    {
        int Flags[2] = {states_.empty() ? 0 : 1, ClosureMeshMatches(Tess, EventTick) ? 0 : 1};
        MPI_Allreduce(MPI_IN_PLACE, Flags, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(Flags[0] == 0)
            return false;
        CacheHit = Flags[1] == 0;
    }

    if(CacheHit)
    {
        if(SourceBins == nullptr)
            SyncPeerBytes(ClosureMeshCache, CanonicalBins, MeshBins);
        else
            SyncPeerBytePairs(ClosureMeshCache, CanonicalBins, *SourceBins, MeshBins, *MeshSourceBins);
        return true;
    }

    // Build and verify mesh neighbor/ownership/ghost tables once for this event mesh.
    CachedClosureMesh& Mesh = ClosureMeshCache;
    Mesh.Valid = false;
    std::size_t const NoIndex = std::numeric_limits<std::size_t>::max();
    MPI_Comm_rank(MPI_COMM_WORLD, &Mesh.Rank);
    MPI_Comm_size(MPI_COMM_WORLD, &Mesh.RankCount);
    Tessellation3D::AllPointsMap const& LocalToGlobal = Tess.GetIndicesInAllPoints();
    std::vector<Vector3D> const& Points = Tess.getMeshPoints();
    std::size_t const MeshSize = Points.size();
    std::size_t const TargetCount = Tess.GetPointNo();
    std::size_t const StateCount = states_.size();

    Mesh.TessPtr = &Tess;
    Mesh.MeshPointsData = Points.empty() ? nullptr : Points.data();
    Mesh.EventTick = EventTick;
    Mesh.StateCount = StateCount;
    Mesh.TargetCount = TargetCount;
    Mesh.MeshSize = MeshSize;
    Mesh.TotalFaces = Tess.GetTotalFacesNumber();
    Mesh.LocalToGlobalSize = LocalToGlobal.size();

    Mesh.NeighborStart.assign(TargetCount + 1, 0);
    Mesh.NeighborList.clear();
    Mesh.NeighborList.reserve(16 * TargetCount);
    Mesh.Required.assign(MeshSize, 0);
    {
        std::vector<std::size_t> Neighbors;
        for(std::size_t LocalI = 0; LocalI < TargetCount; ++LocalI)
        {
            if(LocalI < MeshSize)
                Mesh.Required[LocalI] = 1;
            Neighbors.clear();
            Tess.GetNeighbors(LocalI, Neighbors);
            for(std::size_t const Neighbor : Neighbors)
                if(Neighbor < MeshSize && !Tess.IsPointOutsideBox(Neighbor))
                {
                    Mesh.Required[Neighbor] = 1;
                    Mesh.NeighborList.push_back(Neighbor);
                }
            Mesh.NeighborStart[LocalI + 1] = Mesh.NeighborList.size();
        }
    }

    Mesh.PointOwner.assign(MeshSize, -1);
    Mesh.MeshCanonical.assign(MeshSize, NoIndex);
    Mesh.LocalMappings.clear();
    Mesh.LocalMappings.reserve(LocalToGlobal.size());
    unsigned LocalMappingIssues = LocalToGlobal.size() < TargetCount ? 1u : 0u;
    for(auto const& Mapping : LocalToGlobal)
    {
        if(Mapping.first < MeshSize)
            Mesh.MeshCanonical[Mapping.first] = Mapping.second;
        if(Mapping.first >= MeshSize || Mapping.second >= StateCount)
        {
            LocalMappingIssues |= 2u;
            continue;
        }
        Mesh.PointOwner[Mapping.first] = Mesh.Rank;
        Mesh.LocalMappings.emplace_back(Mapping.first, Mapping.second);
    }

    Mesh.DuplicatedProcs = Tess.GetDuplicatedProcs();
    Mesh.DuplicatedProcsSize = Mesh.DuplicatedProcs.size();
    Mesh.GhostIndices = Tess.GetGhostIndeces();
    if(Mesh.DuplicatedProcs.size() != Mesh.GhostIndices.size())
        LocalMappingIssues |= 4u;

    Mesh.PeerIndexByRank.assign(static_cast<std::size_t>(Mesh.RankCount), -1);
    unsigned LocalPeerUnsafe = Mesh.DuplicatedProcs.size() == Mesh.GhostIndices.size() ? 0u : 1u;
    for(std::size_t Peer = 0; Peer < Mesh.DuplicatedProcs.size() && Peer < Mesh.GhostIndices.size(); ++Peer)
    {
        int const PeerRank = Mesh.DuplicatedProcs[Peer];
        if(PeerRank < 0 || PeerRank >= Mesh.RankCount)
        {
            LocalMappingIssues |= 8u;
            LocalPeerUnsafe = 1u;
        }
        else if(PeerRank == Mesh.Rank || Mesh.PeerIndexByRank[static_cast<std::size_t>(PeerRank)] >= 0)
        {
            LocalPeerUnsafe = 1u;
        }
        else
        {
            Mesh.PeerIndexByRank[static_cast<std::size_t>(PeerRank)] = static_cast<int>(Peer);
        }
        for(std::size_t const Ghost : Mesh.GhostIndices[Peer])
        {
            if(Ghost >= Mesh.PointOwner.size())
            {
                LocalMappingIssues |= 16u;
                LocalPeerUnsafe = 1u;
                continue;
            }
            Mesh.PointOwner[Ghost] = PeerRank;
        }
    }
    for(std::size_t Point = 0; Point < MeshSize; ++Point)
        if(Mesh.Required[Point] != 0 && Mesh.PointOwner[Point] < 0)
            LocalMappingIssues |= 32u;

    Mesh.TargetCanonical.assign(TargetCount, NoIndex);
    Mesh.InvalidTarget = false;
    for(std::size_t LocalI = 0; LocalI < TargetCount; ++LocalI)
    {
        auto const Mapped = LocalToGlobal.find(LocalI);
        if(Mapped == LocalToGlobal.end() || Mapped->second >= StateCount)
            Mesh.InvalidTarget = true;
        else
            Mesh.TargetCanonical[LocalI] = Mapped->second;
    }

    Mesh.ReverseStart.assign(MeshSize + 1, 0);
    for(std::size_t Target = 0; Target < TargetCount; ++Target)
        if(Mesh.TargetCanonical[Target] != NoIndex)
            for(std::size_t k = Mesh.NeighborStart[Target]; k < Mesh.NeighborStart[Target + 1]; ++k)
                ++Mesh.ReverseStart[Mesh.NeighborList[k] + 1];
    for(std::size_t Point = 0; Point < MeshSize; ++Point)
        Mesh.ReverseStart[Point + 1] += Mesh.ReverseStart[Point];
    Mesh.ReverseList.resize(Mesh.ReverseStart[MeshSize]);
    {
        std::vector<std::size_t> Cursor(Mesh.ReverseStart.begin(), Mesh.ReverseStart.end() - 1);
        for(std::size_t Target = 0; Target < TargetCount; ++Target)
            if(Mesh.TargetCanonical[Target] != NoIndex)
                for(std::size_t k = Mesh.NeighborStart[Target]; k < Mesh.NeighborStart[Target + 1]; ++k)
                    Mesh.ReverseList[Cursor[Mesh.NeighborList[k]]++] = Target;
    }

    if(SourceBins == nullptr)
    {
        std::vector<FastClosureEntry> Canonical(StateCount);
        for(std::size_t i = 0; i < StateCount; ++i)
        {
            Canonical[i].CellId = states_[i].cell_id;
            Canonical[i].Bin = CanonicalBins[i];
        }
        std::vector<FastClosureEntry> const Synced = SyncCanonicalDataToMesh(Tess, LocalToGlobal, Canonical);
        MeshBins.resize(Synced.size());
        Mesh.MeshIds.resize(Synced.size());
        for(std::size_t Point = 0; Point < Synced.size(); ++Point)
        {
            MeshBins[Point] = Synced[Point].Bin;
            Mesh.MeshIds[Point] = Synced[Point].CellId;
        }
    }
    else
    {
        std::vector<FastSinglePassEntry> Canonical(StateCount);
        for(std::size_t i = 0; i < StateCount; ++i)
        {
            Canonical[i].CellId = states_[i].cell_id;
            Canonical[i].Bin = CanonicalBins[i];
            Canonical[i].SourceBin = (*SourceBins)[i];
        }
        std::vector<FastSinglePassEntry> const Synced = SyncCanonicalDataToMesh(Tess, LocalToGlobal, Canonical);
        MeshBins.resize(Synced.size());
        MeshSourceBins->resize(Synced.size());
        Mesh.MeshIds.resize(Synced.size());
        for(std::size_t Point = 0; Point < Synced.size(); ++Point)
        {
            MeshBins[Point] = Synced[Point].Bin;
            (*MeshSourceBins)[Point] = Synced[Point].SourceBin;
            Mesh.MeshIds[Point] = Synced[Point].CellId;
        }
    }

    for(std::size_t Point = 0; Point < MeshSize; ++Point)
        if(Mesh.Required[Point] != 0 && (Point >= MeshBins.size() || MeshBins[Point] == 0))
            LocalMappingIssues |= 64u;

    std::vector<std::vector<std::size_t> > const& DuplicatedAllPoints = Tess.GetDuplicatedAllPointIndices();
    if(DuplicatedAllPoints.size() != Mesh.DuplicatedProcs.size())
        LocalPeerUnsafe = 1u;
    unsigned MappingFlags[2] = {LocalMappingIssues, LocalPeerUnsafe};
    MPI_Allreduce(MPI_IN_PLACE, MappingFlags, 2, MPI_UNSIGNED, MPI_BOR, MPI_COMM_WORLD);
    if(MappingFlags[0] != 0)
        throw std::logic_error(
            "Individual timestep MPI neighbor ownership mapping is inconsistent (issue mask " +
            std::to_string(MappingFlags[0]) + ")");

    Mesh.DuplicatedCanonical.resize(DuplicatedAllPoints.size());
    for(std::size_t Peer = 0; Peer < DuplicatedAllPoints.size(); ++Peer)
    {
        Mesh.DuplicatedCanonical[Peer].clear();
        Mesh.DuplicatedCanonical[Peer].reserve(DuplicatedAllPoints[Peer].size());
        for(std::size_t const AllPoint : DuplicatedAllPoints[Peer])
            Mesh.DuplicatedCanonical[Peer].push_back(Tess.GetInputIndexForAllPoint(AllPoint));
    }
    Mesh.PeerExchangeSafe = MappingFlags[1] == 0;
    Mesh.Valid = true;
    return true;
}

void IndividualTimeStepScheduler::LimitNeighborBinsSinglePassFast(const Tessellation3D& Tess,
                                                                  const std::vector<ComputationalCell3D>& Cells,
                                                                  std::uint64_t const EventTick,
                                                                  const std::vector<std::uint8_t>& PropagationBins,
                                                                  bool const AssumeCacheCold,
                                                                  std::uint8_t* OutMinAppliedBin)
{
    std::uint8_t const NoSource = std::numeric_limits<std::uint8_t>::max();
    std::size_t const NoIndex = std::numeric_limits<std::size_t>::max();
    if(Cells.size() != states_.size() || PropagationBins.size() != states_.size())
        throw std::logic_error("Individual timestep neighbor limiter state size mismatch");
    for(std::uint8_t const SourceBin : PropagationBins)
        if(SourceBin != NoSource && SourceBin > options_.maximum_bin)
            throw std::logic_error("Individual timestep neighbor propagation bin is invalid");

    std::size_t const StateCount = states_.size();
    std::vector<std::uint8_t> CanonicalBins(StateCount);
    for(std::size_t i = 0; i < StateCount; ++i)
        CanonicalBins[i] = static_cast<std::uint8_t>(states_[i].time_bin + 1);

    std::vector<std::uint8_t> MeshBins;
    std::vector<std::uint8_t> MeshSourceBins;
    if(!EnsureCachedClosureMesh(Tess, EventTick, CanonicalBins, &PropagationBins, MeshBins, &MeshSourceBins,
                                AssumeCacheCold))
        return;

    CachedClosureMesh const& Mesh = ClosureMeshCache;
    unsigned const MaximumBin = options_.maximum_bin;
    unsigned const Difference = options_.maximum_neighbor_bin_difference;

    // Only targets that are themselves propagation sources or adjacent to a mesh point carrying a propagation source
    // can emit any request on this single pass.
    std::vector<unsigned char> ActiveMark(Mesh.TargetCount, 0);
    std::vector<std::size_t> ActiveTargets;
    auto const MarkTarget = [&](std::size_t const Target)
    {
        if(ActiveMark[Target] == 0)
        {
            ActiveMark[Target] = 1;
            ActiveTargets.push_back(Target);
        }
    };
    for(std::size_t Point = 0; Point < Mesh.MeshSize; ++Point)
    {
        if(MeshBins[Point] == 0 || MeshSourceBins[Point] == NoSource)
            continue;
        if(Point < Mesh.TargetCount && Mesh.TargetCanonical[Point] != NoIndex)
            MarkTarget(Point);
        for(std::size_t k = Mesh.ReverseStart[Point]; k < Mesh.ReverseStart[Point + 1]; ++k)
            MarkTarget(Mesh.ReverseList[k]);
    }
    std::sort(ActiveTargets.begin(), ActiveTargets.end());

    std::vector<std::uint8_t> RequestedBins(StateCount, NoSource);
    std::vector<std::size_t> Requested;
    auto const Request = [&](std::size_t const Index, std::uint8_t const Bin)
    {
        if(RequestedBins[Index] == NoSource)
            Requested.push_back(Index);
        RequestedBins[Index] = std::min(RequestedBins[Index], Bin);
    };

    bool LocalRequestError = Mesh.InvalidTarget;
    std::size_t const PeerCount = Mesh.DuplicatedProcs.size();
    std::vector<std::vector<NeighborBinRequestPod> > PeerOutgoing;
    std::vector<std::vector<NeighborBinRequest> > FallbackOutgoing;
    if(Mesh.PeerExchangeSafe)
        PeerOutgoing.resize(PeerCount);
    else
        FallbackOutgoing.resize(static_cast<std::size_t>(Mesh.RankCount));

    bool LocalHasOutgoing = false;
    for(std::size_t const Target : ActiveTargets)
    {
        std::size_t const i = Mesh.TargetCanonical[Target];
        std::uint8_t const SourceI = PropagationBins[i];
        unsigned const BinI = states_[i].time_bin;
        std::uint8_t const LimitFromI = SourceI != NoSource ?
            static_cast<std::uint8_t>(std::min<unsigned>(MaximumBin, static_cast<unsigned>(SourceI) + Difference)) :
            NoSource;
        for(std::size_t k = Mesh.NeighborStart[Target]; k < Mesh.NeighborStart[Target + 1]; ++k)
        {
            std::size_t const Neighbor = Mesh.NeighborList[k];
            std::uint8_t const Encoded = MeshBins[Neighbor];
            if(Encoded == 0)
            {
                LocalRequestError = true;
                continue;
            }
            unsigned const BinNeighbor = static_cast<unsigned>(Encoded) - 1;
            std::uint8_t const NeighborSource = MeshSourceBins[Neighbor];
            if(NeighborSource != NoSource)
            {
                std::uint8_t const LimitFromNeighbor = static_cast<std::uint8_t>(
                    std::min<unsigned>(MaximumBin, static_cast<unsigned>(NeighborSource) + Difference));
                if(BinI > LimitFromNeighbor)
                    Request(i, LimitFromNeighbor);
            }
            if(SourceI == NoSource || BinNeighbor <= LimitFromI)
                continue;
            std::size_t const Mapped = Mesh.MeshCanonical[Neighbor];
            if(Mapped != NoIndex)
            {
                if(Mapped >= StateCount)
                {
                    LocalRequestError = true;
                    continue;
                }
                Request(Mapped, LimitFromI);
                continue;
            }
            int const Owner = Mesh.PointOwner[Neighbor];
            if(Owner < 0 || Owner >= Mesh.RankCount)
            {
                LocalRequestError = true;
                continue;
            }
            if(Mesh.PeerExchangeSafe)
            {
                int const PeerIdx = Mesh.PeerIndexByRank[static_cast<std::size_t>(Owner)];
                if(PeerIdx < 0)
                {
                    LocalRequestError = true;
                    continue;
                }
                NeighborBinRequestPod& Sent = PeerOutgoing[static_cast<std::size_t>(PeerIdx)].emplace_back();
                Sent.CellId = Mesh.MeshIds[Neighbor];
                Sent.MaximumBin = LimitFromI;
                LocalHasOutgoing = true;
            }
            else
            {
                NeighborBinRequest& Sent = FallbackOutgoing[static_cast<std::size_t>(Owner)].emplace_back();
                Sent.cell_id = Mesh.MeshIds[Neighbor];
                Sent.maximum_bin = LimitFromI;
                LocalHasOutgoing = true;
            }
        }
    }

    int GlobalHasOutgoing = LocalHasOutgoing ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &GlobalHasOutgoing, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(GlobalHasOutgoing != 0)
    {
        if(Mesh.PeerExchangeSafe)
        {
            if(PeerCount > 0)
            {
                std::vector<int> SendCounts(PeerCount, 0);
                std::vector<int> RecvCounts(PeerCount, 0);
                std::vector<MPI_Request> Reqs(2 * PeerCount);
                std::size_t const MaxPodCount =
                    static_cast<std::size_t>(std::numeric_limits<int>::max()) / sizeof(NeighborBinRequestPod);
                for(std::size_t p = 0; p < PeerCount; ++p)
                {
                    if(PeerOutgoing[p].size() > MaxPodCount)
                        throw std::overflow_error("Neighbor bin request message exceeds MPI int byte limit");
                    SendCounts[p] = static_cast<int>(PeerOutgoing[p].size());
                    MPI_Irecv(&RecvCounts[p], 1, MPI_INT, Mesh.DuplicatedProcs[p], ClosureRequestCountTag,
                              MPI_COMM_WORLD, &Reqs[p]);
                    MPI_Isend(&SendCounts[p], 1, MPI_INT, Mesh.DuplicatedProcs[p], ClosureRequestCountTag,
                              MPI_COMM_WORLD, &Reqs[PeerCount + p]);
                }
                MPI_Waitall(static_cast<int>(2 * PeerCount), Reqs.data(), MPI_STATUSES_IGNORE);
                std::size_t TotalRecv = 0;
                std::vector<std::size_t> RecvOffsets(PeerCount, 0);
                for(std::size_t p = 0; p < PeerCount; ++p)
                {
                    RecvOffsets[p] = TotalRecv;
                    TotalRecv += static_cast<std::size_t>(RecvCounts[p]);
                }
                std::vector<NeighborBinRequestPod> Incoming(TotalRecv);
                Reqs.clear();
                for(std::size_t p = 0; p < PeerCount; ++p)
                {
                    if(RecvCounts[p] <= 0)
                        continue;
                    Reqs.emplace_back();
                    MPI_Irecv(&Incoming[RecvOffsets[p]],
                              RecvCounts[p] * static_cast<int>(sizeof(NeighborBinRequestPod)), MPI_BYTE,
                              Mesh.DuplicatedProcs[p], ClosureRequestDataTag, MPI_COMM_WORLD, &Reqs.back());
                }
                for(std::size_t p = 0; p < PeerCount; ++p)
                {
                    if(SendCounts[p] <= 0)
                        continue;
                    Reqs.emplace_back();
                    MPI_Isend(PeerOutgoing[p].data(),
                              SendCounts[p] * static_cast<int>(sizeof(NeighborBinRequestPod)), MPI_BYTE,
                              Mesh.DuplicatedProcs[p], ClosureRequestDataTag, MPI_COMM_WORLD, &Reqs.back());
                }
                if(!Reqs.empty())
                    MPI_Waitall(static_cast<int>(Reqs.size()), Reqs.data(), MPI_STATUSES_IGNORE);
                for(NeighborBinRequestPod const& Received : Incoming)
                {
                    auto const Found = id_to_index_.find(Received.CellId);
                    if(Found == id_to_index_.end())
                    {
                        LocalRequestError = true;
                        continue;
                    }
                    Request(Found->second, Received.MaximumBin);
                }
            }
        }
        else
        {
            std::vector<std::vector<NeighborBinRequest> > const Incoming =
                MPI_Exchange_all_to_all(FallbackOutgoing, MPI_COMM_WORLD);
            for(auto const& RankRequests : Incoming)
                for(NeighborBinRequest const& Received : RankRequests)
                {
                    auto const Found = id_to_index_.find(Received.cell_id);
                    if(Found == id_to_index_.end())
                    {
                        LocalRequestError = true;
                        continue;
                    }
                    Request(Found->second, Received.maximum_bin);
                }
        }
    }

    std::sort(Requested.begin(), Requested.end());
    int LocalMinAppliedBin = 255;
    for(std::size_t const Index : Requested)
    {
        std::uint8_t const RequestedBin = RequestedBins[Index];
        CellTimeState& State = states_[Index];
        if(RequestedBin == NoSource || State.time_bin <= RequestedBin)
            continue;
        noteLowering(1, State.begin_tick, EventTick, RequestedBin);
        unsigned const OldBin = State.time_bin;
        std::uint64_t const OldEnd = State.end_tick;
        State.time_bin = RequestedBin;
        State.end_tick = std::min(State.end_tick, binnedEndTick(State.begin_tick, EventTick, RequestedBin));
        NoteScheduleChange(static_cast<std::uint8_t>(OldBin), OldEnd, State);
        State.pending_neighbor_bin = std::min(State.pending_neighbor_bin, RequestedBin);
        LocalMinAppliedBin = std::min(LocalMinAppliedBin, static_cast<int>(RequestedBin));
    }

    int Flags[2] = {LocalRequestError ? 1 : 0, 255 - LocalMinAppliedBin};
    MPI_Allreduce(MPI_IN_PLACE, Flags, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if(Flags[0] != 0)
        throw std::logic_error("Individual timestep MPI neighbor-bin request mapping failed");
    if(OutMinAppliedBin != nullptr)
        *OutMinAppliedBin = static_cast<std::uint8_t>(std::min<int>(*OutMinAppliedBin, 255 - Flags[1]));
}

void IndividualTimeStepScheduler::LimitNeighborBinsCommitFast(const Tessellation3D& Tess,
                                                              const std::vector<ComputationalCell3D>& Cells,
                                                              std::uint64_t const EventTick,
                                                              const std::vector<std::uint8_t>& PropagationBins,
                                                              bool const AssumeCacheCold,
                                                              std::uint8_t* OutMinAppliedBin)
{
    std::uint8_t const NoSource = std::numeric_limits<std::uint8_t>::max();
    std::size_t const NoIndex = std::numeric_limits<std::size_t>::max();
    if(Cells.size() != states_.size() || PropagationBins.size() != states_.size())
        throw std::logic_error("Individual timestep neighbor limiter state size mismatch");
    for(std::uint8_t const SourceBin : PropagationBins)
        if(SourceBin != NoSource && SourceBin > options_.maximum_bin)
            throw std::logic_error("Individual timestep neighbor propagation bin is invalid");

    std::size_t const StateCount = states_.size();
    unsigned const MaximumBin = options_.maximum_bin;
    unsigned const Difference = options_.maximum_neighbor_bin_difference;

    std::vector<std::uint8_t> CanonicalBins(StateCount);
    std::vector<std::uint8_t> MeshBins;
    std::vector<std::uint8_t> PreviousMeshBins;
    std::vector<std::uint8_t> TargetBins;
    std::vector<unsigned char> RescanMark;
    std::vector<std::size_t> Rescan;
    std::vector<std::uint8_t> RequestedBins(StateCount, NoSource);
    std::vector<std::size_t> Requested;
    auto const Request = [&](std::size_t const Index, std::uint8_t const Bin)
    {
        if(RequestedBins[Index] == NoSource)
            Requested.push_back(Index);
        RequestedBins[Index] = std::min(RequestedBins[Index], Bin);
    };

    int OverallLocalMinAppliedBin = 255;
    bool KeepIterating = true;
    unsigned Iteration = 0;
    while(KeepIterating)
    {
        if(Iteration++ > MaximumBin + 2)
            throw std::logic_error("Individual timestep MPI neighbor-bin closure failed to converge");
        for(std::size_t i = 0; i < StateCount; ++i)
            CanonicalBins[i] = static_cast<std::uint8_t>(states_[i].time_bin + 1);
        Rescan.clear();
        if(Iteration == 1)
        {
            if(!EnsureCachedClosureMesh(Tess, EventTick, CanonicalBins, nullptr, MeshBins, nullptr,
                                        AssumeCacheCold))
                return;
            CachedClosureMesh const& Mesh = ClosureMeshCache;
            TargetBins.assign(Mesh.TargetCount, 0);
            RescanMark.assign(Mesh.TargetCount, 0);
            Rescan.reserve(Mesh.TargetCount);
            for(std::size_t Target = 0; Target < Mesh.TargetCount; ++Target)
                if(Mesh.TargetCanonical[Target] != NoIndex)
                {
                    TargetBins[Target] = states_[Mesh.TargetCanonical[Target]].time_bin;
                    Rescan.push_back(Target);
                }
        }
        else
        {
            CachedClosureMesh const& Mesh = ClosureMeshCache;
            PreviousMeshBins = MeshBins;
            SyncPeerBytes(Mesh, CanonicalBins, MeshBins);
            std::fill(RescanMark.begin(), RescanMark.end(), static_cast<unsigned char>(0));
            for(std::size_t Point = 0; Point < Mesh.MeshSize; ++Point)
            {
                if(MeshBins[Point] == PreviousMeshBins[Point])
                    continue;
                if(Point < Mesh.TargetCount)
                    RescanMark[Point] = 1;
                for(std::size_t k = Mesh.ReverseStart[Point]; k < Mesh.ReverseStart[Point + 1]; ++k)
                    RescanMark[Mesh.ReverseList[k]] = 1;
            }
            for(std::size_t Target = 0; Target < Mesh.TargetCount; ++Target)
            {
                if(Mesh.TargetCanonical[Target] == NoIndex)
                    continue;
                std::uint8_t const Bin = states_[Mesh.TargetCanonical[Target]].time_bin;
                if(Bin != TargetBins[Target])
                {
                    TargetBins[Target] = Bin;
                    RescanMark[Target] = 1;
                }
                if(RescanMark[Target] != 0)
                    Rescan.push_back(Target);
            }
        }

        CachedClosureMesh const& Mesh = ClosureMeshCache;
        bool LocalRequestError = Mesh.InvalidTarget;
        std::size_t const PeerCount = Mesh.DuplicatedProcs.size();
        std::vector<std::vector<NeighborBinRequestPod> > PeerOutgoing;
        std::vector<std::vector<NeighborBinRequest> > FallbackOutgoing;
        if(Mesh.PeerExchangeSafe)
            PeerOutgoing.resize(PeerCount);
        else
            FallbackOutgoing.resize(static_cast<std::size_t>(Mesh.RankCount));

        bool LocalHasOutgoing = false;
        for(std::size_t const Target : Rescan)
        {
            std::size_t const i = Mesh.TargetCanonical[Target];
            unsigned const BinI = states_[i].time_bin;
            std::uint8_t const LimitFromI =
                static_cast<std::uint8_t>(std::min<unsigned>(MaximumBin, BinI + Difference));
            for(std::size_t k = Mesh.NeighborStart[Target]; k < Mesh.NeighborStart[Target + 1]; ++k)
            {
                std::size_t const Neighbor = Mesh.NeighborList[k];
                std::uint8_t const Encoded = MeshBins[Neighbor];
                if(Encoded == 0)
                {
                    LocalRequestError = true;
                    continue;
                }
                unsigned const BinNeighbor = static_cast<unsigned>(Encoded) - 1;
                std::uint8_t const LimitFromNeighbor =
                    static_cast<std::uint8_t>(std::min<unsigned>(MaximumBin, BinNeighbor + Difference));
                if(BinI > LimitFromNeighbor)
                    Request(i, LimitFromNeighbor);
                if(BinNeighbor <= LimitFromI)
                    continue;
                std::size_t const Mapped = Mesh.MeshCanonical[Neighbor];
                if(Mapped != NoIndex)
                {
                    if(Mapped >= StateCount)
                    {
                        LocalRequestError = true;
                        continue;
                    }
                    Request(Mapped, LimitFromI);
                    continue;
                }
                int const Owner = Mesh.PointOwner[Neighbor];
                if(Owner < 0 || Owner >= Mesh.RankCount)
                {
                    LocalRequestError = true;
                    continue;
                }
                if(Mesh.PeerExchangeSafe)
                {
                    int const PeerIdx = Mesh.PeerIndexByRank[static_cast<std::size_t>(Owner)];
                    if(PeerIdx < 0)
                    {
                        LocalRequestError = true;
                        continue;
                    }
                    NeighborBinRequestPod& Sent = PeerOutgoing[static_cast<std::size_t>(PeerIdx)].emplace_back();
                    Sent.CellId = Mesh.MeshIds[Neighbor];
                    Sent.MaximumBin = LimitFromI;
                    LocalHasOutgoing = true;
                }
                else
                {
                    NeighborBinRequest& Sent = FallbackOutgoing[static_cast<std::size_t>(Owner)].emplace_back();
                    Sent.cell_id = Mesh.MeshIds[Neighbor];
                    Sent.maximum_bin = LimitFromI;
                    LocalHasOutgoing = true;
                }
            }
        }

        int GlobalHasOutgoing = LocalHasOutgoing ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &GlobalHasOutgoing, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(GlobalHasOutgoing != 0)
        {
            if(Mesh.PeerExchangeSafe)
            {
                if(PeerCount > 0)
                {
                    std::vector<int> SendCounts(PeerCount, 0);
                    std::vector<int> RecvCounts(PeerCount, 0);
                    std::vector<MPI_Request> Reqs(2 * PeerCount);
                    std::size_t const MaxPodCount =
                        static_cast<std::size_t>(std::numeric_limits<int>::max()) / sizeof(NeighborBinRequestPod);
                    for(std::size_t p = 0; p < PeerCount; ++p)
                    {
                        if(PeerOutgoing[p].size() > MaxPodCount)
                            throw std::overflow_error("Neighbor bin request message exceeds MPI int byte limit");
                        SendCounts[p] = static_cast<int>(PeerOutgoing[p].size());
                        MPI_Irecv(&RecvCounts[p], 1, MPI_INT, Mesh.DuplicatedProcs[p], ClosureRequestCountTag,
                                  MPI_COMM_WORLD, &Reqs[p]);
                        MPI_Isend(&SendCounts[p], 1, MPI_INT, Mesh.DuplicatedProcs[p], ClosureRequestCountTag,
                                  MPI_COMM_WORLD, &Reqs[PeerCount + p]);
                    }
                    MPI_Waitall(static_cast<int>(2 * PeerCount), Reqs.data(), MPI_STATUSES_IGNORE);
                    std::size_t TotalRecv = 0;
                    std::vector<std::size_t> RecvOffsets(PeerCount, 0);
                    for(std::size_t p = 0; p < PeerCount; ++p)
                    {
                        RecvOffsets[p] = TotalRecv;
                        TotalRecv += static_cast<std::size_t>(RecvCounts[p]);
                    }
                    std::vector<NeighborBinRequestPod> Incoming(TotalRecv);
                    Reqs.clear();
                    for(std::size_t p = 0; p < PeerCount; ++p)
                    {
                        if(RecvCounts[p] <= 0)
                            continue;
                        Reqs.emplace_back();
                        MPI_Irecv(&Incoming[RecvOffsets[p]],
                                  RecvCounts[p] * static_cast<int>(sizeof(NeighborBinRequestPod)), MPI_BYTE,
                                  Mesh.DuplicatedProcs[p], ClosureRequestDataTag, MPI_COMM_WORLD, &Reqs.back());
                    }
                    for(std::size_t p = 0; p < PeerCount; ++p)
                    {
                        if(SendCounts[p] <= 0)
                            continue;
                        Reqs.emplace_back();
                        MPI_Isend(PeerOutgoing[p].data(),
                                  SendCounts[p] * static_cast<int>(sizeof(NeighborBinRequestPod)), MPI_BYTE,
                                  Mesh.DuplicatedProcs[p], ClosureRequestDataTag, MPI_COMM_WORLD, &Reqs.back());
                    }
                    if(!Reqs.empty())
                        MPI_Waitall(static_cast<int>(Reqs.size()), Reqs.data(), MPI_STATUSES_IGNORE);
                    for(NeighborBinRequestPod const& Received : Incoming)
                    {
                        auto const Found = id_to_index_.find(Received.CellId);
                        if(Found == id_to_index_.end())
                        {
                            LocalRequestError = true;
                            continue;
                        }
                        Request(Found->second, Received.MaximumBin);
                    }
                }
            }
            else
            {
                std::vector<std::vector<NeighborBinRequest> > const Incoming =
                    MPI_Exchange_all_to_all(FallbackOutgoing, MPI_COMM_WORLD);
                for(auto const& RankRequests : Incoming)
                    for(NeighborBinRequest const& Received : RankRequests)
                    {
                        auto const Found = id_to_index_.find(Received.cell_id);
                        if(Found == id_to_index_.end())
                        {
                            LocalRequestError = true;
                            continue;
                        }
                        Request(Found->second, Received.maximum_bin);
                    }
            }
        }

        std::sort(Requested.begin(), Requested.end());
        bool LocallyChanged = false;
        for(std::size_t const Index : Requested)
        {
            std::uint8_t const RequestedBin = RequestedBins[Index];
            RequestedBins[Index] = NoSource;
            CellTimeState& State = states_[Index];
            if(RequestedBin == NoSource || State.time_bin <= RequestedBin)
                continue;
            noteLowering(1, State.begin_tick, EventTick, RequestedBin);
            unsigned const OldBin = State.time_bin;
            std::uint64_t const OldEnd = State.end_tick;
            State.time_bin = RequestedBin;
            State.end_tick = std::min(State.end_tick, binnedEndTick(State.begin_tick, EventTick, RequestedBin));
            NoteScheduleChange(static_cast<std::uint8_t>(OldBin), OldEnd, State);
            OverallLocalMinAppliedBin = std::min(OverallLocalMinAppliedBin, static_cast<int>(RequestedBin));
            LocallyChanged = true;
        }
        Requested.clear();

        int Flags[3] = {LocalRequestError ? 1 : 0, LocallyChanged ? 1 : 0, 255 - OverallLocalMinAppliedBin};
        MPI_Allreduce(MPI_IN_PLACE, Flags, 3, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(Flags[0] != 0)
            throw std::logic_error("Individual timestep MPI neighbor-bin request mapping failed");
        KeepIterating = Flags[1] != 0;
        if(!KeepIterating && OutMinAppliedBin != nullptr)
            *OutMinAppliedBin = static_cast<std::uint8_t>(std::min<int>(*OutMinAppliedBin, 255 - Flags[2]));
    }
}
#endif

void IndividualTimeStepScheduler::CommitEventPostWakeFast(const Tessellation3D& Tess,
                                                          const std::vector<ComputationalCell3D>& Cells,
                                                          std::uint64_t const EventTick,
                                                          const std::vector<std::uint8_t>& PropagationBins)
{
    std::uint8_t const NoPendingBin = std::numeric_limits<std::uint8_t>::max();
    unsigned int const LocalMinBin = LocalMinimumOccupiedBin();
    unsigned int const LocalHasProp = std::any_of(
        PropagationBins.begin(), PropagationBins.end(),
        [NoPendingBin](std::uint8_t const Bin) { return Bin != NoPendingBin; }) ? 1u : 0u;
#ifdef RICH_MPI
    unsigned int Fused[3] = {255u - LocalMinBin, LocalHasProp, states_.empty() ? 0u : 1u};
    MPI_Allreduce(MPI_IN_PLACE, Fused, 3, MPI_UNSIGNED, MPI_MAX, MPI_COMM_WORLD);
    minimum_occupied_bin_ = static_cast<std::uint8_t>(255u - Fused[0]);
    bool const HasPropagationSource = Fused[1] != 0;
    bool const AnyRankHasCells = Fused[2] != 0;

    std::uint8_t TrackedMinBin = minimum_occupied_bin_;
    bool BuiltClosureCacheThisCommit = false;
    if(needs_full_neighbor_closure_)
    {
        if(AnyRankHasCells)
        {
            std::vector<std::uint8_t> const NoSources(states_.size(), NoPendingBin);
            LimitNeighborBinsCommitFast(Tess, Cells, EventTick, NoSources, true, &TrackedMinBin);
            BuiltClosureCacheThisCommit = true;
        }
        needs_full_neighbor_closure_ = false;
    }
    if(HasPropagationSource && AnyRankHasCells)
        LimitNeighborBinsSinglePassFast(Tess, Cells, EventTick, PropagationBins,
                                        !BuiltClosureCacheThisCommit, &TrackedMinBin);
    // Match applyBinSpreadCap's refreshMinimumOccupiedBin() right before capping (no-op if spread cap is off).
    if(effectiveMaximumBinSpread() >= 0)
        minimum_occupied_bin_ = std::min(minimum_occupied_bin_, TrackedMinBin);
    applyBinSpreadCap(EventTick, false);
#else
    minimum_occupied_bin_ = static_cast<std::uint8_t>(LocalMinBin);
    if(needs_full_neighbor_closure_)
    {
        std::vector<std::uint8_t> const NoSources(states_.size(), NoPendingBin);
        limitNeighborBins(Tess, Cells, EventTick, NoSources, true);
        needs_full_neighbor_closure_ = false;
    }
    if(LocalHasProp != 0)
        limitNeighborBins(Tess, Cells, EventTick, PropagationBins, false);
    if(effectiveMaximumBinSpread() >= 0)
        minimum_occupied_bin_ = static_cast<std::uint8_t>(LocalMinimumOccupiedBin());
    applyBinSpreadCap(EventTick, false);
#endif
}
