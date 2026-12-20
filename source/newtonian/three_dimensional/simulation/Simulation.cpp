#include "Simulation.hpp"
#include "newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "newtonian/three_dimensional/simulation/RuntimeLog.hpp"
#include "misc/universal_error.hpp"
#include "misc/memory_debug.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <spatial_ds/OctTree/OctTree.hpp>
#ifdef RICH_MPI
#include <MeshDecomposer3D/load_balancing/HilbertLoadBalancer.hpp>
#include <mpi_utils/mpi_alltoall.hpp>
#include <mpi_utils/mpi_exchange.hpp>
#include <spatial_ds/DistributedOctTree/DistributedOctTree.hpp>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace
{
bool SameBits(double const Left, double const Right)
{
    return std::memcmp(&Left, &Right, sizeof(double)) == 0;
}

void requireIndividualTimeStepSupport(PhysicsStep const& physics_step)
{
    if(physics_step.supportsIndividualTimeSteps())
        return;

    std::string message = "Physics step '" + physics_step.getName() +
        "' does not support individual timesteps";
    std::string const reason = physics_step.individualTimeStepUnsupportedReason();
    if(!reason.empty())
        message += ": " + reason;
    throw std::invalid_argument(message);
}

void StampIndividualCellTimeSteps(
    IndividualTimeStepScheduler const* scheduler,
    std::vector<ComputationalCell3D>& cells)
{
    if(scheduler == nullptr || !scheduler->initialized())
        return;
    double const time_quantum = scheduler->timeQuantum();
    if(!(std::isfinite(time_quantum) && time_quantum > 0.0))
        return;
    std::vector<CellTimeState> const& states = scheduler->states();
    std::size_t const count = std::min(cells.size(), states.size());
    for(std::size_t i = 0; i < count; ++i)
        cells[i].dt = std::ldexp(time_quantum, static_cast<int>(states[i].time_bin));
}

struct IndividualSignalTreePoint
{
    using coord_type = double;
    using Raw_type = Vector3D;

    std::array<double, 3> position = {{0, 0, 0}};
    std::size_t source_index =
        std::numeric_limits<std::size_t>::max();

    IndividualSignalTreePoint() = default;

    IndividualSignalTreePoint(
        Vector3D const& position_, std::size_t const source_index_)
        : position{{position_.x, position_.y, position_.z}},
          source_index(source_index_)
    {}

    double& operator[](std::size_t const dimension)
    {return position[dimension];}

    double operator[](std::size_t const dimension) const
    {return position[dimension];}

    bool operator==(IndividualSignalTreePoint const& other) const
    {
        return Vector3D(position[0], position[1], position[2]) ==
            Vector3D(other[0], other[1], other[2]);
    }

    bool operator!=(IndividualSignalTreePoint const& other) const
    {return !(*this == other);}

    friend IndividualSignalTreePoint operator+(
        IndividualSignalTreePoint const& left,
        IndividualSignalTreePoint const& right)
    {
        return IndividualSignalTreePoint(
            Vector3D(left[0] + right[0],
                     left[1] + right[1],
                     left[2] + right[2]),
            std::numeric_limits<std::size_t>::max());
    }

    friend IndividualSignalTreePoint operator/(
        IndividualSignalTreePoint const& point,
        double const divisor)
    {
        return IndividualSignalTreePoint(
            Vector3D(point[0] / divisor,
                     point[1] / divisor,
                     point[2] / divisor),
            std::numeric_limits<std::size_t>::max());
    }

    friend IndividualSignalTreePoint operator-(
        IndividualSignalTreePoint const& left,
        IndividualSignalTreePoint const& right)
    {
        return IndividualSignalTreePoint(
            Vector3D(left[0] - right[0],
                     left[1] - right[1],
                     left[2] - right[2]),
            std::numeric_limits<std::size_t>::max());
    }

    friend IndividualSignalTreePoint operator*(
        IndividualSignalTreePoint const& point,
        double const factor)
    {
        return IndividualSignalTreePoint(
            Vector3D(point[0] * factor,
                     point[1] * factor,
                     point[2] * factor),
            std::numeric_limits<std::size_t>::max());
    }

    friend std::ostream& operator<<(
        std::ostream& output,
        IndividualSignalTreePoint const& point)
    {
        return output << Vector3D(
            point[0], point[1], point[2]);
    }
};

static_assert(std::is_trivially_copyable_v<IndividualSignalTreePoint>,
              "MPI tree points must be trivially copyable");

struct IndividualSignalSource
{
    Vector3D position;
    Vector3D velocity;
    std::size_t cell_id = std::numeric_limits<std::size_t>::max();
    double sound_speed = 0;
};

using IndividualSignalTree = OctTree<IndividualSignalTreePoint>;
using IndividualSignalTreeNode = IndividualSignalTree::OctTreeNode;

struct IndividualSignalNodeSummary
{
    bool has_source = false;
    double maximum_sound_speed = 0;
    std::array<double, 3> minimum_velocity = {{
        std::numeric_limits<double>::max(),
        std::numeric_limits<double>::max(),
        std::numeric_limits<double>::max()}};
    std::array<double, 3> maximum_velocity = {{
        -std::numeric_limits<double>::max(),
        -std::numeric_limits<double>::max(),
        -std::numeric_limits<double>::max()}};
};

IndividualSignalNodeSummary individualSignalLeafSummary(
    IndividualSignalSource const& source)
{
    IndividualSignalNodeSummary result;
    result.has_source = true;
    result.maximum_sound_speed = source.sound_speed;
    result.minimum_velocity = {{
        source.velocity.x, source.velocity.y, source.velocity.z}};
    result.maximum_velocity = result.minimum_velocity;
    return result;
}

void mergeIndividualSignalNodeSummary(
    IndividualSignalNodeSummary& destination,
    IndividualSignalNodeSummary const& source)
{
    if(!source.has_source)
        return;
    destination.has_source = true;
    destination.maximum_sound_speed = std::max(
        destination.maximum_sound_speed, source.maximum_sound_speed);
    for(std::size_t dimension = 0; dimension < 3; ++dimension) {
        destination.minimum_velocity[dimension] = std::min(
            destination.minimum_velocity[dimension],
            source.minimum_velocity[dimension]);
        destination.maximum_velocity[dimension] = std::max(
            destination.maximum_velocity[dimension],
            source.maximum_velocity[dimension]);
    }
}

struct IndividualWakeNodeSummary
{
    IndividualSignalNodeSummary target_bounds;
    double maximum_remaining_sleep = 0;
};

void mergeIndividualWakeNodeSummary(
    IndividualWakeNodeSummary& destination,
    IndividualWakeNodeSummary const& source)
{
    mergeIndividualSignalNodeSummary(
        destination.target_bounds, source.target_bounds);
    destination.maximum_remaining_sleep = std::max(
        destination.maximum_remaining_sleep,
        source.maximum_remaining_sleep);
}

struct IndividualSignalQuery
{
    std::size_t cell_id = std::numeric_limits<std::size_t>::max();
    double position[3] = {0, 0, 0};
    double velocity[3] = {0, 0, 0};
    double sound_speed = 0;
    double current_limit = std::numeric_limits<double>::max();
};

struct IndividualWakeSource
{
    std::size_t cell_id = std::numeric_limits<std::size_t>::max();
    double position[3] = {0, 0, 0};
    double velocity[3] = {0, 0, 0};
    double sound_speed = 0;
};

static_assert(std::is_trivially_copyable_v<IndividualWakeSource>,
              "MPI wake sources must be trivially copyable");

struct IndividualFullSourceSweepReport
{
    bool performed = false;
    std::uint8_t minimum_occupied_bin = 0;
    std::uint64_t elapsed_minimum_steps = 0;
    std::uint64_t global_source_count = 0;
    std::uint64_t global_target_count = 0;
    std::uint64_t mpi_exchange_rounds = 0;
    std::uint64_t mpi_source_records = 0;
    std::uint64_t maximum_exchange_buffer_bytes = 0;
    double seconds_max = 0;
    // This rank's own sweep time (seconds_max is the MPI maximum).
    double seconds_local = 0;
    // This rank's wake-limiter profile at every event, sweep or not (S5):
    // deadline preparation, source states (centroids, EOS), local tree and
    // node summaries plus the distributed tree, local evaluation with the
    // destination routing, the sparse exchange (includes waiting for the
    // slowest rank), and evaluation of the received sources.
    double prepare_seconds = 0;
    double sources_seconds = 0;
    double tree_seconds = 0;
    // Parts of tree_seconds: the local signal tree with its node summaries,
    // and the distributed routing tree when it is rebuilt.
    double tree_local_seconds = 0;
    double tree_distributed_seconds = 0;
    double local_route_seconds = 0;
    double exchange_seconds = 0;
    double remote_seconds = 0;
    std::uint64_t local_signal_sources = 0;
    std::uint64_t local_outgoing_records = 0;
    std::uint64_t local_incoming_records = 0;
    // local_route_seconds split: evaluating this rank's own sources against
    // its local tree, and finding plus filling their destination ranks.
    double local_eval_seconds = 0;
    double route_seconds = 0;
    // Own sources whose query radius reached the domain diagonal.
    std::uint64_t local_saturated_sources = 0;
};


double individualPairSignalTimeStep(
    IndividualSignalQuery const& target,
    IndividualSignalSource const& source,
    double const minimum_wake_time)
{
    if(target.cell_id == source.cell_id)
        return target.current_limit;

    double const dx = target.position[0] - source.position.x;
    double const dy = target.position[1] - source.position.y;
    double const dz = target.position[2] - source.position.z;
    double const distance = std::sqrt(dx * dx + dy * dy + dz * dz);
    if(!std::isfinite(distance))
        throw std::runtime_error(
            "invalid distance in individual tree signal");
    double closing_speed = 0;
    if(distance > 0)
    {
        closing_speed = (
            (source.velocity.x - target.velocity[0]) * dx +
            (source.velocity.y - target.velocity[1]) * dy +
            (source.velocity.z - target.velocity[2]) * dz) /
            distance;
        closing_speed = std::max(0.0, closing_speed);
    }

    double const combined_signal_speed =
        target.sound_speed + source.sound_speed + closing_speed;
    if(!std::isfinite(combined_signal_speed) ||
       combined_signal_speed < 0)
        throw std::runtime_error(
            "invalid hydrodynamic signal speed in individual wake tree");
    if(combined_signal_speed == 0)
        return target.current_limit;

    double const pair_time_step = std::max(
        minimum_wake_time,
        distance / combined_signal_speed);
    if(std::isnan(pair_time_step) || pair_time_step <= 0)
        throw std::runtime_error(
            "invalid pair timestep in individual tree signal");
    if(std::isinf(pair_time_step))
        return target.current_limit;
    return std::min(target.current_limit, pair_time_step);
}

IndividualSignalQuery makeIndividualSignalQuery(
    IndividualSignalSource const& source,
    double const current_limit)
{
    IndividualSignalQuery result;
    result.cell_id = source.cell_id;
    result.position[0] = source.position.x;
    result.position[1] = source.position.y;
    result.position[2] = source.position.z;
    result.velocity[0] = source.velocity.x;
    result.velocity[1] = source.velocity.y;
    result.velocity[2] = source.velocity.z;
    result.sound_speed = source.sound_speed;
    result.current_limit = current_limit;
    return result;
}

IndividualWakeSource makeIndividualWakeSource(
    IndividualSignalSource const& source)
{
    IndividualWakeSource result;
    result.cell_id = source.cell_id;
    result.position[0] = source.position.x;
    result.position[1] = source.position.y;
    result.position[2] = source.position.z;
    result.velocity[0] = source.velocity.x;
    result.velocity[1] = source.velocity.y;
    result.velocity[2] = source.velocity.z;
    result.sound_speed = source.sound_speed;
    return result;
}

IndividualSignalSource individualWakeSourceState(
    IndividualWakeSource const& source)
{
    IndividualSignalSource result;
    result.cell_id = source.cell_id;
    result.position = Vector3D(
        source.position[0], source.position[1], source.position[2]);
    result.velocity = Vector3D(
        source.velocity[0], source.velocity[1], source.velocity[2]);
    result.sound_speed = source.sound_speed;
    return result;
}

#ifdef RICH_MPI
IndividualSignalTreePoint individualWakeSourcePoint(
    IndividualWakeSource const& source)
{
    return IndividualSignalTreePoint(
        Vector3D(source.position[0], source.position[1], source.position[2]),
        0);
}
#endif

double minimumDistanceToIndividualSignalNode(
    Vector3D const& position,
    IndividualSignalTreeNode const& node)
{
    Vector3D const lower = node.boundingBox.getLL();
    Vector3D const upper = node.boundingBox.getUR();
    double distance_squared = 0;
    for(std::size_t dimension = 0; dimension < 3; ++dimension) {
        double separation = 0;
        if(position[dimension] < lower[dimension])
            separation = lower[dimension] - position[dimension];
        else if(position[dimension] > upper[dimension])
            separation = position[dimension] - upper[dimension];
        distance_squared += separation * separation;
    }
    return std::sqrt(distance_squared);
}

double maximumIndividualWakeSignalSpeedInNode(
    IndividualWakeSource const& source,
    IndividualSignalNodeSummary const& target_bounds)
{
    double relative_speed_squared = 0;
    for(std::size_t dimension = 0; dimension < 3; ++dimension)
    {
        double const maximum_difference = std::max(
            std::abs(target_bounds.minimum_velocity[dimension] -
                     source.velocity[dimension]),
            std::abs(target_bounds.maximum_velocity[dimension] -
                     source.velocity[dimension]));
        relative_speed_squared += maximum_difference * maximum_difference;
    }
    double const combined_signal_speed =
        source.sound_speed + target_bounds.maximum_sound_speed +
        std::sqrt(relative_speed_squared);
    if(std::isnan(combined_signal_speed) || combined_signal_speed < 0)
        throw std::runtime_error(
            "invalid node hydrodynamic signal speed");
    return combined_signal_speed;
}

bool individualWakeNodeCanBeReached(
    IndividualWakeSource const& source,
    IndividualSignalTreeNode const& node,
    IndividualWakeNodeSummary const& summary)
{
    if(!summary.target_bounds.has_source ||
       summary.maximum_remaining_sleep <= 0)
        return false;
    Vector3D const source_position(
        source.position[0], source.position[1], source.position[2]);
    double const minimum_center_distance =
        minimumDistanceToIndividualSignalNode(source_position, node);
    double const maximum_signal_speed =
        maximumIndividualWakeSignalSpeedInNode(
            source, summary.target_bounds);
    if(maximum_signal_speed <= 0)
        return false;
    double const minimum_arrival_time =
        minimum_center_distance / maximum_signal_speed;
    return minimum_arrival_time < summary.maximum_remaining_sleep;
}

// Wake node summaries indexed by a wake-local pre-order slot: slot k belongs
// to the k-th non-null node of a pre-order walk over node->children, and SubtreeSlots[k] counts the slots of its
// subtree, so a pruned subtree is skipped whole.  OctTree node IDs are left alone (GravityTree reads them).
struct IndividualWakeSlotSummaries
{
    std::vector<IndividualWakeNodeSummary> Summaries;
    std::vector<std::size_t> SubtreeSlots;
};

// The same merges in the same order as buildIndividualWakeNodeSummaries, so every summary has the same bits.
IndividualWakeNodeSummary BuildIndividualWakeSlotSummaries(IndividualSignalTreeNode const* const Node,
    std::vector<IndividualSignalSource> const& Sources, std::vector<double> const& RemainingSleep,
    IndividualWakeSlotSummaries& Slots)
{
    IndividualWakeNodeSummary Result;
    if(Node == nullptr)
        return Result;
    std::size_t const Slot = Slots.Summaries.size();
    Slots.Summaries.emplace_back();
    Slots.SubtreeSlots.push_back(1);
    if(Node->isLeaf) {
        std::size_t const TargetIndex = Node->value.source_index;
        if(TargetIndex >= Sources.size() || TargetIndex >= RemainingSleep.size())
            throw std::out_of_range("invalid target index in individual wake tree");
        if(RemainingSleep[TargetIndex] > 0) {
            Result.target_bounds = individualSignalLeafSummary(Sources[TargetIndex]);
            Result.maximum_remaining_sleep = RemainingSleep[TargetIndex];
        }
    }
    else
        for(IndividualSignalTreeNode const* const Child : Node->children)
            mergeIndividualWakeNodeSummary(Result, BuildIndividualWakeSlotSummaries(Child, Sources, RemainingSleep,
                                                                                    Slots));
    Slots.Summaries[Slot] = Result;
    Slots.SubtreeSlots[Slot] = Slots.Summaries.size() - Slot;
    return Result;
}

// evaluateIndividualWakeNode with the slot summaries: the same nodes are visited in the same order.
void EvaluateIndividualWakeSlot(IndividualWakeSource const& Source, IndividualSignalSource const& SourceState,
    IndividualSignalTreeNode const* const Node, std::size_t const Slot, IndividualWakeSlotSummaries const& Slots,
    std::vector<IndividualSignalSource> const& Targets, std::vector<double> const& RemainingSleep,
    double const MinimumWakeTime, std::vector<double>& SignalWakeDeadlines)
{
    if(Node == nullptr)
        return;
    if(Slot >= Slots.Summaries.size())
        throw std::logic_error("missing node summary in individual wake tree");
    if(!individualWakeNodeCanBeReached(Source, *Node, Slots.Summaries[Slot]))
        return;

    if(Node->isLeaf)
    {
        std::size_t const TargetIndex = Node->value.source_index;
        if(TargetIndex >= Targets.size() || TargetIndex >= RemainingSleep.size() ||
           TargetIndex >= SignalWakeDeadlines.size())
            throw std::out_of_range("invalid target index in individual wake tree");
        if(RemainingSleep[TargetIndex] <= 0)
            return;
        if(Targets[TargetIndex].cell_id == Source.cell_id)
            return;

        double TargetDeadline = RemainingSleep[TargetIndex];
        if(std::isfinite(SignalWakeDeadlines[TargetIndex]))
            TargetDeadline = std::min(TargetDeadline, SignalWakeDeadlines[TargetIndex]);
        IndividualSignalQuery const Target = makeIndividualSignalQuery(Targets[TargetIndex], TargetDeadline);
        double const ArrivalTime = individualPairSignalTimeStep(Target, SourceState, MinimumWakeTime);
        if(ArrivalTime < TargetDeadline)
            SignalWakeDeadlines[TargetIndex] = std::min(SignalWakeDeadlines[TargetIndex], ArrivalTime);
        return;
    }

    std::size_t ChildSlot = Slot + 1;
    for(IndividualSignalTreeNode const* const Child : Node->children)
    {
        if(Child == nullptr)
            continue;
        EvaluateIndividualWakeSlot(Source, SourceState, Child, ChildSlot, Slots, Targets, RemainingSleep,
                                   MinimumWakeTime, SignalWakeDeadlines);
        ChildSlot += Slots.SubtreeSlots[ChildSlot];
    }
}

void EvaluateIndividualWakeSourceSlots(IndividualWakeSource const& Source, IndividualSignalTree const& Tree,
    IndividualWakeSlotSummaries const& Slots, std::vector<IndividualSignalSource> const& Targets,
    std::vector<double> const& RemainingSleep, double const MinimumWakeTime,
    std::vector<double>& SignalWakeDeadlines)
{
    IndividualSignalSource const SourceState = individualWakeSourceState(Source);
    EvaluateIndividualWakeSlot(Source, SourceState, Tree.getRoot(), 0, Slots, Targets, RemainingSleep,
                               MinimumWakeTime, SignalWakeDeadlines);
}

#ifdef RICH_MPI
double individualWakeQueryRadius(
    IndividualWakeSource const& source,
    double const maximum_remaining_sleep,
    double const maximum_sound_speed,
    double const maximum_velocity,
    double const domain_diagonal)
{
    double const source_velocity = std::sqrt(
        source.velocity[0] * source.velocity[0] +
        source.velocity[1] * source.velocity[1] +
        source.velocity[2] * source.velocity[2]);
    double const upper_signal_speed =
        source.sound_speed + maximum_sound_speed +
        source_velocity + maximum_velocity;
    double radius = maximum_remaining_sleep * upper_signal_speed;
    if(!std::isfinite(radius) || radius > domain_diagonal)
        radius = domain_diagonal;
    return std::max(0.0, radius);
}
#endif

IndividualFullSourceSweepReport limitIndividualTreeWakeTimeSteps(
    IndividualStepContext const& context,
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D> const& cells,
    EquationOfState const& eos,
    std::vector<std::shared_ptr<PhysicsStep>> const& physics,
    std::vector<CellTimeState> const& scheduler_states,
    std::vector<double> const& physical_time_step_limits,
    std::vector<double>& signal_wake_deadlines,
    std::uint64_t const last_full_source_sweep_tick,
    std::uint64_t const full_source_sweep_interval_minimum_steps,
    std::uint8_t const sweep_anchor_bin = 0)
{
    auto const wake_start = std::chrono::steady_clock::now();
    IndividualFullSourceSweepReport report;
    bool hydrodynamic_signal = false;
    std::vector<Vector3D> cell_centroids;
    std::vector<IndividualSignalSource> sources;
    std::vector<double> remaining_sleep;
    std::vector<std::size_t> signal_source_indices;
    signal_source_indices.reserve(context.active_indices.size());
    std::uint64_t local_minimum_occupied_bin =
        std::numeric_limits<std::uint64_t>::max();
    std::uint64_t local_passive_target_count = 0;
    std::string local_failure;

    try
    {
        if(scheduler_states.size() != cells.size() ||
           context.active_mask.size() != cells.size() ||
           physical_time_step_limits.size() < cells.size() ||
           signal_wake_deadlines.size() < cells.size())
            throw std::logic_error(
                "individual wake canonical state size mismatch");
        if(!std::isfinite(context.time_quantum) ||
           context.time_quantum <= 0)
            throw std::runtime_error(
                "invalid time quantum in individual wake tree");
        if(full_source_sweep_interval_minimum_steps == 0 ||
           last_full_source_sweep_tick > context.event_tick ||
           sweep_anchor_bin > 62)
            throw std::logic_error(
                "invalid individual full-source sweep cadence");

        for(std::shared_ptr<PhysicsStep> const& step : physics)
            hydrodynamic_signal = hydrodynamic_signal ||
                step->contributesIndividualHydrodynamicSignal();

        // Only a cell that completed its retained physical bin starts a new
        // tree wake event. A short signal catch-up is not a new source.
        for(std::size_t const source_index : context.active_indices)
        {
            if(source_index >= scheduler_states.size())
                throw std::out_of_range(
                    "individual wake source index is out of range");
            CellTimeState const& source_state =
                scheduler_states[source_index];
            if(source_state.time_bin > 62 ||
               source_state.begin_tick > context.event_tick)
                throw std::logic_error(
                    "invalid individual wake source scheduler state");
            std::uint64_t const completed_ticks =
                context.event_tick - source_state.begin_tick;
            std::uint64_t const physical_ticks =
                std::uint64_t(1) << source_state.time_bin;
            if(source_state.end_tick == context.event_tick &&
               completed_ticks >= physical_ticks)
                signal_source_indices.push_back(source_index);
        }

        remaining_sleep.assign(cells.size(), 0.0);
        for(std::size_t target = 0; target < cells.size(); ++target)
        {
            if(scheduler_states[target].cell_id != cells[target].ID)
                throw std::logic_error(
                    "individual wake scheduler state order mismatch");
            if(scheduler_states[target].time_bin > 62)
                throw std::logic_error(
                    "invalid occupied bin in individual wake tree");
            local_minimum_occupied_bin = std::min(
                local_minimum_occupied_bin,
                static_cast<std::uint64_t>(
                    scheduler_states[target].time_bin));
            if(context.isActive(target))
                continue;
            ++local_passive_target_count;
            if(scheduler_states[target].end_tick <= context.event_tick)
                throw std::logic_error(
                    "inactive individual cell has no future wake tick");
            double deadline = context.time_quantum *
                static_cast<double>(
                    scheduler_states[target].end_tick -
                    context.event_tick);
            double const proposed_limit =
                physical_time_step_limits[target];
            if(!(std::isinf(proposed_limit) && proposed_limit > 0))
            {
                if(!std::isfinite(proposed_limit) ||
                   proposed_limit <= 0)
                    throw std::runtime_error(
                        "invalid inactive timestep limit in wake tree");
                deadline = std::min(deadline, proposed_limit);
            }
            if(!std::isfinite(deadline) || deadline <= 0)
                throw std::runtime_error(
                    "invalid inactive deadline in wake tree");
            remaining_sleep[target] = deadline;
        }
    }
    catch(std::exception const& error)
    {
        local_failure = error.what();
    }
    catch(...)
    {
        local_failure =
            "unknown failure preparing individual wake deadlines";
    }

#ifdef RICH_MPI
    int wake_local_valid = local_failure.empty() ? 1 : 0;
    int wake_collective_valid = wake_local_valid;
    MPI_Allreduce(MPI_IN_PLACE, &wake_collective_valid, 1, MPI_INT,
                  MPI_MIN, MPI_COMM_WORLD);
    if(wake_collective_valid == 0)
    {
        if(local_failure.empty())
            local_failure =
                "individual wake deadlines failed on another MPI rank";
        throw std::runtime_error(local_failure);
    }
#else
    if(!local_failure.empty())
        throw std::runtime_error(local_failure);
#endif

#ifdef RICH_MPI
    int local_mode = hydrodynamic_signal ? 1 : 0;
    int minimum_mode = local_mode;
    int maximum_mode = local_mode;
    MPI_Allreduce(MPI_IN_PLACE, &minimum_mode, 1, MPI_INT,
                  MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &maximum_mode, 1, MPI_INT,
                  MPI_MAX, MPI_COMM_WORLD);
    if(minimum_mode != maximum_mode)
        throw std::runtime_error(
            "individual hydro wake mode differs across MPI ranks");
#endif
    report.local_signal_sources =
        static_cast<std::uint64_t>(signal_source_indices.size());
    auto wake_phase_start = std::chrono::steady_clock::now();
    report.prepare_seconds = std::chrono::duration<double>(
        wake_phase_start - wake_start).count();
    if(!hydrodynamic_signal)
        return report;

    // Cadence uses the committed bins entering this event, floored at
    // sweep_anchor_bin when anchored so a few transient sub-anchor cells
    // cannot double elapsed_minimum_steps and fire a premature full sweep.
    std::uint64_t minimum_occupied_bin = local_minimum_occupied_bin;
#ifdef RICH_MPI
    std::uint64_t const anchor_bin_u64 =
        static_cast<std::uint64_t>(sweep_anchor_bin);
    std::uint64_t cadence_state[7] = {
        local_minimum_occupied_bin,
        last_full_source_sweep_tick,
        std::numeric_limits<std::uint64_t>::max() -
            last_full_source_sweep_tick,
        full_source_sweep_interval_minimum_steps,
        std::numeric_limits<std::uint64_t>::max() -
            full_source_sweep_interval_minimum_steps,
        anchor_bin_u64,
        std::numeric_limits<std::uint64_t>::max() - anchor_bin_u64};
    MPI_Allreduce(MPI_IN_PLACE, cadence_state, 7, MPI_UINT64_T,
                  MPI_MIN, MPI_COMM_WORLD);
    minimum_occupied_bin = cadence_state[0];
    std::uint64_t const maximum_last_sweep_tick =
        std::numeric_limits<std::uint64_t>::max() - cadence_state[2];
    std::uint64_t const maximum_interval =
        std::numeric_limits<std::uint64_t>::max() - cadence_state[4];
    std::uint64_t const maximum_anchor_bin =
        std::numeric_limits<std::uint64_t>::max() - cadence_state[6];
    if(cadence_state[1] != maximum_last_sweep_tick ||
       cadence_state[3] != maximum_interval ||
       cadence_state[5] != maximum_anchor_bin)
        throw std::runtime_error(
            "individual full-source sweep cadence differs across MPI ranks");
#endif
    if(minimum_occupied_bin > 62)
        throw std::logic_error(
            "individual full-source sweep found no occupied time bin");

    std::uint64_t const cadence_floor = std::min<std::uint64_t>(
        static_cast<std::uint64_t>(sweep_anchor_bin),
        minimum_occupied_bin + 1);
    std::uint64_t const cadence_bin = std::max(
        minimum_occupied_bin, cadence_floor);
    std::uint64_t const elapsed_ticks =
        context.event_tick - last_full_source_sweep_tick;
    std::uint64_t const minimum_bin_ticks =
        std::uint64_t(1) << cadence_bin;
    std::uint64_t const elapsed_minimum_steps =
        elapsed_ticks / minimum_bin_ticks;
    bool const full_source_sweep =
        elapsed_minimum_steps >=
            full_source_sweep_interval_minimum_steps;

    unsigned long long source_and_target_counts[2] = {
        static_cast<unsigned long long>(full_source_sweep ?
            cells.size() : signal_source_indices.size()),
        static_cast<unsigned long long>(local_passive_target_count)};
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, source_and_target_counts, 2,
                  MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
    if(source_and_target_counts[0] == 0)
    {
        report.prepare_seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wake_phase_start).count();
        return report;
    }

    if(full_source_sweep)
    {
        report.performed = true;
        report.minimum_occupied_bin =
            static_cast<std::uint8_t>(cadence_bin);
        report.elapsed_minimum_steps = elapsed_minimum_steps;
        report.global_source_count = source_and_target_counts[0];
        report.global_target_count = source_and_target_counts[1];
    }

    double maximum_remaining_sleep = 0;
    for(double const deadline : remaining_sleep)
        maximum_remaining_sleep =
            std::max(maximum_remaining_sleep, deadline);
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &maximum_remaining_sleep, 1, MPI_DOUBLE,
                  MPI_MAX, MPI_COMM_WORLD);
#endif
    if(maximum_remaining_sleep <= 0)
    {
        report.prepare_seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wake_phase_start).count();
        if(report.performed)
        {
            report.seconds_max = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - wake_start).count();
            report.seconds_local = report.seconds_max;
#ifdef RICH_MPI
            MPI_Allreduce(MPI_IN_PLACE, &report.seconds_max, 1,
                          MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
        }
        return report;
    }

    report.prepare_seconds += std::chrono::duration<double>(
        std::chrono::steady_clock::now() - wake_phase_start).count();
    wake_phase_start = std::chrono::steady_clock::now();
    local_failure.clear();
    try
    {
        for(std::shared_ptr<PhysicsStep> const& step : physics)
        {
            std::vector<Vector3D> step_centroids;
            if(step->getIndividualCellCentroids(step_centroids))
            {
                if(step_centroids.size() != cells.size())
                    throw std::logic_error(
                        "individual cell centroid count mismatch");
                if(cell_centroids.empty())
                    cell_centroids = std::move(step_centroids);
                else if(cell_centroids != step_centroids)
                    throw std::logic_error(
                        "individual cell centroid providers disagree");
            }
        }

        if(hydrodynamic_signal)
        {
            if(cell_centroids.empty())
            {
                if(tess.GetPointNo() != cells.size())
                    throw std::logic_error(
                        "individual cell centroids unavailable on partial mesh");
                cell_centroids.resize(cells.size());
                for(std::size_t cell = 0; cell < cells.size(); ++cell)
                    cell_centroids[cell] = tess.GetCellCM(cell);
            }

            sources.resize(cells.size());
            for(std::size_t cell_index = 0;
                cell_index < cells.size(); ++cell_index)
            {
                ComputationalCell3D const& cell = cells[cell_index];
                IndividualSignalSource& source = sources[cell_index];
                source.position = cell_centroids[cell_index];
                source.velocity = cell.velocity;
                source.cell_id = cell.ID;

                if(!std::isfinite(source.position.x) ||
                   !std::isfinite(source.position.y) ||
                   !std::isfinite(source.position.z) ||
                   !std::isfinite(source.velocity.x) ||
                   !std::isfinite(source.velocity.y) ||
                   !std::isfinite(source.velocity.z) ||
                   !std::isfinite(cell.density) || cell.density <= 0)
                    throw std::runtime_error(
                        "invalid cell state in individual signal tree");

                source.sound_speed = eos.dp2c(
                    cell.density, cell.pressure, cell.tracers,
                    ComputationalCell3D::tracerNames);
                if(!std::isfinite(source.sound_speed) ||
                   source.sound_speed < 0)
                    throw std::runtime_error(
                        "invalid sound speed in individual signal tree");
            }
        }
    }
    catch(std::exception const& error)
    {
        local_failure = error.what();
    }
    catch(...)
    {
        local_failure =
            "unknown failure preparing individual signal tree";
    }

#ifdef RICH_MPI
    int local_valid = local_failure.empty() ? 1 : 0;
    int collective_valid = local_valid;
    MPI_Allreduce(MPI_IN_PLACE, &collective_valid, 1, MPI_INT,
                  MPI_MIN, MPI_COMM_WORLD);
    if(collective_valid == 0)
    {
        if(local_failure.empty())
            local_failure =
                "individual signal tree failed on another MPI rank";
        throw std::runtime_error(local_failure);
    }

#else
    if(!local_failure.empty())
        throw std::runtime_error(local_failure);
#endif

    report.sources_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - wake_phase_start).count();
    wake_phase_start = std::chrono::steady_clock::now();
    double lower[3] = {
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity()};
    double upper[3] = {
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity(),
        -std::numeric_limits<double>::infinity()};
#ifdef RICH_MPI
    double maximum_sound_speed = 0;
    double maximum_velocity = 0;
#endif
    for(IndividualSignalSource const& source : sources)
    {
        for(std::size_t dimension = 0; dimension < 3; ++dimension)
        {
            lower[dimension] =
                std::min(lower[dimension], source.position[dimension]);
            upper[dimension] =
                std::max(upper[dimension], source.position[dimension]);
        }
#ifdef RICH_MPI
        maximum_sound_speed =
            std::max(maximum_sound_speed, source.sound_speed);
        maximum_velocity = std::max(maximum_velocity, std::sqrt(
            source.velocity.x * source.velocity.x +
            source.velocity.y * source.velocity.y +
            source.velocity.z * source.velocity.z));
#endif
    }
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, lower, 3, MPI_DOUBLE,
                  MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, upper, 3, MPI_DOUBLE,
                  MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &maximum_sound_speed, 1, MPI_DOUBLE,
                  MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &maximum_velocity, 1, MPI_DOUBLE,
                  MPI_MAX, MPI_COMM_WORLD);
#endif

    double diagonal_squared = 0;
    for(std::size_t dimension = 0; dimension < 3; ++dimension)
    {
        double const magnitude = std::max(
            1.0, std::max(std::abs(lower[dimension]),
                          std::abs(upper[dimension])));
        double const padding =
            64 * std::numeric_limits<double>::epsilon() * magnitude;
        lower[dimension] -= padding;
        upper[dimension] += padding;
        double const extent = upper[dimension] - lower[dimension];
        diagonal_squared += extent * extent;
    }
    double const domain_diagonal = std::sqrt(diagonal_squared);
    if(!std::isfinite(domain_diagonal) || domain_diagonal <= 0)
        throw std::runtime_error(
            "invalid domain extent in individual signal tree");

    // The trees' root box is padded by a fraction of the extent, so the
    // sources' extreme positions stay inside an older root for a while and
    // the routing tree below can be reused (a root recomputed tight every
    // event would move under the extreme sources every event).  Queries and
    // the domain diagonal above use the current extent, so the padding only
    // changes the index, not the results.
    for(std::size_t dimension = 0; dimension < 3; ++dimension)
    {
        double const pad = 0.02 * (upper[dimension] - lower[dimension]);
        lower[dimension] -= pad;
        upper[dimension] += pad;
    }
    Vector3D const lower_point(lower[0], lower[1], lower[2]);
    Vector3D const upper_point(upper[0], upper[1], upper[2]);
    IndividualSignalTree local_tree(
        IndividualSignalTreePoint(lower_point, 0),
        IndividualSignalTreePoint(upper_point, 0));
    for(std::size_t source_index = 0;
        source_index < sources.size(); ++source_index)
        local_tree.insert(IndividualSignalTreePoint(
            sources[source_index].position, source_index));
    IndividualWakeSlotSummaries LocalWakeSlots;
    // A hint only: an octree over N points usually has fewer than 2N nodes.
    LocalWakeSlots.Summaries.reserve(2 * sources.size() + 1);
    LocalWakeSlots.SubtreeSlots.reserve(2 * sources.size() + 1);
    BuildIndividualWakeSlotSummaries(local_tree.getRoot(), sources, remaining_sleep, LocalWakeSlots);
    auto EvaluateWithSlots = [&](IndividualWakeSource const& WakeSource)
    {
        EvaluateIndividualWakeSourceSlots(WakeSource, local_tree, LocalWakeSlots, sources, remaining_sleep,
            context.time_quantum, signal_wake_deadlines);
    };
    report.tree_local_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - wake_phase_start).count();

#ifdef RICH_MPI
    int rank_count = 1;
    int local_rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &rank_count);
    MPI_Comm_rank(MPI_COMM_WORLD, &local_rank);
    auto const distributed_start = std::chrono::steady_clock::now();
    DistributedOctTree<IndividualSignalTreePoint> distributed_tree(
        &local_tree, false, MPI_COMM_WORLD);
    report.tree_distributed_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - distributed_start).count();
    std::uint64_t const local_source_count = full_source_sweep ?
        static_cast<std::uint64_t>(sources.size()) :
        static_cast<std::uint64_t>(signal_source_indices.size());
    std::uint64_t maximum_local_source_count = local_source_count;
    MPI_Allreduce(MPI_IN_PLACE, &maximum_local_source_count, 1,
                  MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);

    // Bound both the worst-case outgoing replication and the worst-case
    // incoming payload to roughly this many bytes per rank and round.  The
    // source count is divided by rank count because a domain-wide query can
    // send every source to every rank.
    constexpr std::uint64_t exchange_payload_budget =
        std::uint64_t(16) * 1024 * 1024;
    std::uint64_t const payload_per_source_across_ranks =
        std::max<std::uint64_t>(1,
            static_cast<std::uint64_t>(rank_count) *
            sizeof(IndividualWakeSource));
    std::uint64_t const sources_per_round =
        std::max<std::uint64_t>(
            1, exchange_payload_budget /
                payload_per_source_across_ranks);
    std::uint64_t const exchange_rounds =
        (maximum_local_source_count + sources_per_round - 1) /
            sources_per_round;
    std::uint64_t local_exchanged_source_records = 0;
    std::uint64_t local_peak_exchange_records = 0;
    report.tree_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - wake_phase_start).count();

    for(std::uint64_t round = 0; round < exchange_rounds; ++round)
    {
        auto round_phase_start = std::chrono::steady_clock::now();
        std::uint64_t const first_source = round * sources_per_round;
        std::uint64_t const last_source = std::min(
            local_source_count, first_source + sources_per_round);
        std::vector<std::vector<IndividualWakeSource>>
            outgoing_wake_sources(static_cast<std::size_t>(rank_count));
        std::uint64_t outgoing_record_count = 0;
        for(std::uint64_t ordinal = first_source;
            ordinal < last_source; ++ordinal)
        {
            std::size_t const source_index = full_source_sweep ?
                static_cast<std::size_t>(ordinal) :
                signal_source_indices.at(
                    static_cast<std::size_t>(ordinal));
            IndividualWakeSource const wake_source =
                makeIndividualWakeSource(sources[source_index]);
            auto const eval_start = std::chrono::steady_clock::now();
            EvaluateWithSlots(wake_source);
            auto const route_start = std::chrono::steady_clock::now();
            report.local_eval_seconds +=
                std::chrono::duration<double>(route_start - eval_start).count();
            double const query_radius = individualWakeQueryRadius(
                wake_source, maximum_remaining_sleep,
                maximum_sound_speed, maximum_velocity, domain_diagonal);
            if(!(query_radius < domain_diagonal))
                ++report.local_saturated_sources;
            for(int const destination :
                distributed_tree.getIntersectingRanks(
                    individualWakeSourcePoint(wake_source),
                    query_radius))
                if(destination != local_rank)
                {
                    outgoing_wake_sources.at(
                        static_cast<std::size_t>(destination)).
                        push_back(wake_source);
                    ++outgoing_record_count;
                }
            report.route_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - route_start).count();
        }

        report.local_route_seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - round_phase_start).count();
        round_phase_start = std::chrono::steady_clock::now();
        std::vector<std::vector<IndividualWakeSource>> const
            incoming_wake_sources = MPI_Exchange_all_to_all_sparse(
                outgoing_wake_sources, MPI_COMM_WORLD);
        report.exchange_seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - round_phase_start).count();
        round_phase_start = std::chrono::steady_clock::now();
        std::uint64_t incoming_record_count = 0;
        for(std::vector<IndividualWakeSource> const& rank_sources :
            incoming_wake_sources)
        {
            incoming_record_count += rank_sources.size();
            for(IndividualWakeSource const& wake_source : rank_sources)
                EvaluateWithSlots(wake_source);
        }
        report.remote_seconds += std::chrono::duration<double>(
            std::chrono::steady_clock::now() - round_phase_start).count();
        report.local_outgoing_records += outgoing_record_count;
        report.local_incoming_records += incoming_record_count;
        local_exchanged_source_records += outgoing_record_count;
        local_peak_exchange_records = std::max(
            local_peak_exchange_records,
            outgoing_record_count + incoming_record_count);
    }

    if(report.performed)
    {
        report.mpi_exchange_rounds = exchange_rounds;
        report.mpi_source_records = local_exchanged_source_records;
        MPI_Allreduce(MPI_IN_PLACE, &report.mpi_source_records, 1,
                      MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
        std::uint64_t maximum_exchange_records =
            local_peak_exchange_records;
        MPI_Allreduce(MPI_IN_PLACE, &maximum_exchange_records, 1,
                      MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
        report.maximum_exchange_buffer_bytes =
            maximum_exchange_records * sizeof(IndividualWakeSource);
    }
#else
    if(full_source_sweep)
        for(IndividualSignalSource const& source : sources)
            EvaluateWithSlots(makeIndividualWakeSource(source));
    else
        for(std::size_t const source_index : signal_source_indices)
            EvaluateWithSlots(makeIndividualWakeSource(sources[source_index]));
#endif

    if(report.performed)
    {
        report.seconds_max = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wake_start).count();
        report.seconds_local = report.seconds_max;
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &report.seconds_max, 1,
                      MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
    }
    return report;
}

constexpr std::uint32_t WakeBvhLeafCapacity = 32;
constexpr std::uint32_t WakeBvhMaxSpatialDepth = 48;
constexpr std::uint64_t WakeBvhRebuildInterval = 32;

struct WakeSourceBox
{
    double MinPos[3] = {0.0, 0.0, 0.0};
    double MaxPos[3] = {0.0, 0.0, 0.0};
    double MinVel[3] = {0.0, 0.0, 0.0};
    double MaxVel[3] = {0.0, 0.0, 0.0};
    double MaxSoundSpeed = 0.0;
};

WakeSourceBox MakeWakeSourceBox(IndividualWakeSource const* const Sources, std::size_t const Count)
{
    WakeSourceBox Box;
    if(Count == 0)
        return Box;
    for(std::size_t d = 0; d < 3; ++d)
    {
        Box.MinPos[d] = Box.MaxPos[d] = Sources[0].position[d];
        Box.MinVel[d] = Box.MaxVel[d] = Sources[0].velocity[d];
    }
    Box.MaxSoundSpeed = Sources[0].sound_speed;
    for(std::size_t i = 1; i < Count; ++i)
    {
        IndividualWakeSource const& Src = Sources[i];
        for(std::size_t d = 0; d < 3; ++d)
        {
            Box.MinPos[d] = std::min(Box.MinPos[d], Src.position[d]);
            Box.MaxPos[d] = std::max(Box.MaxPos[d], Src.position[d]);
            Box.MinVel[d] = std::min(Box.MinVel[d], Src.velocity[d]);
            Box.MaxVel[d] = std::max(Box.MaxVel[d], Src.velocity[d]);
        }
        Box.MaxSoundSpeed = std::max(Box.MaxSoundSpeed, Src.sound_speed);
    }
    return Box;
}

// Cell-wise coupled target reach bounds (file-local; 0 B persistent header growth):
//   MaxSelfReach   >= max_i [ sleep_i * (c_i + |v_i|) ]
//   MaxCsReach     >= max_i [ sleep_i * c_i ]
//   NegVelReach[d] >= max_i [ max(0, -sleep_i * v_{i,d}) ]  (approaching from -d)
//   PosVelReach[d] >= max_i [ max(0, +sleep_i * v_{i,d}) ]  (approaching from +d)
// Eliminates cross-multiplication of a long-sleep cold cell's sleep with a short-sleep
// hot/fast outlier cell's speed, AND preserves directional closing sign for supersonic
// ballistic outflows without ever underestimating any exact pair arrival time.
struct WakeNodeReachDouble
{
    double MaxSelfReach = 0.0;
    double MaxCsReach = 0.0;
    double NegVelReach[3] = {0.0, 0.0, 0.0};
    double PosVelReach[3] = {0.0, 0.0, 0.0};
};

double SafeMulWakeReach(double const Sleep, double const Speed)
{
    if(!(Sleep > 0.0) || !(Speed > 0.0))
        return 0.0;
    if(!std::isfinite(Sleep) || !std::isfinite(Speed))
        return std::numeric_limits<double>::infinity();
    double const Limit = std::numeric_limits<double>::max() / std::max(Speed, 1.0);
    return Sleep >= Limit ? std::numeric_limits<double>::infinity() : (Sleep * Speed);
}

WakeNodeReachDouble ComputeTargetWakeReach(IndividualSignalSource const& Target, double const Sleep)
{
    WakeNodeReachDouble Out;
    if(!(Sleep > 0.0))
        return Out;
    constexpr double Guard = 1e140;
    double const Vel[3] = {Target.velocity.x, Target.velocity.y, Target.velocity.z};
    double const Cs = Target.sound_speed;
    if(!std::isfinite(Sleep) || !std::isfinite(Cs) || Cs < 0.0 || Cs > Guard ||
       !std::isfinite(Vel[0]) || !std::isfinite(Vel[1]) || !std::isfinite(Vel[2]) ||
       std::abs(Vel[0]) > Guard || std::abs(Vel[1]) > Guard || std::abs(Vel[2]) > Guard)
    {
        double const Inf = std::numeric_limits<double>::infinity();
        Out.MaxSelfReach = Inf;
        Out.MaxCsReach = Inf;
        for(std::size_t d = 0; d < 3; ++d)
        {
            Out.NegVelReach[d] = Inf;
            Out.PosVelReach[d] = Inf;
        }
        return Out;
    }
    double const VNorm = std::sqrt(Vel[0] * Vel[0] + Vel[1] * Vel[1] + Vel[2] * Vel[2]);
    Out.MaxSelfReach = SafeMulWakeReach(Sleep, Cs + VNorm);
    Out.MaxCsReach = SafeMulWakeReach(Sleep, Cs);
    for(std::size_t d = 0; d < 3; ++d)
    {
        Out.NegVelReach[d] = Vel[d] < 0.0 ? SafeMulWakeReach(Sleep, -Vel[d]) : 0.0;
        Out.PosVelReach[d] = Vel[d] > 0.0 ? SafeMulWakeReach(Sleep, Vel[d]) : 0.0;
    }
    return Out;
}

void MergeWakeNodeReach(WakeNodeReachDouble& Dst, WakeNodeReachDouble const& Src)
{
    Dst.MaxSelfReach = std::max(Dst.MaxSelfReach, Src.MaxSelfReach);
    Dst.MaxCsReach = std::max(Dst.MaxCsReach, Src.MaxCsReach);
    for(std::size_t d = 0; d < 3; ++d)
    {
        Dst.NegVelReach[d] = std::max(Dst.NegVelReach[d], Src.NegVelReach[d]);
        Dst.PosVelReach[d] = std::max(Dst.PosVelReach[d], Src.PosVelReach[d]);
    }
}

#ifdef RICH_MPI
constexpr std::size_t WakeRouteMaxSubBoxes = 32;
constexpr std::uint32_t WakeRemoteBvhLeafCapacity = 16;

struct WakeRouteBox
{
    float MinPos[3] = {0.0f, 0.0f, 0.0f};
    float MaxPos[3] = {0.0f, 0.0f, 0.0f};
    float MinVel[3] = {0.0f, 0.0f, 0.0f};
    float MaxVel[3] = {0.0f, 0.0f, 0.0f};
    float MaxSoundSpeed = 0.0f;
    float MaxRemainingSleep = 0.0f;
    float MaxSelfReach = 0.0f;
    float MaxCsReach = 0.0f;
    float NegVelReach[3] = {0.0f, 0.0f, 0.0f};
    float PosVelReach[3] = {0.0f, 0.0f, 0.0f};
};

WakeNodeReachDouble WakeRouteBoxToReachDouble(WakeRouteBox const& Box)
{
    WakeNodeReachDouble Out;
    Out.MaxSelfReach = static_cast<double>(Box.MaxSelfReach);
    Out.MaxCsReach = static_cast<double>(Box.MaxCsReach);
    for(std::size_t d = 0; d < 3; ++d)
    {
        Out.NegVelReach[d] = static_cast<double>(Box.NegVelReach[d]);
        Out.PosVelReach[d] = static_cast<double>(Box.PosVelReach[d]);
    }
    return Out;
}

struct WakeRankRouteSummary
{
    WakeRouteBox Root;
    WakeRouteBox SubBoxes[WakeRouteMaxSubBoxes];
    std::uint64_t SubBoxCount = 0;
    std::uint64_t LocalSourceCount = 0;
    std::uint64_t Valid = 1;
};
static_assert(std::is_trivially_copyable<WakeRouteBox>::value, "WakeRouteBox must be trivially copyable");
static_assert(std::is_trivially_copyable<WakeRankRouteSummary>::value,
              "WakeRankRouteSummary must be trivially copyable");
static_assert(sizeof(double) == sizeof(std::uint64_t), "IEEE754 64-bit double required");

std::uint64_t NonNegativeFiniteDoubleToOrderedU64(double const Value)
{
    double const Normalized = Value > 0.0 ? Value : 0.0;
    std::uint64_t Bits = 0;
    std::memcpy(&Bits, &Normalized, sizeof(double));
    return Bits;
}

double OrderedU64ToNonNegativeDouble(std::uint64_t const Bits)
{
    double Value = 0.0;
    std::memcpy(&Value, &Bits, sizeof(double));
    return Value;
}

// FPE-safe and FTZ/DAZ-proof conservative outward double -> float conversions
// (no FE_OVERFLOW on extreme values and no subnormal floats that FTZ/DAZ could flush).
float RoundDownToFloat(double const Value)
{
    constexpr double FloatLimit = 0.5 * static_cast<double>(std::numeric_limits<float>::max());
    constexpr double FloatMinNormal = static_cast<double>(std::numeric_limits<float>::min());
    if(!std::isfinite(Value) || Value < -FloatLimit)
        return -std::numeric_limits<float>::infinity();
    if(Value > FloatLimit)
        return std::numeric_limits<float>::max();
    if(Value == 0.0 || (Value > 0.0 && Value < FloatMinNormal))
        return 0.0f;
    if(Value < 0.0 && Value > -FloatMinNormal)
        return -std::numeric_limits<float>::min();
    float Result = static_cast<float>(Value);
    if(static_cast<double>(Result) > Value)
        Result = std::nextafter(Result, -std::numeric_limits<float>::infinity());
    return Result;
}

float RoundUpToFloat(double const Value)
{
    constexpr double FloatLimit = 0.5 * static_cast<double>(std::numeric_limits<float>::max());
    constexpr double FloatMinNormal = static_cast<double>(std::numeric_limits<float>::min());
    if(!std::isfinite(Value) || Value > FloatLimit)
        return std::numeric_limits<float>::infinity();
    if(Value < -FloatLimit)
        return -std::numeric_limits<float>::max();
    if(Value == 0.0 || (Value < 0.0 && Value > -FloatMinNormal))
        return 0.0f;
    if(Value > 0.0 && Value < FloatMinNormal)
        return std::numeric_limits<float>::min();
    float Result = static_cast<float>(Value);
    if(static_cast<double>(Result) < Value)
        Result = std::nextafter(Result, std::numeric_limits<float>::infinity());
    return Result;
}

WakeRouteBox MakeWakeRouteBox(Simulation::IndividualWakeFastCache::BvhNode const& Node,
                              WakeNodeReachDouble const& NodeReach,
                              bool const PadForCache = false)
{
    WakeRouteBox Box;
    if(Node.HasPassive == 0)
    {
        for(std::size_t d = 0; d < 3; ++d)
        {
            Box.MinPos[d] = std::numeric_limits<float>::infinity();
            Box.MaxPos[d] = -std::numeric_limits<float>::infinity();
            Box.MinVel[d] = 0.0f;
            Box.MaxVel[d] = 0.0f;
            Box.NegVelReach[d] = 0.0f;
            Box.PosVelReach[d] = 0.0f;
        }
        Box.MaxSoundSpeed = 0.0f;
        Box.MaxRemainingSleep = 0.0f;
        Box.MaxSelfReach = 0.0f;
        Box.MaxCsReach = 0.0f;
        return Box;
    }
    constexpr double PadGuard = 1e100;
    double MaxSpan = 0.0;
    if(PadForCache)
    {
        for(std::size_t d = 0; d < 3; ++d)
        {
            double const Span = Node.MaxPos[d] - Node.MinPos[d];
            if(std::isfinite(Span) && Span > MaxSpan)
                MaxSpan = Span;
        }
    }
    for(std::size_t d = 0; d < 3; ++d)
    {
        double LoP = Node.MinPos[d];
        double HiP = Node.MaxPos[d];
        double LoV = Node.MinVel[d];
        double HiV = Node.MaxVel[d];
        if(PadForCache && std::isfinite(LoP) && std::isfinite(HiP) &&
           std::isfinite(LoV) && std::isfinite(HiV))
        {
            double const Span = std::max(0.0, HiP - LoP);
            double const VelSpan = std::max(0.0, HiV - LoV);
            double const MaxAbsV = std::max(std::abs(LoV), std::abs(HiV));
            double DriftPad = 0.0;
            if(MaxAbsV < PadGuard && std::isfinite(Node.MaxRemainingSleep) &&
               Node.MaxRemainingSleep > 0.0 && Node.MaxRemainingSleep < PadGuard)
            {
                double const Cap = Span < PadGuard && MaxSpan < PadGuard ?
                    (0.03 * Span + 1e-6 * MaxSpan) : 0.0;
                double const HalfDrift = 0.5 * MaxAbsV * Node.MaxRemainingSleep;
                DriftPad = std::min(Cap, HalfDrift);
            }
            double const PosPad = Span < PadGuard ? (0.003 * Span + DriftPad) : 0.0;
            if(PosPad > 0.0 && std::abs(LoP) < PadGuard && std::abs(HiP) < PadGuard)
            {
                LoP -= PosPad;
                HiP += PosPad;
            }
            double const VelPad = (VelSpan < PadGuard && MaxAbsV < PadGuard) ?
                (0.04 * VelSpan + 0.015 * MaxAbsV) : 0.0;
            if(VelPad > 0.0 && std::abs(LoV) < PadGuard && std::abs(HiV) < PadGuard)
            {
                LoV -= VelPad;
                HiV += VelPad;
            }
        }
        Box.MinPos[d] = RoundDownToFloat(LoP);
        Box.MaxPos[d] = RoundUpToFloat(HiP);
        Box.MinVel[d] = RoundDownToFloat(LoV);
        Box.MaxVel[d] = RoundUpToFloat(HiV);
    }
    auto PadUp = [PadForCache](double Value) -> float
    {
        if(!(Value > 0.0))
            return 0.0f;
        if(PadForCache && std::isfinite(Value) && Value < PadGuard)
            Value *= 1.04;
        return RoundUpToFloat(Value);
    };
    Box.MaxSoundSpeed = PadUp(Node.MaxSoundSpeed);
    Box.MaxRemainingSleep = Node.MaxRemainingSleep > 0.0 ?
        RoundUpToFloat(Node.MaxRemainingSleep) : 0.0f;
    Box.MaxSelfReach = PadUp(NodeReach.MaxSelfReach);
    Box.MaxCsReach = PadUp(NodeReach.MaxCsReach);
    for(std::size_t d = 0; d < 3; ++d)
    {
        Box.NegVelReach[d] = PadUp(NodeReach.NegVelReach[d]);
        Box.PosVelReach[d] = PadUp(NodeReach.PosVelReach[d]);
    }
    return Box;
}

bool WakeNodeEnclosedByBox(Simulation::IndividualWakeFastCache::BvhNode const& Node,
                           WakeNodeReachDouble const& NodeReach,
                           WakeRouteBox const& Cached)
{
    if(!(Cached.MinPos[0] <= Cached.MaxPos[0]))
        return false;
    if(!std::isfinite(Node.MaxSoundSpeed) ||
       static_cast<double>(Cached.MaxSoundSpeed) < Node.MaxSoundSpeed)
        return false;
    if(!std::isfinite(NodeReach.MaxSelfReach) ||
       static_cast<double>(Cached.MaxSelfReach) < NodeReach.MaxSelfReach ||
       !std::isfinite(NodeReach.MaxCsReach) ||
       static_cast<double>(Cached.MaxCsReach) < NodeReach.MaxCsReach)
        return false;
    for(std::size_t d = 0; d < 3; ++d)
    {
        if(!std::isfinite(Node.MinPos[d]) || !std::isfinite(Node.MaxPos[d]) ||
           !std::isfinite(Node.MinVel[d]) || !std::isfinite(Node.MaxVel[d]) ||
           !std::isfinite(NodeReach.NegVelReach[d]) || !std::isfinite(NodeReach.PosVelReach[d]))
            return false;
        if(static_cast<double>(Cached.MinPos[d]) > Node.MinPos[d] ||
           static_cast<double>(Cached.MaxPos[d]) < Node.MaxPos[d] ||
           static_cast<double>(Cached.MinVel[d]) > Node.MinVel[d] ||
           static_cast<double>(Cached.MaxVel[d]) < Node.MaxVel[d] ||
           static_cast<double>(Cached.NegVelReach[d]) < NodeReach.NegVelReach[d] ||
           static_cast<double>(Cached.PosVelReach[d]) < NodeReach.PosVelReach[d])
            return false;
    }
    return true;
}

bool WakeBoxTightEnough(Simulation::IndividualWakeFastCache::BvhNode const& Node,
                        WakeNodeReachDouble const& NodeReach,
                        WakeRouteBox const& Cached,
                        double const RootSpan)
{
    if(!WakeNodeEnclosedByBox(Node, NodeReach, Cached))
        return false;
    // Detect stale over-inflated cached boxes when fast inner bins (e.g. b31/b32)
    // become active and drop out of the passive set, leaving only slower outer
    // shells (b33/b34) passive.
    constexpr double Guard = 1e100;
    double const CachedCs = static_cast<double>(Cached.MaxSoundSpeed);
    if(std::isfinite(CachedCs) && std::isfinite(Node.MaxSoundSpeed) &&
       Node.MaxSoundSpeed < Guard && CachedCs > 1.25 * Node.MaxSoundSpeed &&
       CachedCs > 1e-12)
        return false;
    double const CachedSelfReach = static_cast<double>(Cached.MaxSelfReach);
    if(std::isfinite(CachedSelfReach) && std::isfinite(NodeReach.MaxSelfReach) &&
       NodeReach.MaxSelfReach < Guard && CachedSelfReach > 1.35 * NodeReach.MaxSelfReach &&
       CachedSelfReach > 1e-12)
        return false;
    double const SpanFloor = (std::isfinite(RootSpan) && RootSpan > 0.0 && RootSpan < Guard) ?
        (0.02 * RootSpan) : 0.0;
    for(std::size_t d = 0; d < 3; ++d)
    {
        double const NodeSpan = std::max(0.0, Node.MaxPos[d] - Node.MinPos[d]);
        double const CachedSpan = std::max(0.0,
            static_cast<double>(Cached.MaxPos[d]) - static_cast<double>(Cached.MinPos[d]));
        if(NodeSpan < Guard && CachedSpan < Guard &&
           CachedSpan > 1.35 * NodeSpan + SpanFloor)
            return false;
        double const NodeVelSpan = std::max(0.0, Node.MaxVel[d] - Node.MinVel[d]);
        double const CachedVelSpan = std::max(0.0,
            static_cast<double>(Cached.MaxVel[d]) - static_cast<double>(Cached.MinVel[d]));
        double const MaxAbsNodeV = std::max(std::abs(Node.MinVel[d]), std::abs(Node.MaxVel[d]));
        if(NodeVelSpan < Guard && CachedVelSpan < Guard && MaxAbsNodeV < Guard &&
           CachedVelSpan > 1.35 * NodeVelSpan + 0.15 * MaxAbsNodeV + 1e-12)
            return false;
    }
    return true;
}

struct WakeSleepDelta
{
    float SubBoxMaxRemainingSleep[WakeRouteMaxSubBoxes] = {};
    float RootMaxRemainingSleep = 0.0f;
    std::uint32_t Flags = 0; // bit0=Valid, bit1=NeedOwnSummaryRefresh, bit2=HasPassive, bit3=NeedAllSummaries
    std::uint64_t LocalSourceCount = 0;
};
static_assert(std::is_trivially_copyable<WakeSleepDelta>::value,
              "WakeSleepDelta must be trivially copyable");
static_assert(sizeof(WakeSleepDelta) == 144,
              "WakeSleepDelta must remain compact (144 B)");
#endif

// Conservative directional reachability test for both local BVH nodes and per-rank multi-box routing summaries.
// Combines three mathematically exact upper bounds (taking min(Reach1, Reach2a, Reach2b)):
//   Reach1  = BoxSleep * (c_s + BoxCs + W_close(v_s, BoxVel))             [tight for co-moving supersonic flows]
//   Reach2a = BoxSleep * (c_s + V_{s,close}) + max_i [sleep_i*(c_i+|v_i|)] [kills short-sleep hot-outlier inflation]
//   Reach2b = BoxSleep * c_s + max_i(sleep_i*c_i) + ||BoxSleep*S^+ + T^+|| [directional coupled bound for outflows]
// Each bound carries a (1 + 64*eps) safety margin so FP rounding can never drop a reachable target or rank,
// guaranteeing 100% bit-identical signal_wake_deadlines while staying FPE-safe under FE_INVALID|DIVBYZERO|OVERFLOW.
template<typename BoxT>
bool WakeBoundsCanBeReached(IndividualWakeSource const& Source, BoxT const& Box,
                            WakeNodeReachDouble const& BoxReach)
{
    double const BoxSleep = static_cast<double>(Box.MaxRemainingSleep);
    if(!(BoxSleep > 0.0))
        return false;
    double const BoxCs = static_cast<double>(Box.MaxSoundSpeed);
    if(!std::isfinite(BoxSleep) || !std::isfinite(BoxCs))
        return true;

    constexpr double OverflowGuard = 1e140;
    constexpr double ConservativeFactor = 1.0 + 64.0 * std::numeric_limits<double>::epsilon();
    double const SafeSleep = BoxSleep <= 0.5 * std::numeric_limits<double>::max() ?
        (BoxSleep * ConservativeFactor) : std::numeric_limits<double>::infinity();

    double DistanceSquared = 0.0;
    double ClosingSpeedSquared = 0.0;
    double SrcClosingSpeedSquared = 0.0;
    double DirVelReachSquared = 0.0;
    bool CanUseSelfReach = std::isfinite(BoxReach.MaxSelfReach) && BoxReach.MaxSelfReach >= 0.0 &&
        std::isfinite(Source.sound_speed) && Source.sound_speed >= 0.0 && std::isfinite(SafeSleep);
    bool CanUseDirReach = std::isfinite(BoxReach.MaxCsReach) && BoxReach.MaxCsReach >= 0.0 &&
        std::isfinite(Source.sound_speed) && Source.sound_speed >= 0.0 && std::isfinite(SafeSleep);

    for(std::size_t Dimension = 0; Dimension < 3; ++Dimension)
    {
        double const MinP = static_cast<double>(Box.MinPos[Dimension]);
        double const MaxP = static_cast<double>(Box.MaxPos[Dimension]);
        double const MinV = static_cast<double>(Box.MinVel[Dimension]);
        double const MaxV = static_cast<double>(Box.MaxVel[Dimension]);
        if(!std::isfinite(MinP) || !std::isfinite(MaxP) ||
           !std::isfinite(MinV) || !std::isfinite(MaxV))
            return true;

        double const SrcP = Source.position[Dimension];
        double const SrcV = Source.velocity[Dimension];
        double Separation = 0.0;
        double WPlus = 0.0;
        double SrcWPlus = 0.0;
        double TargetWReach = 0.0;
        if(SrcP < MinP)
        {
            Separation = MinP - SrcP;
            double const WMax = SrcV - MinV;
            if(WMax > 0.0)
                WPlus = WMax;
            if(SrcV > 0.0)
                SrcWPlus = SrcV;
            TargetWReach = BoxReach.NegVelReach[Dimension];
        }
        else if(SrcP > MaxP)
        {
            Separation = SrcP - MaxP;
            double const WNeg = MaxV - SrcV;
            if(WNeg > 0.0)
                WPlus = WNeg;
            if(SrcV < 0.0)
                SrcWPlus = -SrcV;
            TargetWReach = BoxReach.PosVelReach[Dimension];
        }
        else
        {
            WPlus = std::max(std::abs(SrcV - MinV), std::abs(SrcV - MaxV));
            SrcWPlus = std::abs(SrcV);
            TargetWReach = std::max(BoxReach.NegVelReach[Dimension], BoxReach.PosVelReach[Dimension]);
        }

        if(Separation > OverflowGuard || WPlus > OverflowGuard)
            return true;
        DistanceSquared += Separation * Separation;
        ClosingSpeedSquared += WPlus * WPlus;

        if(!std::isfinite(SrcWPlus) || SrcWPlus > OverflowGuard)
        {
            CanUseSelfReach = false;
            CanUseDirReach = false;
        }
        else
        {
            SrcClosingSpeedSquared += SrcWPlus * SrcWPlus;
            if(CanUseDirReach)
            {
                if(!std::isfinite(TargetWReach) || TargetWReach < 0.0 || TargetWReach > OverflowGuard)
                {
                    CanUseDirReach = false;
                }
                else
                {
                    double const SrcAxisReach = SafeMulWakeReach(SafeSleep, SrcWPlus);
                    double const SafeTargetAxisReach = TargetWReach * ConservativeFactor;
                    if(!std::isfinite(SrcAxisReach) || SrcAxisReach > OverflowGuard ||
                       SafeTargetAxisReach > OverflowGuard)
                    {
                        CanUseDirReach = false;
                    }
                    else
                    {
                        double const AxisTotal = SrcAxisReach + SafeTargetAxisReach;
                        if(AxisTotal > OverflowGuard)
                            CanUseDirReach = false;
                        else
                            DirVelReachSquared += AxisTotal * AxisTotal;
                    }
                }
            }
        }
    }

    if(DistanceSquared <= 0.0)
        return true;

    double const ClosingSpeed = ClosingSpeedSquared > 0.0 ? std::sqrt(ClosingSpeedSquared) : 0.0;
    double const MaxSignalSpeed = Source.sound_speed + BoxCs + ClosingSpeed;
    if(std::isnan(MaxSignalSpeed) || MaxSignalSpeed < 0.0)
        throw std::runtime_error("invalid node hydrodynamic signal speed");
    if(MaxSignalSpeed <= 0.0)
        return false;
    if(!std::isfinite(MaxSignalSpeed))
        return true;

    double Reach1 = std::numeric_limits<double>::infinity();
    if(std::isfinite(SafeSleep))
        Reach1 = SafeMulWakeReach(SafeSleep, MaxSignalSpeed);

    double Reach2a = std::numeric_limits<double>::infinity();
    if(CanUseSelfReach)
    {
        double const SrcClosingSpeed = SrcClosingSpeedSquared > 0.0 ? std::sqrt(SrcClosingSpeedSquared) : 0.0;
        double const SrcSignalSpeed = Source.sound_speed + SrcClosingSpeed;
        if(std::isfinite(SrcSignalSpeed) && SrcSignalSpeed >= 0.0)
        {
            double const SrcTerm = SafeMulWakeReach(SafeSleep, SrcSignalSpeed);
            double const SafeSelfReach = BoxReach.MaxSelfReach <= 0.5 * std::numeric_limits<double>::max() ?
                (BoxReach.MaxSelfReach * ConservativeFactor) : std::numeric_limits<double>::infinity();
            if(SrcTerm <= 0.25 * std::numeric_limits<double>::max() &&
               SafeSelfReach <= 0.25 * std::numeric_limits<double>::max())
                Reach2a = SrcTerm + SafeSelfReach;
        }
    }

    double Reach2b = std::numeric_limits<double>::infinity();
    if(CanUseDirReach)
    {
        double const DirVelReach = DirVelReachSquared > 0.0 ? std::sqrt(DirVelReachSquared) : 0.0;
        double const SrcCsReach = SafeMulWakeReach(SafeSleep, Source.sound_speed);
        double const SafeCsReach = BoxReach.MaxCsReach <= 0.5 * std::numeric_limits<double>::max() ?
            (BoxReach.MaxCsReach * ConservativeFactor) : std::numeric_limits<double>::infinity();
        if(DirVelReach <= 0.25 * std::numeric_limits<double>::max() &&
           SrcCsReach <= 0.25 * std::numeric_limits<double>::max() &&
           SafeCsReach <= 0.25 * std::numeric_limits<double>::max())
            Reach2b = SrcCsReach + SafeCsReach + DirVelReach;
    }

    double const MaxReach = std::min(Reach1, std::min(Reach2a, Reach2b));
    if(!std::isfinite(MaxReach))
        return true;
    if(MaxReach <= OverflowGuard)
        return DistanceSquared < MaxReach * MaxReach;
    double const MinDistance = std::sqrt(DistanceSquared);
    return MinDistance < MaxReach;
}

// Conservative box-vs-box directional reachability test for leaf-batched routing and evaluation.
template<typename BoxT>
bool WakeBoxCanReachBox(WakeSourceBox const& SrcBox, BoxT const& DstBox,
                        WakeNodeReachDouble const& DstReach)
{
    double const BoxSleep = static_cast<double>(DstBox.MaxRemainingSleep);
    if(!(BoxSleep > 0.0))
        return false;
    double const BoxCs = static_cast<double>(DstBox.MaxSoundSpeed);
    if(!std::isfinite(BoxSleep) || !std::isfinite(BoxCs) || !std::isfinite(SrcBox.MaxSoundSpeed))
        return true;

    constexpr double OverflowGuard = 1e140;
    constexpr double ConservativeFactor = 1.0 + 64.0 * std::numeric_limits<double>::epsilon();
    double const SafeSleep = BoxSleep <= 0.5 * std::numeric_limits<double>::max() ?
        (BoxSleep * ConservativeFactor) : std::numeric_limits<double>::infinity();

    double DistanceSquared = 0.0;
    double ClosingSpeedSquared = 0.0;
    double SrcClosingSpeedSquared = 0.0;
    double DirVelReachSquared = 0.0;
    bool CanUseSelfReach = std::isfinite(DstReach.MaxSelfReach) && DstReach.MaxSelfReach >= 0.0 &&
        SrcBox.MaxSoundSpeed >= 0.0 && std::isfinite(SafeSleep);
    bool CanUseDirReach = std::isfinite(DstReach.MaxCsReach) && DstReach.MaxCsReach >= 0.0 &&
        SrcBox.MaxSoundSpeed >= 0.0 && std::isfinite(SafeSleep);

    for(std::size_t Dimension = 0; Dimension < 3; ++Dimension)
    {
        double const DstMinP = static_cast<double>(DstBox.MinPos[Dimension]);
        double const DstMaxP = static_cast<double>(DstBox.MaxPos[Dimension]);
        double const DstMinV = static_cast<double>(DstBox.MinVel[Dimension]);
        double const DstMaxV = static_cast<double>(DstBox.MaxVel[Dimension]);
        if(!std::isfinite(DstMinP) || !std::isfinite(DstMaxP) ||
           !std::isfinite(DstMinV) || !std::isfinite(DstMaxV))
            return true;

        double Separation = 0.0;
        double WPlus = 0.0;
        double SrcWPlus = 0.0;
        double TargetWReach = 0.0;
        if(SrcBox.MaxPos[Dimension] < DstMinP)
        {
            Separation = DstMinP - SrcBox.MaxPos[Dimension];
            double const WMax = SrcBox.MaxVel[Dimension] - DstMinV;
            if(WMax > 0.0)
                WPlus = WMax;
            if(SrcBox.MaxVel[Dimension] > 0.0)
                SrcWPlus = SrcBox.MaxVel[Dimension];
            TargetWReach = DstReach.NegVelReach[Dimension];
        }
        else if(SrcBox.MinPos[Dimension] > DstMaxP)
        {
            Separation = SrcBox.MinPos[Dimension] - DstMaxP;
            double const WNeg = DstMaxV - SrcBox.MinVel[Dimension];
            if(WNeg > 0.0)
                WPlus = WNeg;
            if(SrcBox.MinVel[Dimension] < 0.0)
                SrcWPlus = -SrcBox.MinVel[Dimension];
            TargetWReach = DstReach.PosVelReach[Dimension];
        }
        else
        {
            WPlus = std::max(std::abs(SrcBox.MaxVel[Dimension] - DstMinV),
                             std::abs(DstMaxV - SrcBox.MinVel[Dimension]));
            SrcWPlus = std::max(std::abs(SrcBox.MinVel[Dimension]), std::abs(SrcBox.MaxVel[Dimension]));
            TargetWReach = std::max(DstReach.NegVelReach[Dimension], DstReach.PosVelReach[Dimension]);
        }

        if(Separation > OverflowGuard || WPlus > OverflowGuard)
            return true;
        DistanceSquared += Separation * Separation;
        ClosingSpeedSquared += WPlus * WPlus;

        if(!std::isfinite(SrcWPlus) || SrcWPlus > OverflowGuard)
        {
            CanUseSelfReach = false;
            CanUseDirReach = false;
        }
        else
        {
            SrcClosingSpeedSquared += SrcWPlus * SrcWPlus;
            if(CanUseDirReach)
            {
                if(!std::isfinite(TargetWReach) || TargetWReach < 0.0 || TargetWReach > OverflowGuard)
                {
                    CanUseDirReach = false;
                }
                else
                {
                    double const SrcAxisReach = SafeMulWakeReach(SafeSleep, SrcWPlus);
                    double const SafeTargetAxisReach = TargetWReach * ConservativeFactor;
                    if(!std::isfinite(SrcAxisReach) || SrcAxisReach > OverflowGuard ||
                       SafeTargetAxisReach > OverflowGuard)
                    {
                        CanUseDirReach = false;
                    }
                    else
                    {
                        double const AxisTotal = SrcAxisReach + SafeTargetAxisReach;
                        if(AxisTotal > OverflowGuard)
                            CanUseDirReach = false;
                        else
                            DirVelReachSquared += AxisTotal * AxisTotal;
                    }
                }
            }
        }
    }

    if(DistanceSquared <= 0.0)
        return true;

    double const ClosingSpeed = ClosingSpeedSquared > 0.0 ? std::sqrt(ClosingSpeedSquared) : 0.0;
    double const MaxSignalSpeed = SrcBox.MaxSoundSpeed + BoxCs + ClosingSpeed;
    if(std::isnan(MaxSignalSpeed) || MaxSignalSpeed < 0.0)
        throw std::runtime_error("invalid node hydrodynamic signal speed");
    if(MaxSignalSpeed <= 0.0)
        return false;
    if(!std::isfinite(MaxSignalSpeed))
        return true;

    double Reach1 = std::numeric_limits<double>::infinity();
    if(std::isfinite(SafeSleep))
        Reach1 = SafeMulWakeReach(SafeSleep, MaxSignalSpeed);

    double Reach2a = std::numeric_limits<double>::infinity();
    if(CanUseSelfReach)
    {
        double const SrcClosingSpeed = SrcClosingSpeedSquared > 0.0 ? std::sqrt(SrcClosingSpeedSquared) : 0.0;
        double const SrcSignalSpeed = SrcBox.MaxSoundSpeed + SrcClosingSpeed;
        if(std::isfinite(SrcSignalSpeed) && SrcSignalSpeed >= 0.0)
        {
            double const SrcTerm = SafeMulWakeReach(SafeSleep, SrcSignalSpeed);
            double const SafeSelfReach = DstReach.MaxSelfReach <= 0.5 * std::numeric_limits<double>::max() ?
                (DstReach.MaxSelfReach * ConservativeFactor) : std::numeric_limits<double>::infinity();
            if(SrcTerm <= 0.25 * std::numeric_limits<double>::max() &&
               SafeSelfReach <= 0.25 * std::numeric_limits<double>::max())
                Reach2a = SrcTerm + SafeSelfReach;
        }
    }

    double Reach2b = std::numeric_limits<double>::infinity();
    if(CanUseDirReach)
    {
        double const DirVelReach = DirVelReachSquared > 0.0 ? std::sqrt(DirVelReachSquared) : 0.0;
        double const SrcCsReach = SafeMulWakeReach(SafeSleep, SrcBox.MaxSoundSpeed);
        double const SafeCsReach = DstReach.MaxCsReach <= 0.5 * std::numeric_limits<double>::max() ?
            (DstReach.MaxCsReach * ConservativeFactor) : std::numeric_limits<double>::infinity();
        if(DirVelReach <= 0.25 * std::numeric_limits<double>::max() &&
           SrcCsReach <= 0.25 * std::numeric_limits<double>::max() &&
           SafeCsReach <= 0.25 * std::numeric_limits<double>::max())
            Reach2b = SrcCsReach + SafeCsReach + DirVelReach;
    }

    double const MaxReach = std::min(Reach1, std::min(Reach2a, Reach2b));
    if(!std::isfinite(MaxReach))
        return true;
    if(MaxReach <= OverflowGuard)
        return DistanceSquared < MaxReach * MaxReach;
    double const MinDistance = std::sqrt(DistanceSquared);
    return MinDistance < MaxReach;
}

std::uint32_t BuildWakeBvhRecursive(std::uint32_t const Start, std::uint32_t const End,
                                    std::vector<IndividualSignalSource> const& Sources,
                                    Simulation::IndividualWakeFastCache& Cache,
                                    std::uint32_t const Depth)
{
    std::uint32_t const NodeIdx = static_cast<std::uint32_t>(Cache.BvhNodes.size());
    Cache.BvhNodes.emplace_back();
    std::uint32_t const Count = End - Start;
    if(Count <= WakeBvhLeafCapacity)
    {
        Simulation::IndividualWakeFastCache::BvhNode& Leaf = Cache.BvhNodes[NodeIdx];
        Leaf.IsLeaf = 1;
        Leaf.LeftOrStart = Start;
        Leaf.RightOrCount = Count;
        return NodeIdx;
    }

    double Lo[3] = {Sources[Cache.BvhPermutation[Start]].position.x,
                    Sources[Cache.BvhPermutation[Start]].position.y,
                    Sources[Cache.BvhPermutation[Start]].position.z};
    double Hi[3] = {Lo[0], Lo[1], Lo[2]};
    for(std::uint32_t k = Start + 1; k < End; ++k)
    {
        Vector3D const& Pos = Sources[Cache.BvhPermutation[k]].position;
        Lo[0] = std::min(Lo[0], Pos.x);
        Lo[1] = std::min(Lo[1], Pos.y);
        Lo[2] = std::min(Lo[2], Pos.z);
        Hi[0] = std::max(Hi[0], Pos.x);
        Hi[1] = std::max(Hi[1], Pos.y);
        Hi[2] = std::max(Hi[2], Pos.z);
    }
    std::size_t Axis = 0;
    double BestExtent = Hi[0] - Lo[0];
    for(std::size_t d = 1; d < 3; ++d)
    {
        double const Extent = Hi[d] - Lo[d];
        if(Extent > BestExtent)
        {
            BestExtent = Extent;
            Axis = d;
        }
    }
    if(!(BestExtent > 0.0))
    {
        Simulation::IndividualWakeFastCache::BvhNode& Leaf = Cache.BvhNodes[NodeIdx];
        Leaf.IsLeaf = 1;
        Leaf.LeftOrStart = Start;
        Leaf.RightOrCount = Count;
        return NodeIdx;
    }

    // Spatial-midpoint partitioning separates disjoint segmented-Hilbert clusters at depth 1-2;
    // fall back to object median when degenerate or past WakeBvhMaxSpatialDepth to guarantee stack depth < 128.
    auto& Perm = Cache.BvhPermutation;
    std::uint32_t Mid = Start;
    if(Depth < WakeBvhMaxSpatialDepth && std::isfinite(BestExtent))
    {
        double const SplitCoord = Lo[Axis] + 0.5 * BestExtent;
        auto const MidIt = std::partition(
            Perm.begin() + static_cast<std::ptrdiff_t>(Start),
            Perm.begin() + static_cast<std::ptrdiff_t>(End),
            [&Sources, Axis, SplitCoord](std::uint32_t const Idx)
            { return Sources[Idx].position[Axis] < SplitCoord; });
        Mid = static_cast<std::uint32_t>(MidIt - Perm.begin());
    }
    if(Mid == Start || Mid == End)
    {
        Mid = Start + Count / 2;
        std::nth_element(Perm.begin() + static_cast<std::ptrdiff_t>(Start),
                         Perm.begin() + static_cast<std::ptrdiff_t>(Mid),
                         Perm.begin() + static_cast<std::ptrdiff_t>(End),
                         [&Sources, Axis](std::uint32_t const LeftIdx, std::uint32_t const RightIdx)
                         { return Sources[LeftIdx].position[Axis] < Sources[RightIdx].position[Axis]; });
    }
    std::uint32_t const LeftChild = BuildWakeBvhRecursive(Start, Mid, Sources, Cache, Depth + 1);
    std::uint32_t const RightChild = BuildWakeBvhRecursive(Mid, End, Sources, Cache, Depth + 1);
    Simulation::IndividualWakeFastCache::BvhNode& Node = Cache.BvhNodes[NodeIdx];
    Node.IsLeaf = 0;
    Node.LeftOrStart = LeftChild;
    Node.RightOrCount = RightChild;
    return NodeIdx;
}

void BuildWakeBvh(std::vector<IndividualSignalSource> const& Sources,
                  std::vector<ComputationalCell3D> const& Cells,
                  Simulation::IndividualWakeFastCache& Cache,
                  std::uint64_t const OwnershipEpoch)
{
    std::size_t const CellCount = Cells.size();
    Cache.BvhOwnershipEpoch = OwnershipEpoch;
    Cache.BvhEventsSinceRebuild = 0;
    Cache.BvhCellIds.resize(CellCount);
    Cache.BvhPermutation.resize(CellCount);
    for(std::size_t i = 0; i < CellCount; ++i)
    {
        Cache.BvhCellIds[i] = Cells[i].ID;
        Cache.BvhPermutation[i] = static_cast<std::uint32_t>(i);
    }
    Cache.BvhNodes.clear();
    if(CellCount == 0)
        return;
    Cache.BvhNodes.reserve((2 * CellCount) / WakeBvhLeafCapacity + 16);
    BuildWakeBvhRecursive(0, static_cast<std::uint32_t>(CellCount), Sources, Cache, 0);
}

void RefitWakeBvhLeaf(Simulation::IndividualWakeFastCache::BvhNode& Node,
                      WakeNodeReachDouble& NodeReach,
                      std::vector<IndividualSignalSource> const& Sources,
                      std::vector<double> const& EffectiveSleep,
                      std::vector<std::uint32_t> const& Permutation)
{
    std::uint8_t HasPassive = 0;
    double MinPos[3] = {0.0, 0.0, 0.0};
    double MaxPos[3] = {0.0, 0.0, 0.0};
    double MinVel[3] = {0.0, 0.0, 0.0};
    double MaxVel[3] = {0.0, 0.0, 0.0};
    double MaxSoundSpeed = 0.0;
    double MaxSleep = 0.0;
    WakeNodeReachDouble Reach;
    for(std::uint32_t k = 0; k < Node.RightOrCount; ++k)
    {
        std::uint32_t const TargetIdx = Permutation[Node.LeftOrStart + k];
        double const Sleep = EffectiveSleep[TargetIdx];
        if(!(Sleep > 0.0))
            continue;
        IndividualSignalSource const& Target = Sources[TargetIdx];
        WakeNodeReachDouble const CellReach = ComputeTargetWakeReach(Target, Sleep);
        if(HasPassive == 0)
        {
            MinPos[0] = MaxPos[0] = Target.position.x;
            MinPos[1] = MaxPos[1] = Target.position.y;
            MinPos[2] = MaxPos[2] = Target.position.z;
            MinVel[0] = MaxVel[0] = Target.velocity.x;
            MinVel[1] = MaxVel[1] = Target.velocity.y;
            MinVel[2] = MaxVel[2] = Target.velocity.z;
            MaxSoundSpeed = Target.sound_speed;
            MaxSleep = Sleep;
            Reach = CellReach;
            HasPassive = 1;
        }
        else
        {
            MinPos[0] = std::min(MinPos[0], Target.position.x);
            MinPos[1] = std::min(MinPos[1], Target.position.y);
            MinPos[2] = std::min(MinPos[2], Target.position.z);
            MaxPos[0] = std::max(MaxPos[0], Target.position.x);
            MaxPos[1] = std::max(MaxPos[1], Target.position.y);
            MaxPos[2] = std::max(MaxPos[2], Target.position.z);
            MinVel[0] = std::min(MinVel[0], Target.velocity.x);
            MinVel[1] = std::min(MinVel[1], Target.velocity.y);
            MinVel[2] = std::min(MinVel[2], Target.velocity.z);
            MaxVel[0] = std::max(MaxVel[0], Target.velocity.x);
            MaxVel[1] = std::max(MaxVel[1], Target.velocity.y);
            MaxVel[2] = std::max(MaxVel[2], Target.velocity.z);
            MaxSoundSpeed = std::max(MaxSoundSpeed, Target.sound_speed);
            MaxSleep = std::max(MaxSleep, Sleep);
            MergeWakeNodeReach(Reach, CellReach);
        }
    }
    Node.HasPassive = HasPassive;
    for(std::size_t d = 0; d < 3; ++d)
    {
        Node.MinPos[d] = MinPos[d];
        Node.MaxPos[d] = MaxPos[d];
        Node.MinVel[d] = MinVel[d];
        Node.MaxVel[d] = MaxVel[d];
    }
    Node.MaxSoundSpeed = MaxSoundSpeed;
    Node.MaxRemainingSleep = HasPassive != 0 ? MaxSleep : 0.0;
    NodeReach = HasPassive != 0 ? Reach : WakeNodeReachDouble{};
}

void RefitWakeBvhInternalNode(Simulation::IndividualWakeFastCache::BvhNode& Node,
                              WakeNodeReachDouble& NodeReach,
                              Simulation::IndividualWakeFastCache::BvhNode const& Left,
                              WakeNodeReachDouble const& LeftReach,
                              Simulation::IndividualWakeFastCache::BvhNode const& Right,
                              WakeNodeReachDouble const& RightReach)
{
    if(Left.HasPassive == 0 && Right.HasPassive == 0)
    {
        Node.HasPassive = 0;
        Node.MaxRemainingSleep = 0.0;
        NodeReach = WakeNodeReachDouble{};
    }
    else if(Left.HasPassive != 0 && Right.HasPassive == 0)
    {
        Node.HasPassive = 1;
        for(std::size_t d = 0; d < 3; ++d)
        {
            Node.MinPos[d] = Left.MinPos[d];
            Node.MaxPos[d] = Left.MaxPos[d];
            Node.MinVel[d] = Left.MinVel[d];
            Node.MaxVel[d] = Left.MaxVel[d];
        }
        Node.MaxSoundSpeed = Left.MaxSoundSpeed;
        Node.MaxRemainingSleep = Left.MaxRemainingSleep;
        NodeReach = LeftReach;
    }
    else if(Left.HasPassive == 0 && Right.HasPassive != 0)
    {
        Node.HasPassive = 1;
        for(std::size_t d = 0; d < 3; ++d)
        {
            Node.MinPos[d] = Right.MinPos[d];
            Node.MaxPos[d] = Right.MaxPos[d];
            Node.MinVel[d] = Right.MinVel[d];
            Node.MaxVel[d] = Right.MaxVel[d];
        }
        Node.MaxSoundSpeed = Right.MaxSoundSpeed;
        Node.MaxRemainingSleep = Right.MaxRemainingSleep;
        NodeReach = RightReach;
    }
    else
    {
        Node.HasPassive = 1;
        for(std::size_t d = 0; d < 3; ++d)
        {
            Node.MinPos[d] = std::min(Left.MinPos[d], Right.MinPos[d]);
            Node.MaxPos[d] = std::max(Left.MaxPos[d], Right.MaxPos[d]);
            Node.MinVel[d] = std::min(Left.MinVel[d], Right.MinVel[d]);
            Node.MaxVel[d] = std::max(Left.MaxVel[d], Right.MaxVel[d]);
        }
        Node.MaxSoundSpeed = std::max(Left.MaxSoundSpeed, Right.MaxSoundSpeed);
        Node.MaxRemainingSleep = std::max(Left.MaxRemainingSleep, Right.MaxRemainingSleep);
        NodeReach = LeftReach;
        MergeWakeNodeReach(NodeReach, RightReach);
    }
}

void RefitWakeBvh(std::vector<IndividualSignalSource> const& Sources,
                  std::vector<double> const& EffectiveSleep,
                  Simulation::IndividualWakeFastCache& Cache,
                  std::vector<WakeNodeReachDouble>& BvhNodeReach)
{
    using BvhNode = Simulation::IndividualWakeFastCache::BvhNode;
    BvhNodeReach.resize(Cache.BvhNodes.size());
    for(std::size_t NodeIdx = Cache.BvhNodes.size(); NodeIdx-- > 0; )
    {
        BvhNode& Node = Cache.BvhNodes[NodeIdx];
        if(Node.IsLeaf != 0)
            RefitWakeBvhLeaf(Node, BvhNodeReach[NodeIdx], Sources, EffectiveSleep, Cache.BvhPermutation);
        else
            RefitWakeBvhInternalNode(Node, BvhNodeReach[NodeIdx],
                                     Cache.BvhNodes[Node.LeftOrStart], BvhNodeReach[Node.LeftOrStart],
                                     Cache.BvhNodes[Node.RightOrCount], BvhNodeReach[Node.RightOrCount]);
    }
}

void RefreshWakeBvhInternalBounds(Simulation::IndividualWakeFastCache& Cache,
                                  std::vector<WakeNodeReachDouble>& BvhNodeReach)
{
    using BvhNode = Simulation::IndividualWakeFastCache::BvhNode;
    for(std::size_t NodeIdx = Cache.BvhNodes.size(); NodeIdx-- > 0; )
    {
        BvhNode& Node = Cache.BvhNodes[NodeIdx];
        if(Node.IsLeaf == 0)
            RefitWakeBvhInternalNode(Node, BvhNodeReach[NodeIdx],
                                     Cache.BvhNodes[Node.LeftOrStart], BvhNodeReach[Node.LeftOrStart],
                                     Cache.BvhNodes[Node.RightOrCount], BvhNodeReach[Node.RightOrCount]);
    }
}

// Reorder local signal sources into spatially compact leaf-32 clusters (reusing spatial-midpoint partitioning).
void ClusterWakeSourcesRecursive(std::size_t const Start, std::size_t const End,
                                 std::vector<IndividualWakeSource>& WakeSources,
                                 std::uint32_t const Depth)
{
    std::size_t const Count = End - Start;
    if(Count <= WakeBvhLeafCapacity)
        return;
    double Lo[3] = {WakeSources[Start].position[0], WakeSources[Start].position[1], WakeSources[Start].position[2]};
    double Hi[3] = {Lo[0], Lo[1], Lo[2]};
    for(std::size_t i = Start + 1; i < End; ++i)
    {
        for(std::size_t d = 0; d < 3; ++d)
        {
            Lo[d] = std::min(Lo[d], WakeSources[i].position[d]);
            Hi[d] = std::max(Hi[d], WakeSources[i].position[d]);
        }
    }
    std::size_t Axis = 0;
    double BestExtent = Hi[0] - Lo[0];
    for(std::size_t d = 1; d < 3; ++d)
    {
        double const Extent = Hi[d] - Lo[d];
        if(Extent > BestExtent)
        {
            BestExtent = Extent;
            Axis = d;
        }
    }
    if(!(BestExtent > 0.0))
        return;

    std::size_t Mid = Start;
    if(Depth < WakeBvhMaxSpatialDepth && std::isfinite(BestExtent))
    {
        double const SplitCoord = Lo[Axis] + 0.5 * BestExtent;
        auto const MidIt = std::partition(
            WakeSources.begin() + static_cast<std::ptrdiff_t>(Start),
            WakeSources.begin() + static_cast<std::ptrdiff_t>(End),
            [Axis, SplitCoord](IndividualWakeSource const& Src)
            { return Src.position[Axis] < SplitCoord; });
        Mid = static_cast<std::size_t>(MidIt - WakeSources.begin());
    }
    if(Mid == Start || Mid == End)
    {
        Mid = Start + Count / 2;
        std::nth_element(WakeSources.begin() + static_cast<std::ptrdiff_t>(Start),
                         WakeSources.begin() + static_cast<std::ptrdiff_t>(Mid),
                         WakeSources.begin() + static_cast<std::ptrdiff_t>(End),
                         [Axis](IndividualWakeSource const& Left, IndividualWakeSource const& Right)
                         { return Left.position[Axis] < Right.position[Axis]; });
    }
    ClusterWakeSourcesRecursive(Start, Mid, WakeSources, Depth + 1);
    ClusterWakeSourcesRecursive(Mid, End, WakeSources, Depth + 1);
}

// Evaluate a spatially clustered batch of <= 32 wake sources against the local target BVH,
// dynamically tightening leaf bounds whenever any target deadline shrinks.
bool EvaluateWakeBvhBatch(IndividualWakeSource const* const BatchSources,
                          std::size_t const BatchCount,
                          Simulation::IndividualWakeFastCache& Cache,
                          std::vector<WakeNodeReachDouble>& BvhNodeReach,
                          std::vector<IndividualSignalSource> const& Targets,
                          std::vector<double>& EffectiveSleep,
                          double const MinimumWakeTime,
                          std::vector<double>& SignalWakeDeadlines)
{
    if(BatchCount == 0 || Cache.BvhNodes.empty() || Cache.BvhNodes[0].HasPassive == 0)
        return false;
    WakeSourceBox const BatchBox = MakeWakeSourceBox(BatchSources, BatchCount);
    if(!WakeBoxCanReachBox(BatchBox, Cache.BvhNodes[0], BvhNodeReach[0]))
        return false;

    using BvhNode = Simulation::IndividualWakeFastCache::BvhNode;
    std::array<std::uint32_t, 128> Stack{};
    std::size_t Top = 0;
    Stack[Top++] = 0;
    bool AnyTightened = false;
    while(Top > 0)
    {
        std::uint32_t const NodeIdx = Stack[--Top];
        BvhNode& Node = Cache.BvhNodes[NodeIdx];
        WakeNodeReachDouble& NodeReach = BvhNodeReach[NodeIdx];
        if(Node.HasPassive == 0 || !WakeBoxCanReachBox(BatchBox, Node, NodeReach))
            continue;
        if(Node.IsLeaf != 0)
        {
            bool LeafTightened = false;
            for(std::size_t s = 0; s < BatchCount; ++s)
            {
                if(Node.HasPassive == 0 || !WakeBoundsCanBeReached(BatchSources[s], Node, NodeReach))
                    continue;
                IndividualSignalSource const SourceState = individualWakeSourceState(BatchSources[s]);
                bool SourceTightened = false;
                for(std::uint32_t k = 0; k < Node.RightOrCount; ++k)
                {
                    std::size_t const TargetIdx = Cache.BvhPermutation[Node.LeftOrStart + k];
                    double const TargetDeadline = EffectiveSleep[TargetIdx];
                    if(!(TargetDeadline > 0.0))
                        continue;
                    if(Targets[TargetIdx].cell_id == BatchSources[s].cell_id)
                        continue;
                    IndividualSignalQuery const Target = makeIndividualSignalQuery(Targets[TargetIdx], TargetDeadline);
                    double const ArrivalTime = individualPairSignalTimeStep(Target, SourceState, MinimumWakeTime);
                    if(ArrivalTime < TargetDeadline)
                    {
                        SignalWakeDeadlines[TargetIdx] = std::min(SignalWakeDeadlines[TargetIdx], ArrivalTime);
                        EffectiveSleep[TargetIdx] = ArrivalTime <= MinimumWakeTime ? 0.0 : ArrivalTime;
                        SourceTightened = true;
                    }
                }
                if(SourceTightened)
                {
                    RefitWakeBvhLeaf(Node, NodeReach, Targets, EffectiveSleep, Cache.BvhPermutation);
                    LeafTightened = true;
                }
            }
            if(LeafTightened)
                AnyTightened = true;
        }
        else
        {
            if(Cache.BvhNodes[Node.RightOrCount].HasPassive != 0)
                Stack[Top++] = Node.RightOrCount;
            if(Cache.BvhNodes[Node.LeftOrStart].HasPassive != 0)
                Stack[Top++] = Node.LeftOrStart;
        }
    }
    return AnyTightened;
}

#ifdef RICH_MPI
// Compute a BVH node's maximum spatial extent without FE_OVERFLOW on extreme coordinates.
double ComputeWakeNodeRootSpan(Simulation::IndividualWakeFastCache::BvhNode const& Root)
{
    constexpr double Guard = 1e100;
    double RootSpan = 0.0;
    for(std::size_t d = 0; d < 3; ++d)
    {
        double const Lo = Root.MinPos[d];
        double const Hi = Root.MaxPos[d];
        if(std::isfinite(Lo) && std::isfinite(Hi) &&
           std::abs(Lo) <= Guard && std::abs(Hi) <= Guard)
        {
            double const S = Hi - Lo;
            if(S > RootSpan)
                RootSpan = S;
        }
    }
    return RootSpan;
}

// Read-only active-only chain skip matching ExtractWakeRankRouteSummary's StripActiveOnly.
std::uint32_t SkipActiveOnlyWakeNode(
    std::vector<Simulation::IndividualWakeFastCache::BvhNode> const& Nodes,
    std::uint32_t NodeIdx)
{
    while(Nodes[NodeIdx].IsLeaf == 0)
    {
        auto const& N = Nodes[NodeIdx];
        bool const LPass = Nodes[N.LeftOrStart].HasPassive != 0;
        bool const RPass = Nodes[N.RightOrCount].HasPassive != 0;
        if(LPass && !RPass)
            NodeIdx = N.LeftOrStart;
        else if(!LPass && RPass)
            NodeIdx = N.RightOrCount;
        else
            break;
    }
    return NodeIdx;
}

// FPE-safe scale-normalized padded 3D volume of a passive BVH node:
//   V(N; Scale) = prod_d min(1e4, (MaxPos[d] - MinPos[d] + 2*max(MaxSelfReach, 1e-6*MaxSpan)) / Scale)
// Always finite in [0.0, 1e12] with zero FE_INVALID / FE_DIVBYZERO / FE_OVERFLOW.
double WakeNodePaddedVolume(Simulation::IndividualWakeFastCache::BvhNode const& Node,
                            WakeNodeReachDouble const& Reach,
                            double const Scale)
{
    if(Node.HasPassive == 0 || std::isnan(Node.MaxRemainingSleep) || Node.MaxRemainingSleep <= 0.0)
        return 0.0;
    constexpr double Guard = 1e100;
    constexpr double DimCap = 1e4;
    constexpr double VolCap = DimCap * DimCap * DimCap;
    if(!std::isfinite(Node.MaxRemainingSleep))
        return VolCap;
    if(!std::isfinite(Scale) || Scale <= 0.0 || Scale > Guard)
        return 0.0;
    double D[3] = {0.0, 0.0, 0.0};
    for(std::size_t d = 0; d < 3; ++d)
    {
        double const Lo = Node.MinPos[d];
        double const Hi = Node.MaxPos[d];
        if(!std::isfinite(Lo) || !std::isfinite(Hi) ||
           std::abs(Lo) > Guard || std::abs(Hi) > Guard)
            return VolCap;
        D[d] = Hi > Lo ? (Hi - Lo) : 0.0;
    }
    double const MaxSpan = std::max({D[0], D[1], D[2]});
    double const MinPad = 1e-6 * MaxSpan;
    if(!std::isfinite(Reach.MaxSelfReach) || Reach.MaxSelfReach > Guard)
        return VolCap;
    double const SelfReach = Reach.MaxSelfReach > 0.0 ? Reach.MaxSelfReach : 0.0;
    double const Pad = std::max(SelfReach, MinPad);
    double const MaxExt = DimCap * Scale; // 0 < Scale <= 1e100 => always finite.
    double Vol = 1.0;
    for(std::size_t d = 0; d < 3; ++d)
    {
        double const Ext = D[d] + 2.0 * Pad; // <= 4e100, never overflows.
        double const Norm = (Ext >= MaxExt) ? DimCap : std::min(DimCap, Ext / Scale);
        Vol *= Norm;
    }
    return Vol;
}

double WakeNodeLocalPaddedScale(Simulation::IndividualWakeFastCache::BvhNode const& Node,
                                WakeNodeReachDouble const& Reach)
{
    if(Node.HasPassive == 0 || std::isnan(Node.MaxRemainingSleep) || Node.MaxRemainingSleep <= 0.0)
        return 0.0;
    constexpr double CoordGuard = 1e95;
    constexpr double ScaleGuard = 1e100;
    double MaxSpan = 0.0;
    for(std::size_t d = 0; d < 3; ++d)
    {
        double const Lo = Node.MinPos[d];
        double const Hi = Node.MaxPos[d];
        if(!std::isfinite(Lo) || !std::isfinite(Hi) ||
           std::abs(Lo) > CoordGuard || std::abs(Hi) > CoordGuard)
            return 0.0;
        double const S = Hi > Lo ? (Hi - Lo) : 0.0;
        if(S > MaxSpan)
            MaxSpan = S;
    }
    if(!std::isfinite(Reach.MaxSelfReach) || Reach.MaxSelfReach > CoordGuard)
        return 0.0;
    double const SelfReach = Reach.MaxSelfReach > 0.0 ? Reach.MaxSelfReach : 0.0;
    double const Pad = std::max(SelfReach, 1e-6 * MaxSpan);
    double const Scale = MaxSpan + 2.0 * Pad;
    return (std::isfinite(Scale) && Scale > 0.0 && Scale <= ScaleGuard) ? Scale : 0.0;
}

// Multi-scale 2-ply split gain combining:
//  1. Scale-invariant local 1-ply + 2-ply empty-volume fraction, 0.10 floor, and sleep-jump
//     bonus weighted by ParentCount — ensures multi-scale ranks spanning 5+ orders of magnitude
//     in radius split both outer hollow shells and inner-disk shells around the active core
//     without outer ambient cubes starving dense inner clusters.
//  2. Root-normalized 1-ply + 2-ply padded cavity drop weighted by RootPassiveCount — isolates
//     low-count huge-void bridges and extreme-reach outliers without wasting splits on solid
//     outer halo blocks.
double WakeNodeSplitGain(
    std::vector<Simulation::IndividualWakeFastCache::BvhNode> const& Nodes,
    std::vector<WakeNodeReachDouble> const& NodeReach,
    std::uint32_t const NodeIdx,
    std::uint32_t const ParentCount,
    double const RootSpan,
    std::uint32_t const RootPassiveCount)
{
    auto const& Parent = Nodes[NodeIdx];
    if(Parent.IsLeaf != 0 || Parent.HasPassive == 0 || ParentCount == 0 ||
       std::isnan(Parent.MaxRemainingSleep) || Parent.MaxRemainingSleep <= 0.0)
        return 0.0;

    std::uint32_t const LeftIdx = SkipActiveOnlyWakeNode(Nodes, Parent.LeftOrStart);
    std::uint32_t const RightIdx = SkipActiveOnlyWakeNode(Nodes, Parent.RightOrCount);
    auto const& Left = Nodes[LeftIdx];
    auto const& Right = Nodes[RightIdx];

    auto ChildTwoPlyVolume = [&](std::uint32_t const ChildIdx,
                                 double const ChildVol,
                                 double const Scale) -> double
    {
        auto const& Child = Nodes[ChildIdx];
        if(Child.HasPassive == 0 || Child.IsLeaf != 0)
            return ChildVol;
        double const VCL = WakeNodePaddedVolume(
            Nodes[Child.LeftOrStart], NodeReach[Child.LeftOrStart], Scale);
        double const VCR = WakeNodePaddedVolume(
            Nodes[Child.RightOrCount], NodeReach[Child.RightOrCount], Scale);
        return std::min(ChildVol, VCL + VCR);
    };

    // Separate mixed sleep-horizon shells (e.g. b33 vs b34 2-3x sleep jump) weighted by ParentCount.
    double SleepBonus = 0.0;
    if(Left.HasPassive != 0 && Right.HasPassive != 0 &&
       std::isfinite(Left.MaxRemainingSleep) && std::isfinite(Right.MaxRemainingSleep) &&
       Left.MaxRemainingSleep > 0.0 && Right.MaxRemainingSleep > 0.0)
    {
        double const SMax = std::max(Left.MaxRemainingSleep, Right.MaxRemainingSleep);
        double const SMin = std::min(Left.MaxRemainingSleep, Right.MaxRemainingSleep);
        if(SMin < 0.8 * SMax)
            SleepBonus = 0.5 * (SMax - SMin) / SMax;
    }

    // 1. Scale-invariant local 1-ply + 2-ply empty-volume fraction.
    double EmptyFrac1 = 0.0;
    double EmptyFrac2 = 0.0;
    double const LocalScale = WakeNodeLocalPaddedScale(Parent, NodeReach[NodeIdx]);
    if(LocalScale > 0.0)
    {
        double const VPL = WakeNodePaddedVolume(Parent, NodeReach[NodeIdx], LocalScale);
        if(VPL > 0.0)
        {
            double const VLL = WakeNodePaddedVolume(Left, NodeReach[LeftIdx], LocalScale);
            double const VRL = WakeNodePaddedVolume(Right, NodeReach[RightIdx], LocalScale);
            double const V1L = VLL + VRL;
            double const V2L = ChildTwoPlyVolume(LeftIdx, VLL, LocalScale) +
                ChildTwoPlyVolume(RightIdx, VRL, LocalScale);
            if(VPL > V1L)
                EmptyFrac1 = (VPL - V1L) / VPL;
            if(VPL > V2L)
                EmptyFrac2 = (VPL - V2L) / VPL;
        }
    }
    double Gain = (EmptyFrac1 + 0.5 * EmptyFrac2 + 0.10 + SleepBonus) *
        static_cast<double>(ParentCount);

    // 2. Root-normalized 1-ply + 2-ply padded empty-volume cavity reduction.
    constexpr double Guard = 1e100;
    if(std::isfinite(RootSpan) && RootSpan > 0.0 && RootSpan <= Guard && RootPassiveCount > 0)
    {
        double const VPR = WakeNodePaddedVolume(Parent, NodeReach[NodeIdx], RootSpan);
        if(VPR > 0.0)
        {
            double const VLR = WakeNodePaddedVolume(Left, NodeReach[LeftIdx], RootSpan);
            double const VRR = WakeNodePaddedVolume(Right, NodeReach[RightIdx], RootSpan);
            double const V1R = VLR + VRR;
            double const V2R = ChildTwoPlyVolume(LeftIdx, VLR, RootSpan) +
                ChildTwoPlyVolume(RightIdx, VRR, RootSpan);
            double const Empty1R = VPR > V1R ? (VPR - V1R) : 0.0;
            double const Empty2R = VPR > V2R ? (VPR - V2R) : 0.0;
            Gain += (Empty1R + 0.5 * Empty2R) * static_cast<double>(RootPassiveCount);
        }
    }
    return Gain;
}

WakeRankRouteSummary ExtractWakeRankRouteSummary(Simulation::IndividualWakeFastCache const& Cache,
                                                 std::vector<WakeNodeReachDouble> const& BvhNodeReach,
                                                 std::uint64_t const LocalSourceCount,
                                                 std::vector<std::uint32_t>& OutFrontierNodes,
                                                 std::vector<std::uint32_t>& OutSkippedActiveNodes,
                                                 bool const PadForCache = true)
{
    WakeRankRouteSummary Summary;
    Summary.Valid = 1;
    Summary.SubBoxCount = 0;
    Summary.LocalSourceCount = LocalSourceCount;
    OutFrontierNodes.clear();
    OutSkippedActiveNodes.clear();
    if(Cache.BvhNodes.empty() || Cache.BvhNodes[0].HasPassive == 0)
        return Summary;
    std::size_t const NodeCount = Cache.BvhNodes.size();
    std::vector<std::uint32_t> PassiveSubtreeCount(NodeCount, 0);
    for(std::size_t Idx = NodeCount; Idx-- > 0; )
    {
        auto const& Node = Cache.BvhNodes[Idx];
        if(Node.HasPassive == 0)
            PassiveSubtreeCount[Idx] = 0;
        else if(Node.IsLeaf != 0)
            PassiveSubtreeCount[Idx] = Node.RightOrCount;
        else
            PassiveSubtreeCount[Idx] = PassiveSubtreeCount[Node.LeftOrStart] +
                PassiveSubtreeCount[Node.RightOrCount];
    }
    double const RootSpan = ComputeWakeNodeRootSpan(Cache.BvhNodes[0]);
    std::uint32_t const RootPassiveCount = PassiveSubtreeCount[0];
    Summary.Root = MakeWakeRouteBox(Cache.BvhNodes[0], BvhNodeReach[0], PadForCache);
    // Descend past any active-only sibling (HasPassive == 0), recording it in
    // OutSkippedActiveNodes so OutFrontierNodes U OutSkippedActiveNodes remains a
    // complete disjoint partition of all BVH leaves while spending all 32 route
    // slots exclusively on passive subtrees.
    auto const StripActiveOnly = [&](std::uint32_t NodeIdx) -> std::uint32_t
    {
        while(Cache.BvhNodes[NodeIdx].IsLeaf == 0)
        {
            auto const& N = Cache.BvhNodes[NodeIdx];
            bool const LPass = Cache.BvhNodes[N.LeftOrStart].HasPassive != 0;
            bool const RPass = Cache.BvhNodes[N.RightOrCount].HasPassive != 0;
            if(LPass && !RPass)
            {
                OutSkippedActiveNodes.push_back(N.RightOrCount);
                NodeIdx = N.LeftOrStart;
            }
            else if(!LPass && RPass)
            {
                OutSkippedActiveNodes.push_back(N.LeftOrStart);
                NodeIdx = N.RightOrCount;
            }
            else
                break;
        }
        return NodeIdx;
    };
    std::array<std::uint32_t, WakeRouteMaxSubBoxes> Frontier{};
    std::size_t FrontierCount = 1;
    Frontier[0] = StripActiveOnly(0);
    while(FrontierCount < WakeRouteMaxSubBoxes)
    {
        std::size_t BestSlot = FrontierCount;
        double BestGain = -1.0;
        std::uint32_t BestCount = 0;
        for(std::size_t Slot = 0; Slot < FrontierCount; ++Slot)
        {
            std::uint32_t const NodeIdx = Frontier[Slot];
            auto const& Node = Cache.BvhNodes[NodeIdx];
            if(Node.IsLeaf != 0 || Node.HasPassive == 0)
                continue;
            double const Gain = WakeNodeSplitGain(
                Cache.BvhNodes, BvhNodeReach, NodeIdx,
                PassiveSubtreeCount[NodeIdx], RootSpan, RootPassiveCount);
            if(Gain > BestGain || (Gain == BestGain && PassiveSubtreeCount[NodeIdx] > BestCount))
            {
                BestGain = Gain;
                BestCount = PassiveSubtreeCount[NodeIdx];
                BestSlot = Slot;
            }
        }
        if(BestSlot == FrontierCount)
            break;
        std::uint32_t const SplitNode = Frontier[BestSlot];
        Frontier[BestSlot] = StripActiveOnly(Cache.BvhNodes[SplitNode].LeftOrStart);
        Frontier[FrontierCount++] = StripActiveOnly(Cache.BvhNodes[SplitNode].RightOrCount);
    }
    Summary.SubBoxCount = static_cast<std::uint64_t>(FrontierCount);
    OutFrontierNodes.assign(Frontier.begin(), Frontier.begin() + static_cast<std::ptrdiff_t>(FrontierCount));
    for(std::size_t k = 0; k < FrontierCount; ++k)
    {
        std::uint32_t const Idx = Frontier[k];
        Summary.SubBoxes[k] = MakeWakeRouteBox(Cache.BvhNodes[Idx], BvhNodeReach[Idx], PadForCache);
    }
    return Summary;
}

struct WakeRemoteRouteEntry
{
    WakeRouteBox Box;
    int Rank = 0;
    std::uint8_t SubBoxIdx = 0;
};

struct WakeRemoteBvhNode
{
    double MinPos[3] = {0.0, 0.0, 0.0};
    double MaxPos[3] = {0.0, 0.0, 0.0};
    double MinVel[3] = {0.0, 0.0, 0.0};
    double MaxVel[3] = {0.0, 0.0, 0.0};
    double MaxSoundSpeed = 0.0;
    double MaxRemainingSleep = 0.0;
    WakeNodeReachDouble Reach;
    std::uint32_t LeftOrStart = 0;
    std::uint32_t RightOrCount = 0;
    std::uint8_t IsLeaf = 0;
};

double WakeRemoteEntryCenter(WakeRouteBox const& Box, std::size_t const Axis)
{
    double const Lo = static_cast<double>(Box.MinPos[Axis]);
    double const Hi = static_cast<double>(Box.MaxPos[Axis]);
    if(!std::isfinite(Lo) || !std::isfinite(Hi))
        return 0.0;
    return Lo + 0.5 * (Hi - Lo);
}

std::uint32_t BuildRemoteRouteBvhRecursive(std::uint32_t const Start, std::uint32_t const End,
                                           std::vector<WakeRemoteRouteEntry>& Entries,
                                           std::vector<WakeRemoteBvhNode>& Nodes,
                                           std::uint32_t const Depth)
{
    std::uint32_t const NodeIdx = static_cast<std::uint32_t>(Nodes.size());
    Nodes.emplace_back();
    std::uint32_t const Count = End - Start;
    if(Count <= WakeRemoteBvhLeafCapacity)
    {
        WakeRemoteBvhNode& Leaf = Nodes[NodeIdx];
        Leaf.IsLeaf = 1;
        Leaf.LeftOrStart = Start;
        Leaf.RightOrCount = Count;
        WakeRouteBox const& First = Entries[Start].Box;
        for(std::size_t d = 0; d < 3; ++d)
        {
            Leaf.MinPos[d] = static_cast<double>(First.MinPos[d]);
            Leaf.MaxPos[d] = static_cast<double>(First.MaxPos[d]);
            Leaf.MinVel[d] = static_cast<double>(First.MinVel[d]);
            Leaf.MaxVel[d] = static_cast<double>(First.MaxVel[d]);
        }
        Leaf.MaxSoundSpeed = static_cast<double>(First.MaxSoundSpeed);
        Leaf.MaxRemainingSleep = static_cast<double>(First.MaxRemainingSleep);
        Leaf.Reach = First.MaxRemainingSleep > 0.0f ? WakeRouteBoxToReachDouble(First) : WakeNodeReachDouble{};
        for(std::uint32_t i = Start + 1; i < End; ++i)
        {
            WakeRouteBox const& B = Entries[i].Box;
            for(std::size_t d = 0; d < 3; ++d)
            {
                Leaf.MinPos[d] = std::min(Leaf.MinPos[d], static_cast<double>(B.MinPos[d]));
                Leaf.MaxPos[d] = std::max(Leaf.MaxPos[d], static_cast<double>(B.MaxPos[d]));
                Leaf.MinVel[d] = std::min(Leaf.MinVel[d], static_cast<double>(B.MinVel[d]));
                Leaf.MaxVel[d] = std::max(Leaf.MaxVel[d], static_cast<double>(B.MaxVel[d]));
            }
            Leaf.MaxSoundSpeed = std::max(Leaf.MaxSoundSpeed, static_cast<double>(B.MaxSoundSpeed));
            Leaf.MaxRemainingSleep = std::max(Leaf.MaxRemainingSleep, static_cast<double>(B.MaxRemainingSleep));
            if(B.MaxRemainingSleep > 0.0f)
                MergeWakeNodeReach(Leaf.Reach, WakeRouteBoxToReachDouble(B));
        }
        return NodeIdx;
    }

    double Lo[3] = {WakeRemoteEntryCenter(Entries[Start].Box, 0),
                    WakeRemoteEntryCenter(Entries[Start].Box, 1),
                    WakeRemoteEntryCenter(Entries[Start].Box, 2)};
    double Hi[3] = {Lo[0], Lo[1], Lo[2]};
    for(std::uint32_t i = Start + 1; i < End; ++i)
    {
        for(std::size_t d = 0; d < 3; ++d)
        {
            double const C = WakeRemoteEntryCenter(Entries[i].Box, d);
            Lo[d] = std::min(Lo[d], C);
            Hi[d] = std::max(Hi[d], C);
        }
    }
    std::size_t Axis = 0;
    double BestExtent = Hi[0] - Lo[0];
    for(std::size_t d = 1; d < 3; ++d)
    {
        double const Extent = Hi[d] - Lo[d];
        if(Extent > BestExtent)
        {
            BestExtent = Extent;
            Axis = d;
        }
    }

    std::uint32_t Mid = Start;
    if(Depth < WakeBvhMaxSpatialDepth && BestExtent > 0.0 && std::isfinite(BestExtent))
    {
        double const SplitCoord = Lo[Axis] + 0.5 * BestExtent;
        auto const MidIt = std::partition(
            Entries.begin() + static_cast<std::ptrdiff_t>(Start),
            Entries.begin() + static_cast<std::ptrdiff_t>(End),
            [Axis, SplitCoord](WakeRemoteRouteEntry const& Entry)
            { return WakeRemoteEntryCenter(Entry.Box, Axis) < SplitCoord; });
        Mid = static_cast<std::uint32_t>(MidIt - Entries.begin());
    }
    if(Mid == Start || Mid == End)
    {
        Mid = Start + Count / 2;
        std::nth_element(Entries.begin() + static_cast<std::ptrdiff_t>(Start),
                         Entries.begin() + static_cast<std::ptrdiff_t>(Mid),
                         Entries.begin() + static_cast<std::ptrdiff_t>(End),
                         [Axis](WakeRemoteRouteEntry const& L, WakeRemoteRouteEntry const& R)
                         { return WakeRemoteEntryCenter(L.Box, Axis) < WakeRemoteEntryCenter(R.Box, Axis); });
    }

    std::uint32_t const LeftIdx = BuildRemoteRouteBvhRecursive(Start, Mid, Entries, Nodes, Depth + 1);
    std::uint32_t const RightIdx = BuildRemoteRouteBvhRecursive(Mid, End, Entries, Nodes, Depth + 1);
    WakeRemoteBvhNode& Node = Nodes[NodeIdx];
    WakeRemoteBvhNode const& Left = Nodes[LeftIdx];
    WakeRemoteBvhNode const& Right = Nodes[RightIdx];
    Node.IsLeaf = 0;
    Node.LeftOrStart = LeftIdx;
    Node.RightOrCount = RightIdx;
    for(std::size_t d = 0; d < 3; ++d)
    {
        Node.MinPos[d] = std::min(Left.MinPos[d], Right.MinPos[d]);
        Node.MaxPos[d] = std::max(Left.MaxPos[d], Right.MaxPos[d]);
        Node.MinVel[d] = std::min(Left.MinVel[d], Right.MinVel[d]);
        Node.MaxVel[d] = std::max(Left.MaxVel[d], Right.MaxVel[d]);
    }
    Node.MaxSoundSpeed = std::max(Left.MaxSoundSpeed, Right.MaxSoundSpeed);
    Node.MaxRemainingSleep = std::max(Left.MaxRemainingSleep, Right.MaxRemainingSleep);
    Node.Reach = WakeNodeReachDouble{};
    if(Left.MaxRemainingSleep > 0.0)
        MergeWakeNodeReach(Node.Reach, Left.Reach);
    if(Right.MaxRemainingSleep > 0.0)
        MergeWakeNodeReach(Node.Reach, Right.Reach);
    return NodeIdx;
}

void RefitRemoteRouteBvhSleep(std::vector<WakeRemoteRouteEntry> const& Entries,
                              std::vector<WakeRemoteBvhNode>& Nodes)
{
    for(std::size_t NodeIdx = Nodes.size(); NodeIdx-- > 0; )
    {
        WakeRemoteBvhNode& Node = Nodes[NodeIdx];
        if(Node.IsLeaf != 0)
        {
            double MaxSleep = 0.0;
            WakeNodeReachDouble Reach;
            for(std::uint32_t k = 0; k < Node.RightOrCount; ++k)
            {
                WakeRouteBox const& B = Entries[Node.LeftOrStart + k].Box;
                if(B.MaxRemainingSleep > 0.0f)
                {
                    MaxSleep = std::max(MaxSleep, static_cast<double>(B.MaxRemainingSleep));
                    MergeWakeNodeReach(Reach, WakeRouteBoxToReachDouble(B));
                }
            }
            Node.MaxRemainingSleep = MaxSleep;
            Node.Reach = Reach;
        }
        else
        {
            WakeRemoteBvhNode const& Left = Nodes[Node.LeftOrStart];
            WakeRemoteBvhNode const& Right = Nodes[Node.RightOrCount];
            Node.MaxRemainingSleep = std::max(Left.MaxRemainingSleep, Right.MaxRemainingSleep);
            Node.Reach = WakeNodeReachDouble{};
            if(Left.MaxRemainingSleep > 0.0)
                MergeWakeNodeReach(Node.Reach, Left.Reach);
            if(Right.MaxRemainingSleep > 0.0)
                MergeWakeNodeReach(Node.Reach, Right.Reach);
        }
    }
}

void RefitRemoteRouteBvhFull(std::vector<WakeRemoteRouteEntry> const& Entries,
                             std::vector<WakeRemoteBvhNode>& Nodes)
{
    for(std::size_t NodeIdx = Nodes.size(); NodeIdx-- > 0; )
    {
        WakeRemoteBvhNode& Node = Nodes[NodeIdx];
        if(Node.IsLeaf != 0)
        {
            WakeRouteBox const& First = Entries[Node.LeftOrStart].Box;
            for(std::size_t d = 0; d < 3; ++d)
            {
                Node.MinPos[d] = static_cast<double>(First.MinPos[d]);
                Node.MaxPos[d] = static_cast<double>(First.MaxPos[d]);
                Node.MinVel[d] = static_cast<double>(First.MinVel[d]);
                Node.MaxVel[d] = static_cast<double>(First.MaxVel[d]);
            }
            Node.MaxSoundSpeed = static_cast<double>(First.MaxSoundSpeed);
            Node.MaxRemainingSleep = static_cast<double>(First.MaxRemainingSleep);
            Node.Reach = First.MaxRemainingSleep > 0.0f ? WakeRouteBoxToReachDouble(First) : WakeNodeReachDouble{};
            for(std::uint32_t k = 1; k < Node.RightOrCount; ++k)
            {
                WakeRouteBox const& B = Entries[Node.LeftOrStart + k].Box;
                for(std::size_t d = 0; d < 3; ++d)
                {
                    Node.MinPos[d] = std::min(Node.MinPos[d], static_cast<double>(B.MinPos[d]));
                    Node.MaxPos[d] = std::max(Node.MaxPos[d], static_cast<double>(B.MaxPos[d]));
                    Node.MinVel[d] = std::min(Node.MinVel[d], static_cast<double>(B.MinVel[d]));
                    Node.MaxVel[d] = std::max(Node.MaxVel[d], static_cast<double>(B.MaxVel[d]));
                }
                Node.MaxSoundSpeed = std::max(Node.MaxSoundSpeed, static_cast<double>(B.MaxSoundSpeed));
                Node.MaxRemainingSleep = std::max(Node.MaxRemainingSleep, static_cast<double>(B.MaxRemainingSleep));
                if(B.MaxRemainingSleep > 0.0f)
                    MergeWakeNodeReach(Node.Reach, WakeRouteBoxToReachDouble(B));
            }
        }
        else
        {
            WakeRemoteBvhNode const& Left = Nodes[Node.LeftOrStart];
            WakeRemoteBvhNode const& Right = Nodes[Node.RightOrCount];
            for(std::size_t d = 0; d < 3; ++d)
            {
                Node.MinPos[d] = std::min(Left.MinPos[d], Right.MinPos[d]);
                Node.MaxPos[d] = std::max(Left.MaxPos[d], Right.MaxPos[d]);
                Node.MinVel[d] = std::min(Left.MinVel[d], Right.MinVel[d]);
                Node.MaxVel[d] = std::max(Left.MaxVel[d], Right.MaxVel[d]);
            }
            Node.MaxSoundSpeed = std::max(Left.MaxSoundSpeed, Right.MaxSoundSpeed);
            Node.MaxRemainingSleep = std::max(Left.MaxRemainingSleep, Right.MaxRemainingSleep);
            Node.Reach = WakeNodeReachDouble{};
            if(Left.MaxRemainingSleep > 0.0)
                MergeWakeNodeReach(Node.Reach, Left.Reach);
            if(Right.MaxRemainingSleep > 0.0)
                MergeWakeNodeReach(Node.Reach, Right.Reach);
        }
    }
}

std::uint8_t WakeEventTierKey(std::uint64_t const EventTick)
{
    if(EventTick == 0)
        return 64;
    std::uint8_t Bit = 0;
    std::uint64_t Value = EventTick;
    while((Value & 1ULL) == 0ULL)
    {
        Value >>= 1;
        ++Bit;
    }
    return Bit;
}

struct WakeDistributedRouteSlot
{
    std::uint8_t TierKey = 255;
    std::uint64_t LastUsedOrder = 0;
    std::uint64_t CachedBvhNodeCount = 0;
    std::uint64_t CachedBvhTopologyGen = 0;
    std::uint64_t EventsSinceFullRefresh = 0;
    std::vector<std::uint32_t> LocalFrontierNodes;
    std::vector<std::uint32_t> LocalSkippedActiveNodes;
    std::vector<WakeRankRouteSummary> AllSummaries;
    std::vector<WakeRemoteRouteEntry> RemoteEntries;
    std::vector<WakeRemoteBvhNode> RemoteBvhNodes;
    bool RemoteBvhValid = false;
    bool Valid = false;

    void Invalidate(bool const ReleaseMemory = false)
    {
        Valid = false;
        RemoteBvhValid = false;
        TierKey = 255;
        CachedBvhNodeCount = 0;
        CachedBvhTopologyGen = 0;
        EventsSinceFullRefresh = 0;
        LocalFrontierNodes.clear();
        LocalSkippedActiveNodes.clear();
        if(ReleaseMemory)
        {
            std::vector<std::uint32_t>().swap(LocalFrontierNodes);
            std::vector<std::uint32_t>().swap(LocalSkippedActiveNodes);
            std::vector<WakeRankRouteSummary>().swap(AllSummaries);
            std::vector<WakeRemoteRouteEntry>().swap(RemoteEntries);
            std::vector<WakeRemoteBvhNode>().swap(RemoteBvhNodes);
        }
    }
};

// Multi-tier LRU route cache (file-local; 0 B persistent class/struct growth):
// ITS cycles deterministically through 2-5 binary event tiers (b30, b31, b32,
// b33, b34), each with its own passive shell set.  Keeping one slot per active
// tier eliminates 1-slot ping-pong thrashing (81/81 full 1.8 MB Allgathers ->
// ~4 cold Allgathers per AMR super-cycle) with 100% bit-exact deadlines.
struct WakeDistributedRouteCache
{
    static constexpr std::size_t MaxTierSlots = 5;
    Simulation::IndividualWakeFastCache const* Owner = nullptr;
    int RankCount = 0;
    int LocalRank = -1;
    std::uint64_t OwnershipEpoch = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t LocalBvhTopologyGen = 1;
    std::uint64_t UseCounter = 0;
    std::array<WakeDistributedRouteSlot, MaxTierSlots> Slots;

    void Invalidate(void)
    {
        Owner = nullptr;
        RankCount = 0;
        LocalRank = -1;
        OwnershipEpoch = std::numeric_limits<std::uint64_t>::max();
        ++LocalBvhTopologyGen;
        UseCounter = 0;
        for(WakeDistributedRouteSlot& Slot : Slots)
            Slot.Invalidate(true);
    }

    void EnsureEpoch(Simulation::IndividualWakeFastCache const* const InOwner,
                     int const InRankCount, int const InLocalRank,
                     std::uint64_t const InOwnershipEpoch)
    {
        if(Owner != InOwner || RankCount != InRankCount ||
           LocalRank != InLocalRank || OwnershipEpoch != InOwnershipEpoch)
        {
            Invalidate();
            Owner = InOwner;
            RankCount = InRankCount;
            LocalRank = InLocalRank;
            OwnershipEpoch = InOwnershipEpoch;
        }
    }

    WakeDistributedRouteSlot& SelectSlot(std::uint8_t const TierKey)
    {
        ++UseCounter;
        for(WakeDistributedRouteSlot& Slot : Slots)
        {
            if(Slot.Valid && Slot.TierKey == TierKey)
            {
                Slot.LastUsedOrder = UseCounter;
                return Slot;
            }
        }
        std::size_t Victim = 0;
        for(std::size_t i = 0; i < MaxTierSlots; ++i)
        {
            if(!Slots[i].Valid)
            {
                Victim = i;
                break;
            }
            if(Slots[i].LastUsedOrder < Slots[Victim].LastUsedOrder)
                Victim = i;
        }
        Slots[Victim].Invalidate(false);
        Slots[Victim].TierKey = TierKey;
        Slots[Victim].LastUsedOrder = UseCounter;
        return Slots[Victim];
    }
};

WakeDistributedRouteCache& WakeDistributedCacheInstance(void)
{
    static WakeDistributedRouteCache Instance;
    return Instance;
}

void QueryRemoteRouteBvh(WakeSourceBox const& QueryBox,
                         std::vector<WakeRemoteBvhNode> const& Nodes,
                         std::vector<std::uint32_t>& CandidateEntries)
{
    CandidateEntries.clear();
    if(Nodes.empty() || !WakeBoxCanReachBox(QueryBox, Nodes[0], Nodes[0].Reach))
        return;
    std::array<std::uint32_t, 128> Stack{};
    std::size_t Top = 0;
    Stack[Top++] = 0;
    while(Top > 0)
    {
        WakeRemoteBvhNode const& Node = Nodes[Stack[--Top]];
        if(!WakeBoxCanReachBox(QueryBox, Node, Node.Reach))
            continue;
        if(Node.IsLeaf != 0)
        {
            for(std::uint32_t k = 0; k < Node.RightOrCount; ++k)
                CandidateEntries.push_back(Node.LeftOrStart + k);
        }
        else
        {
            Stack[Top++] = Node.RightOrCount;
            Stack[Top++] = Node.LeftOrStart;
        }
    }
}

void PostChunkedBytesIrecv(char* const Buffer, std::size_t const TotalBytes,
                           int const SourceRank, int const Tag, MPI_Comm const Comm,
                           std::vector<MPI_Request>& Requests)
{
    constexpr std::size_t MaxChunk = static_cast<std::size_t>(std::numeric_limits<int>::max());
    std::size_t Offset = 0;
    while(Offset < TotalBytes)
    {
        int const Chunk = static_cast<int>(std::min(TotalBytes - Offset, MaxChunk));
        MPI_Request Req;
        MPI_Irecv(Buffer + Offset, Chunk, MPI_BYTE, SourceRank, Tag, Comm, &Req);
        Requests.push_back(Req);
        Offset += static_cast<std::size_t>(Chunk);
    }
}

void PostChunkedBytesIsend(char const* const Buffer, std::size_t const TotalBytes,
                           int const DestRank, int const Tag, MPI_Comm const Comm,
                           std::vector<MPI_Request>& Requests)
{
    constexpr std::size_t MaxChunk = static_cast<std::size_t>(std::numeric_limits<int>::max());
    std::size_t Offset = 0;
    while(Offset < TotalBytes)
    {
        int const Chunk = static_cast<int>(std::min(TotalBytes - Offset, MaxChunk));
        MPI_Request Req;
        MPI_Isend(Buffer + Offset, Chunk, MPI_BYTE, DestRank, Tag, Comm, &Req);
        Requests.push_back(Req);
        Offset += static_cast<std::size_t>(Chunk);
    }
}

// 2-level node-hierarchical communicator topology for wake collectives (0 B
// persistent class/struct growth).  Attached via MPI_Comm_create_keyval /
// MPI_Comm_set_attr on MPI_COMM_SELF (for MPI_COMM_WORLD, guaranteed by
// MPI-3.1 §8.7.1 to run at the very start of MPI_Finalize before MPI teardown)
// or directly on custom communicators so NodeComm and LeaderComm are always
// freed cleanly before MPI_Finalize().
struct WakeHierarchicalCommTopology
{
    MPI_Comm NodeComm = MPI_COMM_NULL;
    MPI_Comm LeaderComm = MPI_COMM_NULL;
    int WorldSize = 0;
    int WorldRank = 0;
    int NodeSize = 0;
    int NodeRank = 0;
    int LeaderSize = 0;
    int NodeId = -1;
    bool Valid = false;
    bool ContiguousWorldOrder = false;
    std::vector<int> NodeWorldRanks;
    std::vector<int> GroupedToWorld;
    std::vector<int> LeaderNodeSizes;
    std::vector<int> LeaderNodeOffsets;
};

int WakeHierarchicalCommDeleteFn(MPI_Comm, int, void* AttributeVal, void*)
{
    auto* const Topo = static_cast<WakeHierarchicalCommTopology*>(AttributeVal);
    if(Topo != nullptr)
    {
        int Finalized = 0;
        MPI_Finalized(&Finalized);
        if(!Finalized)
        {
            if(Topo->LeaderComm != MPI_COMM_NULL)
                MPI_Comm_free(&Topo->LeaderComm);
            if(Topo->NodeComm != MPI_COMM_NULL)
                MPI_Comm_free(&Topo->NodeComm);
        }
        delete Topo;
    }
    return MPI_SUCCESS;
}

WakeHierarchicalCommTopology const* GetWakeHierarchicalCommTopology(MPI_Comm const Comm)
{
    if(Comm == MPI_COMM_SELF)
        return nullptr;
    static int Keyval = MPI_KEYVAL_INVALID;
    if(Keyval == MPI_KEYVAL_INVALID)
    {
        if(MPI_Comm_create_keyval(MPI_COMM_NULL_COPY_FN, WakeHierarchicalCommDeleteFn,
                                  &Keyval, nullptr) != MPI_SUCCESS)
            return nullptr;
    }
    MPI_Comm const AttrHost = (Comm == MPI_COMM_WORLD) ? MPI_COMM_SELF : Comm;
    void* Existing = nullptr;
    int Found = 0;
    if(MPI_Comm_get_attr(AttrHost, Keyval, &Existing, &Found) == MPI_SUCCESS && Found != 0)
        return static_cast<WakeHierarchicalCommTopology const*>(Existing);

    auto* const Topo = new WakeHierarchicalCommTopology();
    MPI_Comm_size(Comm, &Topo->WorldSize);
    MPI_Comm_rank(Comm, &Topo->WorldRank);
    int LocalNodeSplitOk = 0;
    if(Topo->WorldSize > 1 &&
       MPI_Comm_split_type(Comm, MPI_COMM_TYPE_SHARED, Topo->WorldRank,
                           MPI_INFO_NULL, &Topo->NodeComm) == MPI_SUCCESS &&
       Topo->NodeComm != MPI_COMM_NULL)
    {
        LocalNodeSplitOk = 1;
    }
    int GlobalNodeSplitOk = LocalNodeSplitOk;
    if(Topo->WorldSize > 1)
        MPI_Allreduce(MPI_IN_PLACE, &GlobalNodeSplitOk, 1, MPI_INT, MPI_LAND, Comm);
    if(GlobalNodeSplitOk != 0)
    {
        MPI_Comm_size(Topo->NodeComm, &Topo->NodeSize);
        MPI_Comm_rank(Topo->NodeComm, &Topo->NodeRank);
        Topo->NodeWorldRanks.resize(static_cast<std::size_t>(Topo->NodeSize));
        MPI_Allgather(&Topo->WorldRank, 1, MPI_INT,
                      Topo->NodeWorldRanks.data(), 1, MPI_INT, Topo->NodeComm);

        MPI_Comm_split(Comm, Topo->NodeRank == 0 ? 0 : MPI_UNDEFINED,
                       Topo->WorldRank, &Topo->LeaderComm);
        int NodeMeta[2] = {0, -1};
        if(Topo->NodeRank == 0 && Topo->LeaderComm != MPI_COMM_NULL)
        {
            MPI_Comm_size(Topo->LeaderComm, &NodeMeta[0]);
            MPI_Comm_rank(Topo->LeaderComm, &NodeMeta[1]);
        }
        MPI_Bcast(NodeMeta, 2, MPI_INT, 0, Topo->NodeComm);
        Topo->LeaderSize = NodeMeta[0];
        Topo->NodeId = NodeMeta[1];

        if(Topo->LeaderSize >= 1 && Topo->NodeId >= 0 && Topo->NodeId < Topo->LeaderSize)
        {
            Topo->LeaderNodeSizes.resize(static_cast<std::size_t>(Topo->LeaderSize), 0);
            Topo->LeaderNodeOffsets.resize(static_cast<std::size_t>(Topo->LeaderSize), 0);
            Topo->GroupedToWorld.resize(static_cast<std::size_t>(Topo->WorldSize), -1);
            if(Topo->NodeRank == 0)
            {
                MPI_Allgather(&Topo->NodeSize, 1, MPI_INT,
                              Topo->LeaderNodeSizes.data(), 1, MPI_INT, Topo->LeaderComm);
                int Offset = 0;
                for(int k = 0; k < Topo->LeaderSize; ++k)
                {
                    Topo->LeaderNodeOffsets[static_cast<std::size_t>(k)] = Offset;
                    Offset += Topo->LeaderNodeSizes[static_cast<std::size_t>(k)];
                }
                if(Offset == Topo->WorldSize)
                {
                    MPI_Allgatherv(Topo->NodeWorldRanks.data(), Topo->NodeSize, MPI_INT,
                                   Topo->GroupedToWorld.data(), Topo->LeaderNodeSizes.data(),
                                   Topo->LeaderNodeOffsets.data(), MPI_INT, Topo->LeaderComm);
                }
            }
            MPI_Bcast(Topo->LeaderNodeSizes.data(), Topo->LeaderSize, MPI_INT, 0, Topo->NodeComm);
            MPI_Bcast(Topo->GroupedToWorld.data(), Topo->WorldSize, MPI_INT, 0, Topo->NodeComm);

            int SumSizes = 0;
            for(int k = 0; k < Topo->LeaderSize; ++k)
            {
                Topo->LeaderNodeOffsets[static_cast<std::size_t>(k)] = SumSizes;
                SumSizes += Topo->LeaderNodeSizes[static_cast<std::size_t>(k)];
            }
            bool MappingValid = (SumSizes == Topo->WorldSize);
            bool Contiguous = MappingValid;
            std::vector<unsigned char> Seen(static_cast<std::size_t>(Topo->WorldSize), 0);
            for(int g = 0; MappingValid && g < Topo->WorldSize; ++g)
            {
                int const wr = Topo->GroupedToWorld[static_cast<std::size_t>(g)];
                if(wr < 0 || wr >= Topo->WorldSize || Seen[static_cast<std::size_t>(wr)] != 0)
                    MappingValid = false;
                else
                {
                    Seen[static_cast<std::size_t>(wr)] = 1;
                    if(wr != g)
                        Contiguous = false;
                }
            }
            Topo->ContiguousWorldOrder = Contiguous;
            Topo->Valid = MappingValid;
        }
    }

    int ValidAll = Topo->Valid ? 1 : 0;
    if(Topo->WorldSize > 1)
        MPI_Allreduce(MPI_IN_PLACE, &ValidAll, 1, MPI_INT, MPI_LAND, Comm);
    Topo->Valid = (ValidAll != 0);
    if(!Topo->Valid)
    {
        if(Topo->LeaderComm != MPI_COMM_NULL)
            MPI_Comm_free(&Topo->LeaderComm);
        if(Topo->NodeComm != MPI_COMM_NULL)
            MPI_Comm_free(&Topo->NodeComm);
        Topo->LeaderComm = MPI_COMM_NULL;
        Topo->NodeComm = MPI_COMM_NULL;
        Topo->ContiguousWorldOrder = false;
    }
    int LocalAttrOk = (MPI_Comm_set_attr(AttrHost, Keyval, Topo) == MPI_SUCCESS) ? 1 : 0;
    int GlobalAttrOk = LocalAttrOk;
    if(Topo->WorldSize > 1)
        MPI_Allreduce(MPI_IN_PLACE, &GlobalAttrOk, 1, MPI_INT, MPI_LAND, Comm);
    if(GlobalAttrOk == 0)
    {
        if(LocalAttrOk != 0)
            MPI_Comm_delete_attr(AttrHost, Keyval);
        else
            WakeHierarchicalCommDeleteFn(AttrHost, Keyval, Topo, nullptr);
        return nullptr;
    }
    return Topo;
}

void WakeHierarchicalAllgatherBytes(void const* const SendBuf, void* const RecvBuf,
                                    int const CountBytes, MPI_Comm const Comm)
{
    if(CountBytes <= 0)
        return;
    WakeHierarchicalCommTopology const* const Topo = GetWakeHierarchicalCommTopology(Comm);
    if(Topo == nullptr || !Topo->Valid || Topo->WorldSize <= 1 ||
       static_cast<std::uint64_t>(Topo->WorldSize) * static_cast<std::uint64_t>(CountBytes) >
           static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
    {
        MPI_Allgather(SendBuf, CountBytes, MPI_BYTE, RecvBuf, CountBytes, MPI_BYTE, Comm);
        return;
    }
    if(Topo->LeaderSize == 1 && Topo->ContiguousWorldOrder)
    {
        MPI_Allgather(SendBuf, CountBytes, MPI_BYTE, RecvBuf, CountBytes, MPI_BYTE, Topo->NodeComm);
        return;
    }

    std::size_t const UnitBytes = static_cast<std::size_t>(CountBytes);
    std::size_t const TotalBytes = static_cast<std::size_t>(Topo->WorldSize) * UnitBytes;
    thread_local std::vector<char> Scratch;
    struct ScratchCapGuard
    {
        std::vector<char>& Buf;
        ~ScratchCapGuard()
        {
            if(Buf.capacity() > 8u * 1024u * 1024u)
                std::vector<char>().swap(Buf);
        }
    } const ScratchGuard{Scratch};
    char* const GatherDest = Topo->ContiguousWorldOrder ?
        static_cast<char*>(RecvBuf) :
        (Scratch.resize(TotalBytes), Scratch.data());
    std::size_t const MyNodeOffsetBytes =
        static_cast<std::size_t>(Topo->LeaderNodeOffsets[static_cast<std::size_t>(Topo->NodeId)]) * UnitBytes;

    MPI_Gather(SendBuf, CountBytes, MPI_BYTE,
               Topo->NodeRank == 0 ? (GatherDest + MyNodeOffsetBytes) : nullptr,
               CountBytes, MPI_BYTE, 0, Topo->NodeComm);

    if(Topo->NodeRank == 0)
    {
        std::vector<int> LeaderCounts(static_cast<std::size_t>(Topo->LeaderSize));
        std::vector<int> LeaderDispls(static_cast<std::size_t>(Topo->LeaderSize));
        for(int k = 0; k < Topo->LeaderSize; ++k)
        {
            LeaderCounts[static_cast<std::size_t>(k)] =
                Topo->LeaderNodeSizes[static_cast<std::size_t>(k)] * CountBytes;
            LeaderDispls[static_cast<std::size_t>(k)] =
                Topo->LeaderNodeOffsets[static_cast<std::size_t>(k)] * CountBytes;
        }
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_BYTE,
                       GatherDest, LeaderCounts.data(), LeaderDispls.data(),
                       MPI_BYTE, Topo->LeaderComm);
    }

    MPI_Bcast(GatherDest, static_cast<int>(TotalBytes), MPI_BYTE, 0, Topo->NodeComm);

    if(!Topo->ContiguousWorldOrder)
    {
        char* const Dest = static_cast<char*>(RecvBuf);
        for(int g = 0; g < Topo->WorldSize; ++g)
        {
            int const wr = Topo->GroupedToWorld[static_cast<std::size_t>(g)];
            std::memcpy(Dest + static_cast<std::size_t>(wr) * UnitBytes,
                        GatherDest + static_cast<std::size_t>(g) * UnitBytes,
                        UnitBytes);
        }
    }
}

void WakeHierarchicalAllgathervDirtySummaries(
    WakeRankRouteSummary const* const LocalSummary, bool const LocalDirty,
    WakeRankRouteSummary* const DirtySummaries, int const SummaryBytes,
    int const DirtyCount, std::vector<WakeSleepDelta> const& AllDeltas,
    MPI_Comm const Comm)
{
    if(DirtyCount <= 0 || SummaryBytes <= 0)
        return;
    WakeHierarchicalCommTopology const* const Topo = GetWakeHierarchicalCommTopology(Comm);
    std::uint64_t const TotalBytesU64 =
        static_cast<std::uint64_t>(DirtyCount) * static_cast<std::uint64_t>(SummaryBytes);
    auto FallbackFlat = [&]()
    {
        int RankCount = 0;
        MPI_Comm_size(Comm, &RankCount);
        std::vector<int> RecvCounts(static_cast<std::size_t>(RankCount), 0);
        std::vector<int> RecvDispls(static_cast<std::size_t>(RankCount), 0);
        int ByteOffset = 0;
        for(int r = 0; r < RankCount; ++r)
        {
            RecvDispls[static_cast<std::size_t>(r)] = ByteOffset;
            if((AllDeltas[static_cast<std::size_t>(r)].Flags & 2u) != 0u)
            {
                RecvCounts[static_cast<std::size_t>(r)] = SummaryBytes;
                ByteOffset += SummaryBytes;
            }
        }
        MPI_Allgatherv(LocalSummary, LocalDirty ? SummaryBytes : 0, MPI_BYTE,
                       DirtySummaries, RecvCounts.data(), RecvDispls.data(),
                       MPI_BYTE, Comm);
    };

    if(Topo == nullptr || !Topo->Valid || Topo->WorldSize <= 1 ||
       AllDeltas.size() != static_cast<std::size_t>(Topo->WorldSize) ||
       TotalBytesU64 > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
    {
        FallbackFlat();
        return;
    }

    if(Topo->LeaderSize == 1 && Topo->ContiguousWorldOrder)
    {
        std::vector<int> RecvCounts(static_cast<std::size_t>(Topo->NodeSize), 0);
        std::vector<int> RecvDispls(static_cast<std::size_t>(Topo->NodeSize), 0);
        int ByteOffset = 0;
        for(int r = 0; r < Topo->NodeSize; ++r)
        {
            RecvDispls[static_cast<std::size_t>(r)] = ByteOffset;
            if((AllDeltas[static_cast<std::size_t>(r)].Flags & 2u) != 0u)
            {
                RecvCounts[static_cast<std::size_t>(r)] = SummaryBytes;
                ByteOffset += SummaryBytes;
            }
        }
        MPI_Allgatherv(LocalSummary, LocalDirty ? SummaryBytes : 0, MPI_BYTE,
                       DirtySummaries, RecvCounts.data(), RecvDispls.data(),
                       MPI_BYTE, Topo->NodeComm);
        return;
    }

    std::vector<int> LeaderDirtyBytes(static_cast<std::size_t>(Topo->LeaderSize), 0);
    std::vector<int> LeaderDirtyDispls(static_cast<std::size_t>(Topo->LeaderSize), 0);
    int TotalGroupedBytes = 0;
    for(int k = 0; k < Topo->LeaderSize; ++k)
    {
        LeaderDirtyDispls[static_cast<std::size_t>(k)] = TotalGroupedBytes;
        int const Base = Topo->LeaderNodeOffsets[static_cast<std::size_t>(k)];
        int const Size = Topo->LeaderNodeSizes[static_cast<std::size_t>(k)];
        int NodeDirty = 0;
        for(int j = 0; j < Size; ++j)
        {
            int const wr = Topo->GroupedToWorld[static_cast<std::size_t>(Base + j)];
            if((AllDeltas[static_cast<std::size_t>(wr)].Flags & 2u) != 0u)
                ++NodeDirty;
        }
        LeaderDirtyBytes[static_cast<std::size_t>(k)] = NodeDirty * SummaryBytes;
        TotalGroupedBytes += LeaderDirtyBytes[static_cast<std::size_t>(k)];
    }
    if(static_cast<std::uint64_t>(TotalGroupedBytes) != TotalBytesU64)
    {
        FallbackFlat();
        return;
    }

    thread_local std::vector<char> Scratch;
    struct DirtyScratchCapGuard
    {
        std::vector<char>& Buf;
        ~DirtyScratchCapGuard()
        {
            if(Buf.capacity() > 8u * 1024u * 1024u)
                std::vector<char>().swap(Buf);
        }
    } const DirtyScratchGuard{Scratch};
    char* const GatherDest = Topo->ContiguousWorldOrder ?
        reinterpret_cast<char*>(DirtySummaries) :
        (Scratch.resize(static_cast<std::size_t>(TotalGroupedBytes)), Scratch.data());

    std::vector<int> NodeRecvCounts;
    std::vector<int> NodeRecvDispls;
    if(Topo->NodeRank == 0)
    {
        NodeRecvCounts.assign(static_cast<std::size_t>(Topo->NodeSize), 0);
        NodeRecvDispls.assign(static_cast<std::size_t>(Topo->NodeSize), 0);
        int LocalByteOffset = 0;
        for(int nr = 0; nr < Topo->NodeSize; ++nr)
        {
            int const wr = Topo->NodeWorldRanks[static_cast<std::size_t>(nr)];
            NodeRecvDispls[static_cast<std::size_t>(nr)] = LocalByteOffset;
            if((AllDeltas[static_cast<std::size_t>(wr)].Flags & 2u) != 0u)
            {
                NodeRecvCounts[static_cast<std::size_t>(nr)] = SummaryBytes;
                LocalByteOffset += SummaryBytes;
            }
        }
    }

    int const MyLeaderBytes = LeaderDirtyBytes[static_cast<std::size_t>(Topo->NodeId)];
    int const MyLeaderDispl = LeaderDirtyDispls[static_cast<std::size_t>(Topo->NodeId)];
    char* const NodeGatherBuf = (Topo->NodeRank == 0) ?
        (MyLeaderBytes > 0 ? (GatherDest + MyLeaderDispl) : GatherDest) : nullptr;
    MPI_Gatherv(LocalSummary, LocalDirty ? SummaryBytes : 0, MPI_BYTE,
                NodeGatherBuf,
                Topo->NodeRank == 0 ? NodeRecvCounts.data() : nullptr,
                Topo->NodeRank == 0 ? NodeRecvDispls.data() : nullptr,
                MPI_BYTE, 0, Topo->NodeComm);

    if(Topo->NodeRank == 0)
    {
        MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_BYTE,
                       GatherDest, LeaderDirtyBytes.data(), LeaderDirtyDispls.data(),
                       MPI_BYTE, Topo->LeaderComm);
    }

    MPI_Bcast(GatherDest, TotalGroupedBytes, MPI_BYTE, 0, Topo->NodeComm);

    if(!Topo->ContiguousWorldOrder)
    {
        std::vector<int> WorldDirtyOrdinal(static_cast<std::size_t>(Topo->WorldSize), -1);
        int Ord = 0;
        for(int r = 0; r < Topo->WorldSize; ++r)
            if((AllDeltas[static_cast<std::size_t>(r)].Flags & 2u) != 0u)
                WorldDirtyOrdinal[static_cast<std::size_t>(r)] = Ord++;
        std::size_t const UnitBytes = static_cast<std::size_t>(SummaryBytes);
        int GroupedOrd = 0;
        for(int g = 0; g < Topo->WorldSize; ++g)
        {
            int const wr = Topo->GroupedToWorld[static_cast<std::size_t>(g)];
            int const DestOrd = WorldDirtyOrdinal[static_cast<std::size_t>(wr)];
            if(DestOrd >= 0)
            {
                std::memcpy(reinterpret_cast<char*>(DirtySummaries) +
                                static_cast<std::size_t>(DestOrd) * UnitBytes,
                            GatherDest + static_cast<std::size_t>(GroupedOrd) * UnitBytes,
                            UnitBytes);
                ++GroupedOrd;
            }
        }
    }
}
#endif

// Fast individual wake limiter using fused prepare reductions, self-verifying sound-speed caching,
// spatial-midpoint leaf-32 passive-target BVH with O(N) refit + dynamic sleep tightening, pre-exchange local
// evaluation, 32-sub-box reach-scored float routing summaries with dual-tree source/remote BVH routing, and
// flat-buffer concurrent non-blocking MPI exchange (falling back to DistributedOctTree on periodic full sweeps).
IndividualFullSourceSweepReport LimitIndividualTreeWakeTimeStepsFast(
    IndividualStepContext const& context,
    Tessellation3D const& tess,
    std::vector<ComputationalCell3D> const& cells,
    EquationOfState const& eos,
    std::vector<std::shared_ptr<PhysicsStep>> const& physics,
    std::vector<CellTimeState> const& scheduler_states,
    std::vector<double> const& physical_time_step_limits,
    std::vector<double>& signal_wake_deadlines,
    std::uint64_t const last_full_source_sweep_tick,
    std::uint64_t const full_source_sweep_interval_minimum_steps,
    Simulation::IndividualWakeFastCache& Cache,
    std::uint64_t const OwnershipEpoch,
    std::uint8_t const sweep_anchor_bin = 0)
{
    auto const wake_start = std::chrono::steady_clock::now();
    IndividualFullSourceSweepReport report;
    bool hydrodynamic_signal = false;
    std::vector<Vector3D> cell_centroids;
    std::vector<IndividualSignalSource> sources;
    std::vector<double> remaining_sleep;
    std::vector<std::size_t> signal_source_indices;
    signal_source_indices.reserve(context.active_indices.size());
    std::uint64_t local_minimum_occupied_bin = std::numeric_limits<std::uint64_t>::max();
    double local_maximum_remaining_sleep = 0.0;
    std::string local_failure;

    try
    {
        if(scheduler_states.size() != cells.size() ||
           context.active_mask.size() != cells.size() ||
           physical_time_step_limits.size() < cells.size() ||
           signal_wake_deadlines.size() < cells.size())
            throw std::logic_error("individual wake canonical state size mismatch");
        if(cells.size() > std::numeric_limits<std::uint32_t>::max())
            throw std::overflow_error("individual wake cell count exceeds 32-bit index range");
        if(!std::isfinite(context.time_quantum) || context.time_quantum <= 0)
            throw std::runtime_error("invalid time quantum in individual wake tree");
        if(full_source_sweep_interval_minimum_steps == 0 ||
           last_full_source_sweep_tick > context.event_tick ||
           sweep_anchor_bin > 62)
            throw std::logic_error("invalid individual full-source sweep cadence");

        for(std::shared_ptr<PhysicsStep> const& step : physics)
            hydrodynamic_signal = hydrodynamic_signal || step->contributesIndividualHydrodynamicSignal();

        for(std::size_t const source_index : context.active_indices)
        {
            if(source_index >= scheduler_states.size())
                throw std::out_of_range("individual wake source index is out of range");
            CellTimeState const& source_state = scheduler_states[source_index];
            if(source_state.time_bin > 62 || source_state.begin_tick > context.event_tick)
                throw std::logic_error("invalid individual wake source scheduler state");
            std::uint64_t const completed_ticks = context.event_tick - source_state.begin_tick;
            std::uint64_t const physical_ticks = std::uint64_t(1) << source_state.time_bin;
            if(source_state.end_tick == context.event_tick &&
               completed_ticks >= physical_ticks)
                signal_source_indices.push_back(source_index);
        }

        remaining_sleep.assign(cells.size(), 0.0);
        for(std::size_t target = 0; target < cells.size(); ++target)
        {
            if(scheduler_states[target].cell_id != cells[target].ID)
                throw std::logic_error("individual wake scheduler state order mismatch");
            if(scheduler_states[target].time_bin > 62)
                throw std::logic_error("invalid occupied bin in individual wake tree");
            local_minimum_occupied_bin = std::min(
                local_minimum_occupied_bin, static_cast<std::uint64_t>(scheduler_states[target].time_bin));
            if(context.isActive(target))
                continue;
            if(scheduler_states[target].end_tick <= context.event_tick)
                throw std::logic_error("inactive individual cell has no future wake tick");
            double deadline = context.time_quantum *
                static_cast<double>(scheduler_states[target].end_tick - context.event_tick);
            double const proposed_limit = physical_time_step_limits[target];
            if(!(std::isinf(proposed_limit) && proposed_limit > 0))
            {
                if(!std::isfinite(proposed_limit) || proposed_limit <= 0)
                    throw std::runtime_error("invalid inactive timestep limit in wake tree");
                deadline = std::min(deadline, proposed_limit);
            }
            if(!std::isfinite(deadline) || deadline <= 0)
                throw std::runtime_error("invalid inactive deadline in wake tree");
            remaining_sleep[target] = deadline;
            local_maximum_remaining_sleep = std::max(local_maximum_remaining_sleep, deadline);
        }
    }
    catch(std::exception const& error)
    {
        local_failure = error.what();
    }
    catch(...)
    {
        local_failure = "unknown failure preparing individual wake deadlines";
    }

    report.local_signal_sources = static_cast<std::uint64_t>(signal_source_indices.size());
    std::uint64_t minimum_occupied_bin = local_minimum_occupied_bin;
    std::uint64_t maximum_local_source_count = 0;
    double maximum_remaining_sleep = local_maximum_remaining_sleep;
    bool full_source_sweep = false;
    std::uint64_t elapsed_minimum_steps = 0;

#ifdef RICH_MPI
    constexpr std::uint64_t MaxU64 = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t const anchor_bin_u64 = static_cast<std::uint64_t>(sweep_anchor_bin);
    std::uint64_t PrepareFlags[13] = {
        local_failure.empty() ? 0u : 1u,
        hydrodynamic_signal ? 1u : 0u,
        hydrodynamic_signal ? 0u : 1u,
        MaxU64 - local_minimum_occupied_bin,
        last_full_source_sweep_tick,
        MaxU64 - last_full_source_sweep_tick,
        full_source_sweep_interval_minimum_steps,
        MaxU64 - full_source_sweep_interval_minimum_steps,
        static_cast<std::uint64_t>(signal_source_indices.size()),
        static_cast<std::uint64_t>(cells.size()),
        NonNegativeFiniteDoubleToOrderedU64(local_maximum_remaining_sleep),
        anchor_bin_u64,
        MaxU64 - anchor_bin_u64};
    MPI_Allreduce(MPI_IN_PLACE, PrepareFlags, 13, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
    if(PrepareFlags[0] != 0)
    {
        if(local_failure.empty())
            local_failure = "individual wake deadlines failed on another MPI rank";
        throw std::runtime_error(local_failure);
    }
    if(PrepareFlags[1] != 0 && PrepareFlags[2] != 0)
        throw std::runtime_error("individual hydro wake mode differs across MPI ranks");
    if(!hydrodynamic_signal)
    {
        report.prepare_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wake_start).count();
        return report;
    }
    if(PrepareFlags[4] != MaxU64 - PrepareFlags[5] ||
       PrepareFlags[6] != MaxU64 - PrepareFlags[7] ||
       PrepareFlags[11] != MaxU64 - PrepareFlags[12])
        throw std::runtime_error("individual full-source sweep cadence differs across MPI ranks");
    minimum_occupied_bin = MaxU64 - PrepareFlags[3];
    if(minimum_occupied_bin > 62)
        throw std::logic_error("individual full-source sweep found no occupied time bin");
    std::uint64_t const cadence_floor =
        std::min<std::uint64_t>(anchor_bin_u64, minimum_occupied_bin + 1);
    std::uint64_t const cadence_bin = std::max(minimum_occupied_bin, cadence_floor);
    std::uint64_t const elapsed_ticks = context.event_tick - last_full_source_sweep_tick;
    std::uint64_t const minimum_bin_ticks = std::uint64_t(1) << cadence_bin;
    elapsed_minimum_steps = elapsed_ticks / minimum_bin_ticks;
    full_source_sweep = elapsed_minimum_steps >= full_source_sweep_interval_minimum_steps;
    maximum_local_source_count = full_source_sweep ? PrepareFlags[9] : PrepareFlags[8];
    maximum_remaining_sleep = OrderedU64ToNonNegativeDouble(PrepareFlags[10]);
#else
    if(!local_failure.empty())
        throw std::runtime_error(local_failure);
    if(!hydrodynamic_signal)
    {
        report.prepare_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wake_start).count();
        return report;
    }
    if(minimum_occupied_bin > 62)
        throw std::logic_error("individual full-source sweep found no occupied time bin");
    std::uint64_t const cadence_floor = std::min<std::uint64_t>(
        static_cast<std::uint64_t>(sweep_anchor_bin),
        minimum_occupied_bin + 1);
    std::uint64_t const cadence_bin = std::max(minimum_occupied_bin, cadence_floor);
    std::uint64_t const elapsed_ticks = context.event_tick - last_full_source_sweep_tick;
    std::uint64_t const minimum_bin_ticks = std::uint64_t(1) << cadence_bin;
    elapsed_minimum_steps = elapsed_ticks / minimum_bin_ticks;
    full_source_sweep = elapsed_minimum_steps >= full_source_sweep_interval_minimum_steps;
    maximum_local_source_count = static_cast<std::uint64_t>(
        full_source_sweep ? cells.size() : signal_source_indices.size());
#endif

    if(maximum_local_source_count == 0)
    {
        report.prepare_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wake_start).count();
        return report;
    }

    if(full_source_sweep)
    {
        // Periodic full-source sweeps turn all owned cells into sources, where DistributedOctTree routing avoids
        // coarse multi-box false positives (~12-17x fewer routed records and lower peak RSS on 256 ranks).
        Cache.BvhEventsSinceRebuild = WakeBvhRebuildInterval;
#ifdef RICH_MPI
        WakeDistributedCacheInstance().Invalidate();
#endif
        return limitIndividualTreeWakeTimeSteps(
            context, tess, cells, eos, physics, scheduler_states, physical_time_step_limits,
            signal_wake_deadlines, last_full_source_sweep_tick, full_source_sweep_interval_minimum_steps,
            sweep_anchor_bin);
    }

    if(maximum_remaining_sleep <= 0.0)
    {
        report.prepare_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wake_start).count();
        return report;
    }

    auto wake_phase_start = std::chrono::steady_clock::now();
    report.prepare_seconds = std::chrono::duration<double>(wake_phase_start - wake_start).count();

    local_failure.clear();
    try
    {
        for(std::shared_ptr<PhysicsStep> const& step : physics)
        {
            std::vector<Vector3D> step_centroids;
            if(step->getIndividualCellCentroids(step_centroids))
            {
                if(step_centroids.size() != cells.size())
                    throw std::logic_error("individual cell centroid count mismatch");
                if(cell_centroids.empty())
                    cell_centroids = std::move(step_centroids);
                else if(cell_centroids != step_centroids)
                    throw std::logic_error("individual cell centroid providers disagree");
            }
        }
        if(cell_centroids.empty())
        {
            if(tess.GetPointNo() != cells.size())
                throw std::logic_error("individual cell centroids unavailable on partial mesh");
            cell_centroids.resize(cells.size());
            for(std::size_t cell = 0; cell < cells.size(); ++cell)
                cell_centroids[cell] = tess.GetCellCM(cell);
        }

        std::size_t const CellCount = cells.size();
        std::size_t const ActiveTracerCount = std::min<std::size_t>(
            ComputationalCell3D::tracerNames.size(), MAX_TRACERS);
        bool const SoundSpeedCacheUsable =
            Cache.CachedEos == &eos &&
            Cache.CachedTracerCount == ActiveTracerCount &&
            Cache.SoundSpeedIds.size() == CellCount;
        if(!SoundSpeedCacheUsable)
        {
            Cache.CachedEos = &eos;
            Cache.CachedTracerCount = ActiveTracerCount;
            Cache.SoundSpeedIds.resize(CellCount);
            Cache.SoundSpeedDensity.resize(CellCount);
            Cache.SoundSpeedPressure.resize(CellCount);
            Cache.SoundSpeedTracers.resize(CellCount * ActiveTracerCount);
            Cache.SoundSpeedValues.resize(CellCount);
        }

        sources.resize(CellCount);
        for(std::size_t cell_index = 0; cell_index < CellCount; ++cell_index)
        {
            ComputationalCell3D const& cell = cells[cell_index];
            IndividualSignalSource& source = sources[cell_index];
            source.position = cell_centroids[cell_index];
            source.velocity = cell.velocity;
            source.cell_id = cell.ID;
            if(!std::isfinite(source.position.x) ||
               !std::isfinite(source.position.y) ||
               !std::isfinite(source.position.z) ||
               !std::isfinite(source.velocity.x) ||
               !std::isfinite(source.velocity.y) ||
               !std::isfinite(source.velocity.z) ||
               !std::isfinite(cell.density) || cell.density <= 0)
                throw std::runtime_error("invalid cell state in individual signal tree");

            bool CacheHit = SoundSpeedCacheUsable &&
                Cache.SoundSpeedIds[cell_index] == cell.ID &&
                SameBits(Cache.SoundSpeedDensity[cell_index], cell.density) &&
                SameBits(Cache.SoundSpeedPressure[cell_index], cell.pressure);
            if(CacheHit && ActiveTracerCount > 0)
                CacheHit = std::memcmp(&Cache.SoundSpeedTracers[cell_index * ActiveTracerCount],
                                       cell.tracers.data(),
                                       ActiveTracerCount * sizeof(double)) == 0;
            if(CacheHit)
            {
                source.sound_speed = Cache.SoundSpeedValues[cell_index];
            }
            else
            {
                double const SoundSpeed = eos.dp2c(
                    cell.density, cell.pressure, cell.tracers, ComputationalCell3D::tracerNames);
                if(!std::isfinite(SoundSpeed) || SoundSpeed < 0)
                    throw std::runtime_error("invalid sound speed in individual signal tree");
                source.sound_speed = SoundSpeed;
                Cache.SoundSpeedIds[cell_index] = cell.ID;
                Cache.SoundSpeedDensity[cell_index] = cell.density;
                Cache.SoundSpeedPressure[cell_index] = cell.pressure;
                if(ActiveTracerCount > 0)
                    std::memcpy(&Cache.SoundSpeedTracers[cell_index * ActiveTracerCount],
                                cell.tracers.data(),
                                ActiveTracerCount * sizeof(double));
                Cache.SoundSpeedValues[cell_index] = SoundSpeed;
            }
        }
    }
    catch(std::exception const& error)
    {
        local_failure = error.what();
    }
    catch(...)
    {
        local_failure = "unknown failure preparing individual signal tree";
    }

    report.sources_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - wake_phase_start).count();
    wake_phase_start = std::chrono::steady_clock::now();

    std::vector<double> effective_sleep;
    std::vector<WakeNodeReachDouble> BvhNodeReach;
    std::vector<IndividualWakeSource> local_wake_sources;
#ifdef RICH_MPI
    bool ReusedWakeBvhTopology = false;
#endif
    if(local_failure.empty())
    {
        try
        {
            std::size_t const CellCount = cells.size();
            effective_sleep.resize(CellCount, 0.0);
            for(std::size_t target = 0; target < CellCount; ++target)
            {
                double Sleep = remaining_sleep[target];
                if(Sleep > 0.0)
                {
                    if(std::isfinite(signal_wake_deadlines[target]))
                        Sleep = std::min(Sleep, signal_wake_deadlines[target]);
                    effective_sleep[target] = Sleep <= context.time_quantum ? 0.0 : Sleep;
                }
            }
            bool CanReuseTopology =
                context.active_indices.size() < CellCount &&
                Cache.BvhOwnershipEpoch == OwnershipEpoch &&
                Cache.BvhEventsSinceRebuild < WakeBvhRebuildInterval &&
                !Cache.BvhNodes.empty() &&
                Cache.BvhCellIds.size() == CellCount &&
                Cache.BvhPermutation.size() == CellCount;
            for(std::size_t i = 0; CanReuseTopology && i < CellCount; ++i)
                if(Cache.BvhCellIds[i] != cells[i].ID)
                    CanReuseTopology = false;
#ifdef RICH_MPI
            ReusedWakeBvhTopology = CanReuseTopology;
#endif
            if(CanReuseTopology)
                ++Cache.BvhEventsSinceRebuild;
            else
                BuildWakeBvh(sources, cells, Cache, OwnershipEpoch);
            RefitWakeBvh(sources, effective_sleep, Cache, BvhNodeReach);
        }
        catch(std::exception const& error)
        {
            local_failure = error.what();
        }
        catch(...)
        {
            local_failure = "unknown failure building individual wake BVH";
        }
    }
    report.tree_local_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - wake_phase_start).count();

    // Pre-cluster local sources and evaluate them locally BEFORE broadcasting routing summaries so
    // any passive cell woken by a local neighbor already carries its tightened effective sleep.
    auto const local_eval_start = std::chrono::steady_clock::now();
    if(local_failure.empty() && !signal_source_indices.empty())
    {
        try
        {
            local_wake_sources.resize(signal_source_indices.size());
            for(std::size_t i = 0; i < signal_source_indices.size(); ++i)
                local_wake_sources[i] = makeIndividualWakeSource(sources[signal_source_indices[i]]);
            ClusterWakeSourcesRecursive(0, local_wake_sources.size(), local_wake_sources, 0);

            bool AnyLocalTightened = false;
            std::size_t BatchesSinceRefresh = 0;
            for(std::size_t Offset = 0; Offset < local_wake_sources.size(); Offset += WakeBvhLeafCapacity)
            {
                std::size_t const BatchCount = std::min<std::size_t>(
                    WakeBvhLeafCapacity, local_wake_sources.size() - Offset);
                if(EvaluateWakeBvhBatch(local_wake_sources.data() + Offset, BatchCount, Cache, BvhNodeReach,
                                        sources, effective_sleep, context.time_quantum, signal_wake_deadlines))
                    AnyLocalTightened = true;
                if(AnyLocalTightened && ++BatchesSinceRefresh >= 16)
                {
                    RefreshWakeBvhInternalBounds(Cache, BvhNodeReach);
                    AnyLocalTightened = false;
                    BatchesSinceRefresh = 0;
                }
            }
            if(AnyLocalTightened)
                RefreshWakeBvhInternalBounds(Cache, BvhNodeReach);
        }
        catch(std::exception const& error)
        {
            local_failure = error.what();
        }
        catch(...)
        {
            local_failure = "unknown failure evaluating local individual wake sources";
        }
    }
    report.local_eval_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - local_eval_start).count();
    report.local_route_seconds = report.local_eval_seconds;

#ifdef RICH_MPI
    int rank_count = 1;
    int local_rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &rank_count);
    MPI_Comm_rank(MPI_COMM_WORLD, &local_rank);

    auto const distributed_start = std::chrono::steady_clock::now();
    WakeDistributedRouteCache& RouteCache = WakeDistributedCacheInstance();
    RouteCache.EnsureEpoch(&Cache, rank_count, local_rank, OwnershipEpoch);
    if(!ReusedWakeBvhTopology)
        ++RouteCache.LocalBvhTopologyGen;
    std::uint8_t const EventTierKey = WakeEventTierKey(context.event_tick);
    WakeDistributedRouteSlot& Slot = RouteCache.SelectSlot(EventTierKey);
    bool const LocalHasPassive = local_failure.empty() &&
        !Cache.BvhNodes.empty() && Cache.BvhNodes[0].HasPassive != 0;
    bool const TableMatches =
        Slot.Valid &&
        Slot.TierKey == EventTierKey &&
        Slot.AllSummaries.size() == static_cast<std::size_t>(rank_count) &&
        Slot.EventsSinceFullRefresh < 32;

    WakeSleepDelta LocalDelta;
    LocalDelta.LocalSourceCount = static_cast<std::uint64_t>(local_wake_sources.size());
    bool OwnSummaryClean = false;
    if(local_failure.empty() && TableMatches)
    {
        WakeRankRouteSummary const& CachedOwn = Slot.AllSummaries[static_cast<std::size_t>(local_rank)];
        if(Cache.BvhNodes.empty() || !LocalHasPassive)
        {
            OwnSummaryClean = (CachedOwn.SubBoxCount == 0);
            LocalDelta.RootMaxRemainingSleep = 0.0f;
        }
        else if(Slot.CachedBvhTopologyGen == RouteCache.LocalBvhTopologyGen &&
                Slot.CachedBvhNodeCount == Cache.BvhNodes.size() &&
                !Slot.LocalFrontierNodes.empty() &&
                Slot.LocalFrontierNodes.size() == CachedOwn.SubBoxCount)
        {
            OwnSummaryClean = true;
            for(std::uint32_t const SkippedIdx : Slot.LocalSkippedActiveNodes)
            {
                if(SkippedIdx >= Cache.BvhNodes.size() ||
                   Cache.BvhNodes[SkippedIdx].HasPassive != 0)
                {
                    OwnSummaryClean = false;
                    break;
                }
            }
            double RootSpan = 0.0;
            if(OwnSummaryClean)
            {
                auto const& Root = Cache.BvhNodes[0];
                RootSpan = ComputeWakeNodeRootSpan(Root);
                LocalDelta.RootMaxRemainingSleep = RoundUpToFloat(Root.MaxRemainingSleep);
                if(!WakeBoxTightEnough(Root, BvhNodeReach[0], CachedOwn.Root, RootSpan))
                    OwnSummaryClean = false;
            }
            for(std::size_t k = 0; OwnSummaryClean && k < Slot.LocalFrontierNodes.size(); ++k)
            {
                std::uint32_t const NodeIdx = Slot.LocalFrontierNodes[k];
                if(NodeIdx >= Cache.BvhNodes.size())
                {
                    OwnSummaryClean = false;
                    break;
                }
                auto const& Node = Cache.BvhNodes[NodeIdx];
                if(Node.HasPassive == 0)
                {
                    LocalDelta.SubBoxMaxRemainingSleep[k] = 0.0f;
                }
                else
                {
                    LocalDelta.SubBoxMaxRemainingSleep[k] = RoundUpToFloat(Node.MaxRemainingSleep);
                    if(!WakeBoxTightEnough(Node, BvhNodeReach[NodeIdx], CachedOwn.SubBoxes[k], RootSpan))
                    {
                        OwnSummaryClean = false;
                        break;
                    }
                }
            }
        }
    }
    LocalDelta.Flags =
        (local_failure.empty() ? 1u : 0u) |
        (!OwnSummaryClean ? 2u : 0u) |
        (LocalHasPassive ? 4u : 0u) |
        (!TableMatches ? 8u : 0u);

    thread_local std::vector<WakeSleepDelta> AllDeltas;
    AllDeltas.resize(static_cast<std::size_t>(rank_count));
    WakeHierarchicalAllgatherBytes(&LocalDelta, AllDeltas.data(),
                                   static_cast<int>(sizeof(WakeSleepDelta)),
                                   MPI_COMM_WORLD);

    bool CollectiveValid = true;
    std::uint64_t global_signal_sources = 0;
    bool AnyRankHasPassive = false;
    bool NeedFullAllgather = false;
    int DirtyCount = 0;
    for(int r = 0; r < rank_count; ++r)
    {
        WakeSleepDelta const& D = AllDeltas[static_cast<std::size_t>(r)];
        if((D.Flags & 1u) == 0u)
            CollectiveValid = false;
        global_signal_sources += D.LocalSourceCount;
        if((D.Flags & 4u) != 0u)
            AnyRankHasPassive = true;
        if((D.Flags & 8u) != 0u)
            NeedFullAllgather = true;
        if((D.Flags & 2u) != 0u)
            ++DirtyCount;
    }
    if(!CollectiveValid)
    {
        RouteCache.Invalidate();
        if(local_failure.empty())
            local_failure = "individual signal tree failed on another MPI rank";
        throw std::runtime_error(local_failure);
    }

    if(rank_count <= 1 || !AnyRankHasPassive || global_signal_sources == 0)
    {
        if(NeedFullAllgather || DirtyCount > 0)
            Slot.Invalidate(false);
        report.tree_distributed_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - distributed_start).count();
        report.tree_seconds = report.tree_local_seconds + report.tree_distributed_seconds;
        return report;
    }

    constexpr int SummaryBytes = static_cast<int>(sizeof(WakeRankRouteSummary));
    bool const DoFullAllgather = NeedFullAllgather || DirtyCount * 2 >= rank_count ||
        static_cast<std::uint64_t>(DirtyCount) * sizeof(WakeRankRouteSummary) >
            static_cast<std::uint64_t>(std::numeric_limits<int>::max());
    bool FullRemoteRefitNeeded = false;
    if(DoFullAllgather)
    {
        WakeRankRouteSummary LocalSummary = ExtractWakeRankRouteSummary(
            Cache, BvhNodeReach, static_cast<std::uint64_t>(local_wake_sources.size()),
            Slot.LocalFrontierNodes, Slot.LocalSkippedActiveNodes, true);
        Slot.AllSummaries.resize(static_cast<std::size_t>(rank_count));
        WakeHierarchicalAllgatherBytes(&LocalSummary, Slot.AllSummaries.data(),
                                       SummaryBytes, MPI_COMM_WORLD);
        Slot.TierKey = EventTierKey;
        Slot.CachedBvhNodeCount = Cache.BvhNodes.size();
        Slot.CachedBvhTopologyGen = RouteCache.LocalBvhTopologyGen;
        Slot.EventsSinceFullRefresh = 0;
        Slot.Valid = true;
        Slot.RemoteBvhValid = false;
    }
    else if(DirtyCount > 0)
    {
        bool const LocalDirty = (AllDeltas[static_cast<std::size_t>(local_rank)].Flags & 2u) != 0u;
        WakeRankRouteSummary LocalSummary;
        if(LocalDirty)
        {
            LocalSummary = ExtractWakeRankRouteSummary(
                Cache, BvhNodeReach, static_cast<std::uint64_t>(local_wake_sources.size()),
                Slot.LocalFrontierNodes, Slot.LocalSkippedActiveNodes, true);
            Slot.CachedBvhNodeCount = Cache.BvhNodes.size();
            Slot.CachedBvhTopologyGen = RouteCache.LocalBvhTopologyGen;
        }
        std::vector<WakeRankRouteSummary> DirtySummaries(static_cast<std::size_t>(DirtyCount));
        WakeHierarchicalAllgathervDirtySummaries(
            &LocalSummary, LocalDirty, DirtySummaries.data(),
            SummaryBytes, DirtyCount, AllDeltas, MPI_COMM_WORLD);
        bool SameRemoteLayout = Slot.RemoteBvhValid;
        std::size_t DirtyOrdinal = 0;
        for(int r = 0; r < rank_count; ++r)
        {
            WakeSleepDelta const& D = AllDeltas[static_cast<std::size_t>(r)];
            if((D.Flags & 2u) != 0u)
            {
                WakeRankRouteSummary const& Updated = DirtySummaries[DirtyOrdinal++];
                WakeRankRouteSummary const& Prev = Slot.AllSummaries[static_cast<std::size_t>(r)];
                if(r != local_rank && SameRemoteLayout)
                {
                    if(Updated.SubBoxCount != Prev.SubBoxCount)
                        SameRemoteLayout = false;
                    else
                        for(std::uint64_t k = 0; k < Updated.SubBoxCount; ++k)
                            if((Updated.SubBoxes[k].MinPos[0] <= Updated.SubBoxes[k].MaxPos[0]) !=
                               (Prev.SubBoxes[k].MinPos[0] <= Prev.SubBoxes[k].MaxPos[0]))
                            {
                                SameRemoteLayout = false;
                                break;
                            }
                }
                Slot.AllSummaries[static_cast<std::size_t>(r)] = Updated;
            }
            else
            {
                WakeRankRouteSummary& S = Slot.AllSummaries[static_cast<std::size_t>(r)];
                S.LocalSourceCount = D.LocalSourceCount;
                S.Root.MaxRemainingSleep = D.RootMaxRemainingSleep;
                for(std::uint64_t k = 0; k < S.SubBoxCount; ++k)
                    S.SubBoxes[k].MaxRemainingSleep = D.SubBoxMaxRemainingSleep[k];
            }
        }
        ++Slot.EventsSinceFullRefresh;
        Slot.RemoteBvhValid = SameRemoteLayout;
        FullRemoteRefitNeeded = SameRemoteLayout;
    }
    else
    {
        for(int r = 0; r < rank_count; ++r)
        {
            WakeSleepDelta const& D = AllDeltas[static_cast<std::size_t>(r)];
            WakeRankRouteSummary& S = Slot.AllSummaries[static_cast<std::size_t>(r)];
            S.LocalSourceCount = D.LocalSourceCount;
            S.Root.MaxRemainingSleep = D.RootMaxRemainingSleep;
            for(std::uint64_t k = 0; k < S.SubBoxCount; ++k)
                S.SubBoxes[k].MaxRemainingSleep = D.SubBoxMaxRemainingSleep[k];
        }
        ++Slot.EventsSinceFullRefresh;
    }

    if(Slot.RemoteBvhValid)
    {
        if(FullRemoteRefitNeeded)
        {
            for(WakeRemoteRouteEntry& Entry : Slot.RemoteEntries)
                Entry.Box = Slot.AllSummaries[static_cast<std::size_t>(Entry.Rank)].SubBoxes[Entry.SubBoxIdx];
            RefitRemoteRouteBvhFull(Slot.RemoteEntries, Slot.RemoteBvhNodes);
        }
        else
        {
            for(WakeRemoteRouteEntry& Entry : Slot.RemoteEntries)
                Entry.Box.MaxRemainingSleep =
                    Slot.AllSummaries[static_cast<std::size_t>(Entry.Rank)].SubBoxes[Entry.SubBoxIdx].MaxRemainingSleep;
            RefitRemoteRouteBvhSleep(Slot.RemoteEntries, Slot.RemoteBvhNodes);
        }
    }
    else
    {
        Slot.RemoteEntries.clear();
        Slot.RemoteEntries.reserve(static_cast<std::size_t>(rank_count) * WakeRouteMaxSubBoxes);
        for(int r = 0; r < rank_count; ++r)
        {
            if(r == local_rank)
                continue;
            WakeRankRouteSummary const& Remote = Slot.AllSummaries[static_cast<std::size_t>(r)];
            for(std::uint64_t BoxIdx = 0; BoxIdx < Remote.SubBoxCount; ++BoxIdx)
            {
                WakeRouteBox const& B = Remote.SubBoxes[BoxIdx];
                if(B.MinPos[0] <= B.MaxPos[0])
                    Slot.RemoteEntries.push_back(WakeRemoteRouteEntry{B, r, static_cast<std::uint8_t>(BoxIdx)});
            }
        }
        Slot.RemoteBvhNodes.clear();
        if(!Slot.RemoteEntries.empty())
        {
            Slot.RemoteBvhNodes.reserve((2 * Slot.RemoteEntries.size()) / WakeRemoteBvhLeafCapacity + 16);
            BuildRemoteRouteBvhRecursive(0, static_cast<std::uint32_t>(Slot.RemoteEntries.size()),
                                         Slot.RemoteEntries, Slot.RemoteBvhNodes, 0);
        }
        Slot.RemoteBvhValid = true;
    }
    std::vector<WakeRemoteRouteEntry> const& RemoteEntries = Slot.RemoteEntries;
    std::vector<WakeRemoteBvhNode> const& RemoteBvhNodes = Slot.RemoteBvhNodes;
    report.tree_distributed_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - distributed_start).count();
    report.tree_seconds = report.tree_local_seconds + report.tree_distributed_seconds;

    // Bound per-round incoming and outgoing payload to ~32 MiB/rank while collapsing low/moderate-source events
    // to a single round and slicing big events proportionally across all ranks.
    constexpr std::uint64_t WakeExchangeMemoryBudgetBytes = std::uint64_t(32) * 1024 * 1024;
    constexpr std::uint64_t MaxRecordsPerRound = std::max<std::uint64_t>(
        1, WakeExchangeMemoryBudgetBytes / sizeof(IndividualWakeSource));
    std::uint64_t const local_source_count = static_cast<std::uint64_t>(local_wake_sources.size());
    std::uint64_t const IncomingWaves = std::max<std::uint64_t>(
        1, (global_signal_sources + MaxRecordsPerRound - 1) / MaxRecordsPerRound);

    struct RoutedPair
    {
        int DestRank;
        std::uint32_t SourceOrdinal;
    };
    thread_local std::vector<RoutedPair> RoutedPairs;
    thread_local std::vector<std::uint32_t> CandidateEntries;
    thread_local std::vector<std::uint32_t> RankStamp;
    RankStamp.assign(static_cast<std::size_t>(rank_count), 0);
    std::uint32_t Stamp = 0;
    thread_local std::vector<int> sendCounts;
    thread_local std::vector<int> recvCounts;
    thread_local std::vector<std::size_t> sendDispls;
    thread_local std::vector<std::size_t> recvDispls;
    thread_local std::vector<std::size_t> writePos;
    sendCounts.assign(static_cast<std::size_t>(rank_count), 0);
    recvCounts.assign(static_cast<std::size_t>(rank_count), 0);
    sendDispls.assign(static_cast<std::size_t>(rank_count), 0);
    recvDispls.assign(static_cast<std::size_t>(rank_count), 0);
    writePos.assign(static_cast<std::size_t>(rank_count), 0);
    thread_local std::vector<IndividualWakeSource> SendBuffer;
    thread_local std::vector<IndividualWakeSource> RecvBuffer;
    thread_local std::vector<MPI_Request> Requests;
    struct WakeExchangeScratchCapGuard
    {
        std::vector<RoutedPair>& pairs;
        std::vector<IndividualWakeSource>& send_buf;
        std::vector<IndividualWakeSource>& recv_buf;
        ~WakeExchangeScratchCapGuard(void)
        {
            constexpr std::size_t SoftCap = 65536;
            if(pairs.capacity() > SoftCap)
                std::vector<RoutedPair>().swap(pairs);
            if(send_buf.capacity() > SoftCap)
                std::vector<IndividualWakeSource>().swap(send_buf);
            if(recv_buf.capacity() > SoftCap)
                std::vector<IndividualWakeSource>().swap(recv_buf);
        }
    } const scratch_cap_guard{RoutedPairs, SendBuffer, RecvBuffer};
    constexpr int WakeExchangeTag = 1047;

    std::uint64_t NextSourceOrdinal = 0;
    for(std::uint64_t Wave = 0; Wave < IncomingWaves; ++Wave)
    {
        std::uint64_t const WaveEnd = ((Wave + 1) * local_source_count) / IncomingWaves;
        for(;;)
        {
            auto round_phase_start = std::chrono::steady_clock::now();
            RoutedPairs.clear();
            std::fill(sendCounts.begin(), sendCounts.end(), 0);

            if(!RemoteBvhNodes.empty())
            {
                while(NextSourceOrdinal < WaveEnd && RoutedPairs.size() < MaxRecordsPerRound)
                {
                    std::uint64_t const ChunkEnd = std::min<std::uint64_t>(
                        WaveEnd, NextSourceOrdinal + WakeBvhLeafCapacity);
                    std::size_t const ChunkCount = static_cast<std::size_t>(ChunkEnd - NextSourceOrdinal);
                    WakeSourceBox const ChunkBox = MakeWakeSourceBox(
                        local_wake_sources.data() + NextSourceOrdinal, ChunkCount);
                    QueryRemoteRouteBvh(ChunkBox, RemoteBvhNodes, CandidateEntries);
                    if(CandidateEntries.empty())
                    {
                        NextSourceOrdinal = ChunkEnd;
                        continue;
                    }
                    std::uint64_t Ordinal = NextSourceOrdinal;
                    for(; Ordinal < ChunkEnd; ++Ordinal)
                    {
                        IndividualWakeSource const& WakeSource =
                            local_wake_sources[static_cast<std::size_t>(Ordinal)];
                        ++Stamp;
                        if(Stamp == 0)
                        {
                            std::fill(RankStamp.begin(), RankStamp.end(), 0);
                            Stamp = 1;
                        }
                        for(std::uint32_t const EntryIdx : CandidateEntries)
                        {
                            WakeRemoteRouteEntry const& Entry = RemoteEntries[EntryIdx];
                            std::size_t const DestIdx = static_cast<std::size_t>(Entry.Rank);
                            if(RankStamp[DestIdx] == Stamp)
                                continue;
                            if(WakeBoundsCanBeReached(WakeSource, Entry.Box, WakeRouteBoxToReachDouble(Entry.Box)))
                            {
                                RankStamp[DestIdx] = Stamp;
                                RoutedPairs.push_back(RoutedPair{Entry.Rank, static_cast<std::uint32_t>(Ordinal)});
                                ++sendCounts[DestIdx];
                            }
                        }
                        if(RoutedPairs.size() >= MaxRecordsPerRound)
                        {
                            ++Ordinal;
                            break;
                        }
                    }
                    NextSourceOrdinal = Ordinal;
                }
            }
            else
            {
                NextSourceOrdinal = WaveEnd;
            }

            std::size_t const TotalSend = RoutedPairs.size();
            {
                std::size_t Offset = 0;
                for(int r = 0; r < rank_count; ++r)
                {
                    sendDispls[static_cast<std::size_t>(r)] = Offset;
                    writePos[static_cast<std::size_t>(r)] = Offset;
                    Offset += static_cast<std::size_t>(sendCounts[static_cast<std::size_t>(r)]);
                }
                SendBuffer.resize(TotalSend);
                for(RoutedPair const& Pair : RoutedPairs)
                {
                    std::size_t const DestIdx = static_cast<std::size_t>(Pair.DestRank);
                    SendBuffer[writePos[DestIdx]++] = local_wake_sources[Pair.SourceOrdinal];
                }
            }

            double const RoundRouteSeconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - round_phase_start).count();
            report.route_seconds += RoundRouteSeconds;
            report.local_route_seconds += RoundRouteSeconds;

            round_phase_start = std::chrono::steady_clock::now();
            int RoundFlags[2] = {NextSourceOrdinal < WaveEnd ? 1 : 0, TotalSend > 0 ? 1 : 0};
            MPI_Allreduce(MPI_IN_PLACE, RoundFlags, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            int const AnyHasMore = RoundFlags[0];
            if(RoundFlags[1] == 0)
            {
                report.exchange_seconds += std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - round_phase_start).count();
                if(AnyHasMore == 0)
                    break;
                continue;
            }
            MPI_Alltoall(sendCounts.data(), 1, MPI_INT, recvCounts.data(), 1, MPI_INT, MPI_COMM_WORLD);

            std::size_t TotalRecv = 0;
            for(int r = 0; r < rank_count; ++r)
            {
                recvDispls[static_cast<std::size_t>(r)] = TotalRecv;
                TotalRecv += static_cast<std::size_t>(recvCounts[static_cast<std::size_t>(r)]);
            }
            RecvBuffer.resize(TotalRecv);
            Requests.clear();
            for(int Step = 1; Step < rank_count; ++Step)
            {
                int const Peer = (local_rank - Step + rank_count) % rank_count;
                int const Count = recvCounts[static_cast<std::size_t>(Peer)];
                if(Count > 0)
                    PostChunkedBytesIrecv(
                        reinterpret_cast<char*>(RecvBuffer.data() + recvDispls[static_cast<std::size_t>(Peer)]),
                        static_cast<std::size_t>(Count) * sizeof(IndividualWakeSource),
                        Peer, WakeExchangeTag, MPI_COMM_WORLD, Requests);
            }
            for(int Step = 1; Step < rank_count; ++Step)
            {
                int const Peer = (local_rank + Step) % rank_count;
                int const Count = sendCounts[static_cast<std::size_t>(Peer)];
                if(Count > 0)
                    PostChunkedBytesIsend(
                        reinterpret_cast<char const*>(SendBuffer.data() + sendDispls[static_cast<std::size_t>(Peer)]),
                        static_cast<std::size_t>(Count) * sizeof(IndividualWakeSource),
                        Peer, WakeExchangeTag, MPI_COMM_WORLD, Requests);
            }
            if(!Requests.empty())
                MPI_Waitall(static_cast<int>(Requests.size()), Requests.data(), MPI_STATUSES_IGNORE);
            report.exchange_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - round_phase_start).count();

            round_phase_start = std::chrono::steady_clock::now();
            if(TotalRecv > 0 && !Cache.BvhNodes.empty() && Cache.BvhNodes[0].HasPassive != 0)
            {
                bool PendingRefresh = false;
                std::size_t BatchesSinceRefresh = 0;
                for(int Peer = 0; Peer < rank_count; ++Peer)
                {
                    std::size_t const PeerCount = static_cast<std::size_t>(recvCounts[static_cast<std::size_t>(Peer)]);
                    if(PeerCount == 0)
                        continue;
                    IndividualWakeSource const* const PeerData =
                        RecvBuffer.data() + recvDispls[static_cast<std::size_t>(Peer)];
                    for(std::size_t Offset = 0; Offset < PeerCount; Offset += WakeBvhLeafCapacity)
                    {
                        std::size_t const BatchCount = std::min<std::size_t>(
                            WakeBvhLeafCapacity, PeerCount - Offset);
                        if(EvaluateWakeBvhBatch(PeerData + Offset, BatchCount, Cache, BvhNodeReach,
                                                sources, effective_sleep, context.time_quantum, signal_wake_deadlines))
                            PendingRefresh = true;
                        if(PendingRefresh && ++BatchesSinceRefresh >= 16)
                        {
                            RefreshWakeBvhInternalBounds(Cache, BvhNodeReach);
                            PendingRefresh = false;
                            BatchesSinceRefresh = 0;
                        }
                    }
                }
                if(PendingRefresh)
                    RefreshWakeBvhInternalBounds(Cache, BvhNodeReach);
            }
            report.remote_seconds += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - round_phase_start).count();
            report.local_outgoing_records += static_cast<std::uint64_t>(TotalSend);
            report.local_incoming_records += static_cast<std::uint64_t>(TotalRecv);

            if(AnyHasMore == 0)
                break;
        }
    }
#else
    if(!local_failure.empty())
        throw std::runtime_error(local_failure);
    report.tree_seconds = report.tree_local_seconds;
#endif

    return report;
}

bool parseEnvironmentToggle(char const* const name, bool const fallback,
                            bool& valid)
{
    char const* const value = std::getenv(name);
    if(value == nullptr || value[0] == '\0')
        return fallback;
    if(std::strcmp(value, "1") == 0 || std::strcmp(value, "true") == 0 ||
       std::strcmp(value, "on") == 0 || std::strcmp(value, "yes") == 0)
        return true;
    if(std::strcmp(value, "0") == 0 || std::strcmp(value, "false") == 0 ||
       std::strcmp(value, "off") == 0 || std::strcmp(value, "no") == 0)
        return false;
    valid = false;
    return fallback;
}

// RICH_INDIVIDUAL_STATE_HASH=1 (diagnostic, default off): after every event,
// rank 0 prints order-independent 64-bit hashes, so two runs from one restart
// can be checked for bitwise agreement event by event: of every owned cell's
// stable ID with the bits of its primitive, extensive and scheduler state and
// its committed generator; of the event's active ID set; and of the
// (stable ID, owning rank) pairs, the ownership.  Agreed across ranks (the
// hashes are reductions).
bool individualStateHashEnabled()
{
    static bool const enabled = []()
    {
        bool valid = true;
        int const value = parseEnvironmentToggle("RICH_INDIVIDUAL_STATE_HASH", false, valid) ? 1 : 0;
        int agreement[3] = {value, -value, valid ? 0 : 1};
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, agreement, 3, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
        if(agreement[2] != 0 || agreement[0] != -agreement[1])
            throw std::invalid_argument("RICH_INDIVIDUAL_STATE_HASH must be one boolean on every rank");
        return agreement[0] != 0;
    }();
    return enabled;
}

// splitmix64 finalizer: summing it over cells gives an order-independent hash.
std::uint64_t MixStateHash(std::uint64_t x)
{
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::uint64_t CombineStateHash(std::uint64_t hash, double value)
{
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return MixStateHash(hash ^ bits);
}

std::uint64_t CombineStateHash(std::uint64_t hash, Vector3D const& value)
{
    return CombineStateHash(CombineStateHash(CombineStateHash(hash, value.x), value.y), value.z);
}

// Every stored field that evolves or feeds the evolution; tracers and stickers
// up to the registered names (the rest are not initialized).
std::uint64_t CellStateHash(ComputationalCell3D const& cell, Conserved3D const* extensive,
                            CellTimeState const* state, Vector3D const* generator)
{
    std::uint64_t hash = MixStateHash(static_cast<std::uint64_t>(cell.ID));
    for(double value : {cell.density, cell.pressure, cell.internal_energy, cell.temperature, cell.dt, cell.Erad,
                        cell.Erad_dt, cell.Erad_dt_dt, cell.cs})
        hash = CombineStateHash(hash, value);
    hash = CombineStateHash(hash, cell.velocity);
    for(double value : cell.Eg)
        hash = CombineStateHash(hash, value);
    std::size_t const tracers = std::min(ComputationalCell3D::tracerNames.size(), cell.tracers.size());
    for(std::size_t i = 0; i < tracers; ++i)
        hash = CombineStateHash(hash, cell.tracers[i]);
    std::size_t const stickers = std::min(ComputationalCell3D::stickerNames.size(), cell.stickers.size());
    for(std::size_t i = 0; i < stickers; ++i)
        hash = MixStateHash(hash ^ (cell.stickers[i] ? 1u : 2u));
    if(extensive != nullptr)
    {
        for(double value : {extensive->mass, extensive->energy, extensive->internal_energy, extensive->Erad,
                            extensive->Erad_dt, extensive->Erad_dt_dt})
            hash = CombineStateHash(hash, value);
        hash = CombineStateHash(hash, extensive->momentum);
        for(double value : extensive->Eg)
            hash = CombineStateHash(hash, value);
        for(std::size_t i = 0; i < std::min(tracers, extensive->tracers.size()); ++i)
            hash = CombineStateHash(hash, extensive->tracers[i]);
    }
    if(state != nullptr)
    {
        for(std::uint64_t value : {static_cast<std::uint64_t>(state->cell_id), state->begin_tick, state->end_tick,
                                   state->last_primitive_tick, static_cast<std::uint64_t>(state->time_bin),
                                   static_cast<std::uint64_t>(state->pending_neighbor_bin),
                                   static_cast<std::uint64_t>(state->gravity_half_kick_pending ? 1 : 0),
                                   static_cast<std::uint64_t>(state->change_wake_pending)})
            hash = MixStateHash(hash ^ value);
        hash = CombineStateHash(CombineStateHash(CombineStateHash(hash, state->point_velocity),
                                                 state->cached_acceleration), state->change_wake_ratio);
    }
    if(generator != nullptr)
        hash = CombineStateHash(hash, *generator);
    return hash;
}

#ifdef RICH_MPI
bool individualPerfTraceEnabled()
{
    static bool const enabled = []()
    {
        bool valid = true;
        int const value = parseEnvironmentToggle("RICH_INDIVIDUAL_PERF_TRACE", false, valid) ? 1 : 0;
        int agreement[3] = {value, -value, valid ? 0 : 1};
        MPI_Allreduce(MPI_IN_PLACE, agreement, 3, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(agreement[2] != 0 || agreement[0] != -agreement[1])
            throw std::invalid_argument("RICH_INDIVIDUAL_PERF_TRACE must be one boolean on every rank");
        return agreement[0] != 0;
    }();
    return enabled;
}

struct IndividualRebalanceRuntimeOptions
{
    bool enabled = false;
    bool trace = false;
    bool before_first_event = false;
    double threshold = 1.25;
    double immediate_amr_threshold = 1.5;
    std::size_t cooldown_events = 8;
    double amortization_factor = 2;
};

struct IndividualActiveHilbertRuntimeOptions
{
    bool enabled = true;
    bool explicitly_configured = false;
    bool trace = false;
    bool bound_check = false;
    double active_threshold = 1.25;
    // Active-only cuts must not concentrate so many passive cells that the
    // canonical state becomes a memory hazard.
    double maximum_owned_cell_skew = 2;
    int segments_per_rank = 4;
    bool segment_bins = false;
    double segment_work = 0;
    bool segment_revert = true;
    std::size_t ReferenceAge = 64;
};

IndividualRebalanceRuntimeOptions individualRebalanceOptions(
    IndividualTimeStepOptions const& opts)
{
    if(!std::isfinite(opts.rebalance_threshold) || opts.rebalance_threshold < 1.0 ||
       !std::isfinite(opts.rebalance_amr_threshold) || opts.rebalance_amr_threshold < opts.rebalance_threshold ||
       !std::isfinite(opts.rebalance_amortization_factor) || opts.rebalance_amortization_factor < 0.0 ||
       opts.rebalance_cooldown_events == 0)
        throw std::invalid_argument("Invalid individual rebalance options");
    IndividualRebalanceRuntimeOptions result;
    result.enabled = opts.auto_rebalance;
    result.trace = individualPerfTraceEnabled();
    result.before_first_event = opts.rebalance_before_first_event;
    result.threshold = opts.rebalance_threshold;
    result.immediate_amr_threshold = opts.rebalance_amr_threshold;
    result.cooldown_events = opts.rebalance_cooldown_events;
    result.amortization_factor = opts.rebalance_amortization_factor;
    return result;
}

IndividualActiveHilbertRuntimeOptions individualActiveHilbertOptions(
    IndividualTimeStepOptions const& opts)
{
    if(!std::isfinite(opts.active_hilbert_threshold) || opts.active_hilbert_threshold < 1.0 ||
       !std::isfinite(opts.active_hilbert_max_owned_skew) || opts.active_hilbert_max_owned_skew < 1.0 ||
       opts.active_hilbert_segments_per_rank < 1 || opts.active_hilbert_segments_per_rank > 64 ||
       !std::isfinite(opts.active_hilbert_segment_work) || opts.active_hilbert_segment_work < 0.0 ||
       opts.active_hilbert_segment_work > 1e6 || opts.active_hilbert_reference_age > 100000)
        throw std::invalid_argument("Invalid active Hilbert balance options");
    IndividualActiveHilbertRuntimeOptions result;
    result.enabled = opts.active_hilbert_cache;
    result.explicitly_configured = opts.active_hilbert_require;
    result.trace = individualPerfTraceEnabled();
    result.bound_check = opts.active_hilbert_bound_check;
    result.active_threshold = opts.active_hilbert_threshold;
    result.maximum_owned_cell_skew = opts.active_hilbert_max_owned_skew;
    result.segments_per_rank = opts.active_hilbert_segments_per_rank;
    result.segment_bins = opts.active_hilbert_segment_bins;
    result.segment_revert = opts.active_hilbert_segment_revert;
    result.segment_work = opts.active_hilbert_segment_work;
    result.ReferenceAge = opts.active_hilbert_reference_age;
    return result;
}

struct IndividualHilbertPartitionLoad
{
    std::uint64_t active_cells = 0;
    std::uint64_t maximum_active_cells = 0;
    std::uint64_t owned_cells = 0;
    std::uint64_t minimum_owned_cells = 0;
    std::uint64_t maximum_owned_cells = 0;
    int ranks = 1;

    double activeMaxMean(void) const
    {
        return active_cells > 0 ?
            static_cast<double>(maximum_active_cells) /
                (static_cast<double>(active_cells) / ranks) : 1;
    }

    double ownedMaxMean(void) const
    {
        return owned_cells > 0 ?
            static_cast<double>(maximum_owned_cells) /
                (static_cast<double>(owned_cells) / ranks) : 1;
    }

    bool ownsEveryRank(void) const
    {
        return minimum_owned_cells > 0;
    }

    bool activeBalanced(double const threshold) const
    {
        double const achievable_mean = std::max(
            1.0, static_cast<double>(active_cells) / ranks);
        return static_cast<double>(maximum_active_cells) <=
            threshold * achievable_mean;
    }
};

IndividualHilbertPartitionLoad measureIndividualCurrentLoad(
    std::size_t const local_owned_cells,
    std::size_t const local_active_cells, int const ranks)
{
    unsigned long long totals[2] = {
        static_cast<unsigned long long>(local_owned_cells),
        static_cast<unsigned long long>(local_active_cells)};
    unsigned long long maxima[2] = {totals[0], totals[1]};
    unsigned long long minimum_owned = totals[0];
    MPI_Allreduce(MPI_IN_PLACE, totals, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, maxima, 2, MPI_UNSIGNED_LONG_LONG, MPI_MAX,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &minimum_owned, 1, MPI_UNSIGNED_LONG_LONG,
                  MPI_MIN, MPI_COMM_WORLD);

    IndividualHilbertPartitionLoad result;
    result.owned_cells = totals[0];
    result.active_cells = totals[1];
    result.maximum_owned_cells = maxima[0];
    result.minimum_owned_cells = minimum_owned;
    result.maximum_active_cells = maxima[1];
    result.ranks = ranks;
    return result;
}

// Owned cells (entries [0, ranks)) and active cells (entries [ranks,
// 2 ranks)) in each segment of a cut, from the current generator positions;
// segment r holds the curve keys the cut gives to rank r.  Collective.
std::vector<unsigned long long> countIndividualHilbertSegments(
    HilbertLoadBalancer<Vector3D> const& load_balance,
    std::vector<Vector3D> const& points,
    std::vector<unsigned char> const& active_mask, int const ranks)
{
    if(points.size() != active_mask.size())
        throw std::logic_error(
            "Active Hilbert measurement requires aligned points and activity");

    std::vector<unsigned long long> counts(
        static_cast<std::size_t>(2 * ranks), 0);
    int local_owner_valid = 1;
    for(std::size_t i = 0; i < points.size(); ++i)
    {
        int const owner = load_balance.getOwner(points[i]);
        if(owner < 0 || owner >= ranks)
        {
            local_owner_valid = 0;
            continue;
        }
        ++counts[static_cast<std::size_t>(owner)];
        if(active_mask[i] != 0)
            ++counts[static_cast<std::size_t>(ranks + owner)];
    }
    MPI_Allreduce(MPI_IN_PLACE, &local_owner_valid, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    if(local_owner_valid == 0)
        throw std::logic_error(
            "Active Hilbert boundary selected an invalid MPI owner");
    MPI_Allreduce(MPI_IN_PLACE, counts.data(),
                  static_cast<int>(counts.size()), MPI_UNSIGNED_LONG_LONG,
                  MPI_SUM, MPI_COMM_WORLD);
    return counts;
}

IndividualHilbertPartitionLoad individualHilbertLoadFromSegments(
    std::vector<unsigned long long> const& counts, int const ranks)
{
    IndividualHilbertPartitionLoad result;
    result.ranks = ranks;
    result.minimum_owned_cells = counts[0];
    for(int rank = 0; rank < ranks; ++rank)
    {
        std::uint64_t const owned = counts[static_cast<std::size_t>(rank)];
        std::uint64_t const active =
            counts[static_cast<std::size_t>(ranks + rank)];
        result.owned_cells += owned;
        result.active_cells += active;
        result.maximum_owned_cells = std::max(
            result.maximum_owned_cells, owned);
        result.minimum_owned_cells = std::min(
            result.minimum_owned_cells, owned);
        result.maximum_active_cells = std::max(
            result.maximum_active_cells, active);
    }
    return result;
}

IndividualHilbertPartitionLoad measureIndividualHilbertPartition(
    HilbertLoadBalancer<Vector3D> const& load_balance,
    std::vector<Vector3D> const& points,
    std::vector<unsigned char> const& active_mask, int const ranks)
{
    return individualHilbertLoadFromSegments(countIndividualHilbertSegments(
        load_balance, points, active_mask, ranks), ranks);
}

std::shared_ptr<HilbertLoadBalancer<Vector3D>> CloneHilbertBalancer(
    HilbertLoadBalancer<Vector3D> const& Current)
{
    auto Cloned = std::dynamic_pointer_cast<HilbertLoadBalancer<Vector3D>>(Current.clone());
    if(!Cloned)
        throw std::logic_error("HilbertLoadBalancer::clone() did not return a HilbertLoadBalancer");
    return Cloned;
}

// Per-bin occupancy of a partition: for each time bin, the global cell count
// and the largest count on one rank.  A bin is "constrained" when it holds
// enough cells that ranks * ceil(count / ranks) / count <= threshold (an even
// split can meet the threshold); the partition's bin skew is the largest
// max/mean over constrained bins.  Collective.
struct IndividualBinOccupancy
{
    std::array<unsigned long long, 64> total{};
    std::array<unsigned long long, 64> maximum{};

    bool constrained(int const bin, int const ranks, double const threshold) const
    {
        unsigned long long const count = this->total[static_cast<std::size_t>(bin)];
        if(count == 0)
            return false;
        unsigned long long const per_rank =
            (count + static_cast<unsigned long long>(ranks) - 1) /
            static_cast<unsigned long long>(ranks);
        return static_cast<double>(ranks) * static_cast<double>(per_rank) /
            static_cast<double>(count) <= threshold;
    }

    double skew(int const ranks, double const threshold) const
    {
        double worst = 1;
        for(int bin = 0; bin < 64; ++bin)
            if(this->constrained(bin, ranks, threshold))
                worst = std::max(worst, static_cast<double>(
                    this->maximum[static_cast<std::size_t>(bin)]) /
                    (static_cast<double>(this->total[static_cast<std::size_t>(bin)]) / ranks));
        return worst;
    }
};

// Active-fraction class of an event for the segmented-ownership ledger:
// below 0.1 %, 1 %, 10 %, 50 %, or above.
int IndividualSegmentEventClass(std::uint64_t const active, std::uint64_t const owned)
{
    double const fraction = owned > 0 ?
        static_cast<double>(active) / static_cast<double>(owned) : 1;
    return fraction < 1e-3 ? 0 : fraction < 1e-2 ? 1 : fraction < 1e-1 ? 2 :
        fraction < 0.5 ? 3 : 4;
}

template<typename StateVector>
IndividualBinOccupancy measureIndividualBinOccupancy(StateVector const& states)
{
    IndividualBinOccupancy result;
    std::array<unsigned long long, 64> local{};
    for(auto const& state : states)
        ++local[std::min<std::size_t>(state.time_bin, 63)];
    MPI_Allreduce(local.data(), result.total.data(), 64, MPI_UNSIGNED_LONG_LONG,
                  MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(local.data(), result.maximum.data(), 64, MPI_UNSIGNED_LONG_LONG,
                  MPI_MAX, MPI_COMM_WORLD);
    return result;
}

// Bin-balanced segmented partition (plan stage A2).  Collective.
// 1. Cut the curve into piecesPerRank * ranks pieces of equal weight, where a
//    cell weighs 1 plus, for a constrained bin b, cells / count_b: every
//    constrained bin carries as much weight as all cells together, so pieces
//    are fine exactly where a bin is dense (a top-down refinement by cost in
//    one weighted cut, as AREPO refines its top leaves by cost).
// 2. Count cells and constrained-bin cells per piece (one Allreduce).
// 3. Assign pieces greedily (largest first by AREPO's doubling priority,
//    sum over bins of 2^(coarsest - b) cells) to the rank that minimizes its
//    worst normalized load over cells and constrained bins.  Every rank runs
//    the same deterministic assignment on the same reduced data.
// 4. Merge consecutive pieces with the same owner.
struct IndividualSegmentPlanStats
{
    int pieces = 0;
    int segments = 0;
    int constrained_bins = 0;
    double planned_bin_skew = 0;
    double planned_owned_skew = 0;
};

template<typename StateVector>
std::shared_ptr<HilbertLoadBalancer<Vector3D>> buildIndividualBinBalancedSegments(
    HilbertLoadBalancer<Vector3D> const& current, std::vector<Vector3D> const& points,
    StateVector const& states, IndividualBinOccupancy const& occupancy,
    int const piecesPerRank, int const ranks, double const threshold,
    IndividualSegmentPlanStats& stats)
{
    if(points.size() != states.size())
        throw std::logic_error("Bin-balanced segments need aligned points and scheduler states");
    std::vector<int> constrained_index(64, -1);
    std::vector<int> constrained_bins;
    std::vector<int> inner_slots;
    unsigned long long global_cells = 0;
    int top_bin = 0;
    unsigned long long top_bin_count = 0;
    for(int bin = 0; bin < 64; ++bin)
    {
        unsigned long long const count = occupancy.total[static_cast<std::size_t>(bin)];
        global_cells += count;
        if(count > 0 && count >= top_bin_count)
        {
            top_bin_count = count;
            top_bin = bin;
        }
    }
    unsigned long long const min_small_bin_cells =
        static_cast<unsigned long long>(std::min(ranks, 128));
    for(int bin = 0; bin < 64; ++bin)
    {
        unsigned long long const count = occupancy.total[static_cast<std::size_t>(bin)];
        if(count == 0)
            continue;
        unsigned long long const per_rank =
            (count + static_cast<unsigned long long>(ranks) - 1) /
            static_cast<unsigned long long>(ranks);
        bool const highly_skewed_small_bin =
            count >= min_small_bin_cells &&
            occupancy.maximum[static_cast<std::size_t>(bin)] > 4 * per_rank;
        if(occupancy.constrained(bin, ranks, threshold) || highly_skewed_small_bin)
        {
            int const slot = static_cast<int>(constrained_bins.size());
            constrained_index[static_cast<std::size_t>(bin)] = slot;
            constrained_bins.push_back(bin);
            // Only bins strictly finer than the dominant outer bin (top_bin) are
            // treated as inner bins; top_bin and any stray coarser halo bins
            // (bin >= top_bin) remain together in contiguous Phase B.
            if(bin < top_bin && 2 * count < global_cells)
                inner_slots.push_back(slot);
        }
    }
    std::size_t const bins = constrained_bins.size();
    unsigned long long inner_total_cells = 0;
    for(int const slot : inner_slots)
        inner_total_cells += occupancy.total[static_cast<std::size_t>(
            constrained_bins[static_cast<std::size_t>(slot)])];
    unsigned long long const outer_total_cells =
        global_cells > inner_total_cells ? (global_cells - inner_total_cells) : 0;

    // Two-zone contiguous-outer mode (L1A-v3, K=2/K=4/K=5):
    // - Adaptive per-bin budget:
    //   * bins <= 3 (K=2): subtop gets ~0.88*ranks, fine bins share min(0.76, 0.26*n)*ranks
    //     (pow(c, 0.05)), outer gets up to 16*ranks micro-pieces + subtop skew repair
    //     (preserves R8's -54.3s K=2 win with b31 skew ~1.35x and ~2,150-2,400 segments).
    //   * bins >= 4 (K=4, K=5): caps inner_pieces_budget at 1.25*ranks (weighted by
    //     pow(c, 0.12) with 1.20x subtop share) and outer_micro_cap=12 so total segments
    //     stay compact (~2,050-2,450, down ~700-1,200 vs R8) without shattering top_bin.
    // - Scale-invariant per-bin cutoff (0.14*mean for bins<=3, 0.22*mean for bins>=4) +
    //   sliding-window outer straggler guard (0.24*mean / 0.38*mean).
    // - Pre-coalescing of contiguous inner runs (with cumulative-tier cap for bins>=4),
    //   cumulative-tier + sum-penalized Phase A with skew-safe adjacency discount,
    //   R7 inner-barycenter Phase B contiguous outer sweep (1 compact outer block/rank),
    //   post-Phase-B subtop repair + 2-pass Boundary Merge + final empty-piece fill.
    int const base_pieces_per_rank = std::max(1, piecesPerRank);
    bool const use_two_zone =
        !inner_slots.empty() &&
        outer_total_cells * 2 >= global_cells &&
        ranks > 1 &&
        global_cells >= static_cast<unsigned long long>(ranks) * 16;
    bool const is_many_bin = (inner_slots.size() >= 3);

    int const top_slot = constrained_index[static_cast<std::size_t>(top_bin)];
    int subtop_slot = -1;
    for(int const slot : inner_slots)
        if(constrained_bins[static_cast<std::size_t>(slot)] + 1 == top_bin)
            subtop_slot = slot;

    int cut_pieces = base_pieces_per_rank * ranks;
    std::vector<curve_index_t> indices(points.size());
    std::vector<double> weights(points.size(), 1.0);
    if(use_two_zone)
    {
        double const ppr_scale = base_pieces_per_rank <= 2 ? 0.75 :
            (base_pieces_per_rank <= 4 ? 1.0 :
             std::min(1.5, 0.25 * static_cast<double>(base_pieces_per_rank)));
        std::array<double, 64> bin_budget{};
        bin_budget.fill(0.0);
        double inner_budget_sum = 0.0;
        if(!is_many_bin)
        {
            std::vector<int> fine_deeper_slots;
            for(int const slot : inner_slots)
                if(slot != subtop_slot)
                    fine_deeper_slots.push_back(slot);
            double fine_share_sum = 0.0;
            for(int const slot : fine_deeper_slots)
            {
                unsigned long long const c =
                    occupancy.total[static_cast<std::size_t>(constrained_bins[static_cast<std::size_t>(slot)])];
                if(c > 0)
                    fine_share_sum += std::pow(static_cast<double>(c), 0.05);
            }
            double const fine_total_budget = fine_deeper_slots.empty() ? 0.0 :
                std::min(0.76, 0.26 * static_cast<double>(fine_deeper_slots.size())) *
                    ppr_scale * static_cast<double>(ranks);
            if(subtop_slot >= 0)
            {
                int const bin = constrained_bins[static_cast<std::size_t>(subtop_slot)];
                double const b = std::max(1.0, 0.88 * ppr_scale * static_cast<double>(ranks));
                bin_budget[static_cast<std::size_t>(bin)] = b;
                inner_budget_sum += b;
            }
            for(int const slot : fine_deeper_slots)
            {
                int const bin = constrained_bins[static_cast<std::size_t>(slot)];
                unsigned long long const c = occupancy.total[static_cast<std::size_t>(bin)];
                if(c > 0 && fine_share_sum > 0.0)
                {
                    double const b = std::max(
                        1.0, fine_total_budget * (std::pow(static_cast<double>(c), 0.05) / fine_share_sum));
                    bin_budget[static_cast<std::size_t>(bin)] = b;
                    inner_budget_sum += b;
                }
            }
        }
        else
        {
            double const inner_target_budget = std::max(
                static_cast<double>(ranks),
                static_cast<double>(std::llround(1.25 * ppr_scale * static_cast<double>(ranks))));
            double share_sum = 0.0;
            for(int const slot : inner_slots)
            {
                unsigned long long const c =
                    occupancy.total[static_cast<std::size_t>(constrained_bins[static_cast<std::size_t>(slot)])];
                if(c > 0)
                    share_sum += std::pow(static_cast<double>(c), 0.12) *
                        (slot == subtop_slot ? 1.20 : 1.0);
            }
            for(int const slot : inner_slots)
            {
                int const bin = constrained_bins[static_cast<std::size_t>(slot)];
                unsigned long long const c = occupancy.total[static_cast<std::size_t>(bin)];
                if(c > 0 && share_sum > 0.0)
                {
                    double const share = std::pow(static_cast<double>(c), 0.12) *
                        (slot == subtop_slot ? 1.20 : 1.0);
                    double const b = std::max(1.0, inner_target_budget * (share / share_sum));
                    bin_budget[static_cast<std::size_t>(bin)] = b;
                    inner_budget_sum += b;
                }
            }
        }

        int const inner_pieces_budget = std::max(
            1, static_cast<int>(std::llround(inner_budget_sum)));
        unsigned long long const outer_micro_limit = is_many_bin ? 12ULL : 16ULL;
        int const outer_micro_cap = static_cast<int>(std::min<unsigned long long>(
            outer_micro_limit,
            outer_total_cells / std::max<unsigned long long>(1ULL, static_cast<unsigned long long>(ranks) * 4ULL)));
        int const outer_micro_per_rank = std::max(2, outer_micro_cap);
        int const outer_pieces_budget = outer_micro_per_rank * ranks;
        cut_pieces = inner_pieces_budget + outer_pieces_budget;
        double const w_outer = static_cast<double>(outer_pieces_budget) /
            static_cast<double>(outer_total_cells);
        std::array<double, 64> bin_weight{};
        bin_weight.fill(w_outer);
        for(int const slot : inner_slots)
        {
            int const bin = constrained_bins[static_cast<std::size_t>(slot)];
            unsigned long long const bin_count = occupancy.total[static_cast<std::size_t>(bin)];
            double const b = bin_budget[static_cast<std::size_t>(bin)];
            if(bin_count > 0 && b > 0.0)
                bin_weight[static_cast<std::size_t>(bin)] = b / static_cast<double>(bin_count);
        }
        for(std::size_t i = 0; i < points.size(); ++i)
        {
            indices[i] = current.getCurveIndex(points[i]);
            weights[i] = bin_weight[std::min<std::size_t>(states[i].time_bin, 63)];
        }
    }
    else
    {
        for(std::size_t i = 0; i < points.size(); ++i)
        {
            indices[i] = current.getCurveIndex(points[i]);
            int const k = constrained_index[std::min<std::size_t>(states[i].time_bin, 63)];
            if(k >= 0)
            {
                unsigned long long const bin_count =
                    occupancy.total[static_cast<std::size_t>(constrained_bins[static_cast<std::size_t>(k)])];
                if(bin_count > 0 && 2 * bin_count < global_cells)
                    weights[i] += static_cast<double>(global_cells) / static_cast<double>(bin_count);
            }
        }
    }
    std::vector<curve_index_t> borders = getWeightedBorders3(indices, weights,
        std::less<curve_index_t>{}, MPI_COMM_WORLD, cut_pieces);
    if(borders.size() != static_cast<std::size_t>(cut_pieces))
        throw std::logic_error("Bin-balanced segments got an unexpected piece count");

    std::size_t const width = bins + 1;
    std::vector<unsigned long long> histogram(static_cast<std::size_t>(cut_pieces) * width, 0);
    for(std::size_t i = 0; i < points.size(); ++i)
    {
        std::size_t const piece = std::min<std::size_t>(static_cast<std::size_t>(std::distance(
            borders.cbegin(), std::upper_bound(borders.cbegin(), borders.cend(), indices[i]))),
            static_cast<std::size_t>(cut_pieces - 1));
        ++histogram[piece * width];
        int const k = constrained_index[std::min<std::size_t>(states[i].time_bin, 63)];
        if(k >= 0)
            ++histogram[piece * width + 1 + static_cast<std::size_t>(k)];
    }
    MPI_Allreduce(MPI_IN_PLACE, histogram.data(), static_cast<int>(histogram.size()),
                  MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    std::vector<double> mean(width, 0);
    mean[0] = static_cast<double>(global_cells) / ranks;
    for(std::size_t k = 0; k < bins; ++k)
        mean[1 + k] = static_cast<double>(occupancy.total[static_cast<std::size_t>(constrained_bins[k])]) / ranks;
    std::vector<double> load(static_cast<std::size_t>(ranks) * width, 0);
    std::vector<int> owners(static_cast<std::size_t>(cut_pieces), -1);

    if(use_two_zone)
    {
        std::size_t const num_pieces = static_cast<std::size_t>(cut_pieces);
        std::size_t const num_inner_tiers = inner_slots.size();
        std::vector<double> cum_mean(num_inner_tiers, 0.0);
        {
            double acc_m = 0.0;
            for(std::size_t ti = 0; ti < num_inner_tiers; ++ti)
            {
                acc_m += mean[1 + static_cast<std::size_t>(inner_slots[ti])];
                cum_mean[ti] = acc_m;
            }
        }

        std::vector<unsigned char> is_inner_piece(num_pieces, 0);
        std::vector<std::size_t> outer_pieces;
        outer_pieces.reserve(num_pieces);
        unsigned long long outer_pieces_cells = 0;

        // 1. Scale-invariant per-bin cutoff across ALL inner_slots (0.14*mean for
        //    K=2 / bins<=3, 0.22*mean for K>=4 / bins>=4): catches every >= 1 b30
        //    cell and stops subtop leakage while keeping tiny stray boundary islands
        //    inside contiguous Phase B.
        double const cutoff_frac = is_many_bin ? 0.22 : 0.14;
        for(std::size_t piece = 0; piece < num_pieces; ++piece)
        {
            unsigned long long const tot = histogram[piece * width];
            if(tot == 0)
                continue;
            bool inner_flag = false;
            unsigned long long inner_sum = 0;
            for(int const slot : inner_slots)
            {
                std::size_t const col = 1 + static_cast<std::size_t>(slot);
                unsigned long long const c = histogram[piece * width + col];
                inner_sum += c;
                if(c > 0 && (mean[col] <= 0.0 || static_cast<double>(c) > cutoff_frac * mean[col]))
                {
                    inner_flag = true;
                    break;
                }
            }
            if(inner_flag || inner_sum * 2ULL >= tot)
                is_inner_piece[piece] = 1;
            else
            {
                outer_pieces.push_back(piece);
                outer_pieces_cells += tot;
            }
        }

        // 1b. Sliding-window outer straggler guard (0.24*mean for bins<=3, 0.38*mean
        //     for bins>=4) prevents clustered boundary runs from piling onto one rank.
        double const win_cap_frac = is_many_bin ? 0.38 : 0.24;
        if(!outer_pieces.empty())
        {
            double const target_outer_per_rank =
                static_cast<double>(outer_pieces_cells) / static_cast<double>(ranks);
            double win_cells = 0.0;
            std::vector<double> win_bin(width, 0.0);
            std::vector<std::size_t> kept_outer;
            kept_outer.reserve(outer_pieces.size());
            std::vector<std::size_t> win_q;
            win_q.reserve(outer_pieces.size());
            std::size_t win_head = 0;
            unsigned long long kept_outer_cells = 0;
            for(std::size_t const pi : outer_pieces)
            {
                bool promote = false;
                for(int const slot : inner_slots)
                {
                    std::size_t const col = 1 + static_cast<std::size_t>(slot);
                    double const c = static_cast<double>(histogram[pi * width + col]);
                    if(c > 0.0 && mean[col] > 0.0 && c > 0.04 * mean[col] &&
                       win_bin[col] + c > win_cap_frac * mean[col])
                    {
                        promote = true;
                        break;
                    }
                }
                if(promote)
                {
                    is_inner_piece[pi] = 1;
                }
                else
                {
                    kept_outer.push_back(pi);
                    kept_outer_cells += histogram[pi * width];
                    win_q.push_back(pi);
                    win_cells += static_cast<double>(histogram[pi * width]);
                    for(int const slot : inner_slots)
                    {
                        std::size_t const col = 1 + static_cast<std::size_t>(slot);
                        win_bin[col] += static_cast<double>(histogram[pi * width + col]);
                    }
                    while(win_head < win_q.size() && win_cells > target_outer_per_rank)
                    {
                        std::size_t const old_pi = win_q[win_head++];
                        win_cells -= static_cast<double>(histogram[old_pi * width]);
                        for(int const slot : inner_slots)
                        {
                            std::size_t const col = 1 + static_cast<std::size_t>(slot);
                            win_bin[col] = std::max(
                                0.0, win_bin[col] - static_cast<double>(histogram[old_pi * width + col]));
                        }
                    }
                }
            }
            outer_pieces = std::move(kept_outer);
            outer_pieces_cells = kept_outer_cells;
        }

        // 2. Pre-coalesce contiguous Hilbert runs of inner pieces BEFORE Phase A.
        //    For bins>=4, guard cumulative inner-tier cells (<= 0.75 * cum_mean.back())
        //    so heavy adjacent shells (e.g. b32 + b33) stay free to pack onto disjoint ranks.
        struct InnerRunGroup
        {
            std::size_t first_piece = 0;
            std::size_t last_piece = 0;
            int owner = -1;
            std::vector<double> counts;
        };
        std::vector<InnerRunGroup> groups;
        for(std::size_t p = 0; p < num_pieces; )
        {
            if(is_inner_piece[p] == 0)
            {
                ++p;
                continue;
            }
            InnerRunGroup g;
            g.first_piece = p;
            g.last_piece = p;
            g.counts.assign(width, 0.0);
            for(std::size_t c = 0; c < width; ++c)
                g.counts[c] = static_cast<double>(histogram[p * width + c]);
            ++p;
            while(p < num_pieces && (is_inner_piece[p] != 0 || histogram[p * width] == 0))
            {
                if(histogram[p * width] == 0)
                {
                    ++p;
                    continue;
                }
                bool ok = mean[0] <= 0.0 ||
                    (g.counts[0] + static_cast<double>(histogram[p * width])) <= 0.45 * mean[0];
                if(ok && is_many_bin && !cum_mean.empty() && cum_mean.back() > 0.0)
                {
                    double cur_in = 0.0;
                    double p_in = 0.0;
                    for(int const slot : inner_slots)
                    {
                        std::size_t const col = 1 + static_cast<std::size_t>(slot);
                        cur_in += g.counts[col];
                        p_in += static_cast<double>(histogram[p * width + col]);
                    }
                    if(cur_in + p_in > 0.75 * cum_mean.back())
                        ok = false;
                }
                if(ok)
                {
                    for(int const slot : inner_slots)
                    {
                        std::size_t const col = 1 + static_cast<std::size_t>(slot);
                        double const pb = static_cast<double>(histogram[p * width + col]);
                        if(mean[col] > 0.0 && g.counts[col] > 0.0 && pb > 0.0)
                        {
                            double const limit_f = (!is_many_bin && slot == subtop_slot) ?
                                0.26 : (slot == subtop_slot ? 0.60 : 0.85);
                            if(g.counts[col] + pb > limit_f * mean[col])
                            {
                                ok = false;
                                break;
                            }
                        }
                    }
                }
                if(!ok)
                    break;
                g.last_piece = p;
                for(std::size_t c = 0; c < width; ++c)
                    g.counts[c] += static_cast<double>(histogram[p * width + c]);
                ++p;
            }
            groups.push_back(std::move(g));
        }

        // 3. Phase A: Cumulative-tier-aware greedy assignment of coalesced inner groups.
        //    Includes sum terms (0.25*indiv_sum + 0.25*cum_sum) so high-skew fine bins
        //    (e.g. b30) cannot mask 2x pile-ups in coarser bins (b31/b32/b33), and gates
        //    the 0.88x adjacency discount on zero bin/cumulative pile-up.
        int const coarsest_inner = constrained_bins[static_cast<std::size_t>(inner_slots.back())];
        std::vector<double> group_priority(groups.size(), 0.0);
        for(std::size_t gi = 0; gi < groups.size(); ++gi)
        {
            double prio = 0.0;
            for(int const slot : inner_slots)
                prio += std::ldexp(groups[gi].counts[1 + static_cast<std::size_t>(slot)],
                    coarsest_inner - constrained_bins[static_cast<std::size_t>(slot)]);
            group_priority[gi] = prio;
        }
        std::vector<std::size_t> group_order(groups.size());
        std::iota(group_order.begin(), group_order.end(), std::size_t(0));
        std::stable_sort(group_order.begin(), group_order.end(),
            [&group_priority, &groups](std::size_t a, std::size_t b)
            {
                if(group_priority[a] != group_priority[b])
                    return group_priority[a] > group_priority[b];
                return groups[a].counts[0] > groups[b].counts[0];
            });

        std::vector<double> inner_pos_sum(static_cast<std::size_t>(ranks), 0.0);
        std::vector<double> inner_pos_weight(static_cast<std::size_t>(ranks), 0.0);
        std::vector<double> g_cum(num_inner_tiers, 0.0);
        for(std::size_t const gi : group_order)
        {
            InnerRunGroup& g = groups[gi];
            double acc_g = 0.0;
            for(std::size_t ti = 0; ti < num_inner_tiers; ++ti)
            {
                acc_g += g.counts[1 + static_cast<std::size_t>(inner_slots[ti])];
                g_cum[ti] = acc_g;
            }
            int best_rank = 0;
            double best_score = std::numeric_limits<double>::infinity();
            double best_owned = std::numeric_limits<double>::infinity();
            int const prev_owner = g.first_piece > 0 ? owners[g.first_piece - 1] : -1;
            int const next_owner = g.last_piece + 1 < num_pieces ? owners[g.last_piece + 1] : -1;
            for(int rank = 0; rank < ranks; ++rank)
            {
                std::size_t const row = static_cast<std::size_t>(rank) * width;
                double indiv = 0.0;
                double indiv_sum = 0.0;
                double cum_c = 0.0;
                double cum_sum = 0.0;
                double r_cum = 0.0;
                for(std::size_t ti = 0; ti < num_inner_tiers; ++ti)
                {
                    std::size_t const col = 1 + static_cast<std::size_t>(inner_slots[ti]);
                    r_cum += load[row + col];
                    if(g.counts[col] > 0.0 && mean[col] > 0.0)
                    {
                        double const ratio = (load[row + col] + g.counts[col]) / mean[col];
                        indiv = std::max(indiv, ratio);
                        indiv_sum += ratio;
                    }
                    if(g_cum[ti] > 0.0 && cum_mean[ti] > 0.0)
                    {
                        double const cratio = (r_cum + g_cum[ti]) / cum_mean[ti];
                        cum_c = std::max(cum_c, cratio);
                        cum_sum += cratio;
                    }
                }
                double cost = is_many_bin ?
                    (indiv + 0.25 * indiv_sum + 1.2 * cum_c + 0.25 * cum_sum) :
                    (std::max(indiv, cum_c) + 0.15 * indiv_sum);
                double const owned_ratio = mean[0] > 0.0 ?
                    (load[row] + g.counts[0]) / mean[0] : 0.0;
                if(owned_ratio > 0.90)
                    cost = std::max(cost, 3.0 * owned_ratio);
                bool adj_safe = (rank == prev_owner || rank == next_owner) && owned_ratio <= 0.85;
                if(adj_safe)
                {
                    for(int const slot : inner_slots)
                    {
                        std::size_t const col = 1 + static_cast<std::size_t>(slot);
                        if(g.counts[col] > 0.0 && load[row + col] > 0.0 && mean[col] > 0.0 &&
                           (load[row + col] + g.counts[col]) / mean[col] > 1.25)
                        {
                            adj_safe = false;
                            break;
                        }
                    }
                    if(adj_safe && is_many_bin && !cum_mean.empty() && cum_mean.back() > 0.0 &&
                       (r_cum + g_cum.back()) / cum_mean.back() > 1.35)
                        adj_safe = false;
                }
                double const score = adj_safe ? (cost * 0.88) : cost;
                if(score < best_score ||
                   (score == best_score && owned_ratio < best_owned))
                {
                    best_score = score;
                    best_owned = owned_ratio;
                    best_rank = rank;
                }
            }
            g.owner = best_rank;
            for(std::size_t pi = g.first_piece; pi <= g.last_piece; ++pi)
                owners[pi] = best_rank;
            for(std::size_t c = 0; c < width; ++c)
                load[static_cast<std::size_t>(best_rank) * width + c] += g.counts[c];
            double const mid_pos = 0.5 * static_cast<double>(g.first_piece + g.last_piece);
            inner_pos_sum[static_cast<std::size_t>(best_rank)] += mid_pos * g.counts[0];
            inner_pos_weight[static_cast<std::size_t>(best_rank)] += g.counts[0];
        }

        // 4. Phase B: water-fill exact per-rank cell deficits and sweep outer pieces
        //    contiguously in R7's inner-barycenter rank_order so each rank's outer
        //    block aligns spatially with its inner pieces (compact segments & locality).
        if(!outer_pieces.empty())
        {
            if(outer_pieces.size() < static_cast<std::size_t>(ranks))
            {
                for(std::size_t const piece : outer_pieces)
                {
                    int best_rank = 0;
                    double best_load = std::numeric_limits<double>::infinity();
                    for(int r = 0; r < ranks; ++r)
                    {
                        double const cur_l = load[static_cast<std::size_t>(r) * width];
                        if(cur_l < best_load)
                        {
                            best_load = cur_l;
                            best_rank = r;
                        }
                    }
                    owners[piece] = best_rank;
                    for(std::size_t c = 0; c < width; ++c)
                        load[static_cast<std::size_t>(best_rank) * width + c] +=
                            static_cast<double>(histogram[piece * width + c]);
                }
            }
            else
            {
                std::vector<double> current_owned(static_cast<std::size_t>(ranks));
                for(int r = 0; r < ranks; ++r)
                    current_owned[static_cast<std::size_t>(r)] = load[static_cast<std::size_t>(r) * width];
                std::vector<double> sorted_owned = current_owned;
                std::sort(sorted_owned.begin(), sorted_owned.end());
                double rem = static_cast<double>(outer_pieces_cells);
                double water_level = sorted_owned[0];
                for(int i = 0; i < ranks; ++i)
                {
                    double const next_level = (i + 1 < ranks) ?
                        sorted_owned[static_cast<std::size_t>(i + 1)] :
                        std::numeric_limits<double>::infinity();
                    double const width_i = static_cast<double>(i + 1);
                    double const gap = next_level - sorted_owned[static_cast<std::size_t>(i)];
                    if(std::isfinite(gap) && gap * width_i <= rem)
                    {
                        rem -= gap * width_i;
                        water_level = next_level;
                    }
                    else
                    {
                        water_level = sorted_owned[static_cast<std::size_t>(i)] + rem / width_i;
                        rem = 0.0;
                        break;
                    }
                }
                std::vector<double> deficit(static_cast<std::size_t>(ranks), 0.0);
                for(int r = 0; r < ranks; ++r)
                    deficit[static_cast<std::size_t>(r)] =
                        std::max(0.0, water_level - current_owned[static_cast<std::size_t>(r)]);

                std::vector<int> rank_order(static_cast<std::size_t>(ranks));
                std::iota(rank_order.begin(), rank_order.end(), 0);
                std::stable_sort(rank_order.begin(), rank_order.end(),
                    [&inner_pos_sum, &inner_pos_weight, cut_pieces](int a, int b)
                    {
                        double const pa = inner_pos_weight[static_cast<std::size_t>(a)] > 0.0 ?
                            inner_pos_sum[static_cast<std::size_t>(a)] /
                                inner_pos_weight[static_cast<std::size_t>(a)] :
                            static_cast<double>(cut_pieces) * (static_cast<double>(a) + 0.5) /
                                static_cast<double>(inner_pos_weight.size());
                        double const pb = inner_pos_weight[static_cast<std::size_t>(b)] > 0.0 ?
                            inner_pos_sum[static_cast<std::size_t>(b)] /
                                inner_pos_weight[static_cast<std::size_t>(b)] :
                            static_cast<double>(cut_pieces) * (static_cast<double>(b) + 0.5) /
                                static_cast<double>(inner_pos_weight.size());
                        return pa < pb;
                    });

                std::vector<double> rank_prefix(static_cast<std::size_t>(ranks), 0.0);
                double acc_def = 0.0;
                for(std::size_t j = 0; j < static_cast<std::size_t>(ranks); ++j)
                {
                    acc_def += deficit[static_cast<std::size_t>(rank_order[j])];
                    rank_prefix[j] = acc_def;
                }

                double assigned_outer = 0.0;
                std::size_t cur = 0;
                while(cur + 1 < static_cast<std::size_t>(ranks) &&
                      deficit[static_cast<std::size_t>(rank_order[cur])] <= 0.0 &&
                      load[static_cast<std::size_t>(rank_order[cur]) * width] > 0.0)
                    ++cur;
                for(std::size_t const piece : outer_pieces)
                {
                    double const sz = static_cast<double>(histogram[piece * width]);
                    while(cur + 1 < static_cast<std::size_t>(ranks) &&
                          load[static_cast<std::size_t>(rank_order[cur]) * width] > 0.0 &&
                          assigned_outer + 0.5 * sz >= rank_prefix[cur])
                        ++cur;
                    int const r = rank_order[cur];
                    owners[piece] = r;
                    for(std::size_t c = 0; c < width; ++c)
                        load[static_cast<std::size_t>(r) * width + c] +=
                            static_cast<double>(histogram[piece * width + c]);
                    assigned_outer += sz;
                }
            }
        }

        // 5b. Post-Phase-B subtop skew repair for light subtop shells (inner_slots<=2, e.g.
        //     K=2 b31): move offending groups while keeping owned_skew <= 1.07.
        if(!is_many_bin && subtop_slot >= 0 &&
           mean[1 + static_cast<std::size_t>(subtop_slot)] > 0.0 && mean[0] > 0.0)
        {
            std::size_t const st_col = 1 + static_cast<std::size_t>(subtop_slot);
            for(int iter = 0; iter < 2; ++iter)
            {
                bool changed = false;
                for(InnerRunGroup& g : groups)
                {
                    if(g.counts[st_col] <= 0.0)
                        continue;
                    int const cur_r = g.owner;
                    std::size_t const cur_row = static_cast<std::size_t>(cur_r) * width;
                    double const cur_sk = load[cur_row + st_col] / mean[st_col];
                    if(cur_sk <= 1.32 || load[cur_row] - g.counts[0] <= 0.0)
                        continue;
                    int best_r = -1;
                    double best_new_sk = cur_sk - 1e-6;
                    for(int r = 0; r < ranks; ++r)
                    {
                        if(r == cur_r)
                            continue;
                        std::size_t const r_row = static_cast<std::size_t>(r) * width;
                        if((load[r_row] + g.counts[0]) / mean[0] > 1.07)
                            continue;
                        double const new_st = (load[r_row + st_col] + g.counts[st_col]) / mean[st_col];
                        if(new_st >= best_new_sk)
                            continue;
                        bool ok = true;
                        for(int const slot : inner_slots)
                        {
                            if(slot == subtop_slot)
                                continue;
                            std::size_t const col = 1 + static_cast<std::size_t>(slot);
                            if(g.counts[col] <= 0.0 || mean[col] <= 0.0)
                                continue;
                            if((load[r_row + col] + g.counts[col]) / mean[col] >
                               std::max(1.35, load[cur_row + col] / mean[col]))
                            {
                                ok = false;
                                break;
                            }
                        }
                        if(ok)
                        {
                            best_new_sk = new_st;
                            best_r = r;
                        }
                    }
                    if(best_r >= 0)
                    {
                        std::size_t const best_row = static_cast<std::size_t>(best_r) * width;
                        for(std::size_t c = 0; c < width; ++c)
                        {
                            load[cur_row + c] -= g.counts[c];
                            load[best_row + c] += g.counts[c];
                        }
                        g.owner = best_r;
                        for(std::size_t pi = g.first_piece; pi <= g.last_piece; ++pi)
                            owners[pi] = best_r;
                        changed = true;
                    }
                }
                if(!changed)
                    break;
            }
        }

        // 6. Post-Phase-B 2-pass Boundary Merge (Pass 0 = islands saving 2 segments,
        //    Pass 1 = single-flank saving 1 segment) under strict per-bin, cumulative-tier,
        //    and owned_skew <= 1.07 caps.
        if(!groups.empty() && mean[0] > 0.0)
        {
            std::vector<double> cur_bin_max(width, 1.0);
            for(int const slot : inner_slots)
            {
                std::size_t const col = 1 + static_cast<std::size_t>(slot);
                if(mean[col] > 0.0)
                {
                    double m = 1.0;
                    for(int r = 0; r < ranks; ++r)
                        m = std::max(m, load[static_cast<std::size_t>(r) * width + col] / mean[col]);
                    cur_bin_max[col] = m;
                }
            }
            std::vector<double> cur_cum_max(num_inner_tiers, 1.0);
            for(std::size_t ti = 0; ti < num_inner_tiers; ++ti)
            {
                if(cum_mean[ti] > 0.0)
                {
                    double cm = 1.0;
                    for(int r = 0; r < ranks; ++r)
                    {
                        std::size_t const r_row = static_cast<std::size_t>(r) * width;
                        double s_acc = 0.0;
                        for(std::size_t j = 0; j <= ti; ++j)
                            s_acc += load[r_row + 1 + static_cast<std::size_t>(inner_slots[j])];
                        cm = std::max(cm, s_acc / cum_mean[ti]);
                    }
                    cur_cum_max[ti] = cm;
                }
            }
            std::vector<std::size_t> merge_order(groups.size());
            std::iota(merge_order.begin(), merge_order.end(), std::size_t(0));
            std::stable_sort(merge_order.begin(), merge_order.end(),
                [&groups](std::size_t a, std::size_t b)
                {
                    return groups[a].counts[0] < groups[b].counts[0];
                });
            for(int pass_mode = 0; pass_mode < 2; ++pass_mode)
            {
                for(std::size_t const gi : merge_order)
                {
                    InnerRunGroup& g = groups[gi];
                    int const cur_r = g.owner;
                    std::size_t const cur_row = static_cast<std::size_t>(cur_r) * width;
                    if(load[cur_row] - g.counts[0] <= 0.0)
                        continue;
                    std::size_t left_p = g.first_piece;
                    while(left_p > 0 && histogram[(left_p - 1) * width] == 0)
                        --left_p;
                    int const left_r = left_p > 0 ? owners[left_p - 1] : -1;
                    std::size_t right_p = g.last_piece + 1;
                    while(right_p < num_pieces && histogram[right_p * width] == 0)
                        ++right_p;
                    int const right_r = right_p < num_pieces ? owners[right_p] : -1;
                    if(left_r == cur_r || right_r == cur_r)
                        continue;
                    int cands[2] = {-1, -1};
                    int cand_count = 0;
                    if(pass_mode == 0)
                    {
                        if(left_r < 0 || left_r != right_r)
                            continue;
                        cands[cand_count++] = left_r;
                    }
                    else
                    {
                        if(left_r >= 0)
                            cands[cand_count++] = left_r;
                        if(right_r >= 0 && right_r != left_r)
                            cands[cand_count++] = right_r;
                    }
                    int best_cand = -1;
                    double best_cand_ow = std::numeric_limits<double>::infinity();
                    for(int ci = 0; ci < cand_count; ++ci)
                    {
                        int const r = cands[ci];
                        std::size_t const r_row = static_cast<std::size_t>(r) * width;
                        double const new_ow = (load[r_row] + g.counts[0]) / mean[0];
                        if(new_ow > 1.07)
                            continue;
                        bool ok = true;
                        double r_cum = 0.0;
                        double gr_cum = 0.0;
                        for(std::size_t ti = 0; ti < num_inner_tiers; ++ti)
                        {
                            int const slot = inner_slots[ti];
                            std::size_t const col = 1 + static_cast<std::size_t>(slot);
                            r_cum += load[r_row + col];
                            gr_cum += g.counts[col];
                            if(g.counts[col] > 0.0 && mean[col] > 0.0)
                            {
                                double const new_sk = (load[r_row + col] + g.counts[col]) / mean[col];
                                double const cap = (!is_many_bin && slot == subtop_slot) ?
                                    1.35 : std::max(1.35, cur_bin_max[col]);
                                if(new_sk > cap)
                                {
                                    ok = false;
                                    break;
                                }
                            }
                            if(gr_cum > 0.0 && cum_mean[ti] > 0.0 &&
                               (r_cum + gr_cum) / cum_mean[ti] > std::max(1.35, cur_cum_max[ti]))
                            {
                                ok = false;
                                break;
                            }
                        }
                        if(ok && top_slot >= 0)
                        {
                            std::size_t const tcol = 1 + static_cast<std::size_t>(top_slot);
                            if(mean[tcol] > 0.0 &&
                               (load[r_row + tcol] + g.counts[tcol]) / mean[tcol] > 1.35)
                                ok = false;
                        }
                        if(ok && new_ow < best_cand_ow)
                        {
                            best_cand_ow = new_ow;
                            best_cand = r;
                        }
                    }
                    if(best_cand >= 0)
                    {
                        std::size_t const best_row = static_cast<std::size_t>(best_cand) * width;
                        for(std::size_t c = 0; c < width; ++c)
                        {
                            load[cur_row + c] -= g.counts[c];
                            load[best_row + c] += g.counts[c];
                        }
                        g.owner = best_cand;
                        for(std::size_t pi = g.first_piece; pi <= g.last_piece; ++pi)
                            owners[pi] = best_cand;
                    }
                }
            }
        }

        // Fill empty pieces (zero cells) after Step 5b & Step 6: forward pass sets
        // leading empties to -1 and fills interior/trailing empties with last_valid;
        // backward pass fills only leading empties (owners[piece] < 0) with next_valid
        // (or 0 if all pieces were empty) so zero empty segments are ever emitted.
        int last_valid = -1;
        for(std::size_t piece = 0; piece < num_pieces; ++piece)
        {
            if(histogram[piece * width] > 0 && owners[piece] >= 0)
                last_valid = owners[piece];
            else if(histogram[piece * width] == 0)
                owners[piece] = last_valid;
        }
        int next_valid = 0;
        for(std::size_t piece = num_pieces; piece-- > 0; )
        {
            if(histogram[piece * width] > 0 && owners[piece] >= 0)
                next_valid = owners[piece];
            else if(histogram[piece * width] == 0 && owners[piece] < 0)
                owners[piece] = next_valid;
        }
    }
    else
    {
        int const coarsest = constrained_bins.empty() ? 0 : constrained_bins.back();
        std::vector<double> priority(static_cast<std::size_t>(cut_pieces), 0);
        for(std::size_t piece = 0; piece < static_cast<std::size_t>(cut_pieces); ++piece)
        {
            priority[piece] = static_cast<double>(histogram[piece * width]);
            for(std::size_t k = 0; k < bins; ++k)
                priority[piece] += std::ldexp(static_cast<double>(histogram[piece * width + 1 + k]),
                    coarsest - constrained_bins[k]);
        }
        std::vector<std::size_t> order(static_cast<std::size_t>(cut_pieces));
        std::iota(order.begin(), order.end(), std::size_t(0));
        std::stable_sort(order.begin(), order.end(), [&priority](std::size_t a, std::size_t b)
            { return priority[a] > priority[b]; });

        std::vector<double> worst(static_cast<std::size_t>(ranks), 0);
        for(std::size_t const piece : order)
        {
            int best_rank = 0;
            double best_cost = std::numeric_limits<double>::infinity();
            double best_tie = std::numeric_limits<double>::infinity();
            for(int rank = 0; rank < ranks; ++rank)
            {
                double cost = 0;
                for(std::size_t c = 0; c < width; ++c)
                    if(mean[c] > 0)
                        cost = std::max(cost, (load[static_cast<std::size_t>(rank) * width + c] +
                            static_cast<double>(histogram[piece * width + c])) / mean[c]);
                // Ties: the rank with the smaller current worst load.
                if(cost < best_cost || (cost == best_cost && worst[static_cast<std::size_t>(rank)] < best_tie))
                {
                    best_cost = cost;
                    best_tie = worst[static_cast<std::size_t>(rank)];
                    best_rank = rank;
                }
            }
            owners[piece] = best_rank;
            for(std::size_t c = 0; c < width; ++c)
                load[static_cast<std::size_t>(best_rank) * width + c] +=
                    static_cast<double>(histogram[piece * width + c]);
            worst[static_cast<std::size_t>(best_rank)] = best_cost;
        }
    }

    stats.pieces = cut_pieces;
    stats.constrained_bins = static_cast<int>(bins);
    stats.planned_owned_skew = 0;
    stats.planned_bin_skew = 1;
    for(int rank = 0; rank < ranks; ++rank)
    {
        if(mean[0] > 0)
            stats.planned_owned_skew = std::max(stats.planned_owned_skew,
                load[static_cast<std::size_t>(rank) * width] / mean[0]);
        for(std::size_t k = 0; k < bins; ++k)
            if(mean[1 + k] > 0 && occupancy.constrained(constrained_bins[k], ranks, threshold))
                stats.planned_bin_skew = std::max(stats.planned_bin_skew,
                    load[static_cast<std::size_t>(rank) * width + 1 + k] / mean[1 + k]);
    }

    std::vector<curve_index_t> merged_borders;
    std::vector<int> merged_owners;
    for(std::size_t piece = 0; piece < static_cast<std::size_t>(cut_pieces); ++piece)
    {
        if(!merged_owners.empty() && merged_owners.back() == owners[piece])
            merged_borders.back() = borders[piece];
        else
        {
            merged_borders.push_back(borders[piece]);
            merged_owners.push_back(owners[piece]);
        }
    }
    stats.segments = static_cast<int>(merged_borders.size());
    std::shared_ptr<HilbertLoadBalancer<Vector3D>> proposal = CloneHilbertBalancer(current);
    proposal->setSegments(merged_borders, merged_owners);
    return proposal;
}

// A lower bound on the most cells one rank owns after the active-only
// rebalance (HilbertLoadBalancer::rebalance, weight 1 on active and 0 on
// passive cells).  Both paths of getWeightedBorders3 put each of the first
// P - 1 borders on the key of an active cell (the first point whose prefix
// weight exceeds the target); the appended last border (the last selected
// one + 1) cannot matter because getOwner clamps to rank P - 1.  A key's owner
// is the number of borders at or below it, so the cells whose keys lie
// strictly between two consecutive active keys (or before the first, or after
// the last) end on one rank; equal keys stay together and duplicate borders
// only leave ranks empty.  The cells of consecutive segments of any cut that
// hold no active cell form such a set; the largest run is the bound.
struct IndividualActiveCutBound
{
    std::uint64_t cells = 0;
    int first_segment = -1;
    int segments = 0;
};

IndividualActiveCutBound individualActiveCutOwnedLowerBound(
    std::vector<unsigned long long> const& counts, int const ranks)
{
    IndividualActiveCutBound best;
    std::uint64_t run_cells = 0;
    int run_first = -1;
    for(int segment = 0; segment < ranks; ++segment)
    {
        if(counts[static_cast<std::size_t>(ranks + segment)] != 0)
        {
            run_cells = 0;
            run_first = -1;
            continue;
        }
        if(run_first < 0)
            run_first = segment;
        run_cells += counts[static_cast<std::size_t>(segment)];
        if(run_cells > best.cells)
        {
            best.cells = run_cells;
            best.first_segment = run_first;
            best.segments = segment - run_first + 1;
        }
    }
    return best;
}

// Every value of the event's RICH_STEP_DETAIL lines in one MPI_Gather (rank-major on rank 0).
// One reduction first checks that the entry count and names agree on every rank.  Collective.
std::vector<double> GatherIndividualRankValuesFused(int const Rank, int const RankCount,
    std::vector<std::string> const& Names, std::vector<double> const& Values)
{
    std::uint64_t NameHash = 1469598103934665603ULL;
    for(std::string const& Name : Names)
    {
        for(char const Character : Name)
            NameHash = (NameHash ^ static_cast<unsigned char>(Character)) * 1099511628211ULL;
        NameHash = (NameHash ^ 0xffU) * 1099511628211ULL;
    }
    unsigned long long Check[4] = {static_cast<unsigned long long>(Values.size()),
        ~static_cast<unsigned long long>(Values.size()), static_cast<unsigned long long>(NameHash),
        ~static_cast<unsigned long long>(NameHash)};
    MPI_Allreduce(MPI_IN_PLACE, Check, 4, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    if(Check[0] != ~Check[1] || Check[2] != ~Check[3] || Names.size() != Values.size())
        throw std::logic_error("Individual step-detail entries differ across MPI ranks");
    std::vector<double> Gathered(Rank == 0 ? Values.size() * static_cast<std::size_t>(RankCount) : 0);
    MPI_Gather(Values.data(), static_cast<int>(Values.size()), MPI_DOUBLE, Rank == 0 ? Gathered.data() : nullptr,
               static_cast<int>(Values.size()), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    return Gathered;
}

// Rank 0: one RICH_STEP_DETAIL line from every rank's value (rank order).
void printIndividualRankDistribution(std::size_t const cycle,
                                     std::string const& phase,
                                     std::vector<double> values,
                                     char const* const unit)
{
    auto const minimum_iterator =
        std::min_element(values.begin(), values.end());
    auto const maximum_iterator =
        std::max_element(values.begin(), values.end());
    int const minimum_rank =
        static_cast<int>(std::distance(values.begin(), minimum_iterator));
    int const maximum_rank =
        static_cast<int>(std::distance(values.begin(), maximum_iterator));
    std::sort(values.begin(), values.end());
    std::size_t const median_index = (values.size() - 1) / 2;
    std::size_t const p95_index = static_cast<std::size_t>(
        std::ceil(0.95 * static_cast<double>(values.size()))) - 1;
    double const mean = std::accumulate(values.begin(), values.end(), 0.0) /
        static_cast<double>(values.size());
    std::cout << std::setprecision(17)
              << "RICH_STEP_DETAIL mode=individual cycle=" << cycle
              << " phase=" << phase
               << " unit=" << unit
               << " min=" << values.front()
               << " min_rank=" << minimum_rank
               << " median=" << values[median_index]
               << " mean=" << mean
               << " p95=" << values[p95_index]
               << " max=" << values.back()
               << " max_rank=" << maximum_rank << std::endl;
}

double peakResidentSetKiB()
{
    struct rusage usage;
    return getrusage(RUSAGE_SELF, &usage) == 0 ?
        static_cast<double>(usage.ru_maxrss) : -1.0;
}

double currentResidentSetKiB()
{
    std::ifstream statm("/proc/self/statm");
    unsigned long long virtual_pages = 0;
    unsigned long long resident_pages = 0;
    long const page_size = sysconf(_SC_PAGESIZE);
    if(page_size <= 0 || !(statm >> virtual_pages >> resident_pages))
        return -1.0;
    return static_cast<double>(resident_pages) *
        static_cast<double>(page_size) / 1024.0;
}
#endif

void ValidateRuntimeLogConfiguration(void)
{
    RuntimeLogConfiguration const log_configuration =
        GetRuntimeLogConfiguration();
    RuntimeColorConfiguration const color_configuration =
        GetRuntimeColorConfiguration();
    int valid = log_configuration.valid && color_configuration.valid ? 1 : 0;
    int minimum_configuration[2] = {
        static_cast<int>(log_configuration.level),
        static_cast<int>(color_configuration.mode)};
    int maximum_configuration[2] = {
        minimum_configuration[0], minimum_configuration[1]};
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, minimum_configuration, 2, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, maximum_configuration, 2, MPI_INT, MPI_MAX,
                  MPI_COMM_WORLD);
#endif
    if(valid == 0 || minimum_configuration[0] != maximum_configuration[0] ||
       minimum_configuration[1] != maximum_configuration[1])
        throw std::invalid_argument(
            "Invalid or MPI-inconsistent runtime logging environment; "
            "RICH_RUNTIME_LOG expects summary|detailed and "
            "RICH_RUNTIME_COLOR expects auto|always|never");
}

double RuntimeMaximum(double value)
{
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
#endif
    return value;
}

double RuntimeMinimum(double value)
{
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MIN,
                  MPI_COMM_WORLD);
#endif
    return value;
}

std::uint64_t RuntimeSum(std::uint64_t value)
{
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_UINT64_T, MPI_SUM,
                  MPI_COMM_WORLD);
#endif
    return value;
}

std::uint64_t RuntimeMaximum(std::uint64_t value)
{
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_UINT64_T, MPI_MAX,
                  MPI_COMM_WORLD);
#endif
    return value;
}

std::uint64_t RuntimeMinimum(std::uint64_t value)
{
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_UINT64_T, MPI_MIN,
                  MPI_COMM_WORLD);
#endif
    return value;
}

std::string RuntimeToken(std::string value)
{
    if(value.empty())
        return "unknown";
    for(char& character : value)
        if(std::isspace(static_cast<unsigned char>(character)) ||
           character == '=' || character == ',')
            character = '_';
    return value;
}

double LocalRuntimePhase(
    std::map<std::string, double> const& phases,
    std::string const& phase_name)
{
    auto const exact = phases.find(phase_name);
    if(exact != phases.end())
        return exact->second;
    double seconds = 0;
    for(auto const& phase : phases)
    {
        std::string lowercase = phase.first;
        std::transform(lowercase.begin(), lowercase.end(), lowercase.begin(),
            [](unsigned char character) {
                return static_cast<char>(std::tolower(character));
            });
        if(lowercase.find(phase_name) != std::string::npos)
            seconds += phase.second;
    }
    return seconds;
}

struct RuntimeStepOutput
{
    std::string mode;
    std::size_t cycle = 0;
    double start_time = 0;
    double end_time = 0;
    double event_dt = 0;
    double applied_dt_min = 0;
    double applied_dt_max = 0;
    double next_event_dt = 0;
    std::uint64_t active_cells = 0;
    std::uint64_t total_cells = 0;
    std::string active_bins;
    std::uint64_t source_calls = 0;
    std::uint64_t mesh_builds = 0;
    double hydro_seconds = 0;
    double gravity_seconds = 0;
    double radiation_seconds = 0;
    double amr_seconds = 0;
    double source_seconds = 0;
    double source_first_seconds = 0;
    double source_second_seconds = 0;
    double mesh_seconds = 0;
    double step_seconds = 0;
    // Individual mode only: exclusive scheduler-side sections outside the
    // physics steps (rank maxima), and the per-rank residual, rank max.
    double sync_seconds = 0;
    double prepare_seconds = 0;
    double closure_seconds = 0;
    double suggest_seconds = 0;
    double wake_seconds = 0;
    double sweep_seconds = 0;
    double commit_seconds = 0;
    double other_seconds = 0;
    std::uint64_t full_builds = 0;
};

struct RuntimeAMROutput
{
    std::string mode;
    std::size_t cycle = 0;
    double time = 0;
    std::uint64_t cells_before = 0;
    std::uint64_t added_cells = 0;
    std::uint64_t removed_cells = 0;
    std::uint64_t cells_after = 0;
};

constexpr int runtime_simulation_digits = 12;

std::string RuntimeLabel(
    char const* const label, char const* const ansi_style,
    bool const color_enabled)
{
    if(!color_enabled)
        return label;
    return std::string(ansi_style) + label + "\033[0m";
}

void WriteRuntimeStep(
    int const rank, bool const detailed, bool const color_enabled,
    RuntimeStepOutput const& step)
{
    if(rank != 0)
        return;

    std::ostringstream header_line;
    header_line << RuntimeLabel("RICH_STEP", "\033[1;36m", color_enabled)
                << " mode=" << step.mode
                << " cycle=" << step.cycle;

    std::ostringstream time_line;
    time_line << "  " << RuntimeLabel("time  ", "\033[36m", color_enabled)
              << " | " << std::setprecision(runtime_simulation_digits)
              << "t_start=" << step.start_time
              << " | t_end=" << step.end_time
              << " | event_dt=" << step.event_dt
              << " | applied_dt_min=" << step.applied_dt_min
              << " | applied_dt_max=" << step.applied_dt_max
              << " | next_event_dt=" << step.next_event_dt;

    std::ostringstream work_line;
    work_line << "  " << RuntimeLabel("work  ", "\033[34m", color_enabled)
              << " | active_cells=" << step.active_cells
              << " | total_cells=" << step.total_cells
              << " | active_bins=" << step.active_bins;

    std::ostringstream phases_line;
    phases_line << "  " << RuntimeLabel("phases", "\033[35m", color_enabled)
                << std::fixed << std::setprecision(6)
                << " | step_s=" << step.step_seconds
                << " | hydro_s=" << step.hydro_seconds
                << " | gravity_s=" << step.gravity_seconds
                << " | radiation_s=" << step.radiation_seconds
                << " | amr_s=" << step.amr_seconds;
    if(step.mode == "individual")
        phases_line << " | sync_s=" << step.sync_seconds
                    << " | prepare_s=" << step.prepare_seconds
                    << " | closure_s=" << step.closure_seconds
                    << " | suggest_s=" << step.suggest_seconds
                    << " | wake_s=" << step.wake_seconds
                    << " | sweep_s=" << step.sweep_seconds
                    << " | commit_s=" << step.commit_seconds
                    << " | other_s=" << step.other_seconds;

    std::ostringstream mesh_line;
    mesh_line << "  " << RuntimeLabel("mesh  ", "\033[33m", color_enabled)
              << std::fixed << std::setprecision(6)
              << " | mesh_s=" << step.mesh_seconds
              << " | mesh_builds=" << step.mesh_builds;
    if(step.mode == "individual")
        mesh_line << " | full_builds=" << step.full_builds;

    std::ostringstream source_line;
    source_line << "  " << RuntimeLabel("source", "\033[32m", color_enabled)
                << std::fixed << std::setprecision(6)
                << " | source_s=" << step.source_seconds;
    if(detailed)
        source_line << " | source_first_s=" << step.source_first_seconds
                    << " | source_second_s=" << step.source_second_seconds;
    source_line << " | source_pct="
                << (step.step_seconds > 0 ?
                    100 * step.source_seconds / step.step_seconds : 0)
                << " | source_calls=" << step.source_calls;

    std::cout << header_line.str() << std::endl;
    std::cout << time_line.str() << std::endl;
    std::cout << work_line.str() << std::endl;
    std::cout << phases_line.str() << std::endl;
    std::cout << mesh_line.str() << std::endl;
    std::cout << source_line.str() << std::endl;
    std::cout << std::endl;
}

void WriteRuntimeAMR(
    int const rank, bool const color_enabled, RuntimeAMROutput const& amr)
{
    if(rank != 0)
        return;
    std::cout << RuntimeLabel("RICH_AMR", "\033[1;33m", color_enabled)
              << " mode=" << amr.mode
              << " cycle=" << amr.cycle
              << " time=" << std::setprecision(runtime_simulation_digits)
              << amr.time
              << " cells_before=" << amr.cells_before
              << " added_cells=" << amr.added_cells
              << " removed_cells=" << amr.removed_cells
              << " cells_after=" << amr.cells_after
              << std::endl << std::endl;
}

void ReportRuntimeRetry(
    int const rank, bool const color_enabled,
    RuntimeStepOutput const& step, std::string const& physics,
    std::size_t const attempt, StepRetryRecord retry)
{
    retry.attempted_dt_min = RuntimeMinimum(retry.attempted_dt_min);
    retry.attempted_dt_max = RuntimeMaximum(retry.attempted_dt_max);
    retry.elapsed_seconds = RuntimeMaximum(retry.elapsed_seconds);
    std::uint64_t const local_cell =
        retry.representative_cell ==
            std::numeric_limits<std::size_t>::max() ?
        std::numeric_limits<std::uint64_t>::max() :
        static_cast<std::uint64_t>(retry.representative_cell);
    std::uint64_t const global_cell = RuntimeMinimum(local_cell);
    retry.representative_cell = global_cell ==
        std::numeric_limits<std::uint64_t>::max() ?
        std::numeric_limits<std::size_t>::max() :
        static_cast<std::size_t>(global_cell);

    if(rank != 0)
        return;

    std::ostringstream header_line;
    header_line << RuntimeLabel("RICH_RETRY", "\033[1;33m", color_enabled)
                << " mode=" << step.mode
                << " cycle=" << step.cycle
                << " physics=" << RuntimeToken(physics)
                << " attempt=" << attempt;

    std::ostringstream attempt_line;
    attempt_line << "  "
                 << RuntimeLabel("attempt", "\033[33m", color_enabled)
                 << " | active_cells=" << step.active_cells
                 << " | active_bins=" << step.active_bins
                 << std::setprecision(runtime_simulation_digits)
                 << " | attempted_dt_min=" << retry.attempted_dt_min
                 << " | attempted_dt_max=" << retry.attempted_dt_max;

    std::ostringstream failure_line;
    failure_line << "  "
                 << RuntimeLabel("failure", "\033[31m", color_enabled)
                 << std::fixed << std::setprecision(6)
                 << " | retry_s=" << retry.elapsed_seconds
                 << " | reason=" << RuntimeToken(retry.reason)
                 << " | cell=";
    if(retry.representative_cell ==
       std::numeric_limits<std::size_t>::max())
        failure_line << "none";
    else
        failure_line << retry.representative_cell;

    std::cout << header_line.str() << std::endl;
    std::cout << attempt_line.str() << std::endl;
    std::cout << failure_line.str() << std::endl;
    if(!retry.diagnostics.empty())
        std::cout << "  "
                  << RuntimeLabel("diagnostic", "\033[35m", color_enabled)
                  << " | " << retry.diagnostics << std::endl;
    std::cout << std::endl;
}

struct SimulationAutoTuneState
{
    // One-shot deferred individual AMR callback (never overwrites permanent individualAMR).
    Simulation::IndividualAMRCallback pending_one_shot_amr;

    // Tuner 1: Adaptive Bin Spread K in [2, 5]
    bool spread_enabled = false;
    bool spread_k_initialized_from_limits = false;
    int spread_k = 2;
    int spread_k_cfl = 2;
    std::uint64_t coarse_window_events = 0;
    double coarse_window_sim_dt = 0.0;
    double coarse_window_wall_s = 0.0;
    std::uint64_t window_total_active_cell_events = 0;
    std::uint64_t window_overrun_cells = 0;
    double window_worst_overrun_ratio = 0.0;
    std::uint64_t window_partial_fallbacks = 0;
    bool rad_baseline_initialized = false;
    std::uint64_t last_rad_defect_rejections = 0;
    std::uint64_t last_rad_repaired_cells = 0;
    std::uint64_t spread_cooldown_cycles = 0;
    std::uint64_t spread_backoff_cycles = 1;
    bool spread_probing = false;
    bool spread_probe_active_cycle = false;
    int spread_probe_wait_cycles = 0;
    int spread_probe_base_k = 2;
    double spread_probe_base_tau = 0.0;

    // Tuner 3: Adaptive Active-Hilbert Segmentation
    bool seg_initialized = false;
    int seg_active_segments = 4;
    int seg_ceiling_segments = 4;
    std::uint64_t seg_off_until_event = 0;
    int seg_off_backoffs = 0;
    int seg_single_range_rejects = 0;

    // Tuner 4: Adaptive bin_anchor_margin (default 0.85, floor 0.70, cap 0.90)
    bool margin_initialized = false;
    bool margin_user_overridden = false;
    double tuned_anchor_margin = 0.85;
    bool coarse_cycle_had_sub_anchor = false;
    std::uint64_t consecutive_sub_anchor_cycles = 0;
    std::uint64_t consecutive_clean_anchor_cycles = 0;

    void resetSpreadWindow(void)
    {
        coarse_window_events = 0;
        coarse_window_sim_dt = 0.0;
        coarse_window_wall_s = 0.0;
        window_total_active_cell_events = 0;
        window_overrun_cells = 0;
        window_worst_overrun_ratio = 0.0;
        window_partial_fallbacks = 0;
    }

    void resetSpreadForNewPhase(void)
    {
        resetSpreadWindow();
        spread_k = 2;
        spread_k_cfl = 2;
        spread_k_initialized_from_limits = false;
        rad_baseline_initialized = false;
        spread_cooldown_cycles = 0;
        spread_backoff_cycles = 1;
        spread_probing = false;
        spread_probe_active_cycle = false;
        spread_probe_wait_cycles = 0;
        spread_probe_base_k = 2;
        spread_probe_base_tau = 0.0;
    }

    void resetSegmentation(void)
    {
        seg_initialized = false;
        seg_active_segments = 4;
        seg_ceiling_segments = 4;
        seg_off_until_event = 0;
        seg_off_backoffs = 0;
        seg_single_range_rejects = 0;
    }

    void configureAnchorMargin(double const requested_margin)
    {
        bool const is_default = std::abs(requested_margin - 0.85) <= 1e-12;
        if(!margin_initialized || !is_default)
        {
            margin_initialized = true;
            margin_user_overridden = !is_default;
            tuned_anchor_margin = requested_margin;
            coarse_cycle_had_sub_anchor = false;
            consecutive_sub_anchor_cycles = 0;
            consecutive_clean_anchor_cycles = 0;
        }
    }
};

struct SimulationAutoTuneRegistry
{
    std::mutex mutex;
    std::unordered_map<Simulation const*, SimulationAutoTuneState> entries;
};

SimulationAutoTuneRegistry& SimulationAutoTuneTable()
{
    // Intentionally immortal heap allocation avoids static destruction order UB.
    static SimulationAutoTuneRegistry* const registry = new SimulationAutoTuneRegistry();
    return *registry;
}

SimulationAutoTuneState& AutoTuneStateFor(Simulation const* const sim)
{
    SimulationAutoTuneRegistry& registry = SimulationAutoTuneTable();
    std::lock_guard<std::mutex> lock(registry.mutex);
    return registry.entries[sim];
}

SimulationAutoTuneState* FindAutoTuneState(Simulation const* const sim)
{
    SimulationAutoTuneRegistry& registry = SimulationAutoTuneTable();
    std::lock_guard<std::mutex> lock(registry.mutex);
    auto const it = registry.entries.find(sim);
    return it != registry.entries.end() ? &it->second : nullptr;
}

void EraseAutoTuneState(Simulation const* const sim)
{
    SimulationAutoTuneState removed;
    {
        SimulationAutoTuneRegistry& registry = SimulationAutoTuneTable();
        std::lock_guard<std::mutex> lock(registry.mutex);
        auto const it = registry.entries.find(sim);
        if(it == registry.entries.end())
            return;
        removed = std::move(it->second);
        registry.entries.erase(it);
    }
    // Destroy `removed` (including any captured state in pending_one_shot_amr)
    // outside registry.mutex to prevent re-entrant self-deadlock.
}

bool ShouldEnableAdaptiveBinSpread(IndividualTimeStepOptions const& opts)
{
    // Activate adaptive K in [2, 5] only for default-anchored configurations
    // (1-line drop-in and default production runs). Explicit custom
    // time_quantum or initial_bin (e.g. lane_self_gravity) keep legacy K = 2
    // unless RICH_INDIVIDUAL_MAX_BIN_SPREAD overrides it.
    return !IndividualTimeStepScheduler::maximumBinSpreadOverridden() &&
           !opts.force_synchronized &&
           !(opts.time_quantum > 0.0) &&
           opts.initial_bin == 30;
}

void PopulateSynchronizedContextArrays(
    IndividualStepContext& context,
    IndividualTimeStepScheduler const& scheduler,
    std::size_t const owned_count)
{
    context.active_indices.resize(owned_count);
    std::iota(context.active_indices.begin(), context.active_indices.end(), std::size_t(0));
    context.active_mask.assign(owned_count, 1);
    std::vector<CellTimeState> const& states = scheduler.states();
    context.cell_time_steps.resize(owned_count);
    context.cell_time_bins.resize(owned_count);
    context.primitive_ticks.resize(owned_count);
    context.radiation_accuracy_limits.resize(owned_count);
    context.point_velocities.resize(owned_count);
    context.cached_accelerations.resize(owned_count);
    context.gravity_half_kick_pending.resize(owned_count);
    for(std::size_t i = 0; i < owned_count; ++i)
    {
        context.cell_time_steps[i] = scheduler.timeQuantum() *
            static_cast<double>(states[i].end_tick - states[i].begin_tick);
        context.cell_time_bins[i] = states[i].time_bin;
        context.primitive_ticks[i] = states[i].last_primitive_tick;
        context.radiation_accuracy_limits[i] = states[i].radiation_accuracy_limit;
        context.point_velocities[i] = states[i].point_velocity;
        context.cached_accelerations[i] = states[i].cached_acceleration;
        context.gravity_half_kick_pending[i] = states[i].gravity_half_kick_pending ? 1 : 0;
    }
}

int BinSpreadRatioBucket(double const dt, double const anchor_dt)
{
    if(!(dt > anchor_dt))
        return 0;
    if(!(dt > 2.0 * anchor_dt))
        return 1;
    if(!(dt > 4.0 * anchor_dt))
        return 2;
    if(!(dt > 8.0 * anchor_dt))
        return 3;
    if(!(dt > 16.0 * anchor_dt))
        return 4;
    if(!(dt > 32.0 * anchor_dt))
        return 5;
    return 6;
}

int ComputeKCflFromHistogram(std::array<std::uint64_t, 7> const& hist,
                             std::uint64_t const total_finite)
{
    if(total_finite == 0)
        return 2;
    std::uint64_t cumulative = 0;
    int p90_bucket = 6;
    for(int b = 0; b < 7; ++b)
    {
        cumulative += hist[static_cast<std::size_t>(b)];
        if(cumulative * 10 >= total_finite * 9)
        {
            p90_bucket = b;
            break;
        }
    }
    return std::clamp(p90_bucket, 2, 5);
}

#ifdef RICH_MPI
int AutoScaledHilbertSegments(int const ws, std::uint64_t const global_cells)
{
    if(ws <= 1)
        return 0;
    if(ws < 4 || global_cells < 4096)
        return 1;
    if(ws < 16)
        return 2;
    return 4;
}
#endif
}

Simulation::Simulation(Tessellation3D &tess_, const std::vector<ComputationalCell3D> &cells_, EquationOfState &eos_, bool new_start) :
     tess(tess_), cells(cells_), extensives(cells_.size()), eos(eos_), Max_ID(0),
     wallclockTime(0), initializedFromRestart(!new_start)
#ifdef RICH_MPI
     , currentBox(tess_.GetBoxCoordinates())
#endif // RICH_MPI
{
    #ifdef RICH_MPI
        this->currentLoad = nullptr;
        MPI_Comm_rank(MPI_COMM_WORLD, &this->rank);
        MPI_Comm_size(MPI_COMM_WORLD, &this->size);
    #else // RICH_MPI
        this->rank = 0;
        this->size = 1;
    #endif // RICH_MPI

    if(new_start)
    {
        this->initializeCellIDs();
    }
    else
    {
        this->recomputeMaxID();
    }

#ifdef RICH_MPI
    ComputationalCell3D cdummy;
    MPI_exchange_data(this->tess, this->cells, true, 1, &cdummy);
#endif

    size_t N = this->tess.GetPointNo();
    for(size_t i = 0; i < N; ++i)
    {
        PrimitiveToConserved(this->cells[i], this->tess.GetVolume(i), this->extensives[i]);
    }
}

Simulation::~Simulation(void)
{
    EraseAutoTuneState(this);
}

void Simulation::initializeCellIDs(void)
{
    size_t N = this->cells.size();
    size_t nstart = 0;
#ifdef RICH_MPI
    std::vector<size_t> nrecv(static_cast<size_t>(this->size), 0);
    size_t nsend = N;
    MPI_Allgather(&nsend, 1, MPI_UNSIGNED_LONG_LONG, &nrecv[0], 1, MPI_UNSIGNED_LONG_LONG, MPI_COMM_WORLD);
    for (int i = 0; i < this->rank; ++i)
        nstart += nrecv[static_cast<size_t>(i)];
#endif
    for (size_t i = 0; i < N; ++i)
        this->cells[i].ID = nstart + i;
    this->Max_ID = nstart + N - 1;
#ifdef RICH_MPI
    for (int i = this->rank + 1; i < this->size; ++i)
        this->Max_ID += nrecv[static_cast<size_t>(i)];
#endif
}

void Simulation::recomputeMaxID(void)
{
    size_t N = this->cells.size();
    size_t maxid = 0;
    for (size_t i = 0; i < N; ++i)
        maxid = std::max(maxid, this->cells[i].ID);
#ifdef RICH_MPI
    MPI_Allreduce(&maxid, &this->Max_ID, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
#else
    this->Max_ID = maxid;
#endif
}

size_t &Simulation::GetMaxID(void)
{
    return this->Max_ID;
}

const size_t &Simulation::GetMaxID(void) const
{
    return this->Max_ID;
}

void Simulation::addPhysics(std::shared_ptr<PhysicsStep> physicsStep)
{
    if(this->timeIntegrationMode == TimeIntegrationMode::Individual)
    {
        requireIndividualTimeStepSupport(*physicsStep);
        physicsStep->onIndividualSchedulerStart(0.0);
    }
    this->physics.push_back(physicsStep);
}

void Simulation::EnableIndividualTimeSteps(IndividualTimeStepOptions options)
{
	if(this->individualScheduler && this->individualScheduler->initialized())
		throw std::logic_error("Individual timesteps are already active");
	for(const std::shared_ptr<PhysicsStep> &physicsStep : this->physics)
		requireIndividualTimeStepSupport(*physicsStep);
#ifdef RICH_MPI
	// Expose canonical owned-cell state immediately.  Callers may initialize or
	// customize bins before the first event; ghost copies must never enter the
	// stable-ID scheduler.
	this->cells.resize(this->tess.GetPointNo());
	this->extensives.resize(this->tess.GetPointNo());
#endif
	if(options.full_source_sweep_interval_minimum_steps == 0)
		throw std::invalid_argument("full_source_sweep_interval_minimum_steps must be positive");
	if(!std::isfinite(options.bin_anchor_margin) ||
	   options.bin_anchor_margin < 0.0 || options.bin_anchor_margin > 1.0)
		throw std::invalid_argument("bin_anchor_margin must lie in [0, 1]");
	this->individualScheduler = std::make_unique<IndividualTimeStepScheduler>(options);
    this->timeIntegrationMode = TimeIntegrationMode::Individual;
    for(const std::shared_ptr<PhysicsStep> &physicsStep : this->physics)
        physicsStep->onIndividualSchedulerStart(0.0);
    SimulationAutoTuneState& auto_tune = AutoTuneStateFor(this);
    auto_tune.pending_one_shot_amr = nullptr;
    auto_tune.resetSpreadForNewPhase();
    auto_tune.resetSegmentation();
    auto_tune.margin_initialized = false;
    auto_tune.configureAnchorMargin(options.bin_anchor_margin);
}

void Simulation::RequestSynchronizedIndividualEvent(void)
{
    // Every global step boundary is synchronized; nothing to request.
    if(this->timeIntegrationMode != TimeIntegrationMode::Individual)
        return;
    if(!this->individualScheduler)
        throw std::logic_error(
            "A synchronized event requires individual-timestep mode");
    if(this->individualEventInProgress)
        throw std::logic_error(
            "Cannot request a synchronized event during an individual event");
    this->individualSynchronizedEventRequested = true;
}

bool Simulation::IndividualStateSynchronized(void) const
{
    bool synchronized =
        this->timeIntegrationMode == TimeIntegrationMode::Individual &&
        !this->individualEventInProgress &&
        this->individualScheduler && this->individualScheduler->initialized() &&
        this->extensives.size() == this->cells.size() &&
        this->cells.size() == this->individualScheduler->states().size() &&
        this->tess.GetPointNo() == this->cells.size();
    if(synchronized)
    {
        std::uint64_t const current_tick =
            this->individualScheduler->currentTick();
        for(CellTimeState const& state : this->individualScheduler->states())
            if(state.begin_tick != current_tick ||
               state.last_primitive_tick != current_tick)
            {
                synchronized = false;
                break;
            }
    }
#ifdef RICH_MPI
    int synchronized_on_every_rank = synchronized ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &synchronized_on_every_rank, 1, MPI_INT,
                  MPI_MIN, MPI_COMM_WORLD);
    synchronized = synchronized_on_every_rank != 0;
#endif
    return synchronized;
}

bool Simulation::StateSynchronized(void) const
{
    if(this->timeIntegrationMode != TimeIntegrationMode::Individual)
        return !this->individualEventInProgress;
    return this->IndividualStateSynchronized();
}

void Simulation::SynchronizeIndividualState(void)
{
    if(this->individualEventInProgress)
        throw std::logic_error(
            "Cannot synchronize individual state while an individual event is in progress");
    if(this->StateSynchronized())
        return;
    // Immediately after EnableIndividualTimeSteps() (before the first step),
    // every owned cell is already synchronized at t = t0; do not advance
    // physics by dt just to write an initial snapshot or inspect state.
    bool const pre_first_step =
        this->timeIntegrationMode == TimeIntegrationMode::Individual &&
        this->individualScheduler &&
        !this->individualScheduler->initialized() &&
        this->extensives.size() == this->cells.size() &&
        this->tess.GetPointNo() == this->cells.size();
#ifdef RICH_MPI
    int pre_first_everywhere = pre_first_step ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &pre_first_everywhere, 1, MPI_INT,
                  MPI_MIN, MPI_COMM_WORLD);
    if(pre_first_everywhere != 0)
        return;
#else
    if(pre_first_step)
        return;
#endif
    constexpr std::size_t max_sync_steps = 2;
    for(std::size_t attempt = 0; attempt < max_sync_steps; ++attempt)
    {
        if(this->timeIntegrationMode == TimeIntegrationMode::Individual)
            this->RequestSynchronizedIndividualEvent();
        this->step();
        if(this->StateSynchronized())
            return;
    }
    throw std::logic_error(
        "Failed to synchronize individual timestep state within safety step bound");
}

bool Simulation::ApplySynchronizedIndividualAMR(IndividualAMRCallback callback)
{
    if(!this->IndividualStateSynchronized())
        return false;
    if(!callback)
        return true;

    this->individualEventInProgress = true;
    struct SyncAmrProgressReset
    {
        bool& flag;
        ~SyncAmrProgressReset() { flag = false; }
    } progress_reset{this->individualEventInProgress};

    IndividualTimeStepScheduler& scheduler = *this->individualScheduler;
    std::uint64_t const current_tick = scheduler.currentTick();
    IndividualStepContext context;
    context.previous_event_tick = current_tick;
    context.event_tick = current_tick;
    context.time_origin = scheduler.timeOrigin();
    context.previous_event_time = this->tracker.getTime();
    context.event_time = this->tracker.getTime();
    context.time_quantum = scheduler.timeQuantum();
    context.anchor_time_step = std::ldexp(
        scheduler.timeQuantum(), static_cast<int>(scheduler.options().initial_bin));
    context.mesh_build_policy = scheduler.options().mesh_build_policy;
    context.partial_build_fraction = scheduler.options().partial_build_fraction;
    context.verify_partial_build = scheduler.options().verify_partial_build;
    context.radiation_anchor_band = scheduler.options().radiation_anchor_band;
    context.radiation_entry_probe = scheduler.options().radiation_entry_probe;
    context.radiation_retry_limits_bins = scheduler.options().radiation_retry_limits_bins;
    context.radiation_repair_accounting = &scheduler.radiationRepairAccounting();
    context.radiation_defect_accounting = &scheduler.radiationDefectAccounting();
    std::size_t const owned_count = this->cells.size();
    PopulateSynchronizedContextArrays(context, scheduler, owned_count);

    std::uint64_t const local_cells_before = static_cast<std::uint64_t>(owned_count);
    IndividualAMRChangeSet changes = callback(context);
    std::vector<Vector3D>().swap(context.generator_points);
    std::vector<IndividualAMRChangeSet::AdjacencyEntry> amr_adjacency;
    amr_adjacency.swap(changes.adjacency);
    std::uint64_t const local_added = static_cast<std::uint64_t>(changes.child_parent_ids.size());
    std::uint64_t const local_removed = static_cast<std::uint64_t>(changes.removed_cell_ids.size());

    int any_applied = changes.empty() ? 0 : 1;
    int any_mesh_built =
        (changes.mesh_build_timing.builds > 0 || changes.mesh_build_timing.full_builds > 0) ? 1 : 0;
#ifdef RICH_MPI
    int amr_flags[2] = {any_applied, any_mesh_built};
    MPI_Allreduce(MPI_IN_PLACE, amr_flags, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    any_applied = amr_flags[0];
    any_mesh_built = amr_flags[1];
#endif
    if(any_applied != 0)
    {
        scheduler.applyAMRChangeSet(this->cells, changes, &this->tess);
        this->refreshCurrentAccelerationCaches();
        for(const std::shared_ptr<PhysicsStep>& physicsStep : this->physics)
            physicsStep->afterIndividualAMR();
        if(!amr_adjacency.empty())
            for(const std::shared_ptr<PhysicsStep>& physicsStep : this->physics)
                physicsStep->installIndividualAMRAdjacency(amr_adjacency);
        std::vector<IndividualAMRChangeSet::AdjacencyEntry>().swap(amr_adjacency);
        this->IndividualWakeCache.Clear();
#ifdef RICH_MPI
        WakeDistributedCacheInstance().Invalidate();
#endif
        scheduler.finalizeChangeWakes(false);
        std::uint64_t next_tick = scheduler.nextEventTick();
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &next_tick, 1, MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD);
#endif
        double const next_dt = next_tick == std::numeric_limits<std::uint64_t>::max()
            ? std::numeric_limits<double>::infinity()
            : scheduler.timeQuantum() * static_cast<double>(next_tick - scheduler.currentTick());
        if(this->tsc)
            this->tsc->SetTimeStep(next_dt);
        this->ReportRuntimeAMREvent(
            "individual", this->tracker.getCycle(), this->tracker.getTime(),
            local_cells_before, local_added, local_removed,
            static_cast<std::uint64_t>(this->cells.size()));
    }
    else
    {
        if(any_mesh_built != 0)
            scheduler.invalidateCachedClosureMesh();
        scheduler.enforceNeighborBinClosure(this->tess, this->cells);
    }
    StampIndividualCellTimeSteps(this->individualScheduler.get(), this->cells);
    return true;
}

void Simulation::RequestIndividualAMR(IndividualAMRCallback callback)
{
    if(this->timeIntegrationMode != TimeIntegrationMode::Individual ||
       !this->individualScheduler)
        throw std::logic_error(
            "RequestIndividualAMR requires individual-timestep mode");
    if(this->individualEventInProgress)
        throw std::logic_error(
            "Cannot request individual AMR during an individual event");
    if(!callback)
        return;
    AutoTuneStateFor(this).pending_one_shot_amr = std::move(callback);
    this->RequestSynchronizedIndividualEvent();
}

namespace
{
    void RequireOnAllRanks(bool const valid, char const* message)
    {
        int ok = valid ? 1 : 0;
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
        if(ok == 0)
            throw std::logic_error(message);
    }
}

std::vector<Vector3D> Simulation::CommittedGeneratorPoints(void) const
{
    bool const individual =
        this->timeIntegrationMode == TimeIntegrationMode::Individual;
    std::size_t const count =
        individual ? this->cells.size() : this->tess.GetPointNo();
    std::vector<Vector3D> points;
    if(individual)
    {
        // As writeTessellation: the hydro step keeps the committed canonical
        // positions; the all-points array holds them when it does not.
        for(std::shared_ptr<PhysicsStep> const& physicsStep : this->physics)
        {
            std::vector<Vector3D> candidate;
            if(physicsStep->getIndividualGeneratorPoints(candidate) &&
               candidate.size() >= count)
            {
                points.swap(candidate);
                break;
            }
        }
        if(points.size() < count)
            points = this->tess.getAllPoints();
    }
    else
        points = this->tess.getMeshPoints();
    RequireOnAllRanks(points.size() >= count,
        "Committed generator positions are missing on an MPI rank");
    points.resize(count);
    return points;
}

void Simulation::NotifyDomainChanged(void)
{
    AdaptiveModeState& a = this->adaptiveMode;
    ++a.domainEpoch;
    // The accumulated throughput mixes two workloads.  Measure again from
    // here, excluding the ramp again; a running probe keeps the wall it has
    // already spent against its budget, so the change does not lengthen it.
    a.stepsInMode = 0;
    a.wallMeasured = 0;
    a.simMeasured = 0;
    if(!a.probing)
        a.wallTotalInMode = 0;
    // A new workload is measured afresh, not under an inherited backoff.
    a.dwellMultiplier = 1;
    // A saved stale-baseline probe compares against the domain it was
    // measured in only.
    a.StaleProbeValid = false;
    if(SimulationAutoTuneState* const auto_tune = FindAutoTuneState(this))
    {
        if(auto_tune->spread_probing)
        {
            int const revert_k = std::max(2, auto_tune->spread_probe_base_k);
            int const old_k = auto_tune->spread_k;
            auto_tune->spread_k = revert_k;
            if(this->individualScheduler && auto_tune->spread_enabled)
            {
                this->individualScheduler->setRuntimeMaximumBinSpread(revert_k);
                if(revert_k < old_k && this->IndividualStateSynchronized())
                {
                    this->individualScheduler->applyCurrentBinSpreadCap(true);
                    StampIndividualCellTimeSteps(this->individualScheduler.get(), this->cells);
                    if(this->tsc)
                    {
                        std::uint64_t next_tick = this->individualScheduler->nextEventTick();
#ifdef RICH_MPI
                        MPI_Allreduce(MPI_IN_PLACE, &next_tick, 1, MPI_UINT64_T,
                                      MPI_MIN, MPI_COMM_WORLD);
#endif
                        double const next_dt =
                            next_tick == std::numeric_limits<std::uint64_t>::max()
                                ? std::numeric_limits<double>::infinity()
                                : this->individualScheduler->timeQuantum() *
                                    static_cast<double>(
                                        next_tick - this->individualScheduler->currentTick());
                        this->tsc->SetTimeStep(next_dt);
                    }
                }
            }
        }
        auto_tune->resetSpreadWindow();
        auto_tune->spread_probing = false;
        auto_tune->spread_probe_active_cycle = false;
        auto_tune->spread_probe_wait_cycles = 0;
        auto_tune->spread_cooldown_cycles = 0;
        auto_tune->spread_backoff_cycles = 1;
        auto_tune->resetSegmentation();
    }
    if(a.enabled && this->rank == 0)
        std::cout << std::setprecision(12)
                  << "RICH_MODE_DOMAIN_CHANGE cycle=" << this->tracker.getCycle()
                  << " time=" << this->tracker.getTime()
                  << " mode=" << (this->timeIntegrationMode ==
                      TimeIntegrationMode::Individual ? "individual" : "global")
                  << " probing=" << (a.probing ? 1 : 0)
                  << " wall_s=" << a.wallTotalInMode
                  << " probe_wall_budget_s=" << a.probeWallBudget
                  << " dwell_multiplier=" << a.dwellMultiplier
                  << " epoch=" << a.domainEpoch << std::endl;
}

void Simulation::refreshCurrentAccelerationCaches(void)
{
    IndividualTimeStepScheduler& scheduler = *this->individualScheduler;
    std::vector<CellTimeState>& states = scheduler.states();
    std::size_t const count = this->cells.size();
    // The refresh evaluates owned cells in mesh order: it needs the full mesh
    // in the order of the owned arrays.
    bool aligned = this->tess.GetPointNo() == count && states.size() == count;
#ifdef RICH_MPI
    Tessellation3D::AllPointsMap const& build_map =
        this->tess.GetIndicesInAllPoints();
    for(std::size_t i = 0; aligned && i < count; ++i)
    {
        auto const entry = build_map.find(i);
        aligned = entry != build_map.end() && entry->second == i;
    }
    int aligned_everywhere = aligned ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &aligned_everywhere, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    aligned = aligned_everywhere != 0;
#endif
    std::vector<Vector3D> accelerations;
    if(aligned)
        for(std::shared_ptr<PhysicsStep> const& physicsStep : this->physics)
            if(physicsStep->refreshIndividualAccelerations(accelerations))
                break;
    // Present on some populated rank when a step refreshed (see the growth).
    int refreshed = accelerations.empty() ? 0 : 1;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &refreshed, 1, MPI_INT, MPI_MAX,
                  MPI_COMM_WORLD);
#endif
    if(refreshed != 0)
        RequireOnAllRanks(accelerations.size() == count,
            "AMR cache refresh returned the wrong number of accelerations");
    std::uint64_t const current_tick = scheduler.currentTick();
    for(std::size_t i = 0; i < states.size(); ++i)
    {
        if(states[i].begin_tick != current_tick)
            continue;
        if(refreshed != 0)
        {
            states[i].cached_acceleration = accelerations[i];
            states[i].gravity_half_kick_pending = true;
        }
        else
        {
            states[i].cached_acceleration = Vector3D();
            states[i].gravity_half_kick_pending = false;
        }
    }
}

Simulation::DomainGrowthReport
Simulation::GrowDomainAtSynchronizedIndividualState(
    Vector3D const& ll, Vector3D const& ur,
    std::vector<Vector3D> const& added_points,
    std::vector<ComputationalCell3D> const& added_cells)
{
    auto const start = std::chrono::high_resolution_clock::now();
    RequireOnAllRanks(
        this->timeIntegrationMode == TimeIntegrationMode::Individual &&
        this->individualScheduler && this->individualScheduler->initialized() &&
        !this->individualEventInProgress,
        "Domain growth requires individual mode between events");
    if(!this->IndividualStateSynchronized())
        throw std::logic_error(
            "Domain growth requires a synchronized individual state");
    RequireOnAllRanks(added_points.size() == added_cells.size(),
        "Domain growth received different numbers of points and cells");
#ifdef RICH_MPI
    // A registered buffer cannot be extended by the new cells, and the
    // legacy global resize does not move them either: refuse.
    RequireOnAllRanks(this->migrationBuffers.empty(),
        "Domain growth cannot extend registered migration buffers");
    std::shared_ptr<PhysicsStep> const balanceStep =
        this->findIndividualBalanceStep();
    RequireOnAllRanks(balanceStep != nullptr,
        "Domain growth needs a load-balancing physics step");
#endif
    IndividualTimeStepScheduler& scheduler = *this->individualScheduler;
    std::vector<CellTimeState>& states = scheduler.states();
    DomainGrowthReport report;

    // Before any hook releases them.
    std::vector<Vector3D> points = this->CommittedGeneratorPoints();
    std::size_t const count_before = this->cells.size();
    RequireOnAllRanks(states.size() == count_before &&
        this->extensives.size() == count_before,
        "Domain growth found misaligned individual state");

    unsigned long long max_existing_id = 0;
    unsigned long long min_added_id =
        std::numeric_limits<unsigned long long>::max();
    double before[2] = {0, 0};
    for(std::size_t i = 0; i < count_before; ++i)
    {
        max_existing_id = std::max(max_existing_id,
            static_cast<unsigned long long>(this->cells[i].ID));
        before[0] += this->extensives[i].mass;
        before[1] += this->extensives[i].energy;
    }
    for(ComputationalCell3D const& cell : added_cells)
        min_added_id = std::min(min_added_id,
            static_cast<unsigned long long>(cell.ID));
    unsigned long long counts[2] = {
        static_cast<unsigned long long>(count_before),
        static_cast<unsigned long long>(added_cells.size())};
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &max_existing_id, 1, MPI_UNSIGNED_LONG_LONG,
                  MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &min_added_id, 1, MPI_UNSIGNED_LONG_LONG,
                  MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, before, 2, MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
#endif
    report.cells_before = counts[0];
    report.added_cells = counts[1];
    report.mass_before = before[0];
    report.energy_before = before[1];
    // New cells are recognised by ID below, so every added ID must be fresh.
    RequireOnAllRanks(counts[1] == 0 || min_added_id > max_existing_id,
        "Domain growth needs added cell IDs above every existing ID");

    for(std::shared_ptr<PhysicsStep> const& physicsStep : this->physics)
        physicsStep->beforeIndividualRebalance();
#ifdef RICH_MPI
    balanceStep->beforeLB();
#endif

    // New cells open at the finest bin in use; their own limits, evaluated on
    // the rebuilt mesh below, can only shorten that.
    std::uint8_t const seed_bin = scheduler.minimumOccupiedBin();
    report.seed_bin = seed_bin;
    points.insert(points.end(), added_points.begin(), added_points.end());
    this->cells.insert(this->cells.end(), added_cells.begin(),
                       added_cells.end());
    this->extensives.resize(this->cells.size());
    for(ComputationalCell3D const& cell : added_cells)
        states.push_back(scheduler.synchronizedCellState(cell.ID, seed_bin));

    this->tess.SetBox(ll, ur);
    {
        MeshBuildTimer mesh_build_timer(report.mesh_build_timing);
        ++report.mesh_build_timing.full_builds;
#ifdef RICH_MPI
        // Rebalance and exchange, as the legacy resize: SetBox replaced the
        // decomposition, and the added points may lie on one rank.
        this->tess.BuildParallel(points);
#else
        this->tess.Build(points);
#endif
    }
    std::vector<Vector3D>().swap(points);
#ifdef RICH_MPI
    // One exchange for every per-cell array, in the order of the passed
    // points, as buildDataTransfer does.
    MPI_exchange_data(this->tess, this->extensives, false);
    MPI_exchange_data(this->tess, this->cells, false);
    MPI_exchange_data(this->tess, states, false);
#endif
    std::size_t const count_after = this->tess.GetPointNo();
    this->cells.resize(count_after);
    this->extensives.resize(count_after);
    // rebuildIndex overwrites state IDs; check the pairing first.  An
    // exchanging build indexes its owned points in post-exchange order, the
    // order the arrays above now have (the neighbour closure below maps mesh
    // points to states through GetIndicesInAllPoints).
    bool aligned = states.size() == count_after;
    for(std::size_t i = 0; aligned && i < count_after; ++i)
        aligned = states[i].cell_id == this->cells[i].ID;
#ifdef RICH_MPI
    Tessellation3D::AllPointsMap const& build_map =
        this->tess.GetIndicesInAllPoints();
    for(std::size_t i = 0; aligned && i < count_after; ++i)
    {
        auto const entry = build_map.find(i);
        aligned = entry != build_map.end() && entry->second == i;
    }
#endif
    RequireOnAllRanks(aligned,
        "Domain growth separated a scheduler state from its cell");
    scheduler.rebuildIndex(this->cells);
    unsigned long long total_after =
        static_cast<unsigned long long>(count_after);
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &total_after, 1, MPI_UNSIGNED_LONG_LONG,
                  MPI_SUM, MPI_COMM_WORLD);
#endif
    report.cells_after = total_after;
    RequireOnAllRanks(total_after == report.cells_before + report.added_cells,
        "Domain growth changed the number of existing cells");

    // New cells, and old cells whose volume changed: at a synchronized state
    // the committed volume is mass / density.
    std::vector<unsigned char> reseed(count_after, 0);
    unsigned long long reseeded = 0;
    for(std::size_t i = 0; i < count_after; ++i)
    {
        bool changed = static_cast<unsigned long long>(this->cells[i].ID) >
            max_existing_id;
        if(!changed)
        {
            double const committed_volume =
                this->extensives[i].mass / this->cells[i].density;
            double const volume = this->tess.GetVolume(i);
            changed = !(std::isfinite(committed_volume) &&
                        committed_volume > 0) ||
                std::abs(volume - committed_volume) > 1e-8 * committed_volume;
        }
        if(changed)
        {
            reseed[i] = 1;
            ++reseeded;
        }
    }
    // The legacy resize's semantics (user's choice, 2026-09-24): every
    // extensive from its primitive on the new mesh.
    double after[4] = {0, 0, 0, 0};
    for(std::size_t i = 0; i < count_after; ++i)
    {
        PrimitiveToConserved(this->cells[i], this->tess.GetVolume(i),
                             this->extensives[i]);
        after[0] += this->extensives[i].mass;
        after[1] += this->extensives[i].energy;
        if(static_cast<unsigned long long>(this->cells[i].ID) > max_existing_id)
        {
            after[2] += this->extensives[i].mass;
            after[3] += this->extensives[i].energy;
        }
    }
    // Fresh limits on the rebuilt mesh before anything advances: the next
    // event runs its physics before it refreshes limits at commit.  Every
    // cell, since shape, faces and neighbours can change without a volume
    // change: the individual event's rule (wave-speed CFL, source limits,
    // mesh-drift guard), with the velocities each generator moves with
    // through its next interval (committed at its last event; new cells at
    // rest).  A step that keeps the acceleration cache returns fresh
    // accelerations of the rebuilt state, which every next first half kick
    // then uses; without them the cache is invalidated.
    std::vector<Vector3D> point_velocities(count_after);
    for(std::size_t i = 0; i < count_after; ++i)
        point_velocities[i] = states[i].point_velocity;
    std::vector<double> limits(count_after,
                               std::numeric_limits<double>::infinity());
    std::vector<Vector3D> accelerations;
    bool have_limits = false;
    for(std::shared_ptr<PhysicsStep> const& physicsStep : this->physics)
    {
        std::vector<double> step_limits;
        std::vector<Vector3D> step_accelerations;
        if(!physicsStep->synchronizedCellTimeStepLimits(point_velocities,
                                                        step_limits,
                                                        step_accelerations))
            continue;
        have_limits = true;
        RequireOnAllRanks(step_limits.size() >= count_after,
            "Domain growth received too few per-cell limits");
        for(std::size_t i = 0; i < count_after; ++i)
            limits[i] = std::min(limits[i], step_limits[i]);
        if(!step_accelerations.empty())
            accelerations.swap(step_accelerations);
    }
    RequireOnAllRanks(have_limits,
        "Domain growth needs a physics step with per-cell limits on the rebuilt mesh");
    double smallest_limit = std::numeric_limits<double>::infinity();
    for(double const limit : limits)
        smallest_limit = std::min(smallest_limit, limit);
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &smallest_limit, 1, MPI_DOUBLE, MPI_MIN,
                  MPI_COMM_WORLD);
#endif
    report.smallest_limit = smallest_limit;
    RequireOnAllRanks(smallest_limit > 0 &&
        smallest_limit >= scheduler.timeQuantum(),
        "A cell limit after domain growth is below the individual time quantum");
    std::vector<std::uint8_t> maximum_bins(count_after);
    for(std::size_t i = 0; i < count_after; ++i)
    {
        std::uint8_t bin = scheduler.binForTimeStep(limits[i]);
        // New and volume-changed cells also start no coarser than the finest
        // bin in use.
        if(reseed[i] != 0)
            bin = std::min(bin, seed_bin);
        maximum_bins[i] = bin;
    }
    unsigned long long shortened = static_cast<unsigned long long>(
        scheduler.limitSynchronizedBins(maximum_bins));
    // A step that keeps the cache fills one acceleration per owned cell, so
    // it is present on some populated rank; a rank that owns no cells has
    // none either way.
    int refreshed = accelerations.empty() ? 0 : 1;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &refreshed, 1, MPI_INT, MPI_MAX,
                  MPI_COMM_WORLD);
#endif
    if(refreshed != 0)
        RequireOnAllRanks(accelerations.size() == count_after,
            "Domain growth refreshed accelerations on some ranks only");
    if(refreshed != 0)
    {
        for(std::size_t i = 0; i < count_after; ++i)
        {
            states[i].cached_acceleration = accelerations[i];
            states[i].gravity_half_kick_pending = true;
        }
        report.accelerations_refreshed = true;
    }
    else
        scheduler.invalidateCachedAccelerations();
    if(!scheduler.options().force_synchronized)
        scheduler.enforceNeighborBinClosure(this->tess, this->cells);
    StampIndividualCellTimeSteps(this->individualScheduler.get(), this->cells);
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, after, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &reseeded, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &shortened, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM,
                  MPI_COMM_WORLD);
#endif
    report.mass_after = after[0];
    report.energy_after = after[1];
    report.inserted_mass = after[2];
    report.inserted_energy = after[3];
    report.reseeded_cells = reseeded;
    report.shortened_cells = shortened;

#ifdef RICH_MPI
    // As rebalanceCommittedIndividualState: a new ownership epoch and the
    // decomposition SetBox created as the current load balance.
    this->lastRebalanceCycle = this->tracker.getCycle();
    ++this->individualOwnershipEpoch;
    std::string const load_name = balanceStep->getRequiredLB();
    this->currentLoad = this->tess.GetLoadBalancer();
    this->loads[load_name] = this->currentLoad;
    this->currentLB = load_name;
    this->individualActiveHilbertBoundaries.clear();
    // The new domain returns to positional ownership: segmented-ownership
    // references measured on the old domain do not apply.
    this->individualSegmentDecision = IndividualSegmentDecisionState();
    this->lastIndividualEventLedgerLocalSeconds = 0;
    balanceStep->afterLB();
#endif
    for(std::shared_ptr<PhysicsStep> const& physicsStep : this->physics)
        physicsStep->afterIndividualAMR();
    this->NotifyDomainChanged();

    report.seconds = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - start).count();
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &report.seconds, 1, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
#endif
    return report;
}

// ---------------------------------------------------------------------------
// Adaptive integration mode
//
// The simulation decides for itself whether individual timesteps pay.  Two
// measurements drive it.  The realised throughput of the current mode,
// simulated time per wall second, is accumulated over a dwell window; the
// other mode is then probed with a wall-time budget that is a fraction of
// that window, and the faster mode is kept with a margin.  While stepping
// globally the per-cell CFL distribution gives an upper bound on the gain of
// any individual scheme (global cell-updates over ideal individual
// cell-updates); below a minimum there is little to gain by construction and
// no probe is spent.  Dwell windows double after every decision that confirms
// the current mode, so probe overhead shrinks over time.  Switches happen at
// synchronized states only: out of individual mode after one all-active
// event, into it from any global step boundary with a fresh scheduler whose
// quantum follows the global step of that moment.  Every quantity below is a
// collectively reduced value, so all ranks take the same decision.
namespace
{
struct AdaptiveModeEnvironmentOverride
{
    bool configured = false;
    bool enabled = false;
};

AdaptiveModeEnvironmentOverride const& adaptiveModeEnvironmentOverride()
{
    static AdaptiveModeEnvironmentOverride const override_state = []()
    {
        AdaptiveModeEnvironmentOverride result;
        bool locally_valid = true;
        char const* const configured =
            std::getenv("RICH_INDIVIDUAL_ADAPTIVE_MODE");
        result.configured = configured != nullptr && configured[0] != '\0';
        result.enabled = parseEnvironmentToggle(
            "RICH_INDIVIDUAL_ADAPTIVE_MODE", false, locally_valid);
        int mask = (result.configured ? 1 : 0) | (result.enabled ? 2 : 0) |
            (locally_valid ? 0 : 4);
#ifdef RICH_MPI
        int minimum_mask = mask;
        int maximum_mask = mask;
        MPI_Allreduce(MPI_IN_PLACE, &minimum_mask, 1, MPI_INT, MPI_MIN,
                      MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &maximum_mask, 1, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
        if((maximum_mask & 4) != 0 || minimum_mask != maximum_mask)
            throw std::invalid_argument(
                "Invalid or inconsistent RICH_INDIVIDUAL_ADAPTIVE_MODE");
#else
        if((mask & 4) != 0)
            throw std::invalid_argument(
                "Invalid RICH_INDIVIDUAL_ADAPTIVE_MODE");
#endif
        return result;
    }();
    return override_state;
}

char const* IntegrationModeName(TimeIntegrationMode mode)
{
    return mode == TimeIntegrationMode::Individual ? "individual" : "global";
}
}

bool Simulation::AdaptiveIntegrationModeWillEnable(bool requested)
{
    AdaptiveModeEnvironmentOverride const& runtime =
        adaptiveModeEnvironmentOverride();
    return runtime.configured ? runtime.enabled : requested;
}

void Simulation::SetAdaptiveIntegrationMode(bool enabled,
                                            IndividualTimeStepOptions options)
{
    AdaptiveModeEnvironmentOverride const& runtime =
        adaptiveModeEnvironmentOverride();
    if(runtime.configured)
        enabled = runtime.enabled;
    if(enabled)
        for(const std::shared_ptr<PhysicsStep> &physicsStep : this->physics)
            requireIndividualTimeStepSupport(*physicsStep);
    if(options.full_source_sweep_interval_minimum_steps == 0 ||
       !std::isfinite(options.bin_anchor_margin) ||
       options.bin_anchor_margin < 0.0 || options.bin_anchor_margin > 1.0 ||
       options.adaptive_dwell_min_steps == 0 ||
       options.adaptive_minimum_samples == 0 ||
       options.adaptive_ramp_individual_events == 0 ||
       options.adaptive_ramp_global_steps == 0 ||
       options.adaptive_gate_interval_steps == 0 ||
       options.adaptive_dwell_backoff_cap == 0 ||
       !std::isfinite(options.adaptive_probe_fraction) ||
       options.adaptive_probe_fraction < 0.0 ||
       !std::isfinite(options.adaptive_margin) ||
       options.adaptive_margin < 1.0 ||
       !std::isfinite(options.adaptive_gain_minimum) ||
       options.adaptive_gain_minimum < 1.0 ||
       !std::isfinite(options.adaptive_dwell_wall_max_seconds) ||
       options.adaptive_dwell_wall_max_seconds < 0.0)
        throw std::invalid_argument("Invalid adaptive integration options");
    // Individual mode is entered with a fresh scheduler whose quantum is
    // derived from the global step of that moment.
    options.time_quantum = 0;
    this->adaptiveMode = AdaptiveModeState();
    this->adaptiveMode.enabled = enabled;
    this->adaptiveMode.individualOptions = options;
    if(this->individualScheduler)
        this->individualScheduler->applyRuntimePolicyOptions(options);
    {
        SimulationAutoTuneState& auto_tune = AutoTuneStateFor(this);
        auto_tune.pending_one_shot_amr = nullptr;
        auto_tune.resetSpreadForNewPhase();
        auto_tune.resetSegmentation();
        auto_tune.margin_initialized = false;
        auto_tune.configureAnchorMargin(options.bin_anchor_margin);
    }
    if(enabled && this->rank == 0)
        std::cout << std::setprecision(6)
                  << "RICH_MODE_CONTROLLER enabled=1"
                  << " start_mode=" << IntegrationModeName(this->timeIntegrationMode)
                  << " dwell_min_steps=" << options.adaptive_dwell_min_steps
                  << " minimum_samples=" << options.adaptive_minimum_samples
                  << " ramp_events=" << options.adaptive_ramp_individual_events
                  << " ramp_steps=" << options.adaptive_ramp_global_steps
                  << " probe_fraction=" << options.adaptive_probe_fraction
                  << " margin=" << options.adaptive_margin
                  << " gain_min=" << options.adaptive_gain_minimum
                  << " gate_interval=" << options.adaptive_gate_interval_steps
                  << " dwell_backoff_cap=" << options.adaptive_dwell_backoff_cap
                  << std::endl;
}

void Simulation::adaptiveResetWindow(void)
{
    this->adaptiveMode.stepsInMode = 0;
    this->adaptiveMode.wallTotalInMode = 0;
    this->adaptiveMode.wallMeasured = 0;
    this->adaptiveMode.simMeasured = 0;
}

void Simulation::adaptiveLogDecision(TimeIntegrationMode mode,
                                     char const* action, double tau) const
{
    if(this->rank != 0)
        return;
    AdaptiveModeState const& a = this->adaptiveMode;
    std::cout << std::setprecision(12)
              << "RICH_MODE_DECISION cycle=" << this->tracker.getCycle()
              << " time=" << this->tracker.getTime()
              << " mode=" << IntegrationModeName(mode)
              << " phase=" << (a.probing ? "probe" : "dwell")
              << " steps=" << a.stepsInMode
              << " wall_s=" << a.wallTotalInMode
              << " tau=" << tau
              << " tau_individual=" << a.tauIndividual
              << " tau_global=" << a.tauGlobal
              << " gain_bound=" << a.gainBound
              << " gain_bound_uniform_caps=" << a.gainBoundUniformCaps
              << " dwell_multiplier=" << a.dwellMultiplier
              << " action=" << action << std::endl;
}

void Simulation::adaptiveRequestSwitch(TimeIntegrationMode target,
                                       std::string const& reason)
{
    if(target == this->timeIntegrationMode)
        return;
    if(this->timeIntegrationMode == TimeIntegrationMode::Individual)
    {
        // Leaving individual mode needs one all-active event so that every
        // cell is committed at the same tick; the switch follows it.
        this->adaptiveMode.switchToGlobalRequested = true;
        this->adaptiveMode.pendingReason = reason;
        this->RequestSynchronizedIndividualEvent();
        return;
    }
    this->adaptiveEnterIndividual(reason);
}

// Collective (every rank calls it at the same switch).  The switch itself does
// no physics, only ownership and ghost bookkeeping, so before/after sums must
// agree to round-off (plan S7 gate b).
void Simulation::adaptiveLogSwitchState(char const* phase, char const* direction,
                                        std::size_t owned, double next_dt,
                                        double scheduler_next_dt) const
{
    double sums[8] = {static_cast<double>(std::min(owned, this->extensives.size())),
                      0, 0, 0, 0, 0, 0, 0};
    for(std::size_t i = 0; i < this->extensives.size() && i < owned; ++i)
    {
        Conserved3D const& e = this->extensives[i];
        sums[1] += e.mass;
        sums[2] += e.momentum.x;
        sums[3] += e.momentum.y;
        sums[4] += e.momentum.z;
        sums[5] += std::abs(e.momentum.x) + std::abs(e.momentum.y) +
            std::abs(e.momentum.z);
        sums[6] += e.energy;
        sums[7] += e.Erad;
    }
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, sums, 8, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    if(this->rank != 0)
        return;
    std::cout << std::setprecision(17)
              << "RICH_MODE_SWITCH_STATE cycle=" << this->tracker.getCycle()
              << " time=" << this->tracker.getTime()
              << " phase=" << phase << " direction=" << direction
              << " owned_cells=" << static_cast<unsigned long long>(sums[0])
              << " mass=" << sums[1] << " momentum_x=" << sums[2]
              << " momentum_y=" << sums[3] << " momentum_z=" << sums[4]
              << " momentum_abs=" << sums[5] << " energy=" << sums[6]
              << " erad=" << sums[7] << " next_dt=" << next_dt
              << " scheduler_next_dt=" << scheduler_next_dt << std::endl;
}

void Simulation::adaptiveEnterGlobal(std::string const& reason)
{
    if(!this->individualScheduler)
        throw std::logic_error(
            "Cannot leave individual mode without a scheduler");
    double next_dt = this->individualScheduler->nextEventTimeStep();
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &next_dt, 1, MPI_DOUBLE, MPI_MIN,
                  MPI_COMM_WORLD);
#endif
    double const scheduler_next_dt = next_dt;
    if(!(std::isfinite(next_dt) && next_dt > 0))
        next_dt = this->lastStepAdvance;
    // The first global step may be as long as the finest occupied bin: every
    // cell's bin lies within its own limits, so that length is legal for all
    // cells (and the global CFL evaluation still caps it).  The next event of
    // the individual schedule can be far shorter (a mid-interval shortening
    // cascade put it at 5e-5 against bins of 1e-3 on the TDE); starting the
    // global probe there, with the step growing 1.25x per step, spent the
    // whole probe ramping and made global mode look slower than it is.
    {
        double const finest_bin_dt = std::ldexp(
            this->individualScheduler->timeQuantum(),
            static_cast<int>(this->individualScheduler->minimumOccupiedBin()));
        if(std::isfinite(finest_bin_dt) && finest_bin_dt > next_dt)
            next_dt = finest_bin_dt;
    }
#ifdef RICH_MPI
    // A segmented partition (several curve ranges per rank, built for
    // individual events) returns to one weighted range per rank before the
    // global steps, while the scheduler state it migrates still exists.  The
    // weighted rebalance cuts positional ranges (HilbertLoadBalancer::
    // rebalance).  Agreed across ranks; a failure aborts the switch.
    {
        std::shared_ptr<HilbertLoadBalancer<Vector3D>> const hilbert =
            std::dynamic_pointer_cast<HilbertLoadBalancer<Vector3D>>(
                this->tess.GetLoadBalancer());
        int const local_segmented =
            hilbert && !hilbert->positionalOwnership() ? 1 : 0;
        int segmented_extrema[2] = {local_segmented, -local_segmented};
        MPI_Allreduce(MPI_IN_PLACE, segmented_extrema, 2, MPI_INT, MPI_MAX,
                      MPI_COMM_WORLD);
        if(segmented_extrema[0] != -segmented_extrema[1])
            throw std::logic_error(
                "Segmented Hilbert ownership differs across MPI ranks");
        if(segmented_extrema[0] != 0)
        {
            std::shared_ptr<PhysicsStep> const balance_step =
                this->findIndividualBalanceStep();
            if(!balance_step)
                throw std::logic_error(
                    "Segmented Hilbert ownership has no balancing physics step");
            IndividualRebalanceResult const collapse =
                this->rebalanceToPositionalOwnership(balance_step);
            std::shared_ptr<HilbertLoadBalancer<Vector3D>> const collapsed =
                std::dynamic_pointer_cast<HilbertLoadBalancer<Vector3D>>(
                    this->tess.GetLoadBalancer());
            int positional = collapse.applied && collapsed &&
                collapsed->positionalOwnership() ? 1 : 0;
            MPI_Allreduce(MPI_IN_PLACE, &positional, 1, MPI_INT, MPI_MIN,
                          MPI_COMM_WORLD);
            if(positional == 0)
                throw std::logic_error(
                    "Segmented Hilbert ownership did not collapse before global mode");
            this->individualSegmentMigrationSeconds += collapse.maximumSeconds;
            if(this->rank == 0)
                std::cout << "RICH_SEGMENT_COLLAPSE cycle=" << this->tracker.getCycle()
                          << " migrated_cells=" << collapse.migratedCells
                          << " seconds=" << collapse.maximumSeconds << std::endl;
        }
        // The next individual period measures afresh: its positional
        // reference, ledger and previous-event sample belong to it.
        this->individualSegmentDecision = IndividualSegmentDecisionState();
        this->lastIndividualEventLedgerLocalSeconds = 0;
    }
#endif
    // Individual mode keeps owned-only canonical extensives.
    this->adaptiveLogSwitchState("before", "individual_to_global",
        this->extensives.size(), next_dt, scheduler_next_dt);
    for(const std::shared_ptr<PhysicsStep> &physicsStep : this->physics)
        physicsStep->beforeIndividualRebalance();
    this->individualScheduler.reset();
    this->IndividualWakeCache.Clear();
#ifdef RICH_MPI
    WakeDistributedCacheInstance().Invalidate();
#endif
    this->timeIntegrationMode = TimeIntegrationMode::Global;
    this->individualSynchronizedEventRequested = false;
    this->adaptiveMode.switchToGlobalRequested = false;
    if(SimulationAutoTuneState* const auto_tune = FindAutoTuneState(this))
    {
        auto_tune->pending_one_shot_amr = nullptr;
        auto_tune->resetSpreadForNewPhase();
        auto_tune->resetSegmentation();
    }
#ifdef RICH_MPI
    this->individualActiveHilbertBoundaries.clear();
    // The global path keeps ghost primitives behind the owned cells; the
    // committed individual state is owned-only.
    ComputationalCell3D cdummy;
    MPI_exchange_data(this->tess, this->cells, true, 1, &cdummy);
#endif
    this->tsc->SetTimeStep(next_dt);
    ++this->adaptiveMode.switches;
    this->adaptiveLogSwitchState("after", "individual_to_global",
        this->tess.GetPointNo(), next_dt, scheduler_next_dt);
    if(this->rank == 0)
        std::cout << std::setprecision(12)
                  << "RICH_MODE_SWITCH cycle=" << this->tracker.getCycle()
                  << " time=" << this->tracker.getTime()
                  << " from=individual to=global reason=\"" << reason << "\""
                  << " tau_individual=" << this->adaptiveMode.tauIndividual
                  << " tau_global=" << this->adaptiveMode.tauGlobal
                  << " gain_bound=" << this->adaptiveMode.gainBound
                  << " first_global_dt=" << next_dt
                  << " switches=" << this->adaptiveMode.switches << std::endl;
    this->adaptiveResetWindow();
}

void Simulation::adaptiveEnterIndividual(std::string const& reason)
{
    for(const std::shared_ptr<PhysicsStep> &physicsStep : this->physics)
        requireIndividualTimeStepSupport(*physicsStep);
    // Global mode owns the first GetPointNo() cells.
    this->adaptiveLogSwitchState("before", "global_to_individual",
        this->tess.GetPointNo(), this->tsc->GetTimeStep(),
        std::numeric_limits<double>::quiet_NaN());
    // On the global state, before the owned-only resize: the generator
    // velocities of the first individual intervals.
    for(const std::shared_ptr<PhysicsStep> &physicsStep : this->physics)
        physicsStep->prepareIndividualEntry(this->tsc->GetTimeStep());
    for(const std::shared_ptr<PhysicsStep> &physicsStep : this->physics)
    {
        physicsStep->beforeIndividualRebalance();
        physicsStep->afterIndividualAMR();
    }
#ifdef RICH_MPI
    this->cells.resize(this->tess.GetPointNo());
    this->extensives.resize(this->tess.GetPointNo());
    this->individualActiveHilbertBoundaries.clear();
    this->individualSegmentDecision = IndividualSegmentDecisionState();
    this->lastIndividualEventLedgerLocalSeconds = 0;
#endif
    double dt = this->tsc->GetTimeStep();
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &dt, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
#endif
    if(!(std::isfinite(dt) && dt > 0))
        dt = this->lastStepAdvance;
    this->tsc->SetTimeStep(dt);
    if(SimulationAutoTuneState* const auto_tune = FindAutoTuneState(this))
    {
        if(!auto_tune->margin_user_overridden)
            this->adaptiveMode.individualOptions.bin_anchor_margin =
                auto_tune->tuned_anchor_margin;
        auto_tune->resetSpreadForNewPhase();
        auto_tune->resetSegmentation();
    }
    this->individualScheduler = std::make_unique<IndividualTimeStepScheduler>(
        this->adaptiveMode.individualOptions);
    this->IndividualWakeCache.Clear();
#ifdef RICH_MPI
    WakeDistributedCacheInstance().Invalidate();
#endif
    this->timeIntegrationMode = TimeIntegrationMode::Individual;
    this->individualSynchronizedEventRequested = false;
    ++this->adaptiveMode.switches;
    this->adaptiveLogSwitchState("after", "global_to_individual",
        this->extensives.size(), dt, std::numeric_limits<double>::quiet_NaN());
    if(this->rank == 0)
        std::cout << std::setprecision(12)
                  << "RICH_MODE_SWITCH cycle=" << this->tracker.getCycle()
                  << " time=" << this->tracker.getTime()
                  << " from=global to=individual reason=\"" << reason << "\""
                  << " tau_individual=" << this->adaptiveMode.tauIndividual
                  << " tau_global=" << this->adaptiveMode.tauGlobal
                  << " gain_bound=" << this->adaptiveMode.gainBound
                  << " initial_dt=" << dt
                  << " switches=" << this->adaptiveMode.switches << std::endl;
    this->adaptiveResetWindow();
}

double Simulation::adaptiveGainBound(void)
{
    // Every step with per-cell limits contributes cell by cell; the others act
    // as a uniform cap, as in a global step.  A step counts as per-cell only
    // when every rank has its limits, so all ranks bound the same quantity.
    // The legacy bound, the form before radiation had per-cell limits, takes
    // only limits evaluated on the current state (hydro) per cell and every
    // cached per-cell step (radiation) as its uniform cap; it is logged in
    // RICH_MODE_GAIN beside the bound.
    // The hydro limits need the face velocities of the mesh they are
    // evaluated on, known only for the mesh the hydro step leaves.  When that
    // mesh was rebuilt since on any rank (the post-step callback's AMR pass, a
    // rebalance after the hydro step), the bound is skipped rather than formed
    // with hydro as a cap, and the next global step retries it.
    std::size_t const count = this->physics.size();
    std::vector<std::vector<double>> own(count);
    std::vector<int> per_cell(count, 0);
    int stale = 0;
    for(std::size_t index = 0; index < count; ++index)
    {
        per_cell[index] =
            this->physics[index]->collectCellTimeStepLimits(own[index]) ? 1 : 0;
        if(this->physics[index]->cellTimeStepLimitsStale())
            stale = 1;
    }
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &stale, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
    this->adaptiveMode.gainRetry = stale != 0;
    if(stale != 0)
    {
        std::size_t const streak = ++this->adaptiveMode.gainSkipStreak;
        // First skip of a streak, then at powers of two.
        if(this->rank == 0 && (streak & (streak - 1)) == 0)
            std::cout << std::setprecision(12)
                      << "RICH_MODE_GAIN_SKIPPED cycle=" << this->tracker.getCycle()
                      << " time=" << this->tracker.getTime()
                      << " reason=stale_cell_limits consecutive=" << streak
                      << " retry=next_global_step" << std::endl;
        this->adaptiveMode.gainBoundUniformCaps =
            std::numeric_limits<double>::quiet_NaN();
        return std::numeric_limits<double>::quiet_NaN();
    }
    this->adaptiveMode.gainSkipStreak = 0;
    std::size_t provider = count;
    // Twice: agree on which steps have limits, then on which of them cover
    // the same cells one to one.
    for(int pass = 0; pass < 2; ++pass)
    {
        if(pass == 1)
            for(std::size_t index = 0; index < count; ++index)
                if(per_cell[index] != 0 &&
                   own[index].size() != own[provider].size())
                    per_cell[index] = 0;
#ifdef RICH_MPI
        if(count > 0)
            MPI_Allreduce(MPI_IN_PLACE, per_cell.data(),
                          static_cast<int>(count), MPI_INT, MPI_MIN,
                          MPI_COMM_WORLD);
#endif
        provider = count;
        for(std::size_t index = 0; index < count && provider == count; ++index)
            if(per_cell[index] != 0)
                provider = index;
        if(provider == count)
            return std::numeric_limits<double>::quiet_NaN();
    }
    std::size_t const cell_count = own[provider].size();
    bool have_legacy = false;
    for(std::size_t index = 0; index < count; ++index)
        if(per_cell[index] != 0 &&
           !this->physics[index]->cellTimeStepLimitsCached())
            have_legacy = true;
    std::vector<double> limits(cell_count, std::numeric_limits<double>::infinity());
    std::vector<double> legacy(cell_count, std::numeric_limits<double>::infinity());
    // Per step: its smallest per-cell limit or its uniform cap (MIN), and the
    // cells whose limit it sets (SUM).
    std::vector<double> minima(count, std::numeric_limits<double>::infinity());
    std::vector<double> binding(count, 0);
    double fallbacks = 0;
    // Each step's global limit: the cap of a step without per-cell limits,
    // and of a cached per-cell step in the legacy bound.
    std::vector<double> caps(count, std::numeric_limits<double>::infinity());
    for(std::size_t index = 0; index < count; ++index)
    {
        double const cap = this->physics[index]->suggestTimeStep();
        if(std::isfinite(cap) && cap > 0)
            caps[index] = cap;
        bool const cells_here = per_cell[index] != 0;
        bool const cells_legacy = cells_here &&
            !this->physics[index]->cellTimeStepLimitsCached();
        if(cells_here)
        {
            fallbacks += static_cast<double>(
                this->physics[index]->cellTimeStepLimitFallbacks());
            for(double const limit : own[index])
                if(limit > 0)
                    minima[index] = std::min(minima[index], limit);
            double const own_minimum =
                this->physics[index]->cellTimeStepLimitMinimum();
            if(own_minimum > 0)
                minima[index] = std::min(minima[index], own_minimum);
        }
        else
            minima[index] = caps[index];
        for(std::size_t cell = 0; cell < cell_count; ++cell)
        {
            limits[cell] = std::min(limits[cell],
                cells_here ? own[index][cell] : caps[index]);
            legacy[cell] = std::min(legacy[cell],
                cells_legacy ? own[index][cell] : caps[index]);
        }
    }
    for(std::size_t cell = 0; cell < cell_count; ++cell)
    {
        std::size_t winner = count;
        double smallest = std::numeric_limits<double>::infinity();
        for(std::size_t index = 0; index < count; ++index)
        {
            double const limit = per_cell[index] != 0 ?
                own[index][cell] : caps[index];
            if(limit > 0 && limit < smallest)
            {
                smallest = limit;
                winner = index;
            }
        }
        if(winner < count)
            binding[winner] += 1;
    }
    // Ideal global steps: the smallest limit of each set (MIN).  The bound's
    // also takes every per-cell step's own minimum, so a cell left without a
    // limit here (migrated) cannot raise the reference step: coverage gaps
    // only move cells to coarser bins.
    std::vector<double> smallest(2 + count);
    smallest[0] = smallest[1] = std::numeric_limits<double>::infinity();
    for(std::size_t cell = 0; cell < cell_count; ++cell)
    {
        if(std::isfinite(limits[cell]) && limits[cell] > 0)
            smallest[0] = std::min(smallest[0], limits[cell]);
        if(std::isfinite(legacy[cell]) && legacy[cell] > 0)
            smallest[1] = std::min(smallest[1], legacy[cell]);
    }
    for(std::size_t index = 0; index < count; ++index)
        if(per_cell[index] != 0 && std::isfinite(minima[index]))
            smallest[0] = std::min(smallest[0], minima[index]);
    std::copy(minima.begin(), minima.end(), smallest.begin() + 2);
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, smallest.data(),
                  static_cast<int>(smallest.size()), MPI_DOUBLE, MPI_MIN,
                  MPI_COMM_WORLD);
#endif
    double const dt_global = smallest[0];
    double const dt_legacy = smallest[1];
    if(!(std::isfinite(dt_global) && dt_global > 0))
        return std::numeric_limits<double>::quiet_NaN();
    // The grid an individual phase would use: m times the last global step's
    // CFL/source suggestion under an anchor margin (as initialization), else
    // the smallest limit.  Bins may fall below initial_bin (radiation-limited
    // cells); update counts are normalized against the combined limit.
    // Initialization caps the suggestion by the tightest hydro limit on the
    // switch state; here the hydro steps' current minimum stands in for it (the
    // one of the last switch is stale and would gate the probe that refreshes it).
    double hydro_reference = 0;
    for(std::size_t index = 0; index < count; ++index)
        if(this->physics[index]->contributesIndividualHydrodynamicSignal() &&
           std::isfinite(smallest[2 + index]) && smallest[2 + index] > 0)
            hydro_reference = hydro_reference > 0 ?
                std::min(hydro_reference, smallest[2 + index]) : smallest[2 + index];
    double const anchor_suggestion = this->adaptiveMode.anchorReferenceStep;
    double const anchor_reference = anchor_suggestion > 0 && hydro_reference > 0 ?
        std::min(anchor_suggestion, hydro_reference) :
        (anchor_suggestion > 0 ? anchor_suggestion : hydro_reference);
    IndividualTimeStepOptions const& options =
        this->adaptiveMode.individualOptions;
    double const dt_grid = options.bin_anchor_margin > 0 && anchor_reference > 0 ?
        options.bin_anchor_margin * anchor_reference : dt_global;
    double const anchor_scale = dt_grid / dt_global;
    int const bin_span = options.maximum_bin > options.initial_bin ?
        static_cast<int>(options.maximum_bin - options.initial_bin) : 0;
    // Ideal individual cell-updates per global step: each cell steps at the
    // power-of-two bin its limit allows, the finest bin being the global step.
    // Layout: new bound {sum 2^-bin, cells}, legacy bound {same}, fallbacks,
    // cells per bin of the new bound, cells bound per step.
    std::size_t const bins = static_cast<std::size_t>(bin_span) + 1;
    std::vector<double> totals(5 + bins + count, 0);
    // The top bin is decided before the ratio is formed, so the ratio stays
    // below 2^bin_span and its bin converts to int safely.
    // Below the grid's finest bin only on an anchored grid (limit < dt_min).
    auto bin_of = [bin_span](double limit, double dt_min)
    {
        if(!std::isfinite(limit) || std::ldexp(limit, -bin_span) >= dt_min)
            return bin_span;
        double const bin = std::floor(std::log2(limit / dt_min));
        return bin > -60 ? static_cast<int>(bin) : -60;
    };
    // Under the bin-spread cap (IndividualTimeStepScheduler::maximumBinSpread)
    // no bin exceeds the anchor bin, bin 0 of this grid, by more than K.
    // When not explicitly locked by RICH_INDIVIDUAL_MAX_BIN_SPREAD, mirror the
    // entry auto-tuner's K = min(4, K_cfl) from the exact same limits.
    int const finest_bin = 0;
    int spread = IndividualTimeStepScheduler::maximumBinSpread();
    if(ShouldEnableAdaptiveBinSpread(options))
    {
        std::array<std::uint64_t, 8> gain_hist{};
        for(std::size_t cell = 0; cell < cell_count; ++cell)
        {
            double const lim = limits[cell];
            if(std::isfinite(lim) && lim > 0.0)
            {
                ++gain_hist[static_cast<std::size_t>(
                    BinSpreadRatioBucket(lim, dt_grid))];
                ++gain_hist[7];
            }
        }
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, gain_hist.data(), 8, MPI_UINT64_T,
                      MPI_SUM, MPI_COMM_WORLD);
#endif
        std::array<std::uint64_t, 7> h{};
        for(std::size_t b = 0; b < 7; ++b)
            h[b] = gain_hist[b];
        int const k_cfl = ComputeKCflFromHistogram(h, gain_hist[7]);
        spread = std::min(4, k_cfl);
    }
    for(std::size_t cell = 0; cell < cell_count; ++cell)
    {
        if(limits[cell] > 0)
        {
            int const bin = spread >= 0 ? std::min(bin_of(limits[cell], dt_grid), finest_bin + spread) :
                bin_of(limits[cell], dt_grid);
            totals[0] += std::ldexp(1.0, -bin);
            totals[1] += 1;
            totals[5 + static_cast<std::size_t>(std::max(bin, 0))] += 1;
        }
        if(legacy[cell] > 0 && std::isfinite(dt_legacy) && dt_legacy > 0)
        {
            totals[2] += std::ldexp(1.0, -bin_of(legacy[cell], dt_legacy));
            totals[3] += 1;
        }
    }
    totals[4] = fallbacks;
    std::copy(binding.begin(), binding.end(), totals.begin() + 5 + bins);
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, totals.data(), static_cast<int>(totals.size()),
                  MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
    // Under an anchor margin the grid's bins last 2^bin * dt_grid (dt_grid = m
    // times the last global step's hydro/source suggestion): the update count
    // on that grid, normalized against the combined global limit dt_global.
    double const bound = totals[0] > 0 && totals[1] > 0 ?
        anchor_scale * totals[1] / totals[0] : std::numeric_limits<double>::quiet_NaN();
    this->adaptiveMode.gainBoundUniformCaps =
        have_legacy && totals[2] > 0 && totals[3] > 0 ?
        totals[3] / totals[2] : std::numeric_limits<double>::quiet_NaN();
    if(this->rank == 0)
    {
        std::ostringstream line;
        line << std::setprecision(6)
             << "RICH_MODE_GAIN cycle=" << this->tracker.getCycle()
             << " time=" << std::setprecision(12) << this->tracker.getTime()
             << std::setprecision(6)
             << " gain_bound=" << bound
             << " gain_bound_uniform_caps="
             << this->adaptiveMode.gainBoundUniformCaps
             << " dt_cell_min=" << dt_global << " limits=";
        for(std::size_t index = 0; index < count; ++index)
            line << (index ? "," : "") << this->physics[index]->getName()
                 << ':' << (per_cell[index] != 0 ? "cell" : "cap") << ':'
                 << smallest[2 + index];
        line << " bound_cells=";
        for(std::size_t index = 0; index < count; ++index)
            line << (index ? "," : "") << this->physics[index]->getName()
                 << ':' << static_cast<unsigned long long>(
                        totals[5 + bins + index]);
        line << " bins=";
        bool first = true;
        for(std::size_t bin = 0; bin < bins; ++bin)
            if(totals[5 + bin] > 0)
            {
                line << (first ? "" : ",") << bin << ':'
                     << static_cast<unsigned long long>(totals[5 + bin]);
                first = false;
            }
        line << " fallback_cells="
             << static_cast<unsigned long long>(totals[4]);
        std::cout << line.str() << std::endl;
    }
    return bound;
}

void Simulation::adaptiveAfterStep(TimeIntegrationMode mode)
{
    AdaptiveModeState& a = this->adaptiveMode;
    if(!a.enabled)
        return;
    IndividualTimeStepOptions const& o = a.individualOptions;
    bool const individual = mode == TimeIntegrationMode::Individual;
    std::size_t const ramp = individual ?
        o.adaptive_ramp_individual_events : o.adaptive_ramp_global_steps;
    ++a.stepsInMode;
    a.wallTotalInMode += this->lastStepSecondsMax;
    if(a.stepsInMode > ramp)
    {
        a.wallMeasured += this->lastStepSecondsMax;
        a.simMeasured += this->lastStepAdvance;
    }
    if(!individual && (a.stepsInMode == 1 ||
                       a.stepsInMode % o.adaptive_gate_interval_steps == 0 ||
                       a.gainRetry))
        a.gainBound = this->adaptiveGainBound();
    // Return after a probe that a domain change made stale: re-measure global
    // in two blocks after its ramp; if the saved post-change individual
    // throughput still beats both by the decision margin, adopt individual
    // without the full global dwell.  Otherwise the ordinary dwell continues
    // with the samples already collected.
    if(!individual && a.StaleProbeValid && a.StaleProbeEpoch == a.domainEpoch && a.stepsInMode > ramp)
    {
        std::size_t const BlockSteps = std::max<std::size_t>(8, o.adaptive_minimum_samples);
        if(a.StaleBlocks < 2)
        {
            a.StaleBlockWall += this->lastStepSecondsMax;
            a.StaleBlockSim += this->lastStepAdvance;
            ++a.StaleBlockSteps;
            if(a.StaleBlockSteps >= BlockSteps)
            {
                double const BlockTau = a.StaleBlockWall > 0 ? a.StaleBlockSim / a.StaleBlockWall : 0;
                a.StaleBlockTau[a.StaleBlocks] = BlockTau;
                ++a.StaleBlocks;
                a.StaleBlockWall = 0;
                a.StaleBlockSim = 0;
                a.StaleBlockSteps = 0;
            }
        }
        // Ordinary dwell decisions wait for both blocks (and for a deferred
        // decision), so a probe cannot start between them.
        if(a.StaleBlocks < 2 || this->adaptiveDecisionsDeferred)
            return;
        {
            double const BestGlobal = std::max(a.StaleBlockTau[0], a.StaleBlockTau[1]);
            bool const Adopt = BestGlobal > 0 && a.StaleProbeTau >= o.adaptive_margin * BestGlobal;
            a.StaleProbeValid = false;
            if(this->rank == 0)
                std::cout << std::setprecision(12) << "RICH_MODE_STALE_RECHECK cycle=" << this->tracker.getCycle()
                          << " time=" << this->tracker.getTime() << " epoch=" << a.domainEpoch
                          << " individual_tau=" << a.StaleProbeTau << " global_block_tau=" << a.StaleBlockTau[0]
                          << "," << a.StaleBlockTau[1] << " block_steps=" << BlockSteps << " ramp=" << ramp
                          << " margin=" << o.adaptive_margin << " action=" << (Adopt ? "adopt_individual" : "continue_global")
                          << std::endl;
            if(Adopt)
            {
                a.tauGlobal = BestGlobal;
                a.tauGlobalEpoch = a.domainEpoch;
                a.tauIndividual = a.StaleProbeTau;
                a.tauIndividualEpoch = a.domainEpoch;
                a.dwellMultiplier = 1;
                a.individualAdopted = true;
                ++a.decisions;
                this->adaptiveLogDecision(mode, "adopt_individual_after_stale_baseline", BestGlobal);
                this->adaptiveRequestSwitch(TimeIntegrationMode::Individual,
                    "saved individual probe beats the re-measured global baseline");
                return;
            }
        }
    }

    if(individual && a.switchToGlobalRequested)
    {
        if(this->IndividualStateSynchronized())
            this->adaptiveEnterGlobal(a.pendingReason);
        return;
    }
    if(a.stepsInMode < ramp + o.adaptive_minimum_samples || !(a.wallMeasured > 0))
        return;
    // A driver target pending on the global path postpones every decision to
    // the first global step after it (SetAdaptiveDecisionsDeferred).
    if(!individual && this->adaptiveDecisionsDeferred)
        return;
    double const tau = a.simMeasured / a.wallMeasured;
    double& tau_here = individual ? a.tauIndividual : a.tauGlobal;
    std::uint64_t& tau_here_epoch =
        individual ? a.tauIndividualEpoch : a.tauGlobalEpoch;
    double const tau_other = individual ? a.tauGlobal : a.tauIndividual;
    std::uint64_t const tau_other_epoch =
        individual ? a.tauGlobalEpoch : a.tauIndividualEpoch;
    TimeIntegrationMode const other = individual ?
        TimeIntegrationMode::Global : TimeIntegrationMode::Individual;

    if(a.probing)
    {
        if(a.wallTotalInMode < a.probeWallBudget)
            return;
        // An individual probe decides only once its measured window spans the
        // interval of the coarsest occupied bin, i.e. every cell has stepped at
        // least once in it.  A shorter window measures a fraction of the cycle
        // (all-active events, or a run of closely spaced events) and can be
        // off by an order of magnitude either way (TDE job 10208589, t=21.13: a
        // 20-event probe, 7 of them measured, all in a burst of events 0.004 of
        // the global step apart, gave 0.04x global against 0.78x for the
        // previous probe).  Waiting stops at four times the wall budget, so a
        // probe of a mode that is truly slow still ends.  The scheduler state is
        // replicated, so is this branch (one MPI_MAX per event while waiting).
        if(individual && a.wallTotalInMode < 4 * a.probeWallBudget &&
           this->individualScheduler && this->individualScheduler->initialized())
        {
            int coarsest_bin = -1;
            for(CellTimeState const& state : this->individualScheduler->states())
                coarsest_bin = std::max(coarsest_bin, static_cast<int>(state.time_bin));
#ifdef RICH_MPI
            MPI_Allreduce(MPI_IN_PLACE, &coarsest_bin, 1, MPI_INT, MPI_MAX,
                          MPI_COMM_WORLD);
#endif
            double const coarsest_interval = coarsest_bin < 0 ? 0 :
                this->individualScheduler->timeQuantum() * static_cast<double>(
                    this->individualScheduler->binTicks(
                        static_cast<std::uint8_t>(coarsest_bin)));
            if(a.simMeasured < coarsest_interval)
            {
                // Logged on the first event that extends: the previous event
                // was not yet eligible to decide (before the ramp and sample
                // gate, or before the wall budget).
                bool const previous_eligible =
                    a.stepsInMode > ramp + o.adaptive_minimum_samples &&
                    a.wallTotalInMode - this->lastStepSecondsMax >= a.probeWallBudget;
                if(this->rank == 0 && !previous_eligible)
                    std::cout << std::setprecision(12)
                              << "RICH_MODE_PROBE_EXTENDED cycle=" << this->tracker.getCycle()
                              << " time=" << this->tracker.getTime()
                              << " measured_sim=" << a.simMeasured
                              << " coarsest_bin=" << coarsest_bin
                              << " coarsest_interval=" << coarsest_interval
                              << " wall_s=" << a.wallTotalInMode
                              << " wall_budget_s=" << a.probeWallBudget
                              << " wall_cap_s=" << 4 * a.probeWallBudget << std::endl;
                return;
            }
        }
        tau_here = tau;
        tau_here_epoch = a.domainEpoch;
        a.probing = false;
        ++a.decisions;
        // The domain changed after the baseline was measured (box growth
        // can change the gravity cost ~10x): the comparison would be against
        // a different workload.  Return to the baseline mode, which then
        // re-measures before the next probe.
        if(tau_other > 0 && tau_other_epoch != a.domainEpoch)
        {
            // A fresh measurement of the baseline, not an inherited long dwell
            // (a backoff of 16 held a 3x-slower individual phase for 1036
            // events on the TDE, job 10222326).
            a.dwellMultiplier = 1;
            // An individual probe measured entirely after the change (the
            // window restarts at a domain change) is kept for a short
            // re-measurement of global, when it passed the sample minimum and
            // covered the coarsest occupied interval.
            a.StaleProbeValid = false;
            if(individual && o.adaptive_stale_recheck && this->individualScheduler &&
               this->individualScheduler->initialized())
            {
                int CoarsestBin = -1;
                for(CellTimeState const& state : this->individualScheduler->states())
                    CoarsestBin = std::max(CoarsestBin, static_cast<int>(state.time_bin));
#ifdef RICH_MPI
                MPI_Allreduce(MPI_IN_PLACE, &CoarsestBin, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
#endif
                double const CoarsestInterval = CoarsestBin < 0 ? 0 :
                    this->individualScheduler->timeQuantum() * static_cast<double>(
                        this->individualScheduler->binTicks(static_cast<std::uint8_t>(CoarsestBin)));
                bool const Covered = CoarsestBin >= 0 && a.simMeasured >= CoarsestInterval;
                if(Covered && tau > 0)
                {
                    a.StaleProbeValid = true;
                    a.StaleProbeTau = tau;
                    a.StaleProbeEpoch = a.domainEpoch;
                    a.StaleBlocks = 0;
                    a.StaleBlockWall = 0;
                    a.StaleBlockSim = 0;
                    a.StaleBlockSteps = 0;
                }
                if(this->rank == 0)
                    std::cout << std::setprecision(12) << "RICH_MODE_STALE_PROBE cycle=" << this->tracker.getCycle()
                              << " time=" << this->tracker.getTime() << " epoch=" << a.domainEpoch
                              << " individual_tau=" << tau << " measured_sim=" << a.simMeasured
                              << " coarsest_interval=" << CoarsestInterval << " saved=" << (a.StaleProbeValid ? 1 : 0)
                              << std::endl;
            }
            this->adaptiveLogDecision(mode,
                (std::string("revert_to_") + IntegrationModeName(other) +
                 "_stale_baseline").c_str(), tau);
            this->adaptiveRequestSwitch(other,
                std::string("baseline of ") + IntegrationModeName(other) +
                " predates a domain change");
            return;
        }
        if(!(tau_other > 0) || tau >= tau_other * o.adaptive_margin)
        {
            a.dwellMultiplier = 1;
            if(individual)
                a.individualAdopted = true;
            this->adaptiveLogDecision(mode,
                (std::string("adopt_") + IntegrationModeName(mode)).c_str(),
                tau);
            this->adaptiveResetWindow();
            return;
        }
        a.dwellMultiplier = std::min(2 * a.dwellMultiplier,
                                     o.adaptive_dwell_backoff_cap);
        this->adaptiveLogDecision(mode,
            (std::string("revert_to_") + IntegrationModeName(other)).c_str(),
            tau);
        this->adaptiveRequestSwitch(other,
            std::string("probe of ") + IntegrationModeName(mode) +
            " was slower");
        return;
    }

    // The dwell also ends after adaptive_dwell_wall_max_seconds in the mode
    // (0 disables), once the ramp and the minimum samples are behind it,
    // so a backed-off dwell cannot hold a mode that became slow.
    bool const dwell_wall_elapsed = o.adaptive_dwell_wall_max_seconds > 0 &&
        a.wallTotalInMode >= o.adaptive_dwell_wall_max_seconds &&
        a.stepsInMode > ramp + o.adaptive_minimum_samples;
    if(a.stepsInMode < ramp + o.adaptive_dwell_min_steps * a.dwellMultiplier &&
       !dwell_wall_elapsed)
        return;
    tau_here = tau;
    tau_here_epoch = a.domainEpoch;
    ++a.decisions;
    // adaptive_stay_individual: after an individual probe was adopted,
    // completed dwells in individual mode start no performance probe of the
    // global mode (their wall time counts against the individual run); the
    // stale-baseline and synchronization paths above are unchanged.
    if(individual && a.individualAdopted && o.adaptive_stay_individual)
    {
        this->adaptiveLogDecision(mode, "stay_individual", tau);
        this->adaptiveResetWindow();
        return;
    }
    if(!individual && std::isfinite(a.gainBound) &&
       a.gainBound < o.adaptive_gain_minimum)
    {
        a.dwellMultiplier = std::min(2 * a.dwellMultiplier,
                                     o.adaptive_dwell_backoff_cap);
        this->adaptiveLogDecision(mode, "stay_global_little_to_gain", tau);
        this->adaptiveResetWindow();
        return;
    }
    a.probing = true;
    a.probeWallBudget = o.adaptive_probe_fraction * a.wallTotalInMode;
    this->adaptiveLogDecision(mode,
        (std::string("probe_") + IntegrationModeName(other)).c_str(), tau);
    this->adaptiveRequestSwitch(other,
        std::string("dwell complete, probing ") + IntegrationModeName(other));
}

// The tightest individual per-cell limit on the switch state, from the
// physics steps (0 when none reports one); the same on every rank.
double Simulation::individualEntryReference(void) const
{
    double reference = 0;
    for(const std::shared_ptr<PhysicsStep> &physicsStep : this->physics)
    {
        double const candidate = physicsStep->individualEntryReferenceStep();
        if(candidate > 0)
            reference = reference > 0 ? std::min(reference, candidate) : candidate;
    }
    return reference;
}

// The anchor reference: the latest global step's CFL/source suggestion,
// capped by the tightest individual per-cell limit on the switch state.
double Simulation::individualAnchorReference(void) const
{
    double const global = this->adaptiveMode.anchorReferenceStep;
    double const entry = this->individualEntryReference();
    if(global > 0 && entry > 0)
        return std::min(global, entry);
    return global > 0 ? global : entry;
}

double Simulation::GetTime(void) const
{
    return this->tracker.getTime();
}

size_t Simulation::GetCycle(void) const
{
    return this->tracker.getCycle();
}

void Simulation::SetCycle(size_t cycle)
{
    this->tracker.cycle = cycle;
    // ReadSimulation restores the cycle on an already constructed Simulation.
    // Remember that provenance so an opt-in pre-event rebalance can
    // distinguish restored committed state from a fresh start.
    this->initializedFromRestart = true;
}

void Simulation::SetTime(double t)
{
    this->tracker.time = t;
    if(this->individualScheduler)
        this->individualScheduler->resetTimeOrigin(t);
}

void Simulation::SetTimeStep(double dt)
{
    this->tsc->SetTimeStep(dt);
    if(this->timeIntegrationMode == TimeIntegrationMode::Individual &&
       this->individualScheduler && this->individualScheduler->initialized())
        StampIndividualCellTimeSteps(this->individualScheduler.get(), this->cells);
}

double Simulation::GetTimeStep(void) const
{
    if(this->timeIntegrationMode == TimeIntegrationMode::Individual &&
       this->individualScheduler && this->individualScheduler->initialized())
        return this->individualScheduler->nextEventTimeStep();
    return this->tsc->GetTimeStep();
}

#ifdef RICH_MPI
    void Simulation::buildDataTransfer(void)
    {
        MPI_exchange_data(this->tess, this->extensives, false);
        MPI_exchange_data(this->tess, this->cells, false);
        const bool individual =
            this->timeIntegrationMode == TimeIntegrationMode::Individual &&
            this->individualScheduler && this->individualScheduler->initialized();
        if(individual)
            MPI_exchange_data(this->tess, this->individualScheduler->states(), false);
        else
        {
            ComputationalCell3D cdummy;
            MPI_exchange_data(this->tess, this->cells, true, 1, &cdummy);
        }
        for(MigrationBuffer &buff : this->migrationBuffers)
        {
            buff.transfer();
        }
        if(individual)
        {
            // Individual state is canonical and owned-only between events.
            this->cells.resize(this->tess.GetPointNo());
            this->extensives.resize(this->tess.GetPointNo());
            this->individualScheduler->rebuildIndex(this->cells);
            StampIndividualCellTimeSteps(this->individualScheduler.get(), this->cells);
        }
    }

    void Simulation::buildDataTransfer(const ExchangeChain &chain)
    {
        if (chain.GetNorg() == 0)
            return;
        for(MigrationBuffer &buff : this->migrationBuffers)
        {
            buff.transferChain(chain);
        }
    }
#endif // RICH_MPI

double Simulation::GetWallclockTime(void) const
{
    return this->wallclockTime;
}

void Simulation::SetWallclockTime(double t)
{
    this->wallclockTime = t;
}

void Simulation::ReportRuntimeAMREvent(
    std::string const& mode, std::size_t const cycle, double const time,
    std::uint64_t const local_cells_before,
    std::uint64_t const local_added_cells,
    std::uint64_t const local_removed_cells,
    std::uint64_t const local_cells_after) const
{
    ValidateRuntimeLogConfiguration();
    std::array<std::uint64_t, 4> counts{{
        local_cells_before, local_added_cells, local_removed_cells,
        local_cells_after}};
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, counts.data(),
                  static_cast<int>(counts.size()), MPI_UINT64_T, MPI_SUM,
                  MPI_COMM_WORLD);
#endif
    if(counts[0] + counts[1] < counts[2] ||
       counts[3] != counts[0] + counts[1] - counts[2])
        throw std::logic_error("AMR runtime cell accounting is inconsistent");
    if(counts[1] == 0 && counts[2] == 0)
        return;

    RuntimeAMROutput output;
    output.mode = mode;
    output.cycle = cycle;
    output.time = time;
    output.cells_before = counts[0];
    output.added_cells = counts[1];
    output.removed_cells = counts[2];
    output.cells_after = counts[3];
    WriteRuntimeAMR(this->rank, RuntimeColorEnabled(), output);
}

void Simulation::step(void)
{
    ValidateRuntimeLogConfiguration();
    bool const detailed_runtime_log = RuntimeLogDetailed();
    bool const runtime_color_enabled = RuntimeColorEnabled();
    if(this->timeIntegrationMode == TimeIntegrationMode::Individual)
    {
        this->stepIndividual();
        this->adaptiveAfterStep(TimeIntegrationMode::Individual);
        return;
    }

    MEMORY_DEBUG_PRINT("Simulation::step START cycle=" + std::to_string(this->tracker.getCycle()));
    this->lastPhysicsTimes.clear();
    this->lastLocalPhysicsTimes.clear();
    auto stepWallStart = std::chrono::high_resolution_clock::now();
    double loadBalanceSwitchSeconds = 0; // switching between the physics' load balances
    std::size_t const step_cycle = this->tracker.getCycle();
    double const step_start_time = this->tracker.getTime();
    std::uint64_t const local_step_active_cells =
        static_cast<std::uint64_t>(this->tess.GetPointNo());
    SourceStepTiming local_source_timing;
    MeshBuildTiming local_mesh_build_timing;
    RuntimeStepOutput retry_output;
    retry_output.mode = "global";
    retry_output.cycle = step_cycle;
    retry_output.active_cells = RuntimeSum(local_step_active_cells);
    retry_output.active_bins = "global";
    double next_time_step = std::numeric_limits<double>::max();
    // double dt = std::numeric_limits<double>::max();
    #ifdef RICH_MPI
        if(this->rank == 0)
    #endif // RICH_MPI
    if(detailed_runtime_log)
    {
        std::cout << "\nCycle " << this->tracker.getCycle() << " at time " << this->tracker.getTime() << std::endl;
    }

    for(std::shared_ptr<PhysicsStep> physics : this->physics)
    {
        std::string name = physics->getName();
        std::size_t retry_attempt = 0;
        int const runtime_rank = this->rank;
        physics->setStepRetryReporter(
            [retry_output, name, retry_attempt, runtime_rank,
             runtime_color_enabled](
                StepRetryRecord const& retry) mutable
            {
                ReportRuntimeRetry(runtime_rank, runtime_color_enabled,
                                   retry_output, name,
                                   ++retry_attempt, retry);
            });
        if(detailed_runtime_log && this->rank == 0)
            std::cout << "Running physics: " << name << std::endl;

        bool didRebalance = false;
        #ifdef RICH_MPI
            // if(this->tracker.getCycle() == this->lastRebalanceCycle + 2)
            // {
            //     physics->dumpCost(this->tracker.getCycle());
            // }

            std::string LB = physics->getRequiredLB();
            // A step that requires no particular load balance ("", e.g. RadiationStep without a cost calculator) runs on the
            // current one. Switching to "" and back made the next step restore its balance every cycle: SetLoadBalancer
            // exchanges all points and rebuilds the mesh (4.3 s per step in 2D_h1, more than the physics).
            bool const noRequiredLB = LB.empty();
            if(noRequiredLB)
                LB = this->currentLB;
            bool firstTime = false;

            if(this->currentLB != LB)
            {
                if(detailed_runtime_log && this->rank == 0) std::cout << "Changing load balance to " << LB << " (from " << this->currentLB << ")" << std::endl;
                auto it = this->loads.find(LB);
                if(it != this->loads.cend())
                {
                    if(detailed_runtime_log && this->rank == 0) std::cout << "Load balance restored" << std::endl;
                    const auto switchStart = std::chrono::high_resolution_clock::now();
                    this->setCurrentLoadBalance(LB,
                                                local_mesh_build_timing);
                    loadBalanceSwitchSeconds += std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - switchStart).count();
                }
                else
                {
                    if(detailed_runtime_log && this->rank == 0) std::cout << "Load balance generated for first time" << std::endl;
                    // std::vector<double> weights = physics->getLoadBalanceWeights();
                    // std::vector<Vector3D> points = this->tess.getMeshPoints();
                    // points.resize(this->tess.GetPointNo());
                    // this->tess.BuildParallel(points, weights, true);
                    firstTime = true;
                    // this->buildDataTransfer();
                }
            }

            bool forceRebalance = this->forceRebalanceSteps > 0 && this->tracker.getCycle() < this->forceRebalanceSteps;
            double rebalanceTime = 0;

            if(!noRequiredLB && (physics->allowRebalance() || forceRebalance))
            {
                if(detailed_runtime_log && this->rank == 0) std::cout << "allowRebalance=true, computing weights..." << std::endl;
                std::vector<double> weights = physics->getLoadBalanceWeights();
                if(detailed_runtime_log && this->rank == 0) std::cout << "Weights computed (" << weights.size() << "), checking ShouldRebalance..." << std::endl;
                bool shouldRebalance = this->tess.ShouldRebalance(weights);
                if(detailed_runtime_log && this->rank == 0)
                {
                    std::cout << "Should Rebalance: " << shouldRebalance << std::endl;
                }
                if(shouldRebalance)
                {
                    if(detailed_runtime_log && this->rank == 0) std::cout << "Doing rebalance on LB " << LB << std::endl;
                    auto rebalanceStart = std::chrono::high_resolution_clock::now();

                    didRebalance = true;
                    this->lastRebalanceCycle = this->tracker.getCycle();
                    physics->beforeLB();
                    {
                        MeshBuildTimer mesh_build_timer(
                            local_mesh_build_timing);
                        this->tess.Rebalance(weights);
                    }
                    if(detailed_runtime_log && this->rank == 0)
                    {
                        std::cout << "Did rebalanced" << std::endl;
                        // auto lb = this->tess.GetLoadBalancer();
                        // if (lb) lb->printInfo();
                    }                
                    this->buildDataTransfer();
                    physics->afterLB();

                    MPI_Barrier(MPI_COMM_WORLD);
                    rebalanceTime = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - rebalanceStart).count();
                    if(detailed_runtime_log && this->rank == 0) std::cout << "Rebalance time: " << rebalanceTime << "s" << std::endl;
                }
                else
                {
                    if(detailed_runtime_log && this->rank == 0) std::cout << LB << " is already rebalanced" << std::endl;
                }
            }

            std::shared_ptr<LoadBalancer<Vector3D>> load = this->tess.GetLoadBalancer();
            this->loads[LB] = load;
            this->currentLoad = load;
            this->currentLB = LB;
        #endif // RICH_MPI

        double dt = this->tsc->GetTimeStep();
        if(detailed_runtime_log && this->rank == 0)
            std::cout << "Running " << name << " with dt " << dt << std::endl;
        if(detailed_runtime_log)
            std::cout.flush();
        double dt_before = dt;

        MEMORY_DEBUG_PRINT("Before " + name);
        #ifdef RICH_MPI
            MPI_Barrier(MPI_COMM_WORLD);
        #endif // RICH_MPI
        auto start = std::chrono::high_resolution_clock::now();

        if(not didRebalance and this->tracker.getCycle() > 100)
        {
            vtune_start();
        }
        physics->step(dt);
        vtune_stop();

        double dt_actual = this->tsc->GetTimeStep();
        if(detailed_runtime_log && this->rank == 0 && dt_actual != dt_before)
            std::cout << "Hydro dt actually used: " << dt_actual << " (requested: " << dt_before << ")" << std::endl;

        double localTime = std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - start).count();

        #ifdef RICH_MPI
            MPI_Barrier(MPI_COMM_WORLD);
        #endif // RICH_MPI

        MEMORY_DEBUG_PRINT("After " + name);
        auto end = std::chrono::high_resolution_clock::now();
        double physicsTime = std::chrono::duration_cast<std::chrono::duration<double>>(end - start).count();

        #ifdef RICH_MPI
        double totalPhysicsTime = physicsTime + rebalanceTime;
        if(detailed_runtime_log && this->rank == 0) std::cout << "Physics " << name << " time: " << totalPhysicsTime << " (step=" << physicsTime << "s, rebalance=" << rebalanceTime << "s)" << std::endl;
        this->lastPhysicsTimes[name] = totalPhysicsTime;
        this->lastLocalPhysicsTimes[name] = localTime;
        #else
        if(detailed_runtime_log && this->rank == 0) std::cout << "Physics " << name << " time: " << physicsTime << std::endl;
        this->lastPhysicsTimes[name] = physicsTime;
        this->lastLocalPhysicsTimes[name] = localTime;
        #endif

        SourceStepTiming const source_timing = physics->getSourceStepTiming();
        local_source_timing.first_seconds += source_timing.first_seconds;
        local_source_timing.second_seconds += source_timing.second_seconds;
        local_source_timing.calls += source_timing.calls;
        MeshBuildTiming const mesh_build_timing = physics->getMeshBuildTiming();
        local_mesh_build_timing.seconds += mesh_build_timing.seconds;
        local_mesh_build_timing.builds += mesh_build_timing.builds;
        double dt_suggest = physics->suggestTimeStep();
        next_time_step = std::min(next_time_step, dt_suggest);
        // if(this->rank == 0) std::cout << "Suggested " << next_time_step << ", dt_suggest " << dt_suggest << std::endl;
        
        #ifdef RICH_MPI
            this->buildDataTransfer(physics->GetExchangeChain());
            
            if(firstTime)
            {
                physics->beforeLB();
                std::vector<double> weights = physics->getLoadBalanceWeights();
                {
                    MeshBuildTimer mesh_build_timer(
                        local_mesh_build_timing);
                    this->tess.Rebalance(weights);
                }
                if(detailed_runtime_log && this->rank == 0)
                {
                    std::cout << "Rebalanced first time - load balance:" << std::endl;
                    auto lb = this->tess.GetLoadBalancer();
                    if (lb) lb->printInfo();
                }            
                this->buildDataTransfer();
                physics->afterLB();
            }
        #endif // RICH_MPI

        #ifdef RICH_MPI
            std::pair<Vector3D, Vector3D> newBox = this->tess.GetBoxCoordinates();
            if(newBox != this->currentBox)
            {
                this->currentBox = newBox;
                for(auto &entry : this->loads)
                {
                    entry.second->changeBox(this->currentBox);
                }
            }
        #endif // RICH_MPI

        if(detailed_runtime_log && this->rank == 0)
        {
            std::cout << name << " suggested " << dt_suggest << " for dt " << std::endl;
            std::cout << std::endl;
        }
    }
    
    double dt_used = this->tsc->GetTimeStep();
    if(std::isfinite(dt_used) && dt_used > 0.0)
    {
        for(ComputationalCell3D& cell : this->cells)
            cell.dt = dt_used;
    }
    if(detailed_runtime_log && this->rank == 0)
        std::cout << "Advancing time by dt=" << dt_used << ", next suggested dt=" << next_time_step << std::endl;
    this->tracker.updateTime(dt_used);
    this->tsc->SetTimeStep(next_time_step);
    // Anchor reference for a later individual phase: this step's CFL/source
    // suggestion, taken here while the mesh and the step's limits agree (the
    // post-step callback below may run AMR).  Collective; 0 when unavailable.
    if(this->adaptiveMode.individualOptions.bin_anchor_margin > 0)
    {
        double suggested = this->tsc->SuggestTimeStep();
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &suggested, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
#endif
        this->adaptiveMode.anchorReferenceStep = std::isfinite(suggested) && suggested > 0 ? suggested : 0;
    }
    // The run's global post-step work follows the completed cycle, as in a
    // global driver's main loop, and is part of the timed step so that the
    // controller measures it as it measures the individual callbacks.  Before
    // the controller acts: a switch at the end of this step must not skip it.
    this->tracker.updateCycle();
    if(this->globalPostStep)
        this->globalPostStep();

    double const local_step_seconds = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - stepWallStart).count();
    this->wallclockTime += local_step_seconds;
    if(detailed_runtime_log && this->rank == 0)
        std::cout << "Step wall time: " << local_step_seconds << " s (load balance switches " << loadBalanceSwitchSeconds << " s)" << std::endl;

    RuntimeStepOutput output;
    output.mode = "global";
    output.cycle = step_cycle;
    output.start_time = step_start_time;
    output.end_time = this->tracker.getTime();
    output.event_dt = dt_used;
    output.applied_dt_min = dt_used;
    output.applied_dt_max = dt_used;
    output.next_event_dt = next_time_step;
    output.active_cells = retry_output.active_cells;
    output.total_cells = retry_output.active_cells;
    output.active_bins = retry_output.active_bins;
    output.source_calls = RuntimeMaximum(static_cast<std::uint64_t>(
        local_source_timing.calls));
    output.mesh_builds = RuntimeMaximum(static_cast<std::uint64_t>(
        local_mesh_build_timing.builds));
    output.mesh_seconds = RuntimeMaximum(local_mesh_build_timing.seconds);
    output.hydro_seconds = RuntimeMaximum(LocalRuntimePhase(
        this->lastLocalPhysicsTimes, "hydro"));
    output.gravity_seconds = RuntimeMaximum(LocalRuntimePhase(
        this->lastLocalPhysicsTimes, "gravity"));
    output.radiation_seconds = RuntimeMaximum(LocalRuntimePhase(
        this->lastLocalPhysicsTimes, "radiation"));
    output.amr_seconds = RuntimeMaximum(LocalRuntimePhase(
        this->lastLocalPhysicsTimes, "amr") + LocalRuntimePhase(
        this->lastLocalPhysicsTimes, "topology-release"));
    output.source_seconds = RuntimeMaximum(
        local_source_timing.totalSeconds());
    output.source_first_seconds = RuntimeMaximum(
        local_source_timing.first_seconds);
    output.source_second_seconds = RuntimeMaximum(
        local_source_timing.second_seconds);
    output.step_seconds = RuntimeMaximum(local_step_seconds);
    WriteRuntimeStep(this->rank, detailed_runtime_log,
                     runtime_color_enabled, output);
    this->lastStepAdvance = dt_used;
    this->lastStepSecondsMax = output.step_seconds;
    this->adaptiveAfterStep(TimeIntegrationMode::Global);
}

#ifdef RICH_MPI
namespace
{
// Records, on the mesh the tessellation holds, the face neighbours of every owned cell by stable ID with the
// owner's rank, by the rules of the event-mesh recorder in HDSim3D (mirrors and points outside the box skipped,
// remote ghosts by ID).  Ghost IDs come from one exchange of owned IDs over the mesh's ghost maps, entered by every
// rank.  Collective: unless every rank passes the checks (one mesh point per owned cell, sent indices owned, ghost
// slots inside the ghost range and claimed by one peer, one ID per ghost slot), no rank keeps records and the
// function returns false on every rank.
bool RecordMeshAdjacencyById(Tessellation3D const& tess, std::vector<ComputationalCell3D> const& cells,
    int const rank, std::vector<IndividualAMRChangeSet::AdjacencyEntry>& entries)
{
    entries.clear();
    std::size_t const owned = cells.size();
    std::size_t const mesh_size = tess.getMeshPoints().size();
    std::vector<int> const peers = tess.GetDuplicatedProcs();
    std::vector<std::vector<std::size_t> > const& sent = tess.GetDuplicatedPoints();
    std::vector<std::vector<std::size_t> > const& ghosts = tess.GetGhostIndeces();
    int local_ok = (tess.GetPointNo() == owned && owned <= mesh_size && sent.size() == peers.size() &&
                    ghosts.size() == peers.size()) ? 1 : 0;
    std::vector<int> ghost_owner;
    if(local_ok != 0)
    {
        ghost_owner.assign(mesh_size, -1);
        for(std::size_t peer = 0; local_ok != 0 && peer < peers.size(); ++peer)
        {
            for(std::size_t const index : sent[peer])
                if(index >= owned)
                {
                    local_ok = 0;
                    break;
                }
            for(std::size_t const ghost : ghosts[peer])
            {
                if(ghost < owned || ghost >= mesh_size ||
                   (ghost_owner[ghost] >= 0 && ghost_owner[ghost] != peers[peer]))
                {
                    local_ok = 0;
                    break;
                }
                ghost_owner[ghost] = peers[peer];
            }
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &local_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(local_ok == 0)
        return false;
    std::size_t const no_id = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> ghost_id(mesh_size, no_id);
    {
        std::vector<std::size_t> owned_ids(owned);
        for(std::size_t i = 0; i < owned; ++i)
            owned_ids[i] = cells[i].ID;
        std::vector<std::vector<std::size_t> > const incoming = MPI_exchange_data_indexed(peers, owned_ids, sent);
        local_ok = incoming.size() == peers.size() ? 1 : 0;
        for(std::size_t peer = 0; local_ok != 0 && peer < peers.size(); ++peer)
        {
            if(incoming[peer].size() != ghosts[peer].size())
            {
                local_ok = 0;
                break;
            }
            for(std::size_t j = 0; j < ghosts[peer].size(); ++j)
                ghost_id[ghosts[peer][j]] = incoming[peer][j];
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &local_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if(local_ok == 0)
        return false;
    entries.resize(owned);
    std::vector<std::size_t> neighbors;
    for(std::size_t local = 0; local < owned; ++local)
    {
        IndividualAMRChangeSet::AdjacencyEntry& entry = entries[local];
        entry.cell_id = cells[local].ID;
        tess.GetNeighbors(local, neighbors);
        entry.neighbor_ids.reserve(neighbors.size());
        entry.neighbor_owners.reserve(neighbors.size());
        for(std::size_t const neighbor : neighbors)
        {
            if(neighbor >= mesh_size || tess.IsPointOutsideBox(neighbor))
                continue;
            if(neighbor < owned)
            {
                entry.neighbor_ids.push_back(cells[neighbor].ID);
                entry.neighbor_owners.push_back(rank);
                continue;
            }
            int const owner = ghost_owner[neighbor];
            if(owner < 0 || owner == rank || ghost_id[neighbor] == no_id)
                continue;
            entry.neighbor_ids.push_back(ghost_id[neighbor]);
            entry.neighbor_owners.push_back(owner);
        }
    }
    return true;
}
}  // namespace

void Simulation::afterAppliedIndividualMigration(void)
{
    std::vector<IndividualAMRChangeSet::AdjacencyEntry> entries;
    if(RecordMeshAdjacencyById(this->tess, this->cells, this->rank, entries))
        for(std::shared_ptr<PhysicsStep> const& physicsStep : this->physics)
            physicsStep->installIndividualAMRAdjacency(entries);
}

Simulation::IndividualRebalanceResult Simulation::rebalanceToPositionalOwnership(
    std::shared_ptr<PhysicsStep> const& balanceStep)
{
    std::shared_ptr<HilbertLoadBalancer<Vector3D>> const current =
        std::dynamic_pointer_cast<HilbertLoadBalancer<Vector3D>>(
            this->tess.GetLoadBalancer());
    std::vector<Vector3D> points = this->tess.getAllPoints();
    int local_valid = current && points.size() >= this->cells.size() ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &local_valid, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    if(local_valid == 0)
        throw std::logic_error(
            "Positional Hilbert ownership needs a Hilbert balancer and canonical generators");
    points.resize(this->cells.size());
    double const planning_start = MPI_Wtime();
    std::shared_ptr<HilbertLoadBalancer<Vector3D>> proposal = CloneHilbertBalancer(*current);
    proposal->rebalance(points, std::vector<double>());
    double planning_seconds = MPI_Wtime() - planning_start;
    MPI_Allreduce(MPI_IN_PLACE, &planning_seconds, 1, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
    IndividualRebalanceResult result = this->rebalanceCommittedIndividualState(
        balanceStep, true, 1.0, std::vector<double>(this->cells.size(), 1.0),
        proposal);
    // The cut is part of the transition cost callers charge.
    result.maximumSeconds += planning_seconds;
    return result;
}

std::shared_ptr<PhysicsStep> Simulation::findIndividualBalanceStep(void) const
{
    for(std::shared_ptr<PhysicsStep> const& physicsStep : this->physics)
        if(physicsStep->allowRebalance())
            return physicsStep;
    return std::shared_ptr<PhysicsStep>();
}

Simulation::IndividualRebalanceResult
Simulation::rebalanceCommittedIndividualState(
    std::shared_ptr<PhysicsStep> const& balanceStep,
    bool const forceRebalance, double const threshold,
    std::vector<double> explicitWeights,
    std::shared_ptr<LoadBalancer<Vector3D>> exactLoadBalance)
{
    if(!balanceStep || !balanceStep->allowRebalance())
        throw std::logic_error(
            "Individual load balancing has no supporting physics step");
    if(!this->individualScheduler ||
       !this->individualScheduler->initialized())
        throw std::logic_error(
            "Individual load balancing requires initialized scheduler state");

    IndividualRebalanceResult result;
    result.currentRssBeforeKiB = currentResidentSetKiB();
    const auto balance_start = std::chrono::high_resolution_clock::now();
    this->lastIndividualBalanceCheckCycle = this->tracker.getCycle();

    int local_state_valid =
        this->extensives.size() == this->cells.size() &&
        this->individualScheduler->states().size() == this->cells.size() ?
        1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &local_state_valid, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    if(local_state_valid == 0)
        throw std::logic_error(
            "Individual load balancing requires aligned committed state");

    unsigned long long local_owned_cells =
        static_cast<unsigned long long>(this->cells.size());
    result.totalOwnedCells = local_owned_cells;
    MPI_Allreduce(MPI_IN_PLACE, &result.totalOwnedCells, 1,
                  MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);

    std::vector<std::size_t> previous_owned_ids;
    previous_owned_ids.reserve(this->cells.size());
    for(ComputationalCell3D const& cell : this->cells)
        previous_owned_ids.push_back(cell.ID);
    std::sort(previous_owned_ids.begin(), previous_owned_ids.end());
    bool const use_exact_load_balance = exactLoadBalance != nullptr;
    // The build below is collective, so every rank must take the same branch:
    // a rank whose partial target covered all its owned cells has as many
    // mesh points as cells while the others do not.
    bool canonical_mesh =
        this->tess.GetPointNo() == this->cells.size();
    Tessellation3D::AllPointsMap const& build_map =
        this->tess.GetIndicesInAllPoints();
    for(std::size_t i = 0; canonical_mesh && i < this->cells.size(); ++i)
    {
        auto const entry = build_map.find(i);
        canonical_mesh = entry != build_map.end() && entry->second == i;
    }
    int canonical_everywhere = canonical_mesh ? 1 : 0;
    MPI_Allreduce(MPI_IN_PLACE, &canonical_everywhere, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    if(!use_exact_load_balance || canonical_everywhere == 0)
    {
        std::vector<Vector3D> points = this->tess.getAllPoints();
        int local_points_valid = points.size() >= this->cells.size() ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &local_points_valid, 1, MPI_INT, MPI_MIN,
                      MPI_COMM_WORLD);
        if(local_points_valid == 0)
            throw std::logic_error(
                "Individual load balancing is missing canonical generator positions");
        points.resize(this->cells.size());
        {
            MeshBuildTimer mesh_build_timer(
                this->individualMeshBuildTiming);
            ++this->individualMeshBuildTiming.full_builds;
            this->tess.BuildParallel(points, true /* no rebalance */,
                                     true /* no exchange */);
        }
        int local_mesh_valid =
            this->tess.GetPointNo() == this->cells.size() ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &local_mesh_valid, 1, MPI_INT, MPI_MIN,
                      MPI_COMM_WORLD);
        if(local_mesh_valid == 0)
            throw std::logic_error(
                "Individual load balancing could not restore the canonical mesh");
    }

    balanceStep->beforeLB();
    std::vector<double> weights = use_exact_load_balance ?
        std::move(explicitWeights) : balanceStep->getLoadBalanceWeights();
    int local_weights_valid = weights.size() == this->cells.size() ?
        1 : 0;
    double local_weight = 0;
    if(local_weights_valid != 0)
        for(double const weight : weights)
        {
            if(!std::isfinite(weight) || weight < 0 ||
               (!use_exact_load_balance && weight == 0))
            {
                local_weights_valid = 0;
                break;
            }
            local_weight += weight;
        }
    MPI_Allreduce(MPI_IN_PLACE, &local_weights_valid, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    if(local_weights_valid == 0)
    {
        balanceStep->afterLB();
        throw std::logic_error(
            "Individual load-balance weights must align with owned cells "
            "and be finite and nonnegative");
    }

    double total_weight = local_weight;
    double maximum_weight = local_weight;
    MPI_Allreduce(MPI_IN_PLACE, &total_weight, 1, MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &maximum_weight, 1, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
    if(!(total_weight > 0))
    {
        balanceStep->afterLB();
        throw std::logic_error(
            "Individual load balancing requires positive global work");
    }
    double const mean_weight = total_weight / static_cast<double>(this->size);
    result.weightSkew = mean_weight > 0 ? maximum_weight / mean_weight : 1.0;
    int local_should_rebalance =
        (forceRebalance ||
         (result.weightSkew > threshold &&
          this->tess.ShouldRebalance(weights))) ? 1 : 0;
    int minimum_should_rebalance = local_should_rebalance;
    int maximum_should_rebalance = local_should_rebalance;
    MPI_Allreduce(MPI_IN_PLACE, &minimum_should_rebalance, 1, MPI_INT,
                  MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &maximum_should_rebalance, 1, MPI_INT,
                  MPI_MAX, MPI_COMM_WORLD);
    if(minimum_should_rebalance != maximum_should_rebalance)
    {
        balanceStep->afterLB();
        throw std::logic_error(
            "Individual load-balance decision differs across MPI ranks");
    }
    result.applied = maximum_should_rebalance != 0;
    bool owned_count_preserved = true;

    if(result.applied)
    {
        // Release every package's old ownership-sized scratch before the
        // tessellation and registered state buffers migrate.  Calling only the
        // selected balanceStep's beforeLB() is insufficient: radiation is
        // normally not the package that supplies the hydro balance weights.
        for(std::shared_ptr<PhysicsStep> const& physicsStep : this->physics)
            physicsStep->beforeIndividualRebalance();
        {
            MeshBuildTimer mesh_build_timer(this->individualMeshBuildTiming);
            if(use_exact_load_balance)
                this->tess.SetLoadBalancer(std::move(exactLoadBalance));
            else
                this->tess.Rebalance(weights);
        }
        std::vector<double>().swap(weights);
        // This migrates primitives, extensives, scheduler state, and every
        // registered migration buffer by stable cell ID, then rebuilds the
        // scheduler index against the new ownership.
        this->buildDataTransfer();
        for(ComputationalCell3D const& cell : this->cells)
            if(!std::binary_search(previous_owned_ids.begin(),
                                   previous_owned_ids.end(), cell.ID))
                ++result.migratedCells;
        MPI_Allreduce(MPI_IN_PLACE, &result.migratedCells, 1,
                      MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        unsigned long long total_owned_after =
            static_cast<unsigned long long>(this->cells.size());
        MPI_Allreduce(MPI_IN_PLACE, &total_owned_after, 1,
                      MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        owned_count_preserved = total_owned_after == result.totalOwnedCells;
        if(owned_count_preserved)
        {
            this->lastRebalanceCycle = this->tracker.getCycle();
            ++this->individualOwnershipEpoch;
            const std::string load_name = balanceStep->getRequiredLB();
            this->currentLoad = this->tess.GetLoadBalancer();
            this->loads[load_name] = this->currentLoad;
            this->currentLB = load_name;
        }
    }
	std::vector<double>().swap(weights);
	std::vector<std::size_t>().swap(previous_owned_ids);

    // The selected physics step owns topology-dependent mesh caches.
    balanceStep->afterLB();
    if(!owned_count_preserved)
        throw std::logic_error(
            "Individual load balancing changed global owned-cell count");
    if(result.applied)
        this->afterAppliedIndividualMigration();
    MPI_Barrier(MPI_COMM_WORLD);
    result.localSeconds = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - balance_start).count();
    result.maximumSeconds = result.localSeconds;
    MPI_Allreduce(MPI_IN_PLACE, &result.maximumSeconds, 1, MPI_DOUBLE,
                  MPI_MAX, MPI_COMM_WORLD);
    if(result.applied)
        this->lastIndividualRebalanceSeconds = result.maximumSeconds;
    result.currentRssAfterKiB = currentResidentSetKiB();
    return result;
}

bool Simulation::individualActiveHilbertBalanceEnabled(void) const
{
    IndividualActiveHilbertRuntimeOptions const options =
        individualActiveHilbertOptions(this->individualScheduler->options());
    if(!options.enabled)
        return false;
    if(this->size <= 1 && !options.explicitly_configured)
        return false;

    bool const has_balance_step =
        static_cast<bool>(this->findIndividualBalanceStep());
    bool const has_hilbert_load_balance = static_cast<bool>(
        std::dynamic_pointer_cast<HilbertLoadBalancer<Vector3D>>(
            this->tess.GetLoadBalancer()));
    unsigned int const local_support =
        (has_balance_step ? 1u : 0u) |
        (has_hilbert_load_balance ? 2u : 0u);
    unsigned int support_mask = 1u << local_support;
    MPI_Allreduce(MPI_IN_PLACE, &support_mask, 1, MPI_UNSIGNED, MPI_BOR,
                  MPI_COMM_WORLD);
    if((support_mask & (support_mask - 1u)) != 0u)
        throw std::logic_error(
            "Active Hilbert balance compatibility differs across MPI ranks");

    if(has_balance_step && has_hilbert_load_balance)
        return true;
    if(!options.explicitly_configured)
        return false;
    if(!has_balance_step)
        throw std::logic_error(
            "Active Hilbert balancing has no supporting physics step");
    throw std::logic_error(
        "Active Hilbert balancing requires a Hilbert load balancer");
}

void Simulation::maybeRebalanceBeforeFirstIndividualEvent(
    bool const activeHilbertBalance)
{
    if(this->preFirstIndividualRebalanceChecked)
        return;
    this->preFirstIndividualRebalanceChecked = true;

    if(activeHilbertBalance)
        return;

    IndividualRebalanceRuntimeOptions const options =
        individualRebalanceOptions(this->individualScheduler->options());
    auto const trace_decision = [&](char const* const reason,
                                    bool const supported,
                                    double const owned_cell_skew,
                                    bool const requested)
    {
        if(options.trace && this->rank == 0)
            std::clog << std::setprecision(17)
                      << "INDIVIDUAL_PRE_FIRST_EVENT_REBALANCE_DECISION"
                      << " cycle=" << this->tracker.getCycle()
                      << " restart="
                      << (this->initializedFromRestart ? 1 : 0)
                      << " enabled="
                      << (options.before_first_event ? 1 : 0)
                      << " auto_rebalance=" << (options.enabled ? 1 : 0)
                      << " supported=" << (supported ? 1 : 0)
                      << " owned_max_mean=" << owned_cell_skew
                      << " threshold=" << options.threshold
                      << " requested=" << (requested ? 1 : 0)
                      << " reason=" << reason
                      << " ownership_epoch="
                      << this->individualOwnershipEpoch
                      << std::endl;
    };

    if(!options.before_first_event)
    {
        trace_decision("disabled", false, 1.0, false);
        return;
    }

    int const local_state = (this->initializedFromRestart ? 1 : 0) |
        (this->individualScheduler &&
         this->individualScheduler->initialized() ? 2 : 0);
    unsigned int state_mask =
        1u << static_cast<unsigned int>(local_state);
    MPI_Allreduce(MPI_IN_PLACE, &state_mask, 1, MPI_UNSIGNED, MPI_BOR,
                  MPI_COMM_WORLD);
    if((state_mask & (state_mask - 1u)) != 0u)
        throw std::logic_error(
            "Pre-first-event rebalance state differs across MPI ranks");
    if(!this->initializedFromRestart)
    {
        trace_decision("fresh_start", false, 1.0, false);
        return;
    }
    if(!this->individualScheduler ||
       !this->individualScheduler->initialized())
    {
        trace_decision("scheduler_uninitialized", false, 1.0, false);
        return;
    }
    if(this->individualEventInProgress)
        throw std::logic_error(
            "Pre-first-event rebalance cannot run during an event");
    if(!options.enabled)
    {
        trace_decision("auto_rebalance_disabled", false, 1.0, false);
        return;
    }

    std::shared_ptr<PhysicsStep> const balance_step =
        this->findIndividualBalanceStep();
    unsigned int support_mask =
        1u << static_cast<unsigned int>(balance_step ? 1 : 0);
    MPI_Allreduce(MPI_IN_PLACE, &support_mask, 1, MPI_UNSIGNED, MPI_BOR,
                  MPI_COMM_WORLD);
    if((support_mask & (support_mask - 1u)) != 0u)
        throw std::logic_error(
            "Pre-first-event rebalance support differs across MPI ranks");
    if(!balance_step)
    {
        trace_decision("unsupported", false, 1.0, false);
        return;
    }

    unsigned long long local_owned_cells =
        static_cast<unsigned long long>(this->cells.size());
    unsigned long long total_owned_cells = local_owned_cells;
    unsigned long long maximum_owned_cells = local_owned_cells;
    MPI_Allreduce(MPI_IN_PLACE, &total_owned_cells, 1,
                  MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &maximum_owned_cells, 1,
                  MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    double const mean_owned_cells = static_cast<double>(total_owned_cells) /
        static_cast<double>(this->size);
    double const owned_cell_skew = mean_owned_cells > 0 ?
        static_cast<double>(maximum_owned_cells) / mean_owned_cells : 1.0;
    bool const requested = owned_cell_skew > options.threshold;
    trace_decision(requested ? "requested" : "balanced", true,
                   owned_cell_skew, requested);
    if(!requested)
        return;

    IndividualRebalanceResult const result =
        this->rebalanceCommittedIndividualState(
            balance_step, false, options.threshold);
    this->lastPhysicsTimes["individual-pre-first-event-load-balance"] =
        result.maximumSeconds;
    this->lastLocalPhysicsTimes["individual-pre-first-event-load-balance"] =
        result.localSeconds;
    if(this->rank == 0)
        std::clog << std::setprecision(17)
                  << "INDIVIDUAL_PRE_FIRST_EVENT_REBALANCE_RESULT"
                  << " cycle=" << this->tracker.getCycle()
                  << " applied=" << (result.applied ? 1 : 0)
                  << " seconds_max=" << result.maximumSeconds
                  << " weight_max_mean=" << result.weightSkew
                  << " migrated_cells=" << result.migratedCells
                  << " total_owned_cells=" << result.totalOwnedCells
                  << " ownership_epoch=" << this->individualOwnershipEpoch
                  << " current_rss_before_kib="
                  << result.currentRssBeforeKiB
                  << " current_rss_after_kib="
                  << result.currentRssAfterKiB
                  << " peak_rss_kib=" << peakResidentSetKiB()
                  << std::endl;
}

void Simulation::maybeBalanceIndividualEventByActiveBins(
    IndividualStepContext& context, std::uint64_t const eventTick)
{
    IndividualTimeStepOptions const& sched_opts =
        this->individualScheduler->options();
    IndividualActiveHilbertRuntimeOptions options =
        individualActiveHilbertOptions(sched_opts);
    bool const segments_user_overridden =
        (sched_opts.active_hilbert_segments_per_rank != 4);
    SimulationAutoTuneState& auto_tune = AutoTuneStateFor(this);

    auto const decision_start = std::chrono::high_resolution_clock::now();
    std::shared_ptr<PhysicsStep> const balance_step =
        this->findIndividualBalanceStep();
    std::shared_ptr<HilbertLoadBalancer<Vector3D>> current_load_balance =
        std::dynamic_pointer_cast<HilbertLoadBalancer<Vector3D>>(
            this->tess.GetLoadBalancer());
    if(!balance_step || !current_load_balance)
        throw std::logic_error(
            "Active Hilbert balance compatibility changed during an event");
    // The boundary cache holds positional (one range per rank) cuts only; a
    // segmented partition is never stored or compared as bare boundaries.
    bool const current_positional = current_load_balance->positionalOwnership();

    if(!segments_user_overridden && auto_tune.seg_initialized &&
       auto_tune.seg_active_segments == 0 && current_positional)
    {
        if(auto_tune.seg_ceiling_segments <= 0)
            return;
        ++this->individualSegmentDecision.event_counter;
        if(this->individualSegmentDecision.event_counter <
           auto_tune.seg_off_until_event)
            return;
        auto_tune.seg_active_segments = 1;
        auto_tune.seg_single_range_rejects = 0;
        if(this->rank == 0)
            std::cout << "RICH_ITS_AUTOTUNE param=active_hilbert_segments"
                      << " action=backoff_resume segments=1"
                      << " cycle=" << this->tracker.getCycle()
                      << " event=" << this->individualSegmentDecision.event_counter
                      << std::endl;
    }

    unsigned int local_input_errors = 0;
    if(context.active_mask.size() != this->cells.size())
        local_input_errors |= 1u << 0;
    if(this->individualScheduler->states().size() != this->cells.size())
        local_input_errors |= 1u << 1;
    for(std::size_t const active : context.active_indices)
    {
        if(active >= this->cells.size())
        {
            local_input_errors |= 1u << 2;
            continue;
        }
        if(!context.isActive(active))
            local_input_errors |= 1u << 3;
        if(this->individualScheduler->states()[active].time_bin > 62)
            local_input_errors |= 1u << 4;
    }
    unsigned int global_input_errors = local_input_errors;
    MPI_Allreduce(MPI_IN_PLACE, &global_input_errors, 1, MPI_UNSIGNED, MPI_BOR,
                  MPI_COMM_WORLD);
    if(global_input_errors != 0)
    {
        int first_bad_rank = local_input_errors == 0 ? this->size : this->rank;
        MPI_Allreduce(MPI_IN_PLACE, &first_bad_rank, 1, MPI_INT, MPI_MIN,
                      MPI_COMM_WORLD);
        throw std::logic_error(
            "Active Hilbert balancing requires aligned Hilbert scheduler state"
            " (error mask " + std::to_string(global_input_errors) +
            ", first rank " + std::to_string(first_bad_rank) + ")");
    }

    std::uint64_t active_bin_mask = IndividualActiveTimeBinMask(
        context, this->individualScheduler->states());
    MPI_Allreduce(MPI_IN_PLACE, &active_bin_mask, 1, MPI_UINT64_T,
                  MPI_BOR, MPI_COMM_WORLD);
    if(active_bin_mask == 0)
        throw std::logic_error(
            "Active Hilbert balancing found an event without active cells");

    IndividualHilbertPartitionLoad const current_load =
        measureIndividualCurrentLoad(this->cells.size(),
                                     context.active_indices.size(),
                                     this->size);
    if(current_load.active_cells == 0 || current_load.owned_cells == 0)
        throw std::logic_error(
            "Active Hilbert balancing found empty global scheduler state");

    bool force_autoscale_revert = false;
    if(!segments_user_overridden)
    {
        int const scaled_cap = AutoScaledHilbertSegments(
            this->size, current_load.owned_cells);
        if(!auto_tune.seg_initialized)
        {
            auto_tune.seg_initialized = true;
            auto_tune.seg_ceiling_segments = scaled_cap;
            auto_tune.seg_active_segments = scaled_cap;
            if(scaled_cap != 4 && this->rank == 0)
                std::cout << "RICH_ITS_AUTOTUNE param=active_hilbert_segments"
                          << " action=autoscale ws=" << this->size
                          << " global_cells=" << current_load.owned_cells
                          << " segments=" << scaled_cap
                          << " cycle=" << this->tracker.getCycle() << std::endl;
        }
        else if(scaled_cap < auto_tune.seg_active_segments)
        {
            int const old_seg = auto_tune.seg_active_segments;
            auto_tune.seg_ceiling_segments = scaled_cap;
            auto_tune.seg_active_segments = scaled_cap;
            if(this->rank == 0)
                std::cout << "RICH_ITS_AUTOTUNE param=active_hilbert_segments"
                          << " action=autoscale_clamp ws=" << this->size
                          << " global_cells=" << current_load.owned_cells
                          << " old_segments=" << old_seg
                          << " new_segments=" << scaled_cap
                          << " cycle=" << this->tracker.getCycle() << std::endl;
        }
        else if(scaled_cap > auto_tune.seg_ceiling_segments)
        {
            auto_tune.seg_ceiling_segments = scaled_cap;
            if(auto_tune.seg_off_backoffs == 0 &&
               this->individualSegmentDecision.reverts == 0 &&
               auto_tune.seg_active_segments > 0)
                auto_tune.seg_active_segments = scaled_cap;
        }
        if(!current_positional && auto_tune.seg_active_segments <= 1)
        {
            // Never orphan an active segmented partition when clamping to <= 1:
            // cleanly revert to positional ownership first.
            force_autoscale_revert = true;
        }
        else if(auto_tune.seg_active_segments <= 0)
        {
            return;
        }
        else
        {
            options.segments_per_rank = auto_tune.seg_active_segments;
            // Enforce logged revert cooldown after a 2 -> 1 step-down before
            // starting single-range rebuilds.
            if(options.segments_per_rank == 1 &&
               this->individualSegmentDecision.event_counter <
                   this->individualSegmentDecision.cooldown_until_event)
            {
                ++this->individualSegmentDecision.event_counter;
                return;
            }
        }
    }

    auto cached = this->individualActiveHilbertBoundaries.find(
        active_bin_mask);
    int local_cache_hit = cached !=
        this->individualActiveHilbertBoundaries.end() ? 1 : 0;
    int minimum_cache_hit = local_cache_hit;
    int maximum_cache_hit = local_cache_hit;
    MPI_Allreduce(MPI_IN_PLACE, &minimum_cache_hit, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &maximum_cache_hit, 1, MPI_INT, MPI_MAX,
                  MPI_COMM_WORLD);
    if(minimum_cache_hit != maximum_cache_hit)
        throw std::logic_error(
            "Active Hilbert boundary cache differs across MPI ranks");
    bool const cache_hit = maximum_cache_hit != 0;

    std::string action;
    IndividualHilbertPartitionLoad proposed_load = current_load;
    std::shared_ptr<HilbertLoadBalancer<Vector3D>> proposed_load_balance;
    std::vector<double> active_weights;
    IndividualActiveCutBound cut_bound;
    double cut_bound_max_mean = 0;
    // Segmented ownership decided to return to a weighted positional cut.
    bool revert_to_positional = false;
    // A segmented safety repair migrates even to an unchanged assignment.
    bool force_segment_migration = false;
    // What proposed_load measures: "current" (balanced), "cache", "rebuild",
    // or "none" when the rebuild was skipped (no proposal was measured).
    char const* proposal_source = "current";

    bool const current_active_balanced =
        current_load.activeBalanced(options.active_threshold);
    bool const current_owned_safe = current_load.ownedMaxMean() <=
        options.maximum_owned_cell_skew;
    // Segmented ownership decides (and accounts) on every event.
    if(force_autoscale_revert)
    {
        revert_to_positional = true;
        proposal_source = "positional";
        action = "revert-autoscale-clamp";
    }
    else if(options.segments_per_rank <= 1 && current_active_balanced &&
       current_owned_safe)
    {
        if(current_positional)
            this->individualActiveHilbertBoundaries[active_bin_mask] =
                current_load_balance->getBoundaries();
        action = cache_hit ? "refresh-balanced" : "store-balanced";
    }
    else
    {
        std::vector<Vector3D> points = this->tess.getAllPoints();
        int local_points_valid = points.size() >= this->cells.size() ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &local_points_valid, 1, MPI_INT, MPI_MIN,
                      MPI_COMM_WORLD);
        if(local_points_valid == 0)
            throw std::logic_error(
                "Active Hilbert balancing is missing owned generator positions");
        points.resize(this->cells.size());
        active_weights.assign(this->cells.size(), 0);
        for(std::size_t const active : context.active_indices)
            active_weights[active] = 1;

        // The current cut's segments at the current positions bound every
        // active-only rebuild (individualActiveCutOwnedLowerBound) and measure a
        // cached cut that equals the current one.  Only the single-range path
        // uses them: segmented ownership decides from its event ledger and
        // counts a fresh proposal itself, so there the recount (a getOwner per
        // generator, ~0.13 s per late TDE event) is skipped and the bound is
        // logged as unmeasured (-1).  segments_per_rank is agreed on every rank.
        IndividualHilbertPartitionLoad current_position_load;
        bool rebuild_exceeds_owned_skew = false;
        cut_bound_max_mean = -1;
        if(options.segments_per_rank <= 1)
        {
            std::vector<unsigned long long> const current_segments =
                countIndividualHilbertSegments(*current_load_balance, points,
                                               context.active_mask, this->size);
            current_position_load =
                individualHilbertLoadFromSegments(current_segments, this->size);
            // The passive-run bound needs the current cut to be one curve range
            // per rank, in rank order.
            if(current_positional)
                cut_bound = individualActiveCutOwnedLowerBound(current_segments,
                                                               this->size);
            cut_bound_max_mean = current_position_load.owned_cells > 0 ?
                static_cast<double>(cut_bound.cells) /
                    (static_cast<double>(current_position_load.owned_cells) /
                     this->size) : 0;
            rebuild_exceeds_owned_skew =
                cut_bound_max_mean > options.maximum_owned_cell_skew;
        }

        bool rebuild_boundaries = !cache_hit;
        if(options.segments_per_rank > 1)
        {
            // Segmented ownership (plan stages A2/A3) replaces the active-only
            // single-range cut, which provably cannot spread clustered active
            // cells (the passive-run bound), and its cache.  Every quantity
            // below is reduced, so every rank takes the same branch.
            //
            // Adoption is a measured probe, as in the adaptive mode
            // controller: a partition is adopted once a positional reference
            // exists and the current partition concentrates a time bin; it is
            // then judged by its event-mesh time against positional events of
            // the same active-fraction class, charged with its planning and
            // migration.  A loss reverts to positional, with a cooldown that
            // doubles on every revert.
            rebuild_boundaries = false;
            IndividualRebalanceRuntimeOptions const balance_options =
                individualRebalanceOptions(this->individualScheduler->options());
            IndividualSegmentDecisionState& decision =
                this->individualSegmentDecision;
            ++decision.event_counter;
            // The previous event's ledger seconds (max over ranks); named
            // "mesh" for the debt baseline it also feeds.
            double last_event_mesh = this->lastIndividualEventLedgerLocalSeconds;
            MPI_Allreduce(MPI_IN_PLACE, &last_event_mesh, 1, MPI_DOUBLE,
                          MPI_MAX, MPI_COMM_WORLD);
            int const measured_class = decision.pending_class;
            IndividualBinOccupancy const occupancy =
                measureIndividualBinOccupancy(this->individualScheduler->states());
            double const current_bin_skew =
                occupancy.skew(this->size, options.active_threshold);
            std::uint64_t const cooldown = static_cast<std::uint64_t>(
                std::max<std::size_t>(balance_options.cooldown_events, 1));
            // Every activity class is in the ledger, all-active events too:
            // their full builds also depend on the partition (TDE, job
            // 10232900: 1.1 s per full build positional, 3.9 s on a segmented
            // plan 300 events old).
            int const ledger_classes = IndividualSegmentDecisionState::classes;
            std::uint64_t positional_samples = 0;
            for(int c = 0; c < ledger_classes; ++c)
                positional_samples += decision.positional_count[static_cast<std::size_t>(c)];
            bool const measured = measured_class >= 0 &&
                measured_class < ledger_classes && last_event_mesh > 0;
            // Reference for an event class: its own positional mean, with at
            // least two samples.  Classes differ in kind (below 0.1 % active
            // the positional builds are partial, above it mostly full), so no
            // other class stands in: an event of a class without a reference
            // is not credited, and a probe without enough credited events is
            // kept rather than reverted (the concentration that adopted it is
            // the evidence).
            int reference_source = -1;
            auto positional_reference = [&](int c)
            {
                std::size_t const k = static_cast<std::size_t>(c);
                if(decision.positional_count[k] >= 2)
                {
                    reference_source = c;
                    return decision.positional_sum[k] /
                        static_cast<double>(decision.positional_count[k]);
                }
                if(decision.positional_count[k] == 1 && decision.RetainedPositionalValid[k])
                {
                    reference_source = c;
                    return 0.5 * (decision.positional_sum[k] + decision.RetainedPositionalSeconds[k]);
                }
                reference_source = -1;
                return -1.0;
            };
            bool replan = false;
            char const* replan_reason = "";
            if(current_positional)
            {
                if(measured)
                {
                    decision.positional_sum[static_cast<std::size_t>(measured_class)] +=
                        last_event_mesh;
                    ++decision.positional_count[static_cast<std::size_t>(measured_class)];
                    ++positional_samples;
                    decision.LastPositionalSeconds[static_cast<std::size_t>(measured_class)] = last_event_mesh;
                    decision.LastPositionalEvent[static_cast<std::size_t>(measured_class)] =
                        decision.event_counter;
                    decision.HasLastPositional[static_cast<std::size_t>(measured_class)] = true;
                }
                // A probe is adopted only with a reference for every class
                // that carries a quarter or more of the positional seconds,
                // and for every class a measuring revert returned for (until
                // its deadline): otherwise the probe's dominant class cannot
                // be credited and the probe can never be judged (job
                // 10232900: 607 unreferenced 0.1-1 % events kept a losing
                // segmented plan for 2 time units).
                double positional_seconds = 0;
                for(int c = 0; c < ledger_classes; ++c)
                    positional_seconds += decision.positional_sum[static_cast<std::size_t>(c)];
                bool references_ready = true;
                for(int c = 0; c < ledger_classes; ++c)
                {
                    std::size_t const k = static_cast<std::size_t>(c);
                    bool const dominant = 4 * decision.positional_sum[k] >= positional_seconds &&
                        decision.positional_sum[k] > 0;
                    bool const measuring = (decision.measure_mask >> c & 1u) != 0 &&
                        decision.event_counter < decision.measure_deadline_event;
                    if((dominant || measuring) && !decision.HasPositionalReference(k))
                        references_ready = false;
                }
                // The reference-period gate reads measured seconds: off when
                // segment_revert is false OR when initial positional active-bin skew
                // is extreme (>20x with zero prior reverts), so segmented ownership
                // activates immediately on Event 1 instead of suffering 8 positional
                // events and FULL fallbacks.
                bool const extreme_initial_skew =
                    decision.reverts == 0 && current_bin_skew > 20.0;
                replan = decision.event_counter >= decision.cooldown_until_event &&
                    (positional_samples >= cooldown || !options.segment_revert || extreme_initial_skew) &&
                    (references_ready || !options.segment_revert || extreme_initial_skew) &&
                    current_bin_skew > options.active_threshold;
                replan_reason = "positional-bin-skew";
            }
            else
            {
                ++decision.probe_events;
                ++decision.events_since_migration;
                if(measured)
                {
                    ++decision.measured_events;
                    decision.measured_seconds += last_event_mesh;
                    decision.class_seconds[static_cast<std::size_t>(measured_class)] +=
                        last_event_mesh;
                    decision.window_measured_seconds += last_event_mesh;
                    double const reference = positional_reference(measured_class);
                    if(reference >= 0)
                    {
                        double const saving = reference - last_event_mesh;
                        decision.net_benefit += saving;
                        decision.window_saving += saving;
                        ++decision.credited_events;
                        ++decision.window_credited;
                        decision.credited_seconds += last_event_mesh;
                        decision.window_credited_seconds += last_event_mesh;
                    }
                    // The first event after a migration pays for it: it is
                    // in the ledger above but not in the baseline.
                    if(decision.events_since_migration >= 2)
                    {
                        // Same-class aging baseline (first four events of the
                        // class after the migration), then the excess over it.
                        std::size_t const k = static_cast<std::size_t>(measured_class);
                        if(decision.age_base_count[k] < 4)
                        {
                            decision.age_base_sum[k] += last_event_mesh;
                            ++decision.age_base_count[k];
                        }
                        else
                        {
                            double const Base = decision.age_base_sum[k] /
                                static_cast<double>(decision.age_base_count[k]);
                            // Cap any single event's positive aging spike (e.g. a
                            // radiation retry or FMM rebuild on a full event) so
                            // one noisy event cannot spoof plan aging.
                            double const Delta = std::min(last_event_mesh - Base, 2.0 * Base);
                            decision.age_debt = std::max(0.0, decision.age_debt + Delta);
                        }
                        if(decision.baseline_pending)
                        {
                            decision.baseline_mesh = last_event_mesh;
                            decision.baseline_pending = false;
                        }
                        else
                            decision.debt += std::max(0.0,
                                last_event_mesh - decision.baseline_mesh);
                    }
                }
                ++decision.window_events;
                bool revert = false;
                bool measure_revert = false;
                bool unjudgeable_revert = false;
                unsigned measure_classes = 0;
                if(decision.window_events >= cooldown)
                {
                    // A window counts as losing only when at least half of
                    // its own events were credited.
                    bool const window_representative =
                        2 * decision.window_credited >= decision.window_events &&
                        2 * decision.window_credited_seconds >=
                            decision.window_measured_seconds;
                    decision.negative_windows =
                        decision.window_saving < 0 && window_representative ?
                        decision.negative_windows + 1 : 0;
                    decision.window_saving = 0;
                    decision.window_events = 0;
                    decision.window_credited = 0;
                    decision.window_measured_seconds = 0;
                    decision.window_credited_seconds = 0;
                    // Revert (a) after two consecutive losing windows, (b) when
                    // three windows have not repaid the period's costs.
                    // Only on representative evidence: enough credited
                    // events, covering at least half of the measured ones.
                    // Every class holding a quarter or more of the probe's
                    // measured seconds must have its own reference.
                    bool dominant_classes_referenced = true;
                    for(int c = 0; c < ledger_classes; ++c)
                        if(4 * decision.class_seconds[static_cast<std::size_t>(c)] >=
                               decision.measured_seconds &&
                           decision.class_seconds[static_cast<std::size_t>(c)] > 0 &&
                           !decision.HasPositionalReference(static_cast<std::size_t>(c)))
                            dominant_classes_referenced = false;
                    // A dominant partial class without a reference: return to
                    // positional ownership to measure it only when references
                    // actually exist for other classes (not after immediate
                    // extreme-skew or direct-seeded adoption) and genuine severe
                    // aging has accumulated.  Never include the all-active/FULL
                    // class (ledger_classes - 1) under bin-balanced segmentation.
                    unsigned missing_mask = 0;
                    int const check_classes = options.segment_bins ?
                        (ledger_classes - 1) : ledger_classes;
                    for(int c = 0; c < check_classes; ++c)
                        if(4 * decision.class_seconds[static_cast<std::size_t>(c)] >=
                               decision.measured_seconds &&
                           decision.class_seconds[static_cast<std::size_t>(c)] > 0 &&
                           !decision.HasPositionalReference(static_cast<std::size_t>(c)))
                            missing_mask |= 1u << c;
                    bool const allow_measure_revert =
                        options.segment_revert &&
                        !(options.segment_bins && positional_samples == 0);
                    measure_revert = allow_measure_revert && missing_mask != 0 &&
                        (missing_mask & ~decision.measure_mask) != 0 &&
                        decision.probe_events >= 3 * cooldown &&
                        decision.age_debt > 4.0 * balance_options.amortization_factor *
                            decision.last_migration_seconds;
                    if(measure_revert)
                        measure_classes = missing_mask;
                    // Measured once and still unreferenced (the positional
                    // stretch never produced two samples before its
                    // deadline): the probe cannot be judged, so it ends as an
                    // ordinary revert with its backoff.
                    unjudgeable_revert = allow_measure_revert && missing_mask != 0 &&
                        (missing_mask & decision.measure_mask) != 0 &&
                        !measure_revert && decision.probe_events >= 3 * cooldown;
                    revert = options.segment_revert &&
                        decision.credited_events >= cooldown &&
                        dominant_classes_referenced &&
                        2 * decision.credited_events >= decision.measured_events &&
                        2 * decision.credited_seconds >= decision.measured_seconds &&
                        (decision.negative_windows >= 2 ||
                         (decision.probe_events >= 3 * cooldown &&
                          decision.net_benefit < 0));
                }
                if(revert || unjudgeable_revert)
                {
                    revert_to_positional = true;
                    proposal_source = "positional";
                    action = revert ? "revert-segmented" : "revert-unjudgeable";
                    decision.cooldown_until_event = decision.event_counter +
                        (3 * cooldown << std::min(decision.reverts, 10));
                    ++decision.reverts;
                    if(!segments_user_overridden && options.segment_revert)
                    {
                        int const old_seg = auto_tune.seg_active_segments;
                        int const new_seg = old_seg > 2 ? 2 : (old_seg == 2 ? 1 : 0);
                        auto_tune.seg_active_segments = new_seg;
                        auto_tune.seg_single_range_rejects = 0;
                        if(new_seg == 0)
                        {
                            auto_tune.seg_off_until_event = decision.event_counter +
                                (3 * cooldown << std::min(auto_tune.seg_off_backoffs, 10));
                            ++auto_tune.seg_off_backoffs;
                        }
                        if(this->rank == 0)
                            std::cout << "RICH_ITS_AUTOTUNE param=active_hilbert_segments"
                                      << " action=step_down old_segments=" << old_seg
                                      << " new_segments=" << new_seg
                                      << " reason=" << action
                                      << " cooldown_until="
                                      << (new_seg == 0 ? auto_tune.seg_off_until_event
                                                       : decision.cooldown_until_event)
                                      << " cycle=" << this->tracker.getCycle()
                                      << std::endl;
                    }
                }
                else if(measure_revert)
                {
                    revert_to_positional = true;
                    proposal_source = "positional";
                    action = "revert-measure";
                    decision.cooldown_until_event = decision.event_counter + cooldown;
                    decision.measure_mask |= measure_classes;
                    decision.measure_deadline_event = decision.event_counter + 8 * cooldown;
                }
                else if(!current_owned_safe || !current_load.ownsEveryRank())
                {
                    // Safety: the owned-cell skew drifted past its limit.  An
                    // accepted repair migrates even if its assignment equals
                    // the current one (cells moved out of their segments).
                    replan = true;
                    replan_reason = "segmented-owned-skew";
                    force_segment_migration = true;
                }
                else if(options.segment_bins &&
                        decision.event_counter >= decision.cooldown_until_event &&
                        decision.events_since_migration >= 256 &&
                        decision.last_migration_seconds > 0 &&
                        decision.age_debt > 4.0 * balance_options.amortization_factor *
                            decision.last_migration_seconds)
                {
                    bool CanonicalMesh = this->tess.GetPointNo() == this->cells.size();
                    Tessellation3D::AllPointsMap const& BuildMap = this->tess.GetIndicesInAllPoints();
                    for(std::size_t Index = 0; CanonicalMesh && Index < this->cells.size(); ++Index)
                    {
                        auto const Entry = BuildMap.find(Index);
                        CanonicalMesh = Entry != BuildMap.end() && Entry->second == Index;
                    }
                    int CanonicalEverywhere = CanonicalMesh ? 1 : 0;
                    MPI_Allreduce(MPI_IN_PLACE, &CanonicalEverywhere, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
                    constexpr std::uint64_t MaxAgingDeferEvents = 32;
                    if(CanonicalEverywhere != 0 || decision.age_defer_events >= MaxAgingDeferEvents)
                    {
                        replan = true;
                        replan_reason = "segmented-debt";
                        decision.age_defer_events = 0;
                    }
                    else
                    {
                        ++decision.age_defer_events;
                        proposal_source = "none";
                        action = "defer-segmented-debt";
                    }
                }
                else if(!options.segment_bins &&
                        decision.event_counter >= decision.cooldown_until_event &&
                        decision.events_since_migration >= 256 &&
                        decision.last_migration_seconds > 0 &&
                        decision.age_debt > 4.0 * balance_options.amortization_factor *
                            decision.last_migration_seconds)
                {
                    // The plan aged (each rank's pieces spread as the gas
                    // flows; job 10232900: partial events 1.0 -> 4.2 s over
                    // 300 events at a constant cell balance): a fresh plan from
                    // the current positions once the same-class excess has
                    // paid for a migration, deferred until a canonical mesh
                    // (capped at MaxAgingDeferEvents).
                    bool CanonicalMesh = this->tess.GetPointNo() == this->cells.size();
                    Tessellation3D::AllPointsMap const& BuildMap = this->tess.GetIndicesInAllPoints();
                    for(std::size_t Index = 0; CanonicalMesh && Index < this->cells.size(); ++Index)
                    {
                        auto const Entry = BuildMap.find(Index);
                        CanonicalMesh = Entry != BuildMap.end() && Entry->second == Index;
                    }
                    int CanonicalEverywhere = CanonicalMesh ? 1 : 0;
                    MPI_Allreduce(MPI_IN_PLACE, &CanonicalEverywhere, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
                    constexpr std::uint64_t MaxAgingDeferEvents = 32;
                    if(CanonicalEverywhere != 0 || decision.age_defer_events >= MaxAgingDeferEvents)
                    {
                        replan = true;
                        replan_reason = "segmented-aging";
                        decision.age_defer_events = 0;
                    }
                    else
                    {
                        ++decision.age_defer_events;
                        proposal_source = "none";
                        action = "defer-segmented-aging";
                    }
                }
                else
                {
                    decision.age_defer_events = 0;
                    proposal_source = "none";
                    action = "keep-segmented";
                }
            }
            IndividualSegmentPlanStats plan_stats;
            if(replan)
            {
                double const planning_start = MPI_Wtime();
                ++this->individualActiveHilbertBuiltRebuilds;
                double const PlanWork = options.segment_work;
                proposed_load_balance = options.segment_bins ?
                    buildIndividualBinBalancedSegments(*current_load_balance,
                        points, this->individualScheduler->states(), occupancy,
                        options.segments_per_rank, this->size,
                        options.active_threshold, plan_stats) :
                    CloneHilbertBalancer(*current_load_balance);
                if(!options.segment_bins)
                {
                    std::vector<double> piece_weights;
                    if(PlanWork > 0)
                    {
                        // Work weights from the replicated bin occupancy.
                        int coarsest = 0;
                        long double total_work = 0;
                        unsigned long long total_cells = 0;
                        for(int bin = 0; bin < 64; ++bin)
                            if(occupancy.total[static_cast<std::size_t>(bin)] > 0)
                                coarsest = bin;
                        for(int bin = 0; bin < 64; ++bin)
                        {
                            total_cells += occupancy.total[static_cast<std::size_t>(bin)];
                            total_work += std::ldexp(static_cast<long double>(
                                occupancy.total[static_cast<std::size_t>(bin)]),
                                coarsest - bin);
                        }
                        double const scale = total_work > 0 ?
                            static_cast<double>(static_cast<long double>(total_cells) /
                                total_work) : 0;
                        auto const& states = this->individualScheduler->states();
                        piece_weights.resize(points.size());
                        for(std::size_t i = 0; i < points.size(); ++i)
                            piece_weights[i] = 1 + PlanWork * scale *
                                std::ldexp(1.0, coarsest - static_cast<int>(
                                    std::min<std::size_t>(states[i].time_bin, 63)));
                    }
                    proposed_load_balance->rebalanceInterleaved(points,
                        piece_weights, options.segments_per_rank);
                }
                proposed_load = measureIndividualHilbertPartition(
                    *proposed_load_balance, points, context.active_mask,
                    this->size);
                proposal_source = "segmented";
                // Bin plans must preserve good bin balance: when leaving positional
                // ownership accept either within 2 * active_threshold or >=2x skew
                // reduction (so a 380x -> 2.6x improvement is never rejected); when
                // refreshing an existing segmented plan (safety repair or spatial
                // aging refresh) accept any compact plan within max(2*threshold,
                // 1.05*current_bin_skew) so aging refreshes do not thrash.
                bool const bins_ok = !options.segment_bins ||
                    (current_positional
                         ? (plan_stats.planned_bin_skew < current_bin_skew &&
                            (plan_stats.planned_bin_skew <= 2.0 * options.active_threshold ||
                             plan_stats.planned_bin_skew <= 0.5 * current_bin_skew))
                         : (plan_stats.planned_bin_skew <=
                                std::max(2.0 * options.active_threshold,
                                         1.05 * current_bin_skew)));
                if(!proposed_load.ownsEveryRank())
                {
                    proposed_load_balance.reset();
                    action = "reject-segmented-empty-rank";
                }
                else if(proposed_load.ownedMaxMean() >
                        options.maximum_owned_cell_skew)
                {
                    proposed_load_balance.reset();
                    action = "reject-segmented-owned-skew";
                }
                else if(!bins_ok)
                {
                    proposed_load_balance.reset();
                    if(!current_positional)
                        decision.age_debt = 0;
                    action = "reject-segmented-bins";
                }
                else
                {
                    action = "segmented";
                    // An accepted re-plan within segmented ownership migrates
                    // even when it reproduces the current map: cells drifted
                    // across segment boundaries are what it repairs.
                    if(!current_positional)
                        force_segment_migration = true;
                }
                double planning_seconds = MPI_Wtime() - planning_start;
                MPI_Allreduce(MPI_IN_PLACE, &planning_seconds, 1, MPI_DOUBLE,
                              MPI_MAX, MPI_COMM_WORLD);
                this->individualSegmentMigrationSeconds += planning_seconds;
                if(proposed_load_balance)
                    decision.pending_planning_seconds = planning_seconds;
                else
                {
                    // A rejected plan's cost is lost; wait before the next.
                    if(!current_positional)
                        decision.net_benefit -= planning_seconds;
                    decision.cooldown_until_event = decision.event_counter + cooldown;
                    // A failed repair of an unsafe segmented partition returns
                    // to positional ownership (validated by the revert path).
                    if(!current_positional &&
                       (!current_owned_safe || !current_load.ownsEveryRank()))
                    {
                        revert_to_positional = true;
                        proposal_source = "positional";
                        action = "revert-segmented-unsafe";
                    }
                }
            }
            if(options.trace && this->rank == 0)
                std::clog << std::setprecision(6)
                          << "RICH_ACTIVE_HILBERT_SEGMENT_DECISION cycle="
                          << this->tracker.getCycle() << " event=" << decision.event_counter
                          << " action=" << (action.empty() ? "none" : action.c_str())
                          << " reason=" << (replan ? replan_reason : "")
                          << " positional=" << (current_positional ? 1 : 0)
                          << " bin_skew=" << current_bin_skew
                          << " planned_bin_skew=" << plan_stats.planned_bin_skew
                          << " planned_owned_skew=" << plan_stats.planned_owned_skew
                          << " constrained_bins=" << plan_stats.constrained_bins
                          << " pieces=" << plan_stats.pieces
                          << " segments=" << plan_stats.segments
                          << " last_event_mesh=" << last_event_mesh
                          << " last_event_class=" << measured_class
                          << " reference_class=" << reference_source
                          << " credited_events=" << decision.credited_events
                          << " measured_events=" << decision.measured_events
                          << " positional_samples=" << positional_samples
                          << " baseline=" << decision.baseline_mesh
                          << " debt=" << decision.debt
                          << " last_migration=" << decision.last_migration_seconds
                          << " net_benefit=" << decision.net_benefit
                          << " negative_windows=" << decision.negative_windows
                          << " reverts=" << decision.reverts
                          << " segment_cost_total=" << this->individualSegmentMigrationSeconds
                          << " active_spread=" << current_load.activeMaxMean() << std::endl;
            decision.pending_class = IndividualSegmentEventClass(
                current_load.active_cells, current_load.owned_cells);
        }
        else if(cache_hit)
        {
            int local_cached_is_current = current_positional &&
                cached->second == current_load_balance->getBoundaries() ? 1 : 0;
            int minimum_cached_is_current = local_cached_is_current;
            int maximum_cached_is_current = local_cached_is_current;
            MPI_Allreduce(MPI_IN_PLACE, &minimum_cached_is_current, 1, MPI_INT,
                          MPI_MIN, MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &maximum_cached_is_current, 1, MPI_INT,
                          MPI_MAX, MPI_COMM_WORLD);
            if(minimum_cached_is_current != maximum_cached_is_current)
                throw std::logic_error(
                    "Active Hilbert cached cut comparison differs across MPI ranks");
            proposed_load_balance = CloneHilbertBalancer(*current_load_balance);
            proposed_load_balance->setSegments(cached->second, {});
            proposed_load = maximum_cached_is_current != 0 ?
                current_position_load : measureIndividualHilbertPartition(
                    *proposed_load_balance, points, context.active_mask,
                    this->size);
            proposal_source = "cache";
            if(!proposed_load.ownsEveryRank())
            {
                proposed_load_balance.reset();
                rebuild_boundaries = true;
            }
            else if(proposed_load.ownedMaxMean() >
               options.maximum_owned_cell_skew)
            {
                proposed_load_balance.reset();
                rebuild_boundaries = true;
            }
            else if(proposed_load.activeBalanced(options.active_threshold))
                action = "reuse-cache";
            else
            {
                proposed_load_balance.reset();
                rebuild_boundaries = true;
            }
        }

        if(rebuild_boundaries && rebuild_exceeds_owned_skew &&
           !options.bound_check && this->individualActiveHilbertBoundTrusted)
        {
            // The rebuild would be rejected for its owned-cell skew (or an
            // empty rank); skip its root-gathered sort of every generator.
            proposed_load_balance.reset();
            proposal_source = "none";
            action = "skip-rebuild-owned-skew-bound";
            ++this->individualActiveHilbertSkippedRebuilds;
        }
        else if(rebuild_boundaries)
        {
            ++this->individualActiveHilbertBuiltRebuilds;
            proposed_load_balance = CloneHilbertBalancer(*current_load_balance);
            proposed_load_balance->rebalance(points, active_weights);
            proposed_load = measureIndividualHilbertPartition(
                *proposed_load_balance, points, context.active_mask,
                this->size);
            proposal_source = "rebuild";
            // Both sides are global, so every rank takes the same branch.
            if(proposed_load.maximum_owned_cells < cut_bound.cells)
            {
                std::string const violation =
                    "Active Hilbert rebuild owns fewer cells on its largest rank ("
                    + std::to_string(proposed_load.maximum_owned_cells) +
                    ") than the passive-run bound (" +
                    std::to_string(cut_bound.cells) + ")";
                if(options.bound_check)
                    throw std::logic_error(violation);
                // Production: stop trusting the bound; the measured acceptance
                // checks below still decide this and every later rebuild.
                this->individualActiveHilbertBoundTrusted = false;
                if(this->rank == 0)
                    std::cout << "INDIVIDUAL_ACTIVE_HILBERT_BOUND_VIOLATION cycle="
                              << this->tracker.getCycle() << " event_tick="
                              << eventTick << " active_bin_mask="
                              << active_bin_mask << " bound_cells="
                              << cut_bound.cells << " bound_first_segment="
                              << cut_bound.first_segment << " bound_segments="
                              << cut_bound.segments << " proposed_max_owned="
                              << proposed_load.maximum_owned_cells
                              << " action=skips_disabled (" << violation << ")"
                              << std::endl;
            }
            if(!proposed_load.ownsEveryRank())
            {
                proposed_load_balance.reset();
                action = "reject-rebuild-empty-rank";
            }
            else if(proposed_load.ownedMaxMean() >
               options.maximum_owned_cell_skew)
            {
                proposed_load_balance.reset();
                action = "reject-rebuild-owned-skew";
            }
            else if(!proposed_load.activeBalanced(options.active_threshold))
            {
                proposed_load_balance.reset();
                action = "reject-rebuild-active-skew";
            }
            else
            {
                this->individualActiveHilbertBoundaries[active_bin_mask] =
                    proposed_load_balance->getBoundaries();
                action = "rebuild";
            }
        }
    }

    IndividualRebalanceResult migration;
    bool migrated = false;
    if(revert_to_positional)
    {
        migration = this->rebalanceToPositionalOwnership(balance_step);
        migrated = migration.applied;
        std::shared_ptr<HilbertLoadBalancer<Vector3D>> const reverted =
            std::dynamic_pointer_cast<HilbertLoadBalancer<Vector3D>>(
                this->tess.GetLoadBalancer());
        int positional = migrated && reverted &&
            reverted->positionalOwnership() ? 1 : 0;
        MPI_Allreduce(MPI_IN_PLACE, &positional, 1, MPI_INT, MPI_MIN,
                      MPI_COMM_WORLD);
        if(positional == 0)
            throw std::logic_error(
                "Segmented Hilbert ownership did not revert to positional");
        this->individualSegmentMigrationSeconds += migration.maximumSeconds;
        // A fresh positional reference period; the revert cooldown and the
        // revert count stay.
        IndividualSegmentDecisionState& decision = this->individualSegmentDecision;
        IndividualSegmentDecisionState fresh;
        fresh.last_migration_seconds = migration.maximumSeconds;
        fresh.cooldown_until_event = decision.cooldown_until_event;
        fresh.event_counter = decision.event_counter;
        fresh.reverts = decision.reverts;
        fresh.pending_class = decision.pending_class;
        // Only a measuring revert keeps its classes: any other revert starts
        // a reference period in which every class may be measured again.
        if(action == "revert-measure")
        {
            fresh.measure_mask = decision.measure_mask;
            fresh.measure_deadline_event = decision.measure_deadline_event;
        }
        // A measuring revert keeps each class's latest genuine positional
        // sample when it is at most ReferenceAge events old.  It completes a
        // reference that has exactly one fresh sample and counts as no sample
        // itself.  Ordinary reverts, domain changes and mode switches start
        // without retained samples; the cache of genuine samples is carried
        // only through measuring reverts and never re-stamped.
        std::ostringstream RetainedLog;
        if(action == "revert-measure" && options.ReferenceAge > 0 && options.segment_revert)
        {
            fresh.LastPositionalSeconds = decision.LastPositionalSeconds;
            fresh.LastPositionalEvent = decision.LastPositionalEvent;
            fresh.HasLastPositional = decision.HasLastPositional;
            for(std::size_t k = 0; k < IndividualSegmentDecisionState::classes; ++k)
            {
                if(!decision.HasLastPositional[k])
                    continue;
                std::uint64_t const Age = decision.event_counter - decision.LastPositionalEvent[k];
                if(Age > options.ReferenceAge)
                    continue;
                fresh.RetainedPositionalSeconds[k] = decision.LastPositionalSeconds[k];
                fresh.RetainedPositionalValid[k] = true;
                RetainedLog << " class" << k << "=" << decision.LastPositionalSeconds[k] << "s/age" << Age;
            }
        }
        decision = fresh;
        if(this->rank == 0 && !RetainedLog.str().empty())
            std::clog << "INDIVIDUAL_SEGMENT_REFERENCE_RETAINED cycle=" << this->tracker.getCycle()
                      << " max_age=" << options.ReferenceAge << RetainedLog.str() << std::endl;
        bool const all_active_event =
            current_load.active_cells == current_load.owned_cells;
        context = this->individualScheduler->prepareEvent(
            this->cells, eventTick, all_active_event);
    }
    else if(proposed_load_balance)
    {
        int local_partition_change =
            !proposed_load_balance->sameAssignment(*current_load_balance) ? 1 : 0;
        int minimum_partition_change = local_partition_change;
        int maximum_partition_change = local_partition_change;
        MPI_Allreduce(MPI_IN_PLACE, &minimum_partition_change, 1, MPI_INT,
                      MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &maximum_partition_change, 1, MPI_INT,
                      MPI_MAX, MPI_COMM_WORLD);
        if(minimum_partition_change != maximum_partition_change)
            throw std::logic_error(
                "Active Hilbert partition decision differs across MPI ranks");
        if(maximum_partition_change != 0 || force_segment_migration)
        {
            bool const all_active_event =
                proposed_load.active_cells == proposed_load.owned_cells;
            migration = this->rebalanceCommittedIndividualState(
                balance_step, true, options.active_threshold,
                std::move(active_weights), proposed_load_balance);
            migrated = migration.applied;
            std::string const source = proposal_source;
            if(migrated && source == "segmented")
            {
                // A migration into or within segmented ownership: charge it
                // and its planning once, restart the per-period state.
                this->individualSegmentMigrationSeconds += migration.maximumSeconds;
                IndividualSegmentDecisionState& decision =
                    this->individualSegmentDecision;
                if(current_positional)
                {
                    // A new probe: its age, windows and ledger start here.
                    decision.net_benefit = 0;
                    decision.probe_events = 0;
                    decision.measured_events = 0;
                    decision.credited_events = 0;
                    decision.negative_windows = 0;
                    decision.window_events = 0;
                    decision.window_saving = 0;
                    decision.window_credited = 0;
                    decision.window_measured_seconds = 0;
                    decision.window_credited_seconds = 0;
                    decision.measured_seconds = 0;
                    decision.credited_seconds = 0;
                    decision.class_seconds.fill(0);
                }
                // An internal re-plan keeps the probe's age, windows and
                // ledger (so re-plans cannot postpone a revert); only the
                // debt baseline restarts.
                decision.net_benefit -= migration.maximumSeconds +
                    decision.pending_planning_seconds;
                decision.pending_planning_seconds = 0;
                decision.last_migration_seconds = migration.maximumSeconds;
                decision.events_since_migration = 0;
                decision.baseline_mesh = 0;
                decision.baseline_pending = true;
                decision.age_base_sum.fill(0);
                decision.age_base_count.fill(0);
                decision.age_debt = 0;
                decision.age_defer_events = 0;
                // The fresh plan is judged for at least one cooldown.
                decision.cooldown_until_event = std::max(decision.cooldown_until_event,
                    decision.event_counter + static_cast<std::uint64_t>(
                        std::max<std::size_t>(this->individualScheduler->options().rebalance_cooldown_events, 1)));
                decision.debt = 0;
            }
            context = this->individualScheduler->prepareEvent(
                this->cells, eventTick, all_active_event);
        }
        else
            action += "-already-current";
    }

    if(!segments_user_overridden && options.segment_revert &&
       options.segments_per_rank == 1)
    {
        if(migrated)
        {
            auto_tune.seg_single_range_rejects = 0;
        }
        else if(action == "reject-rebuild-empty-rank" ||
                action == "reject-rebuild-owned-skew" ||
                action == "reject-rebuild-active-skew" ||
                action == "skip-rebuild-owned-skew-bound")
        {
            ++auto_tune.seg_single_range_rejects;
            if(auto_tune.seg_single_range_rejects >= 8)
            {
                IndividualRebalanceRuntimeOptions const bal_opts =
                    individualRebalanceOptions(sched_opts);
                std::uint64_t const cd = static_cast<std::uint64_t>(
                    std::max<std::size_t>(bal_opts.cooldown_events, 1));
                auto_tune.seg_active_segments = 0;
                auto_tune.seg_single_range_rejects = 0;
                auto_tune.seg_off_until_event =
                    this->individualSegmentDecision.event_counter +
                    (3 * cd << std::min(auto_tune.seg_off_backoffs, 10));
                ++auto_tune.seg_off_backoffs;
                if(this->rank == 0)
                    std::cout << "RICH_ITS_AUTOTUNE param=active_hilbert_segments"
                              << " action=step_down old_segments=1 new_segments=0"
                              << " reason=" << action
                              << " cooldown_until=" << auto_tune.seg_off_until_event
                              << " cycle=" << this->tracker.getCycle() << std::endl;
            }
        }
    }

    double local_decision_seconds = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - decision_start).count();
    double maximum_decision_seconds = local_decision_seconds;
    MPI_Allreduce(MPI_IN_PLACE, &maximum_decision_seconds, 1, MPI_DOUBLE,
                  MPI_MAX, MPI_COMM_WORLD);
    this->lastPhysicsTimes["individual-active-hilbert-balance"] =
        maximum_decision_seconds;
    this->lastLocalPhysicsTimes["individual-active-hilbert-balance"] =
        local_decision_seconds;

    bool const proposal_measured = std::string(proposal_source) != "none";
    if(options.trace && this->rank == 0)
        std::clog << std::setprecision(17)
                  << "INDIVIDUAL_ACTIVE_HILBERT_DECISION"
                  << " cycle=" << this->tracker.getCycle()
                  << " event_tick=" << eventTick
                  << " active_bin_mask=" << active_bin_mask
                  << " cache_hit=" << (cache_hit ? 1 : 0)
                  << " action=" << action
                  << " active_cells=" << current_load.active_cells
                  << " current_active_max_mean="
                  << current_load.activeMaxMean()
                  << " proposal_source=" << proposal_source
                  << " proposed_active_max_mean=" << (proposal_measured ?
                      std::to_string(proposed_load.activeMaxMean()) : "nan")
                  << " proposed_owned_max_mean=" << (proposal_measured ?
                      std::to_string(proposed_load.ownedMaxMean()) : "nan")
                  << " proposed_owned_min=" << (proposal_measured ?
                      std::to_string(proposed_load.minimum_owned_cells) : "nan")
                  << " active_threshold=" << options.active_threshold
                  << " maximum_owned_cell_skew="
                  << options.maximum_owned_cell_skew
                  << " cached_partitions="
                  << this->individualActiveHilbertBoundaries.size()
                  << " cut_bound_max_mean=" << cut_bound_max_mean
                  << " cut_bound_segments=" << cut_bound.segments
                  << " cut_bound_first_segment=" << cut_bound.first_segment
                  << " bound_check=" << (options.bound_check ? 1 : 0)
                  << " bound_trusted="
                  << (this->individualActiveHilbertBoundTrusted ? 1 : 0)
                  << " skipped_rebuilds_total="
                  << this->individualActiveHilbertSkippedRebuilds
                  << " built_rebuilds_total="
                  << this->individualActiveHilbertBuiltRebuilds
                  << " migrated=" << (migrated ? 1 : 0)
                  << " migrated_cells=" << migration.migratedCells
                  << " migration_seconds_max=" << migration.maximumSeconds
                  << " decision_seconds_max=" << maximum_decision_seconds
                  << " ownership_epoch=" << this->individualOwnershipEpoch
                  << std::endl;
}
#endif

void Simulation::stepIndividual(void)
{
    bool const detailed_runtime_log = RuntimeLogDetailed();
    bool const runtime_color_enabled = RuntimeColorEnabled();
    if(!this->individualScheduler)
        throw std::logic_error("Individual timestep mode has no scheduler");
    if(!this->individualScheduler->initialized())
    {
        for(const std::shared_ptr<PhysicsStep> &physicsStep : this->physics)
            if(!physicsStep->supportsIndividualTimeSteps())
                throw std::invalid_argument("Physics step '" + physicsStep->getName() +
                                            "' does not support individual timesteps");
#ifdef RICH_MPI
        // Canonical scheduler state is owned-cell only.  Ghost primitives are
        // reconstructed collectively by each physics step from the current
        // tessellation exchange map.
        this->cells.resize(this->tess.GetPointNo());
        this->extensives.resize(this->tess.GetPointNo());
        double initial_dt_min = this->tsc->GetTimeStep();
        double initial_dt_max = initial_dt_min;
        MPI_Allreduce(MPI_IN_PLACE, &initial_dt_min, 1, MPI_DOUBLE,
                      MPI_MIN, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &initial_dt_max, 1, MPI_DOUBLE,
                      MPI_MAX, MPI_COMM_WORLD);
        if(initial_dt_min != initial_dt_max)
            throw std::logic_error(
                "MPI individual timestep initialization requires one shared base timestep");
        this->tsc->SetTimeStep(initial_dt_min);
#endif
        // The anchor is the grid the gain estimate used: m times the last
        // global step's hydro/source suggestion (MPI minimum, taken before its
        // post-step AMR).  Without one (a fresh individual start) the grid stays
        // on the initial step.  The reference is collective, so every rank
        // takes the same branch.
        // An explicitly configured quantum fixes the grid itself, so it keeps it.
        SimulationAutoTuneState& init_auto_tune = AutoTuneStateFor(this);
        if(!init_auto_tune.margin_initialized)
            init_auto_tune.configureAnchorMargin(
                this->individualScheduler->options().bin_anchor_margin);
        double const anchor_margin = init_auto_tune.margin_user_overridden
            ? this->individualScheduler->options().bin_anchor_margin
            : init_auto_tune.tuned_anchor_margin;
        init_auto_tune.spread_enabled =
            ShouldEnableAdaptiveBinSpread(this->individualScheduler->options());
        double const anchor_reference = this->individualAnchorReference();
        double const anchor_dt = anchor_margin > 0 && std::isfinite(anchor_reference) &&
            anchor_reference > 0 && !(this->individualScheduler->options().time_quantum > 0) ?
            anchor_margin * anchor_reference : 0;
        // The first interval stays within every synchronized per-cell limit of
        // the switch state (wave speed, sources, drift); the anchor keeps the
        // pre-drift reference above.
        bool const allow_direct_seed =
            anchor_dt > 0 && !this->individualScheduler->options().force_synchronized;
        bool direct_seed_enabled = false;
        if(allow_direct_seed)
        {
            static bool const parsed_direct_seed = []()
            {
                bool valid = true;
                bool const parsed = parseEnvironmentToggle(
                    "RICH_ITS_DIRECT_EQUILIBRIUM_SEED", true, valid);
#ifdef RICH_MPI
                int agree[3] = {parsed ? 1 : 0, parsed ? -1 : 0, valid ? 0 : 1};
                MPI_Allreduce(MPI_IN_PLACE, agree, 3, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
                if(agree[2] != 0 || agree[0] != -agree[1])
                    throw std::invalid_argument(
                        "RICH_ITS_DIRECT_EQUILIBRIUM_SEED must be one boolean on every rank");
                return agree[0] != 0;
#else
                if(!valid)
                    throw std::invalid_argument(
                        "RICH_ITS_DIRECT_EQUILIBRIUM_SEED must be a boolean");
                return parsed;
#endif
            }();
            direct_seed_enabled = parsed_direct_seed;
        }
        std::size_t const owned_count = this->cells.size();
        std::vector<std::vector<std::pair<std::size_t, Vector3D> > > saved_entry_velocities;
        std::vector<Vector3D> seed_point_velocities;
        std::vector<double> seed_limits;
        std::vector<unsigned char> seed_hydro_only;
        std::vector<unsigned char> step_seeded_synchronized(this->physics.size(), 0);
        std::vector<Vector3D> seed_accelerations;
        bool local_have_seed_limits = false;
        int has_entry_velocities = 0;
        double entry_bound = 0;
        double uniform_non_sync_bound = 0;
        if(direct_seed_enabled)
        {
            saved_entry_velocities.reserve(this->physics.size());
            std::unordered_map<std::size_t, Vector3D> entry_vel_by_id;
            for(const std::shared_ptr<PhysicsStep> &physicsStep : this->physics)
            {
                std::vector<std::pair<std::size_t, Vector3D> > entry_velocities;
                if(physicsStep->takeIndividualEntryPointVelocities(entry_velocities))
                {
                    has_entry_velocities = 1;
                    entry_vel_by_id.reserve(entry_vel_by_id.size() + entry_velocities.size());
                    for(auto const& entry : entry_velocities)
                        entry_vel_by_id[entry.first] = entry.second;
                    saved_entry_velocities.push_back(std::move(entry_velocities));
                }
            }
#ifdef RICH_MPI
            MPI_Allreduce(MPI_IN_PLACE, &has_entry_velocities, 1, MPI_INT, MPI_MAX,
                          MPI_COMM_WORLD);
#endif
            seed_point_velocities.assign(owned_count, Vector3D());
            for(std::size_t i = 0; i < owned_count; ++i)
            {
                auto const found = entry_vel_by_id.find(this->cells[i].ID);
                if(found != entry_vel_by_id.end())
                    seed_point_velocities[i] = found->second;
            }
            seed_limits.assign(owned_count, std::numeric_limits<double>::infinity());
            seed_hydro_only.assign(owned_count, 0);
            for(std::size_t step_idx = 0; step_idx < this->physics.size(); ++step_idx)
            {
                std::shared_ptr<PhysicsStep> const& physicsStep = this->physics[step_idx];
                std::vector<double> step_limits;
                std::vector<Vector3D> step_accelerations;
                if(physicsStep->synchronizedCellTimeStepLimits(
                       seed_point_velocities, step_limits, step_accelerations))
                {
                    double local_min = std::numeric_limits<double>::infinity();
                    std::size_t const lim_n = std::min(owned_count, step_limits.size());
                    for(std::size_t i = 0; i < lim_n; ++i)
                        if(std::isfinite(step_limits[i]) && step_limits[i] > 0.0)
                            local_min = std::min(local_min, step_limits[i]);
                    int sync_size_ok = (step_limits.size() >= owned_count) ? 1 : 0;
#ifdef RICH_MPI
                    MPI_Allreduce(MPI_IN_PLACE, &local_min, 1, MPI_DOUBLE, MPI_MIN,
                                  MPI_COMM_WORLD);
                    MPI_Allreduce(MPI_IN_PLACE, &sync_size_ok, 1, MPI_INT, MPI_MIN,
                                  MPI_COMM_WORLD);
#endif
                    if(std::isfinite(local_min) && local_min > 0.0)
                        entry_bound = entry_bound > 0 ? std::min(entry_bound, local_min) : local_min;
                    if(sync_size_ok != 0)
                    {
                        step_seeded_synchronized[step_idx] = 1;
                        local_have_seed_limits = true;
                        bool const is_hydro = physicsStep->contributesIndividualHydrodynamicSignal();
                        std::vector<unsigned char> reasons;
                        bool const has_reasons = is_hydro &&
                            physicsStep->getIndividualLimitReasons(reasons) &&
                            reasons.size() >= owned_count;
                        for(std::size_t i = 0; i < owned_count; ++i)
                        {
                            double const lim = step_limits[i];
                            bool const cell_is_hydro_cfl = is_hydro && has_reasons && reasons[i] == 1;
                            bool const already_blocked =
                                (seed_limits[i] < anchor_dt && seed_hydro_only[i] == 0);
                            if(lim < seed_limits[i])
                            {
                                seed_limits[i] = lim;
                                seed_hydro_only[i] =
                                    (cell_is_hydro_cfl && !already_blocked) ? 1 : 0;
                            }
                            else if(lim < anchor_dt && !cell_is_hydro_cfl)
                            {
                                seed_hydro_only[i] = 0;
                            }
                        }
                        if(!step_accelerations.empty())
                            seed_accelerations.swap(step_accelerations);
                    }
                }
                else
                {
                    double const candidate = physicsStep->individualEntryIntervalBound();
                    if(candidate > 0)
                    {
                        entry_bound = entry_bound > 0 ? std::min(entry_bound, candidate) : candidate;
                        uniform_non_sync_bound = uniform_non_sync_bound > 0 ?
                            std::min(uniform_non_sync_bound, candidate) : candidate;
                    }
                    double const step_ref = physicsStep->individualEntryReferenceStep();
                    if(step_ref > 0)
                        uniform_non_sync_bound = uniform_non_sync_bound > 0 ?
                            std::min(uniform_non_sync_bound, step_ref) : step_ref;
                }
            }
        }
        else
        {
            for(const std::shared_ptr<PhysicsStep> &physicsStep : this->physics)
            {
                double const candidate = physicsStep->individualEntryIntervalBound();
                if(candidate > 0)
                    entry_bound = entry_bound > 0 ? std::min(entry_bound, candidate) : candidate;
            }
        }
        double const entry_reference = this->individualEntryReference();
        if(entry_reference > 0)
            entry_bound = entry_bound > 0 ? std::min(entry_bound, entry_reference) : entry_reference;
        double const first_step = entry_bound > 0 ?
            std::min(this->tsc->GetTimeStep(), entry_bound) : this->tsc->GetTimeStep();
        this->individualScheduler->initialize(this->cells,
                                              this->tracker.getTime(),
                                              first_step,
                                              anchor_dt);
        for(const std::shared_ptr<PhysicsStep> &physicsStep : this->physics)
            physicsStep->onIndividualSchedulerStart(this->tsc->GetTimeStep());
        if(direct_seed_enabled)
        {
            for(auto const& entry_velocities : saved_entry_velocities)
                this->individualScheduler->setInitialPointVelocities(entry_velocities);
        }
        else
        {
            for(const std::shared_ptr<PhysicsStep> &physicsStep : this->physics)
            {
                std::vector<std::pair<std::size_t, Vector3D> > entry_velocities;
                if(physicsStep->takeIndividualEntryPointVelocities(entry_velocities))
                    this->individualScheduler->setInitialPointVelocities(entry_velocities);
            }
        }
        bool direct_seeded = false;
        if(allow_direct_seed)
        {
            if(direct_seed_enabled)
            {
                IndividualTimeStepScheduler& scheduler = *this->individualScheduler;
                IndividualTimeStepOptions const& sched_opts = scheduler.options();
                std::vector<CellTimeState>& states = scheduler.states();
                int all_have_limits = local_have_seed_limits ? 1 : 0;
#ifdef RICH_MPI
                MPI_Allreduce(MPI_IN_PLACE, &all_have_limits, 1, MPI_INT, MPI_MIN,
                              MPI_COMM_WORLD);
#endif
                if(all_have_limits != 0)
                {
                    // Fold in any non-synchronized per-cell limits (e.g. RadiationStep),
                    // respecting radiation_anchor_band (and recording
                    // radiation_accuracy_limit so Event 1 subcycles identically to
                    // RadiationStep::suggestIndividualTimeSteps). If any such step is
                    // stale, unavailable (cold start / post-checkpoint / custom step
                    // without per-cell limits), or has unresolved fallback cells
                    // (post-AMR / migrated), fall back cleanly to !direct_seeded.
                    std::vector<double> seed_rad_accuracy(owned_count, 0.0);
                    int all_non_sync_ok = 1;
                    for(std::size_t step_idx = 0; step_idx < this->physics.size(); ++step_idx)
                    {
                        if(step_seeded_synchronized[step_idx] != 0)
                            continue;
                        std::shared_ptr<PhysicsStep> const& physicsStep = this->physics[step_idx];
                        std::vector<double> step_limits;
                        int ok = (owned_count == 0 ||
                                  (!physicsStep->cellTimeStepLimitsStale() &&
                                   physicsStep->collectCellTimeStepLimits(step_limits) &&
                                   step_limits.size() >= owned_count)) ? 1 : 0;
                        int has_fallbacks = (owned_count > 0 &&
                                             physicsStep->cellTimeStepLimitFallbacks() > 0) ? 1 : 0;
                        int any_collected = (owned_count > 0 && !step_limits.empty()) ? 1 : 0;
                        int any_owned = owned_count > 0 ? 1 : 0;
                        if(ok != 0 && owned_count > 0)
                        {
                            for(std::size_t i = 0; i < owned_count; ++i)
                            {
                                double const lim = step_limits[i];
                                if(!((std::isfinite(lim) && lim > 0.0) ||
                                     (std::isinf(lim) && lim > 0.0)))
                                {
                                    ok = 0;
                                    break;
                                }
                            }
                        }
                        int step_flags[4] = {
                            ok == 0 ? 1 : 0, has_fallbacks, any_collected, any_owned};
#ifdef RICH_MPI
                        MPI_Allreduce(MPI_IN_PLACE, step_flags, 4, MPI_INT, MPI_MAX,
                                      MPI_COMM_WORLD);
#endif
                        if(step_flags[0] != 0 || step_flags[1] != 0 ||
                           (step_flags[3] != 0 && step_flags[2] == 0))
                        {
                            all_non_sync_ok = 0;
                            break;
                        }
                        bool const is_non_hydro = !physicsStep->contributesIndividualHydrodynamicSignal();
                        bool const relax_band = is_non_hydro &&
                            sched_opts.radiation_anchor_band > 0.0 &&
                            sched_opts.radiation_anchor_band < 1.0;
                        for(std::size_t i = 0; i < owned_count; ++i)
                        {
                            double lim = step_limits[i];
                            if(!(std::isfinite(lim) && lim > 0.0))
                                continue;
                            if(relax_band &&
                               lim >= sched_opts.radiation_anchor_band * anchor_dt &&
                               lim < anchor_dt)
                            {
                                if(seed_rad_accuracy[i] <= 0.0 || lim < seed_rad_accuracy[i])
                                    seed_rad_accuracy[i] = lim;
                                lim = anchor_dt;
                            }
                            if(lim < anchor_dt)
                                seed_hydro_only[i] = 0;
                            seed_limits[i] = std::min(seed_limits[i], lim);
                        }
                    }
                    if(all_non_sync_ok != 0)
                    {
                    if(uniform_non_sync_bound > 0.0 && std::isfinite(uniform_non_sync_bound))
                    {
                        for(std::size_t i = 0; i < owned_count; ++i)
                        {
                            if(uniform_non_sync_bound < anchor_dt)
                                seed_hydro_only[i] = 0;
                            seed_limits[i] = std::min(seed_limits[i], uniform_non_sync_bound);
                        }
                    }
                    // Verify canonical identity mesh before using index-aligned geometry.
                    bool have_canonical_mesh = this->tess.GetPointNo() == owned_count;
                    if(have_canonical_mesh)
                    {
                        Tessellation3D::AllPointsMap const& build_map =
                            this->tess.GetIndicesInAllPoints();
                        if(!build_map.empty())
                        {
                            for(std::size_t i = 0; have_canonical_mesh && i < owned_count; ++i)
                            {
                                auto const entry = build_map.find(i);
                                have_canonical_mesh = entry != build_map.end() && entry->second == i;
                            }
                        }
                    }
                    // Guard against box-wall exit over multi-bin seeded intervals on
                    // non-periodic domains (FPE-safe against FE_OVERFLOW when v_out is tiny).
                    if(!this->tess.HasPeriodic() && have_canonical_mesh && owned_count > 0)
                    {
                        auto const box = this->tess.GetBoxCoordinates();
                        auto const clamp_wall = [&](std::size_t const idx, double const dist, double const v_out)
                        {
                            if(!(v_out > 0.0 && dist > 0.0 &&
                                 std::isfinite(v_out) && std::isfinite(dist)))
                                return;
                            constexpr double Guard = 1e140;
                            if(dist < Guard && v_out > dist * 1e-140)
                            {
                                double const wall_lim = 0.5 * dist / v_out;
                                if(wall_lim < anchor_dt)
                                    seed_hydro_only[idx] = 0;
                                seed_limits[idx] = std::min(seed_limits[idx], wall_lim);
                            }
                        };
                        for(std::size_t i = 0; i < owned_count; ++i)
                        {
                            Vector3D const& p = this->tess.GetMeshPoint(i);
                            Vector3D const& v = seed_point_velocities[i];
                            if(v.x > 0.0)
                                clamp_wall(i, box.second.x - p.x, v.x);
                            else if(v.x < 0.0)
                                clamp_wall(i, p.x - box.first.x, -v.x);
                            if(v.y > 0.0)
                                clamp_wall(i, box.second.y - p.y, v.y);
                            else if(v.y < 0.0)
                                clamp_wall(i, p.y - box.first.y, -v.y);
                            if(v.z > 0.0)
                                clamp_wall(i, box.second.z - p.z, v.z);
                            else if(v.z < 0.0)
                                clamp_wall(i, p.z - box.first.z, -v.z);
                        }
                    }
                    // Apply the same hydro-only, CFL-headroom-gated anchor-boundary
                    // tiny-count hysteresis as commitEvent.
                    auto const* seed_cfl_fn =
                        dynamic_cast<CourantFriedrichsLewy const*>(this->tsc.get());
                    bool const seed_cfl_headroom = seed_cfl_fn != nullptr &&
                        std::isfinite(seed_cfl_fn->GetCFL()) &&
                        seed_cfl_fn->GetCFL() > 0.0 &&
                        seed_cfl_fn->GetCFL() < 0.82;
                    if(sched_opts.initial_bin > 0 && seed_cfl_headroom)
                    {
                        double const hyst_floor = 0.82 * anchor_dt;
                        std::uint64_t counts[3] = {
                            static_cast<std::uint64_t>(owned_count), 0, 0};
                        for(std::size_t i = 0; i < owned_count; ++i)
                        {
                            double const lim = seed_limits[i];
                            if(std::isfinite(lim) && lim > 0.0 && lim < anchor_dt)
                            {
                                if(lim < hyst_floor || seed_hydro_only[i] == 0)
                                    ++counts[1];
                                else
                                    ++counts[2];
                            }
                        }
#ifdef RICH_MPI
                        MPI_Allreduce(MPI_IN_PLACE, counts, 3, MPI_UINT64_T,
                                      MPI_SUM, MPI_COMM_WORLD);
#endif
                        if(counts[0] >= 10000 && counts[1] == 0 &&
                           counts[2] > 0 && counts[2] <= counts[0] / 10000)
                        {
                            for(std::size_t i = 0; i < owned_count; ++i)
                                if(seed_hydro_only[i] != 0 &&
                                   std::isfinite(seed_limits[i]) &&
                                   seed_limits[i] >= hyst_floor &&
                                   seed_limits[i] < anchor_dt)
                                    seed_limits[i] = anchor_dt;
                        }
                    }
                    double min_seed_limit = std::numeric_limits<double>::infinity();
                    int seed_valid = 1;
                    for(double const lim : seed_limits)
                    {
                        if(!(std::isfinite(lim) && lim > 0.0))
                        {
                            if(!(std::isinf(lim) && lim > 0.0))
                                seed_valid = 0;
                        }
                        else
                        {
                            min_seed_limit = std::min(min_seed_limit, lim);
                        }
                    }
#ifdef RICH_MPI
                    MPI_Allreduce(MPI_IN_PLACE, &seed_valid, 1, MPI_INT, MPI_MIN,
                                  MPI_COMM_WORLD);
                    MPI_Allreduce(MPI_IN_PLACE, &min_seed_limit, 1, MPI_DOUBLE, MPI_MIN,
                                  MPI_COMM_WORLD);
#endif
                    if(seed_valid != 0 && min_seed_limit >= scheduler.timeQuantum())
                    {
                        std::vector<std::uint8_t> target_bins(owned_count, sched_opts.initial_bin);
                        std::array<std::uint64_t, 8> init_spread_hist{};
                        for(std::size_t i = 0; i < owned_count; ++i)
                        {
                            double const lim = seed_limits[i];
                            target_bins[i] = scheduler.binForTimeStep(lim);
                            if(init_auto_tune.spread_enabled &&
                               std::isfinite(lim) && lim > 0.0)
                            {
                                ++init_spread_hist[static_cast<std::size_t>(
                                    BinSpreadRatioBucket(lim, anchor_dt))];
                                ++init_spread_hist[7];
                            }
                        }
                        if(init_auto_tune.spread_enabled)
                        {
#ifdef RICH_MPI
                            MPI_Allreduce(MPI_IN_PLACE, init_spread_hist.data(), 8,
                                          MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
                            std::array<std::uint64_t, 7> hist7{};
                            for(std::size_t b = 0; b < 7; ++b)
                                hist7[b] = init_spread_hist[b];
                            int const k_cfl = ComputeKCflFromHistogram(
                                hist7, init_spread_hist[7]);
                            int const max_span = std::max<int>(0,
                                static_cast<int>(sched_opts.maximum_bin) -
                                static_cast<int>(sched_opts.initial_bin));
                            int const k_init = std::min(
                                std::min(4, k_cfl),
                                std::max(2, std::min(5, max_span)));
                            init_auto_tune.spread_k_cfl = k_cfl;
                            init_auto_tune.spread_k = k_init;
                            init_auto_tune.spread_k_initialized_from_limits = true;
                            init_auto_tune.resetSpreadWindow();
                            scheduler.setRuntimeMaximumBinSpread(k_init);
                            if(this->rank == 0)
                                std::cout << "RICH_ITS_AUTOTUNE param=max_bin_spread"
                                          << " action=init k=" << k_init
                                          << " k_cfl=" << k_cfl
                                          << " cycle=" << this->tracker.getCycle()
                                          << " time=" << std::setprecision(12)
                                          << this->tracker.getTime()
                                          << std::setprecision(6) << std::endl;
                        }
                        scheduler.seedSynchronizedBins(target_bins);
                        scheduler.enforceNeighborBinClosure(this->tess, this->cells);
                        for(std::size_t i = 0; i < owned_count; ++i)
                            if(seed_rad_accuracy[i] > 0.0)
                                states[i].radiation_accuracy_limit = seed_rad_accuracy[i];
                        // Bound genuine entry RoundCells3D centroid-rounding offsets dw
                        // over the final post-closure interval so |dw| * dt_seeded <= 0.75 * d_cm.
                        // Never touch Eulerian/static meshes, pinned no_move cells (w==0),
                        // CorrectPointOverShoot/SlowDownAll radial damping, or box-wall speeds.
                        if(has_entry_velocities != 0 && have_canonical_mesh && owned_count > 0)
                        {
                            constexpr double Guard = 1e140;
                            bool const check_walls = !this->tess.HasPeriodic();
                            auto const box = this->tess.GetBoxCoordinates();
                            auto const wall_ok = [](double const w_new_c, double const w_old_c,
                                                    double const dist, double const dt_s)
                            {
                                if(!(w_new_c > 0.0 && w_new_c > w_old_c))
                                    return true;
                                if(!(dist > 0.0 && std::isfinite(dist)))
                                    return false;
                                if(w_new_c < Guard && dt_s < Guard)
                                    return w_new_c * dt_s <= 0.3 * dist;
                                return false;
                            };
                            for(std::size_t i = 0; i < owned_count; ++i)
                            {
                                double const dt_seeded = std::ldexp(
                                    scheduler.timeQuantum(), static_cast<int>(states[i].time_bin));
                                if(!(dt_seeded > first_step && std::isfinite(dt_seeded)))
                                    continue;
                                Vector3D const& w_old = states[i].point_velocity;
                                double const w_mag = fastabs(w_old);
                                if(!(w_mag > 0.0 && std::isfinite(w_mag) && w_mag < Guard))
                                    continue;
                                Vector3D const& v_cell = this->cells[i].velocity;
                                double const v_mag = fastabs(v_cell);
                                if(!std::isfinite(v_mag) || v_mag >= Guard)
                                    continue;
                                // Skip cells slowed down radially (CorrectPointOverShoot / SlowDownAll).
                                if(v_mag > 0.0 && w_mag < v_mag &&
                                   ScalarProd(w_old, v_cell) >= (1.0 - 1e-4) * w_mag * v_mag)
                                    continue;
                                Vector3D const s_minus_r =
                                    this->tess.GetCellCM(i) - this->tess.GetMeshPoint(i);
                                double const d_cm = fastabs(s_minus_r);
                                Vector3D const dw = w_old - v_cell;
                                double const dw_mag = fastabs(dw);
                                if(!(d_cm > 0.0 && dw_mag > 0.0 &&
                                     d_cm < Guard && dw_mag < Guard &&
                                     dt_seeded > d_cm * 1e-140 &&
                                     std::isfinite(d_cm) && std::isfinite(dw_mag)))
                                    continue;
                                // Require dw strictly aligned with (CM - r) (RoundCells3D offset).
                                if(ScalarProd(dw, s_minus_r) < (1.0 - 1e-6) * dw_mag * d_cm)
                                    continue;
                                double const max_dw = 0.75 * d_cm / dt_seeded;
                                if(!(dw_mag > max_dw))
                                    continue;
                                Vector3D const w_new = v_cell + dw * (max_dw / dw_mag);
                                Vector3D const& p = this->tess.GetMeshPoint(i);
                                if(!check_walls ||
                                   (wall_ok(w_new.x, w_old.x, box.second.x - p.x, dt_seeded) &&
                                    wall_ok(-w_new.x, -w_old.x, p.x - box.first.x, dt_seeded) &&
                                    wall_ok(w_new.y, w_old.y, box.second.y - p.y, dt_seeded) &&
                                    wall_ok(-w_new.y, -w_old.y, p.y - box.first.y, dt_seeded) &&
                                    wall_ok(w_new.z, w_old.z, box.second.z - p.z, dt_seeded) &&
                                    wall_ok(-w_new.z, -w_old.z, p.z - box.first.z, dt_seeded)))
                                {
                                    states[i].point_velocity = w_new;
                                }
                            }
                        }
                        int refreshed = seed_accelerations.empty() ? 0 : 1;
#ifdef RICH_MPI
                        MPI_Allreduce(MPI_IN_PLACE, &refreshed, 1, MPI_INT, MPI_MAX,
                                      MPI_COMM_WORLD);
#endif
                        int accel_size_ok = (refreshed == 0 ||
                                             seed_accelerations.size() == owned_count) ? 1 : 0;
#ifdef RICH_MPI
                        MPI_Allreduce(MPI_IN_PLACE, &accel_size_ok, 1, MPI_INT, MPI_MIN,
                                      MPI_COMM_WORLD);
#endif
                        if(refreshed != 0 && accel_size_ok != 0 &&
                           seed_accelerations.size() == owned_count)
                        {
                            for(std::size_t i = 0; i < owned_count; ++i)
                            {
                                states[i].cached_acceleration = seed_accelerations[i];
                                states[i].gravity_half_kick_pending = true;
                            }
                        }
                        direct_seeded = true;
                        std::array<unsigned long long, 64> bin_hist{};
                        for(CellTimeState const& st : states)
                            ++bin_hist[std::min<std::size_t>(st.time_bin, 63)];
#ifdef RICH_MPI
                        MPI_Allreduce(MPI_IN_PLACE, bin_hist.data(), 64,
                                      MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
#endif
                        if(this->rank == 0)
                        {
                            std::cout << "RICH_INDIVIDUAL_DIRECT_SEED time=" << std::setprecision(12)
                                      << this->tracker.getTime()
                                      << " accel_refreshed=" << refreshed << " bins=[";
                            bool first_b = true;
                            for(int b = 0; b < 64; ++b)
                                if(bin_hist[static_cast<std::size_t>(b)] > 0)
                                {
                                    if(!first_b) std::cout << ", ";
                                    std::cout << "b" << b << ":" << bin_hist[static_cast<std::size_t>(b)];
                                    first_b = false;
                                }
                            std::cout << "]" << std::setprecision(6) << std::endl;
                        }
                    }
                    }
                }
            }
            if(!direct_seeded)
            {
                std::uint64_t first_end_ticks = this->individualScheduler->nextEventTick();
#ifdef RICH_MPI
                MPI_Allreduce(MPI_IN_PLACE, &first_end_ticks, 1, MPI_UINT64_T,
                              MPI_MIN, MPI_COMM_WORLD);
#endif
                if(first_end_ticks > 0 &&
                   first_end_ticks != std::numeric_limits<std::uint64_t>::max())
                    this->individualScheduler->alignFreshTimelineToDoublingPhase(first_end_ticks);
            }
        }
        if(this->rank == 0 && anchor_margin > 0)
            std::cout << std::setprecision(12)
                      << "RICH_INDIVIDUAL_BIN_ANCHOR time=" << this->tracker.getTime()
                      << " global_dt=" << this->tsc->GetTimeStep()
                      << " anchor_margin=" << anchor_margin
                      << " anchor_reference=" << anchor_reference
                      << " anchor_dt=" << (anchor_dt > 0 ? anchor_dt : this->tsc->GetTimeStep())
                      << " entry_bound=" << entry_bound
                      << " first_interval=" << this->individualScheduler->nextEventTimeStep() << std::endl;
        if(!direct_seeded)
            this->individualScheduler->enforceNeighborBinClosure(
                this->tess, this->cells);
        StampIndividualCellTimeSteps(this->individualScheduler.get(), this->cells);
    }

    SimulationAutoTuneState& step_auto_tune = AutoTuneStateFor(this);
    if(!step_auto_tune.margin_initialized)
        step_auto_tune.configureAnchorMargin(
            this->individualScheduler->options().bin_anchor_margin);
    if(!step_auto_tune.rad_baseline_initialized)
    {
        step_auto_tune.last_rad_defect_rejections =
            this->individualScheduler->radiationDefectAccounting().defect_rejections;
        step_auto_tune.last_rad_repaired_cells =
            this->individualScheduler->radiationRepairAccounting().repaired_cells;
        step_auto_tune.rad_baseline_initialized = true;
        step_auto_tune.spread_enabled =
            ShouldEnableAdaptiveBinSpread(this->individualScheduler->options());
        if(step_auto_tune.spread_enabled)
            this->individualScheduler->setRuntimeMaximumBinSpread(step_auto_tune.spread_k);
    }

    this->lastPhysicsTimes.clear();
    this->lastLocalPhysicsTimes.clear();
    const auto stepWallStart = std::chrono::high_resolution_clock::now();
    // Exclusive per-rank timers for the scheduler-side sections outside the
    // physics steps (decision 2026-09-22 D2, plan r2 step 3).  Rank maxima
    // are taken once, at output; no control flow depends on them.
    // prepare_s covers the prepareEvent calls made here; the one inside
    // active-Hilbert balancing stays in that phase.
    double individual_sync_seconds = 0;
    double individual_prepare_seconds = 0;
    double individual_closure_seconds = 0;
    double individual_suggest_seconds = 0;
    double individual_wake_seconds = 0;
    double individual_sweep_seconds = 0;
    double individual_commit_seconds = 0;
    auto const seconds_since =
        [](std::chrono::high_resolution_clock::time_point const& start)
    {
        return std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - start).count();
    };
    std::size_t const step_cycle = this->tracker.getCycle();
    SourceStepTiming local_source_timing;
    MeshBuildTiming local_mesh_build_timing;
#ifndef RICH_MPI
    if(this->individualScheduler->options().active_hilbert_require &&
       this->individualScheduler->options().active_hilbert_cache)
        throw std::logic_error("Active Hilbert balancing requires an MPI build");
#endif
#ifdef RICH_MPI
    this->individualMeshBuildTiming = MeshBuildTiming();
    bool const active_hilbert_balance =
        this->individualActiveHilbertBalanceEnabled();
    // Restart state is already committed.  Any ownership migration must
    // finish before prepareEvent creates an in-flight event context.
    this->maybeRebalanceBeforeFirstIndividualEvent(active_hilbert_balance);
#endif

    this->individualEventInProgress = true;
    struct EventProgressReset
    {
        bool& flag;
        ~EventProgressReset() { flag = false; }
    } event_progress_reset{this->individualEventInProgress};

    std::uint64_t event_tick = this->individualScheduler->nextEventTick();
    bool force_all_active_latched =
        this->individualScheduler->forceAllActiveLatched();
    bool force_all_active_once = this->individualSynchronizedEventRequested;
#ifdef RICH_MPI
    std::uint64_t const local_current_tick =
        this->individualScheduler->currentTick();
    std::uint64_t event_collective[7] = {
        event_tick, force_all_active_latched ? 1u : 0u,
        force_all_active_latched ? 0u : 1u, local_current_tick,
        std::numeric_limits<std::uint64_t>::max() - local_current_tick,
        force_all_active_once ? 1u : 0u,
        force_all_active_once ? 0u : 1u};
    {
        auto const sync_start = std::chrono::high_resolution_clock::now();
        MPI_Allreduce(MPI_IN_PLACE, event_collective, 7, MPI_UINT64_T,
                      MPI_MIN, MPI_COMM_WORLD);
        individual_sync_seconds += seconds_since(sync_start);
    }
    event_tick = event_collective[0];
    if(event_collective[1] == 0 && event_collective[2] == 0)
        throw std::logic_error(
            "Inconsistent force-all-active latch state across MPI ranks");
    std::uint64_t const maximum_current_tick =
        std::numeric_limits<std::uint64_t>::max() - event_collective[4];
    if(event_collective[3] != maximum_current_tick)
        throw std::logic_error(
            "Inconsistent individual scheduler clock across MPI ranks");
    if(event_collective[5] == 0 && event_collective[6] == 0)
        throw std::logic_error(
            "Inconsistent synchronized-event request across MPI ranks");
    force_all_active_latched = event_collective[1] != 0;
    force_all_active_once = event_collective[5] != 0;
#endif
    if(event_tick == std::numeric_limits<std::uint64_t>::max())
        throw std::logic_error("Individual timestep scheduler has no cells on any rank");
    auto const prepare_start = std::chrono::high_resolution_clock::now();
    IndividualStepContext context =
        this->individualScheduler->prepareEvent(this->cells, event_tick);
    individual_prepare_seconds += seconds_since(prepare_start);
#ifndef RICH_MPI
    if((force_all_active_latched || force_all_active_once) &&
       context.active_indices.size() != this->cells.size())
    {
        auto const prepare_again = std::chrono::high_resolution_clock::now();
        context = this->individualScheduler->prepareEvent(
            this->cells, event_tick, true);
        individual_prepare_seconds += seconds_since(prepare_again);
    }
#endif
#ifdef RICH_MPI
    auto const closure_start = std::chrono::high_resolution_clock::now();
    double closure_sync_seconds = 0;
    double closure_prepare_seconds = 0;
    if(force_all_active_latched || force_all_active_once)
    {
        std::uint64_t closure_counts[2] = {
            static_cast<std::uint64_t>(this->cells.size()),
            static_cast<std::uint64_t>(context.active_indices.size())};
        std::uint64_t maximum_active_interval_ticks = 0;
        std::vector<CellTimeState> const& states =
            this->individualScheduler->states();
        for(std::size_t const active : context.active_indices)
        {
            CellTimeState const& state = states.at(active);
            if(state.begin_tick >= event_tick)
                throw std::logic_error(
                    "Active individual cell has a non-advancing event interval");
            maximum_active_interval_ticks = std::max(
                maximum_active_interval_ticks,
                event_tick - state.begin_tick);
        }
        {
            auto const sync_start = std::chrono::high_resolution_clock::now();
            MPI_Allreduce(MPI_IN_PLACE, closure_counts, 2, MPI_UINT64_T, MPI_SUM,
                          MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &maximum_active_interval_ticks, 1,
                          MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD);
            closure_sync_seconds += seconds_since(sync_start);
        }
        if(closure_counts[1] < closure_counts[0])
        {
            std::uint64_t const global_promoted_cells =
                closure_counts[0] - closure_counts[1];
            {
                auto const prepare_again = std::chrono::high_resolution_clock::now();
                context = this->individualScheduler->prepareEvent(
                    this->cells, event_tick, true);
                closure_prepare_seconds += seconds_since(prepare_again);
            }
            if(this->rank == 0)
                std::clog << std::setprecision(17)
                          << "INDIVIDUAL_FORCE_ALL_ACTIVE"
                          << " reason=" << (force_all_active_once ? "requested" : "latched")
                          << " latched=" << (force_all_active_latched ? 1 : 0)
                          << " cycle=" << this->tracker.getCycle()
                          << " previous_event_tick="
                          << this->individualScheduler->currentTick()
                          << " event_tick=" << event_tick
                          << " event_interval_ticks="
                          << (event_tick -
                              this->individualScheduler->currentTick())
                          << " maximum_active_interval_ticks="
                          << maximum_active_interval_ticks
                          << " maximum_active_interval_dt="
                          << (this->individualScheduler->timeQuantum() *
                              static_cast<double>(
                                  maximum_active_interval_ticks))
                          << " global_active_before=" << closure_counts[1]
                          << " global_owned_cells=" << closure_counts[0]
                          << " global_promoted_cells="
                          << global_promoted_cells << std::endl;
        }
    }
    individual_sync_seconds += closure_sync_seconds;
    individual_prepare_seconds += closure_prepare_seconds;
    individual_closure_seconds += std::max(0.0, seconds_since(closure_start) -
        closure_sync_seconds - closure_prepare_seconds);
#endif
#ifdef RICH_MPI
    if(active_hilbert_balance)
        this->maybeBalanceIndividualEventByActiveBins(context, event_tick);
    IndividualRebalanceRuntimeOptions const balance_options =
        individualRebalanceOptions(this->individualScheduler->options());
#endif
    std::vector<double> timeStepLimits(
        this->individualScheduler->states().size(),
                                      std::numeric_limits<double>::infinity());
    std::vector<double> signalWakeDeadlines(
        this->individualScheduler->states().size(),
        std::numeric_limits<double>::infinity());
    std::vector<double> changeWakeRatios(
        this->individualScheduler->states().size(), 0.0);

    std::uint64_t const local_active_cells =
        static_cast<std::uint64_t>(context.active_indices.size());
    // Active stable-ID set hash (RICH_INDIVIDUAL_STATE_HASH), reduced with the counts.
    std::uint64_t local_active_hash = 0;
    if(individualStateHashEnabled())
        for(std::size_t const active_index : context.active_indices)
            if(active_index < this->cells.size())
                local_active_hash += MixStateHash(static_cast<std::uint64_t>(this->cells[active_index].ID));
    std::array<std::uint64_t, 3> global_cell_counts{{
        local_active_cells,
        static_cast<std::uint64_t>(this->cells.size()),
        local_active_hash}};
#ifdef RICH_MPI
    {
        auto const sync_start = std::chrono::high_resolution_clock::now();
        MPI_Allreduce(MPI_IN_PLACE, global_cell_counts.data(),
                      static_cast<int>(global_cell_counts.size()), MPI_UINT64_T,
                      MPI_SUM, MPI_COMM_WORLD);
        individual_sync_seconds += seconds_since(sync_start);
    }
#endif
    std::uint64_t const global_active_cells = global_cell_counts[0];
    std::uint64_t const global_total_cells = global_cell_counts[1];
    std::array<std::uint64_t, 63> active_bin_counts{};
    double local_applied_dt_min = std::numeric_limits<double>::infinity();
    double local_applied_dt_max = 0;
    std::vector<CellTimeState> const& scheduler_states =
        this->individualScheduler->states();
    for(std::size_t const active_index : context.active_indices)
    {
        if(active_index >= scheduler_states.size() ||
           scheduler_states[active_index].time_bin >= active_bin_counts.size())
            throw std::logic_error("Individual active cell has an invalid time bin");
        ++active_bin_counts[scheduler_states[active_index].time_bin];
        double const active_dt = context.cellTimeStep(active_index);
        local_applied_dt_min = std::min(local_applied_dt_min, active_dt);
        local_applied_dt_max = std::max(local_applied_dt_max, active_dt);
    }
#ifdef RICH_MPI
    {
        auto const sync_start = std::chrono::high_resolution_clock::now();
        MPI_Allreduce(MPI_IN_PLACE, active_bin_counts.data(),
                      static_cast<int>(active_bin_counts.size()), MPI_UINT64_T,
                      MPI_SUM, MPI_COMM_WORLD);
        individual_sync_seconds += seconds_since(sync_start);
    }
#endif
    std::ostringstream active_bins_stream;
    active_bins_stream << '['
                       << std::setprecision(runtime_simulation_digits);
    bool first_active_bin = true;
    for(std::size_t bin = 0; bin < active_bin_counts.size(); ++bin)
        if(active_bin_counts[bin] > 0)
        {
            if(!first_active_bin)
                active_bins_stream << "; ";
            active_bins_stream << "bin=" << bin
                << ",count=" << active_bin_counts[bin]
                << ",dt="
                << std::ldexp(this->individualScheduler->timeQuantum(),
                              static_cast<int>(bin));
            first_active_bin = false;
        }
    active_bins_stream << ']';
    std::string const active_bins = active_bins_stream.str();
    RuntimeStepOutput retry_output;
    retry_output.mode = "individual";
    retry_output.cycle = step_cycle;
    retry_output.active_cells = global_active_cells;
    retry_output.active_bins = active_bins;

    // Clear any stale partial-mesh fallback counter before running physics steps.
    (void)ConsumeIndividualPartialMeshFallbacks(*this->individualScheduler);
    for(const std::shared_ptr<PhysicsStep> &physicsStep : this->physics)
    {
        const std::string name = physicsStep->getName();
        std::size_t retry_attempt = 0;
        int const runtime_rank = this->rank;
        physicsStep->setStepRetryReporter(
            [retry_output, name, retry_attempt, runtime_rank,
             runtime_color_enabled](
                StepRetryRecord const& retry) mutable
            {
                ReportRuntimeRetry(runtime_rank, runtime_color_enabled,
                                   retry_output, name,
                                   ++retry_attempt, retry);
            });
        MEMORY_DEBUG_PRINT("Before individual " + name);
        const auto start = std::chrono::high_resolution_clock::now();
        physicsStep->stepIndividual(context);
        const double elapsed = std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - start).count();
        this->lastPhysicsTimes[name] = elapsed;
        this->lastLocalPhysicsTimes[name] = elapsed;
        for(auto const& counter :
            physicsStep->getIndividualPerformanceCounters())
            this->lastLocalPhysicsTimes[counter.first] = counter.second;
        SourceStepTiming const source_timing =
            physicsStep->getSourceStepTiming();
        local_source_timing.first_seconds += source_timing.first_seconds;
        local_source_timing.second_seconds += source_timing.second_seconds;
        local_source_timing.calls += source_timing.calls;
        MeshBuildTiming const mesh_build_timing =
            physicsStep->getMeshBuildTiming();
        local_mesh_build_timing.seconds += mesh_build_timing.seconds;
        local_mesh_build_timing.builds += mesh_build_timing.builds;
        local_mesh_build_timing.full_builds += mesh_build_timing.full_builds;
        MEMORY_DEBUG_PRINT("After individual " + name);
        if(detailed_runtime_log && this->rank == 0)
            std::cout << "Individual physics " << name << " time: "
                      << elapsed << std::endl;
    }
    std::uint64_t const local_partial_mesh_fallback =
        ConsumeIndividualPartialMeshFallbacks(*this->individualScheduler) > 0 ? 1u : 0u;

    if(this->individualPostPhysics)
    {
        const auto start = std::chrono::high_resolution_clock::now();
        this->individualPostPhysics(context);
        const double elapsed = std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - start).count();
        this->lastPhysicsTimes["individual-post-physics"] = elapsed;
        this->lastLocalPhysicsTimes["individual-post-physics"] = elapsed;
    }

    IndividualTimeStepOptions const& commit_sched_opts =
        this->individualScheduler->options();
    double const commit_anchor_dt = context.anchor_time_step;
    auto const* commit_cfl_fn =
        dynamic_cast<CourantFriedrichsLewy const*>(this->tsc.get());
    bool const commit_cfl_headroom = commit_cfl_fn != nullptr &&
        std::isfinite(commit_cfl_fn->GetCFL()) &&
        commit_cfl_fn->GetCFL() > 0.0 &&
        commit_cfl_fn->GetCFL() < 0.82;
    bool const track_hysteresis_hydro_only =
        commit_sched_opts.initial_bin > 0 &&
        !commit_sched_opts.force_synchronized &&
        std::isfinite(commit_anchor_dt) && commit_anchor_dt > 0.0 &&
        commit_cfl_headroom;
    std::vector<unsigned char> hysteresis_hydro_only;
    std::vector<unsigned char> hysteresis_non_hydro_blocked;
    std::vector<double> prev_active_limits;
    std::vector<unsigned char> step_reasons;
    if(track_hysteresis_hydro_only)
    {
        hysteresis_hydro_only.assign(timeStepLimits.size(), 0);
        hysteresis_non_hydro_blocked.assign(timeStepLimits.size(), 0);
        prev_active_limits.resize(context.active_indices.size());
    }
    for(const std::shared_ptr<PhysicsStep> &physicsStep : this->physics)
    {
        const auto start = std::chrono::high_resolution_clock::now();
        if(track_hysteresis_hydro_only)
        {
            bool const is_hydro = physicsStep->contributesIndividualHydrodynamicSignal();
            if(is_hydro)
            {
                for(std::size_t k = 0; k < context.active_indices.size(); ++k)
                    prev_active_limits[k] = timeStepLimits[context.active_indices[k]];
                physicsStep->suggestIndividualTimeSteps(context, timeStepLimits);
                bool const has_reasons =
                    physicsStep->getIndividualLimitReasons(step_reasons) &&
                    step_reasons.size() >= timeStepLimits.size();
                for(std::size_t k = 0; k < context.active_indices.size(); ++k)
                {
                    std::size_t const idx = context.active_indices[k];
                    double const now_lim = timeStepLimits[idx];
                    if(now_lim < prev_active_limits[k])
                    {
                        bool const cfl_only = has_reasons && step_reasons[idx] == 1 &&
                            hysteresis_non_hydro_blocked[idx] == 0;
                        hysteresis_hydro_only[idx] = cfl_only ? 1 : 0;
                        if(!(has_reasons && step_reasons[idx] == 1) && now_lim < commit_anchor_dt)
                            hysteresis_non_hydro_blocked[idx] = 1;
                    }
                    else if(has_reasons && step_reasons[idx] != 1 && now_lim < commit_anchor_dt)
                    {
                        hysteresis_hydro_only[idx] = 0;
                        hysteresis_non_hydro_blocked[idx] = 1;
                    }
                }
            }
            else
            {
                thread_local std::vector<double> non_hydro_limits;
                struct NonHydroLimitsCapGuard
                {
                    std::vector<double>& buf;
                    std::size_t max_cap;
                    ~NonHydroLimitsCapGuard()
                    {
                        if(buf.capacity() > max_cap)
                            std::vector<double>().swap(buf);
                    }
                } const non_hydro_cap_guard{
                    non_hydro_limits,
                    4 * std::max<std::size_t>(timeStepLimits.size(), 4096)
                };
                non_hydro_limits.assign(
                    timeStepLimits.size(), std::numeric_limits<double>::infinity());
                physicsStep->suggestIndividualTimeSteps(context, non_hydro_limits);
                for(std::size_t i = 0; i < timeStepLimits.size(); ++i)
                {
                    double const nh_lim = non_hydro_limits[i];
                    if(nh_lim < std::numeric_limits<double>::infinity())
                    {
                        if(nh_lim < timeStepLimits[i])
                            timeStepLimits[i] = nh_lim;
                        if(nh_lim < commit_anchor_dt)
                        {
                            hysteresis_hydro_only[i] = 0;
                            hysteresis_non_hydro_blocked[i] = 1;
                        }
                    }
                }
            }
        }
        else
        {
            physicsStep->suggestIndividualTimeSteps(context, timeStepLimits);
        }
        physicsStep->suggestIndividualWakeDeadlines(
            context, signalWakeDeadlines);
        physicsStep->suggestIndividualChangeWakes(context, changeWakeRatios);
        const double elapsed = std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - start).count();
        // Reported as its own section (suggest_s) so hydro_s/radiation_s
        // stay exclusive.
        individual_suggest_seconds += elapsed;
    }
    this->lastPhysicsTimes["individual-suggest"] = individual_suggest_seconds;
    this->lastLocalPhysicsTimes["individual-suggest"] = individual_suggest_seconds;

    auto const wake_start = std::chrono::high_resolution_clock::now();
    std::uint64_t const WakeOwnershipEpoch =
#ifdef RICH_MPI
        this->individualOwnershipEpoch;
#else
        0;
#endif
    IndividualTimeStepOptions const& wake_sched_opts =
        this->individualScheduler->options();
    std::uint8_t const wake_sweep_anchor_bin =
        (wake_sched_opts.initial_bin > 0 && !wake_sched_opts.force_synchronized &&
         std::isfinite(context.anchor_time_step) && context.anchor_time_step > 0.0) ?
        wake_sched_opts.initial_bin : static_cast<std::uint8_t>(0);
    IndividualFullSourceSweepReport const full_source_sweep =
        LimitIndividualTreeWakeTimeStepsFast(
            context, this->tess, this->cells, this->eos, this->physics,
            scheduler_states, timeStepLimits,
            signalWakeDeadlines,
            this->individualScheduler->lastFullSourceSweepTick(),
            wake_sched_opts.full_source_sweep_interval_minimum_steps,
            this->IndividualWakeCache, WakeOwnershipEpoch,
            wake_sweep_anchor_bin);

    {
        double const wake_total = seconds_since(wake_start);
        individual_sweep_seconds = full_source_sweep.performed ?
            full_source_sweep.seconds_local : 0;
        individual_wake_seconds = std::max(0.0, wake_total - individual_sweep_seconds);
    }
    // Sub-phases of wake_s + sweep_s (S5); nested, so not subtracted from other_s.
    this->lastLocalPhysicsTimes["individual-wake-prepare"] =
        full_source_sweep.prepare_seconds;
    this->lastLocalPhysicsTimes["individual-wake-sources"] =
        full_source_sweep.sources_seconds;
    this->lastLocalPhysicsTimes["individual-wake-tree"] =
        full_source_sweep.tree_seconds;
    this->lastLocalPhysicsTimes["individual-wake-tree-local"] =
        full_source_sweep.tree_local_seconds;
    this->lastLocalPhysicsTimes["individual-wake-tree-distributed"] =
        full_source_sweep.tree_distributed_seconds;
    this->lastLocalPhysicsTimes["individual-wake-local-route"] =
        full_source_sweep.local_route_seconds;
    this->lastLocalPhysicsTimes["individual-wake-local-eval"] =
        full_source_sweep.local_eval_seconds;
    this->lastLocalPhysicsTimes["individual-wake-route"] =
        full_source_sweep.route_seconds;
    this->lastLocalPhysicsTimes["individual-wake-exchange"] =
        full_source_sweep.exchange_seconds;
    this->lastLocalPhysicsTimes["individual-wake-remote"] =
        full_source_sweep.remote_seconds;
    auto const commit_start = std::chrono::high_resolution_clock::now();
    // Anchor-boundary marginal hysteresis: when CFL has headroom (cfl < 0.82,
    // ensuring effective CFL < 1), no cell in the domain genuinely drops below
    // 0.82 * anchor_dt or is bound by a strict radiation/positivity/drift limit,
    // and no passive cell is already below anchor_bin, absorb tiny (<= 0.01% of
    // mesh) marginal hydro dips just below anchor_dt onto anchor_bin so 1-13
    // cells cannot force the entire simulation onto sub-anchor half-tick events.
    {
        if(track_hysteresis_hydro_only)
        {
            double const hysteresis_floor = 0.82 * commit_anchor_dt;
            std::uint64_t counts[4] = {
                static_cast<std::uint64_t>(this->cells.size()), 0, 0, 0};
            for(std::size_t i = 0; i < timeStepLimits.size(); ++i)
            {
                if(!context.isActive(i) &&
                   scheduler_states[i].time_bin < commit_sched_opts.initial_bin)
                    ++counts[3];
                double const lim = timeStepLimits[i];
                if(std::isfinite(lim) && lim > 0.0 && lim < commit_anchor_dt)
                {
                    if(lim < hysteresis_floor ||
                       hysteresis_hydro_only[i] == 0 ||
                       hysteresis_non_hydro_blocked[i] != 0)
                        ++counts[1];
                    else
                        ++counts[2];
                }
            }
#ifdef RICH_MPI
            MPI_Allreduce(MPI_IN_PLACE, counts, 4, MPI_UINT64_T,
                          MPI_SUM, MPI_COMM_WORLD);
#endif
            std::uint64_t const total_cells = counts[0];
            std::uint64_t const severe_below = counts[1];
            std::uint64_t const marginal_below = counts[2];
            std::uint64_t const passive_already_below = counts[3];
            if(total_cells >= 10000 && severe_below == 0 &&
               passive_already_below == 0 && marginal_below > 0 &&
               marginal_below <= total_cells / 10000)
            {
                for(std::size_t i = 0; i < timeStepLimits.size(); ++i)
                    if(hysteresis_hydro_only[i] != 0 &&
                       hysteresis_non_hydro_blocked[i] == 0 &&
                       std::isfinite(timeStepLimits[i]) &&
                       timeStepLimits[i] >= hysteresis_floor &&
                       timeStepLimits[i] < commit_anchor_dt)
                        timeStepLimits[i] = commit_anchor_dt;
            }
        }
    }
    // Sample pre-commit minimumOccupiedBin for Tuner 4 so a sub-anchor bin
    // committed at a coarse boundary belongs strictly to the next cycle (not
    // double-counted against both the finishing and next cycles).
    if(!this->individualScheduler->options().force_synchronized &&
       this->individualScheduler->minimumOccupiedBin() <
           this->individualScheduler->options().initial_bin)
        step_auto_tune.coarse_cycle_had_sub_anchor = true;

    this->individualScheduler->commitEvent(context, this->tess,
                                           this->cells, timeStepLimits,
                                           signalWakeDeadlines,
                                           changeWakeRatios);
    this->individualScheduler->alignSignalWakeEndTicks(context,
                                                       signalWakeDeadlines);
    StampIndividualCellTimeSteps(this->individualScheduler.get(), this->cells);
    individual_commit_seconds += seconds_since(commit_start);

    bool const natural_coarse_sync =
        (global_active_cells == global_total_cells) &&
        !force_all_active_once &&
        !force_all_active_latched &&
        !this->individualScheduler->options().force_synchronized;
    std::array<std::uint64_t, 10> sync_spread_counts{};
    if(natural_coarse_sync && step_auto_tune.spread_enabled &&
       std::isfinite(context.anchor_time_step) && context.anchor_time_step > 0.0)
    {
        IndividualTimeStepOptions const& tuner_opts = this->individualScheduler->options();
        int const cur_k = this->individualScheduler->effectiveMaximumBinSpread();
        unsigned const cap_bin = cur_k >= 0
            ? std::min<unsigned>(tuner_opts.maximum_bin,
                static_cast<unsigned>(tuner_opts.initial_bin) + static_cast<unsigned>(cur_k))
            : static_cast<unsigned>(tuner_opts.maximum_bin);
        std::vector<CellTimeState> const& post_commit_states =
            this->individualScheduler->states();
        std::size_t const n_lim = std::min(timeStepLimits.size(), post_commit_states.size());
        for(std::size_t i = 0; i < n_lim; ++i)
        {
            if(static_cast<unsigned>(post_commit_states[i].time_bin) == cap_bin)
                ++sync_spread_counts[9];
            double const lim = timeStepLimits[i];
            if(!std::isfinite(lim) || !(lim > 0.0))
                continue;
            ++sync_spread_counts[static_cast<std::size_t>(
                BinSpreadRatioBucket(lim, context.anchor_time_step))];
            ++sync_spread_counts[7];
            if(static_cast<unsigned>(post_commit_states[i].time_bin) == cap_bin &&
               static_cast<unsigned>(this->individualScheduler->binForTimeStep(lim)) > cap_bin)
                ++sync_spread_counts[8];
        }
    }
    if(full_source_sweep.performed)
    {
        this->individualScheduler->recordFullSourceSweep(
            context.event_tick);
        if(this->rank == 0)
        {
            double const minimum_dt = std::ldexp(
                context.time_quantum,
                static_cast<int>(
                    full_source_sweep.minimum_occupied_bin));
            std::ostringstream message;
            message << std::setprecision(17)
                    << "RICH_FULL_SOURCE_SWEEP"
                    << " event_tick=" << context.event_tick
                    << " time=" << context.event_time
                    << " min_bin="
                    << static_cast<unsigned>(
                        full_source_sweep.minimum_occupied_bin)
                    << " min_dt=" << minimum_dt
                    << " interval_min_steps="
                    << this->individualScheduler->options().
                        full_source_sweep_interval_minimum_steps
                    << " elapsed_min_steps="
                    << full_source_sweep.elapsed_minimum_steps
                    << " sources="
                    << full_source_sweep.global_source_count
                    << " passive_targets="
                    << full_source_sweep.global_target_count
                    << " mpi_rounds="
                    << full_source_sweep.mpi_exchange_rounds
                    << " mpi_source_records="
                    << full_source_sweep.mpi_source_records
                    << " mpi_peak_payload_bytes="
                    << full_source_sweep.
                        maximum_exchange_buffer_bytes
                    << " seconds_max="
                    << full_source_sweep.seconds_max;
            std::cout << message.str() << std::endl;
        }
    }
    this->individualSynchronizedEventRequested = false;
    this->tracker.time = context.event_time;
    bool individual_amr_applied = false;
    std::uint64_t const local_amr_cells_before =
        static_cast<std::uint64_t>(this->cells.size());
    std::uint64_t local_amr_added_cells = 0;
    std::uint64_t local_amr_removed_cells = 0;
    // Adjacency records captured by the AMR pass (installed after the AMR hooks below).
    std::vector<IndividualAMRChangeSet::AdjacencyEntry> amr_adjacency;
    if(this->individualAMR)
    {
        const auto amr_start = std::chrono::high_resolution_clock::now();
        // Leave context.generator_points empty here: AMR3D builds committed
        // generators lazily via CommittedGeneratorPoints() only when a pass runs.
        IndividualAMRChangeSet changes = this->individualAMR(context);
        std::vector<Vector3D>().swap(context.generator_points);
        amr_adjacency.swap(changes.adjacency);
        local_mesh_build_timing.seconds += changes.mesh_build_timing.seconds;
        local_mesh_build_timing.builds += changes.mesh_build_timing.builds;
        local_mesh_build_timing.full_builds +=
            changes.mesh_build_timing.full_builds;
        local_amr_added_cells = static_cast<std::uint64_t>(
            changes.child_parent_ids.size());
        local_amr_removed_cells = static_cast<std::uint64_t>(
            changes.removed_cell_ids.size());
        // "AMR happened" is collective: a rank with no local changes still
        // remaps when another rank changed (remote merges, closure), and the
        // rebalance below enters collectives.  When no rank changed anything,
        // cell IDs and order are unchanged, so the remap (maps and a copy of
        // every scheduler state, ~0.16 s per late TDE event) reduces to its
        // final neighbour-bin closure.
        int any_individual_amr_applied = changes.empty() ? 0 : 1;
        int any_individual_amr_mesh_built =
            (changes.mesh_build_timing.builds > 0 || changes.mesh_build_timing.full_builds > 0) ? 1 : 0;
#ifdef RICH_MPI
        int AmrFlags[2] = {any_individual_amr_applied, any_individual_amr_mesh_built};
        MPI_Allreduce(MPI_IN_PLACE, AmrFlags, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        any_individual_amr_applied = AmrFlags[0];
        any_individual_amr_mesh_built = AmrFlags[1];
#endif
        individual_amr_applied = any_individual_amr_applied != 0;
        if(individual_amr_applied)
            this->individualScheduler->applyAMRChangeSet(this->cells, changes,
                                                          &this->tess);
        else
        {
            if(any_individual_amr_mesh_built != 0)
                this->individualScheduler->invalidateCachedClosureMesh();
            this->individualScheduler->enforceNeighborBinClosure(this->tess,
                                                                 this->cells);
        }
        const double elapsed = std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - amr_start).count();
        this->lastPhysicsTimes["individual-amr"] = elapsed;
        this->lastLocalPhysicsTimes["individual-amr"] = elapsed;
        if(detailed_runtime_log && this->rank == 0)
            std::cout << "Individual AMR time: " << elapsed << std::endl;
    }

    // One-shot deferred AMR requested via RequestIndividualAMR (runs once at a
    // synchronized event without overwriting permanent SetIndividualAMR).
    {
        int has_one_shot_amr = step_auto_tune.pending_one_shot_amr ? 1 : 0;
#ifdef RICH_MPI
        int one_shot_agree[2] = {has_one_shot_amr, -has_one_shot_amr};
        MPI_Allreduce(MPI_IN_PLACE, one_shot_agree, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if(one_shot_agree[0] != -one_shot_agree[1])
            throw std::logic_error(
                "One-shot individual AMR request differs across MPI ranks");
        has_one_shot_amr = one_shot_agree[0];
#endif
        if(has_one_shot_amr != 0)
        {
            IndividualAMRCallback one_shot_callback =
                std::move(step_auto_tune.pending_one_shot_amr);
            step_auto_tune.pending_one_shot_amr = nullptr;
            if(individual_amr_applied)
            {
                // Ensure cached accelerations, generator positions, and every
                // per-cell context array reflect the permanent AMR pass before
                // running the one-shot pass.
                this->refreshCurrentAccelerationCaches();
                for(const std::shared_ptr<PhysicsStep>& physicsStep : this->physics)
                    physicsStep->afterIndividualAMR();
                PopulateSynchronizedContextArrays(
                    context, *this->individualScheduler, this->cells.size());
            }
            const auto amr_start = std::chrono::high_resolution_clock::now();
            IndividualAMRChangeSet one_shot_changes = one_shot_callback(context);
            std::vector<Vector3D>().swap(context.generator_points);
            local_mesh_build_timing.seconds += one_shot_changes.mesh_build_timing.seconds;
            local_mesh_build_timing.builds += one_shot_changes.mesh_build_timing.builds;
            local_mesh_build_timing.full_builds +=
                one_shot_changes.mesh_build_timing.full_builds;
            local_amr_added_cells += static_cast<std::uint64_t>(
                one_shot_changes.child_parent_ids.size());
            local_amr_removed_cells += static_cast<std::uint64_t>(
                one_shot_changes.removed_cell_ids.size());
            int any_one_shot_applied = one_shot_changes.empty() ? 0 : 1;
            int any_one_shot_mesh_built =
                (one_shot_changes.mesh_build_timing.builds > 0 ||
                 one_shot_changes.mesh_build_timing.full_builds > 0) ? 1 : 0;
#ifdef RICH_MPI
            int OneShotFlags[2] = {any_one_shot_applied, any_one_shot_mesh_built};
            MPI_Allreduce(MPI_IN_PLACE, OneShotFlags, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
            any_one_shot_applied = OneShotFlags[0];
            any_one_shot_mesh_built = OneShotFlags[1];
#endif
            if(any_one_shot_applied != 0)
            {
                amr_adjacency.swap(one_shot_changes.adjacency);
                individual_amr_applied = true;
                this->individualScheduler->applyAMRChangeSet(
                    this->cells, one_shot_changes, &this->tess);
            }
            else
            {
                if(any_one_shot_mesh_built != 0)
                    this->individualScheduler->invalidateCachedClosureMesh();
                this->individualScheduler->enforceNeighborBinClosure(
                    this->tess, this->cells);
            }
            const double elapsed = std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() - amr_start).count();
            this->lastPhysicsTimes["individual-amr"] += elapsed;
            this->lastLocalPhysicsTimes["individual-amr"] += elapsed;
        }
    }

    if(individual_amr_applied)
    {
        // A cached acceleration is the acceleration at the start of its
        // cell's current interval.  For a cell in mid-interval that is a past
        // state, which this AMR pass cannot change.  For a cell whose interval
        // opens now (active in this event, and every AMR child) it is the
        // current state, which AMR just reshaped: children, parents, merge
        // recipients and refinement donors on any rank, the latter not named
        // by the change set.  Refresh those caches on the rebuilt mesh (one
        // solve; it also absorbs this event's sink removal), else drop them.
        auto const cache_refresh_start =
            std::chrono::high_resolution_clock::now();
        this->refreshCurrentAccelerationCaches();
        double cache_refresh_seconds = std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() -
            cache_refresh_start).count();
        this->lastLocalPhysicsTimes["individual-amr-cache-refresh"] =
            cache_refresh_seconds;
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &cache_refresh_seconds, 1, MPI_DOUBLE,
                      MPI_MAX, MPI_COMM_WORLD);
#endif
        this->lastPhysicsTimes["individual-amr-cache-refresh"] =
            cache_refresh_seconds;
        auto const topology_release_start =
            std::chrono::high_resolution_clock::now();
        for(const std::shared_ptr<PhysicsStep>& physicsStep : this->physics)
            physicsStep->afterIndividualAMR();
        // Local, no communication.
        if(!amr_adjacency.empty())
            for(const std::shared_ptr<PhysicsStep>& physicsStep : this->physics)
                physicsStep->installIndividualAMRAdjacency(amr_adjacency);
        std::vector<IndividualAMRChangeSet::AdjacencyEntry>().swap(amr_adjacency);
        double const local_topology_release_seconds =
            std::chrono::duration<double>(
                std::chrono::high_resolution_clock::now() -
                topology_release_start).count();
        double maximum_topology_release_seconds =
            local_topology_release_seconds;
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &maximum_topology_release_seconds, 1,
                      MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
        this->lastLocalPhysicsTimes["individual-topology-release"] +=
            local_topology_release_seconds;
        this->lastPhysicsTimes["individual-topology-release"] =
            maximum_topology_release_seconds;
    }

#ifdef RICH_MPI
    bool const forced_balance = this->forceRebalanceSteps > 0 &&
        this->tracker.getCycle() < this->forceRebalanceSteps &&
        this->lastRebalanceCycle != this->tracker.getCycle();
    // With active-Hilbert balance on, request_balance and automatic_balance are
    // false whatever these four reductions give, and only the trace line below
    // reads them otherwise.  Both flags are agreed on every rank.
    bool const SkipBalanceReductions = active_hilbert_balance && !balance_options.trace;
    unsigned long long local_owned_cells =
        static_cast<unsigned long long>(this->cells.size());
    unsigned long long total_owned_cells = local_owned_cells;
    unsigned long long maximum_owned_cells = local_owned_cells;
    if(!SkipBalanceReductions)
    {
        MPI_Allreduce(MPI_IN_PLACE, &total_owned_cells, 1,
                      MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &maximum_owned_cells, 1,
                      MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    }
    double const mean_owned_cells = static_cast<double>(total_owned_cells) /
        static_cast<double>(this->size);
    double const owned_cell_skew = mean_owned_cells > 0 ?
        static_cast<double>(maximum_owned_cells) / mean_owned_cells : 1.0;

    double local_event_seconds = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - stepWallStart).count();
    double maximum_event_seconds = local_event_seconds;
    double total_event_seconds = local_event_seconds;
    if(!SkipBalanceReductions)
    {
        MPI_Allreduce(MPI_IN_PLACE, &maximum_event_seconds, 1, MPI_DOUBLE,
                      MPI_MAX, MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, &total_event_seconds, 1, MPI_DOUBLE,
                      MPI_SUM, MPI_COMM_WORLD);
    }
    double const mean_event_seconds = total_event_seconds /
        static_cast<double>(this->size);
    double const predicted_horizon_savings =
        static_cast<double>(balance_options.cooldown_events) *
        std::max(0.0, maximum_event_seconds - mean_event_seconds);
    bool const amortized = this->lastIndividualRebalanceSeconds <= 0 ||
        predicted_horizon_savings > balance_options.amortization_factor *
            this->lastIndividualRebalanceSeconds;
    bool const cooldown_complete =
        this->lastIndividualBalanceCheckCycle ==
            std::numeric_limits<size_t>::max() ||
        (this->tracker.getCycle() >= this->lastIndividualBalanceCheckCycle &&
         this->tracker.getCycle() - this->lastIndividualBalanceCheckCycle >=
             balance_options.cooldown_events);
    bool const immediate_after_amr = individual_amr_applied &&
        owned_cell_skew > balance_options.immediate_amr_threshold;
    bool const automatic_balance = !active_hilbert_balance &&
        balance_options.enabled &&
        owned_cell_skew > balance_options.threshold &&
        (immediate_after_amr || (cooldown_complete && amortized));
    bool const request_balance = !active_hilbert_balance &&
        (forced_balance || automatic_balance);

    if(balance_options.trace && this->rank == 0)
        std::clog << std::setprecision(17)
                  << "INDIVIDUAL_LOAD_BALANCE_DECISION"
                  << " cycle=" << this->tracker.getCycle()
                  << " enabled=" << (balance_options.enabled ? 1 : 0)
                  << " active_hilbert_cache="
                  << (active_hilbert_balance ? 1 : 0)
                  << " forced=" << (forced_balance ? 1 : 0)
                  << " amr=" << (individual_amr_applied ? 1 : 0)
                  << " owned_max_mean=" << owned_cell_skew
                  << " threshold=" << balance_options.threshold
                  << " cooldown_complete=" << (cooldown_complete ? 1 : 0)
                  << " predicted_savings_seconds="
                  << predicted_horizon_savings
                  << " previous_migration_seconds="
                  << this->lastIndividualRebalanceSeconds
                  << " requested=" << (request_balance ? 1 : 0)
                  << " ownership_epoch=" << this->individualOwnershipEpoch
                  << std::endl;

    if(request_balance)
    {
        std::shared_ptr<PhysicsStep> const balance_step =
            this->findIndividualBalanceStep();
        if(!balance_step)
            throw std::logic_error(
                "Individual load balancing has no supporting physics step");
        auto const balance_start = std::chrono::high_resolution_clock::now();
        IndividualRebalanceResult const result =
            this->rebalanceCommittedIndividualState(
                balance_step, forced_balance, balance_options.threshold);
        double const balance_local_seconds = std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - balance_start).count();
        this->lastPhysicsTimes["individual-load-balance"] =
            result.maximumSeconds;
        this->lastLocalPhysicsTimes["individual-load-balance"] =
            balance_local_seconds;
        if(detailed_runtime_log && this->rank == 0)
            std::cout << "Individual load balance time: "
                      << result.maximumSeconds
                      << " s, applied=" << (result.applied ? 1 : 0)
                      << ", weight max/mean=" << result.weightSkew
                      << ", migrated cells=" << result.migratedCells
                      << ", ownership epoch="
                      << this->individualOwnershipEpoch << std::endl;
    }

#endif
    // Every endpoint of this event is set (commit, AMR, load balance), so the
    // conserved-change wakes can join the next scheduled event.
    std::uint64_t change_wake_next_tick = 0;
    {
        auto const finalize_start = std::chrono::high_resolution_clock::now();
        IndividualTimeStepScheduler::ChangeWakeFinalization const wakes =
            this->individualScheduler->finalizeChangeWakes(false);
        change_wake_next_tick = wakes.next_tick_after;
        individual_commit_seconds += seconds_since(finalize_start);
    }
    StampIndividualCellTimeSteps(this->individualScheduler.get(), this->cells);
    std::uint64_t next_tick = this->individualScheduler->nextEventTick();
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &next_tick, 1, MPI_UINT64_T,
                  MPI_MIN, MPI_COMM_WORLD);
#endif
    if(next_tick != change_wake_next_tick)
        throw std::logic_error("Conserved-change wakes changed the next individual event");
    const double next_dt = next_tick == std::numeric_limits<std::uint64_t>::max()
        ? std::numeric_limits<double>::infinity()
        : this->individualScheduler->timeQuantum() *
          static_cast<double>(next_tick - this->individualScheduler->currentTick());
    this->tsc->SetTimeStep(next_dt);
    double const local_step_seconds = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - stepWallStart).count();
    this->wallclockTime += local_step_seconds;
    // Per-rank residual: step wall minus every exclusive section above and
    // every top-level physics/scheduler phase (sub-phase counters such as
    // radiation-driver are nested inside their phase and not subtracted).
    double local_other_seconds = local_step_seconds -
        (individual_sync_seconds + individual_prepare_seconds +
         individual_closure_seconds + individual_suggest_seconds +
         individual_wake_seconds + individual_sweep_seconds +
         individual_commit_seconds);
    for(const std::shared_ptr<PhysicsStep> &physicsStep : this->physics)
        local_other_seconds -= LocalRuntimePhase(
            this->lastLocalPhysicsTimes, physicsStep->getName());
    for(char const* const phase : {"individual-post-physics",
                                    "individual-amr",
                                    "individual-amr-cache-refresh",
                                    "individual-topology-release",
                                    "individual-active-hilbert-balance",
                                    "individual-pre-first-event-load-balance",
                                    "individual-load-balance"})
        local_other_seconds -= LocalRuntimePhase(
            this->lastLocalPhysicsTimes, phase);
    this->lastLocalPhysicsTimes["individual-sync"] = individual_sync_seconds;
    this->lastLocalPhysicsTimes["individual-prepare"] = individual_prepare_seconds;
    this->lastLocalPhysicsTimes["individual-closure"] = individual_closure_seconds;
    this->lastLocalPhysicsTimes["individual-wake"] = individual_wake_seconds;
    this->lastLocalPhysicsTimes["individual-sweep"] = individual_sweep_seconds;
    this->lastLocalPhysicsTimes["individual-commit"] = individual_commit_seconds;
    this->lastLocalPhysicsTimes["individual-other"] = local_other_seconds;

    // The segmented-ownership ledger compares whole events, less the parts a
    // partition does not shape: the AMR pass and the balance decision (whose
    // planning and migration are charged separately).
#ifdef RICH_MPI
    this->lastIndividualEventLedgerLocalSeconds = std::max(0.0, local_step_seconds -
        LocalRuntimePhase(this->lastLocalPhysicsTimes, "individual-amr") -
        LocalRuntimePhase(this->lastLocalPhysicsTimes,
            "individual-active-hilbert-balance"));
    if(balance_options.trace || detailed_runtime_log)
    {
        // All RICH_STEP_DETAIL lines gathered in one MPI_Gather.
        std::vector<std::string> Names;
        std::vector<double> Values;
        std::vector<char const*> Units;
        auto AddEntry = [&](std::string const& Name, double const Value, char const* const Unit)
        {
            Names.push_back(Name);
            Values.push_back(Value);
            Units.push_back(Unit);
        };
        for(auto const& phase : this->lastLocalPhysicsTimes)
            AddEntry(phase.first, phase.second, "seconds");
        AddEntry("event-wall", local_step_seconds, "seconds");
        AddEntry("individual-wake-signal-sources", static_cast<double>(full_source_sweep.local_signal_sources),
                 "count");
        AddEntry("individual-wake-outgoing-records", static_cast<double>(full_source_sweep.local_outgoing_records),
                 "count");
        AddEntry("individual-wake-incoming-records", static_cast<double>(full_source_sweep.local_incoming_records),
                 "count");
        AddEntry("individual-wake-saturated-sources", static_cast<double>(full_source_sweep.local_saturated_sources),
                 "count");
        AddEntry("current-rss", currentResidentSetKiB(), "KiB");
        AddEntry("peak-rss", peakResidentSetKiB(), "KiB");
        std::vector<double> const Fused = GatherIndividualRankValuesFused(this->rank, this->size, Names, Values);
        if(this->rank == 0)
            for(std::size_t Entry = 0; Entry < Values.size(); ++Entry)
            {
                std::vector<double> Column(static_cast<std::size_t>(this->size));
                for(int Source = 0; Source < this->size; ++Source)
                    Column[static_cast<std::size_t>(Source)] =
                        Fused[static_cast<std::size_t>(Source) * Values.size() + Entry];
                printIndividualRankDistribution(step_cycle, Names[Entry], std::move(Column), Units[Entry]);
            }
    }
#endif

    RuntimeStepOutput output;
    output.mode = "individual";
    output.cycle = step_cycle;
    output.start_time = context.previous_event_time;
    output.end_time = context.event_time;
    output.event_dt = context.time_quantum * static_cast<double>(
        context.event_tick - context.previous_event_tick);
    output.next_event_dt = next_dt;
    output.active_cells = global_active_cells;
    output.total_cells = global_total_cells;
    output.active_bins = active_bins;
#ifdef RICH_MPI
    local_mesh_build_timing.seconds +=
        this->individualMeshBuildTiming.seconds;
    local_mesh_build_timing.builds +=
        this->individualMeshBuildTiming.builds;
    local_mesh_build_timing.full_builds +=
        this->individualMeshBuildTiming.full_builds;
#endif
    {
        // All rank maxima (and the applied-dt minimum as the negated maximum,
        // exact) in one reduction per type.
        std::array<double, 19> Maxima{{-local_applied_dt_min, local_applied_dt_max,
            local_mesh_build_timing.seconds,
            LocalRuntimePhase(this->lastLocalPhysicsTimes, "hydro"),
            LocalRuntimePhase(this->lastLocalPhysicsTimes, "gravity"),
            LocalRuntimePhase(this->lastLocalPhysicsTimes, "radiation"),
            LocalRuntimePhase(this->lastLocalPhysicsTimes, "amr") +
                LocalRuntimePhase(this->lastLocalPhysicsTimes, "topology-release"),
            local_source_timing.totalSeconds(), local_source_timing.first_seconds,
            local_source_timing.second_seconds, local_step_seconds, individual_sync_seconds,
            individual_prepare_seconds, individual_closure_seconds, individual_suggest_seconds,
            individual_wake_seconds, individual_sweep_seconds, individual_commit_seconds,
            local_other_seconds}};
        std::array<std::uint64_t, 4> CountMaxima{{static_cast<std::uint64_t>(local_source_timing.calls),
            static_cast<std::uint64_t>(local_mesh_build_timing.builds),
            static_cast<std::uint64_t>(local_mesh_build_timing.full_builds),
            local_partial_mesh_fallback}};
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, Maxima.data(), static_cast<int>(Maxima.size()), MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, CountMaxima.data(), static_cast<int>(CountMaxima.size()), MPI_UINT64_T,
                      MPI_MAX, MPI_COMM_WORLD);
#endif
        Maxima[0] = -Maxima[0];
        std::array<double*, 19> const Fields{{&output.applied_dt_min, &output.applied_dt_max,
            &output.mesh_seconds, &output.hydro_seconds, &output.gravity_seconds, &output.radiation_seconds,
            &output.amr_seconds, &output.source_seconds, &output.source_first_seconds,
            &output.source_second_seconds, &output.step_seconds, &output.sync_seconds, &output.prepare_seconds,
            &output.closure_seconds, &output.suggest_seconds, &output.wake_seconds, &output.sweep_seconds,
            &output.commit_seconds, &output.other_seconds}};
        std::array<std::uint64_t*, 3> const CountFields{{&output.source_calls, &output.mesh_builds,
            &output.full_builds}};
        for(std::size_t Index = 0; Index < Fields.size(); ++Index)
            *Fields[Index] = Maxima[Index];
        for(std::size_t Index = 0; Index < CountFields.size(); ++Index)
            *CountFields[Index] = CountMaxima[Index];

        // Tuner 1 per-event accumulation (all quantities are MPI-agreed; 0 extra collectives).
        if(step_auto_tune.spread_enabled)
        {
            ++step_auto_tune.coarse_window_events;
            step_auto_tune.coarse_window_sim_dt += output.event_dt;
            step_auto_tune.coarse_window_wall_s += output.step_seconds;
            step_auto_tune.window_total_active_cell_events += global_active_cells;
            std::uint64_t ev_overruns = 0;
            double ev_worst_overrun = 0.0;
            this->individualScheduler->lastCommitBinOverrunStats(
                ev_overruns, ev_worst_overrun);
            step_auto_tune.window_overrun_cells += ev_overruns;
            step_auto_tune.window_worst_overrun_ratio = std::max(
                step_auto_tune.window_worst_overrun_ratio, ev_worst_overrun);
            if(CountMaxima[3] != 0)
                ++step_auto_tune.window_partial_fallbacks;
        }
    }

    // Online auto-tuners run ONLY at natural synchronized coarse-cycle boundaries
    // (100% MPI-agreed across every rank).
    if(natural_coarse_sync)
    {
        // Tuner 4: Adaptive bin_anchor_margin (default 0.85, floor 0.70, cap 0.90).
        // Only runs when anchor_dt is margin-derived (not pinned via explicit time_quantum
        // or custom initial_bin).
        if(!step_auto_tune.margin_user_overridden &&
           !(this->individualScheduler->options().time_quantum > 0.0) &&
           this->individualScheduler->options().initial_bin == 30)
        {
            if(step_auto_tune.coarse_cycle_had_sub_anchor)
            {
                ++step_auto_tune.consecutive_sub_anchor_cycles;
                step_auto_tune.consecutive_clean_anchor_cycles = 0;
                if(step_auto_tune.consecutive_sub_anchor_cycles >= 2)
                {
                    double const old_margin = step_auto_tune.tuned_anchor_margin;
                    double const new_margin = std::max(
                        0.70, std::round((old_margin - 0.05) * 100.0) / 100.0);
                    step_auto_tune.consecutive_sub_anchor_cycles = 0;
                    if(new_margin < old_margin - 1e-12)
                    {
                        step_auto_tune.tuned_anchor_margin = new_margin;
                        this->adaptiveMode.individualOptions.bin_anchor_margin = new_margin;
                        if(this->rank == 0)
                            std::cout << "RICH_ITS_AUTOTUNE param=bin_anchor_margin"
                                      << " action=decrease old_margin=" << old_margin
                                      << " new_margin=" << new_margin
                                      << " cycle=" << step_cycle
                                      << " time=" << std::setprecision(12)
                                      << context.event_time
                                      << std::setprecision(6) << std::endl;
                    }
                }
            }
            else
            {
                step_auto_tune.consecutive_sub_anchor_cycles = 0;
                ++step_auto_tune.consecutive_clean_anchor_cycles;
                if(step_auto_tune.consecutive_clean_anchor_cycles >= 4 &&
                   step_auto_tune.tuned_anchor_margin < 0.85 - 1e-12)
                {
                    double const old_margin = step_auto_tune.tuned_anchor_margin;
                    double const new_margin = std::min(
                        0.90, std::min(0.85, std::round((old_margin + 0.05) * 100.0) / 100.0));
                    step_auto_tune.consecutive_clean_anchor_cycles = 0;
                    if(new_margin > old_margin + 1e-12)
                    {
                        step_auto_tune.tuned_anchor_margin = new_margin;
                        this->adaptiveMode.individualOptions.bin_anchor_margin = new_margin;
                        if(this->rank == 0)
                            std::cout << "RICH_ITS_AUTOTUNE param=bin_anchor_margin"
                                      << " action=increase old_margin=" << old_margin
                                      << " new_margin=" << new_margin
                                      << " cycle=" << step_cycle
                                      << " time=" << std::setprecision(12)
                                      << context.event_time
                                      << std::setprecision(6) << std::endl;
                    }
                }
            }
        }
        step_auto_tune.coarse_cycle_had_sub_anchor = false;

        // Tuner 1: Adaptive Bin Spread K in [2, 5].
        if(step_auto_tune.spread_enabled)
        {
#ifdef RICH_MPI
            MPI_Allreduce(MPI_IN_PLACE, sync_spread_counts.data(),
                          static_cast<int>(sync_spread_counts.size()),
                          MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
            std::uint64_t const total_finite = sync_spread_counts[7];
            std::uint64_t const capped_wanting = sync_spread_counts[8];
            std::uint64_t const occupied_at_cap = sync_spread_counts[9];
            if(total_finite > 0)
            {
                std::array<std::uint64_t, 7> hist7{};
                for(std::size_t b = 0; b < 7; ++b)
                    hist7[b] = sync_spread_counts[b];
                step_auto_tune.spread_k_cfl = ComputeKCflFromHistogram(hist7, total_finite);
            }

            std::uint64_t const cur_rad_defects =
                this->individualScheduler->radiationDefectAccounting().defect_rejections;
            std::uint64_t const cur_rad_repairs =
                this->individualScheduler->radiationRepairAccounting().repaired_cells;
            bool const rad_trigger =
                (cur_rad_defects > step_auto_tune.last_rad_defect_rejections) ||
                (cur_rad_repairs > step_auto_tune.last_rad_repaired_cells);
            step_auto_tune.last_rad_defect_rejections = cur_rad_defects;
            step_auto_tune.last_rad_repaired_cells = cur_rad_repairs;
            bool const overrun_trigger =
                (step_auto_tune.window_worst_overrun_ratio > 8.0) ||
                (step_auto_tune.window_total_active_cell_events > 0 &&
                 step_auto_tune.window_overrun_cells * 100 >
                     step_auto_tune.window_total_active_cell_events);
            bool const fallback_trigger = step_auto_tune.window_partial_fallbacks > 0;
            bool const safety_trigger = rad_trigger || overrun_trigger || fallback_trigger;

            double const raw_tau = step_auto_tune.coarse_window_wall_s > 0.0
                ? (step_auto_tune.coarse_window_sim_dt / step_auto_tune.coarse_window_wall_s)
                : 0.0;
            double const window_tau =
                (std::isfinite(raw_tau) && raw_tau > 0.0) ? raw_tau : 0.0;
            int const tuner_old_k = step_auto_tune.spread_k;
            int tuner_new_k = tuner_old_k;
            IndividualTimeStepOptions const& tuner_opts = this->individualScheduler->options();
            int const max_span = std::max<int>(0,
                static_cast<int>(tuner_opts.maximum_bin) -
                static_cast<int>(tuner_opts.initial_bin));
            int const k_upper = std::min(5, std::min(step_auto_tune.spread_k_cfl,
                std::max(2, max_span)));

            if(!step_auto_tune.spread_k_initialized_from_limits && total_finite > 0)
            {
                step_auto_tune.spread_k_initialized_from_limits = true;
                if(!safety_trigger)
                {
                    tuner_new_k = std::min(4, k_upper);
                    step_auto_tune.spread_k = tuner_new_k;
                    if(tuner_new_k != tuner_old_k && this->rank == 0)
                        std::cout << "RICH_ITS_AUTOTUNE param=max_bin_spread action=init"
                                  << " k=" << tuner_new_k
                                  << " k_cfl=" << step_auto_tune.spread_k_cfl
                                  << " cycle=" << step_cycle
                                  << " time=" << std::setprecision(12) << context.event_time
                                  << std::setprecision(6) << std::endl;
                }
            }
            else if(step_auto_tune.spread_probing)
            {
                if(safety_trigger)
                {
                    step_auto_tune.spread_probing = false;
                    step_auto_tune.spread_probe_active_cycle = false;
                    step_auto_tune.spread_probe_wait_cycles = 0;
                    tuner_new_k = std::max(2, step_auto_tune.spread_probe_base_k);
                    step_auto_tune.spread_k = tuner_new_k;
                    step_auto_tune.spread_cooldown_cycles =
                        std::max<std::uint64_t>(2, step_auto_tune.spread_backoff_cycles);
                    step_auto_tune.spread_backoff_cycles =
                        std::min<std::uint64_t>(16, step_auto_tune.spread_backoff_cycles * 2);
                    if(this->rank == 0)
                        std::cout << "RICH_ITS_AUTOTUNE param=max_bin_spread"
                                  << " action=probe_revert_safety old_k=" << tuner_old_k
                                  << " new_k=" << tuner_new_k
                                  << " tau=" << window_tau
                                  << " base_tau=" << step_auto_tune.spread_probe_base_tau
                                  << " rad=" << (rad_trigger ? 1 : 0)
                                  << " overrun_ratio=" << step_auto_tune.window_worst_overrun_ratio
                                  << " fallbacks=" << step_auto_tune.window_partial_fallbacks
                                  << " cooldown=" << step_auto_tune.spread_cooldown_cycles
                                  << " cycle=" << step_cycle << std::endl;
                }
                else if(!step_auto_tune.spread_probe_active_cycle)
                {
                    // Wait until cells have actually promoted into bin (initial_bin + K_probe)
                    // on an aligned coarse boundary before measuring tau(K_probe).
                    if(occupied_at_cap > 0)
                    {
                        step_auto_tune.spread_probe_active_cycle = true;
                        step_auto_tune.spread_probe_wait_cycles = 0;
                        if(window_tau > 0.0)
                            step_auto_tune.spread_probe_base_tau = window_tau;
                    }
                    else if(++step_auto_tune.spread_probe_wait_cycles >= 3)
                    {
                        step_auto_tune.spread_probing = false;
                        step_auto_tune.spread_probe_wait_cycles = 0;
                        tuner_new_k = step_auto_tune.spread_probe_base_k;
                        step_auto_tune.spread_k = tuner_new_k;
                        step_auto_tune.spread_cooldown_cycles = 1;
                        if(this->rank == 0)
                            std::cout << "RICH_ITS_AUTOTUNE param=max_bin_spread"
                                      << " action=probe_cancel_unpopulated old_k=" << tuner_old_k
                                      << " new_k=" << tuner_new_k
                                      << " cycle=" << step_cycle << std::endl;
                    }
                }
                else
                {
                    step_auto_tune.spread_probing = false;
                    step_auto_tune.spread_probe_active_cycle = false;
                    step_auto_tune.spread_probe_wait_cycles = 0;
                    if(std::isfinite(step_auto_tune.spread_probe_base_tau) &&
                       step_auto_tune.spread_probe_base_tau > 0.0 &&
                       std::isfinite(window_tau) &&
                       window_tau >= 1.03 * step_auto_tune.spread_probe_base_tau)
                    {
                        step_auto_tune.spread_backoff_cycles = 1;
                        step_auto_tune.spread_cooldown_cycles = 0;
                        if(this->rank == 0)
                            std::cout << "RICH_ITS_AUTOTUNE param=max_bin_spread"
                                      << " action=probe_keep k=" << tuner_old_k
                                      << " tau=" << window_tau
                                      << " base_tau=" << step_auto_tune.spread_probe_base_tau
                                      << " gain=" << (window_tau / step_auto_tune.spread_probe_base_tau)
                                      << " cycle=" << step_cycle << std::endl;
                    }
                    else
                    {
                        tuner_new_k = step_auto_tune.spread_probe_base_k;
                        step_auto_tune.spread_k = tuner_new_k;
                        step_auto_tune.spread_cooldown_cycles = step_auto_tune.spread_backoff_cycles;
                        step_auto_tune.spread_backoff_cycles =
                            std::min<std::uint64_t>(16, step_auto_tune.spread_backoff_cycles * 2);
                        if(this->rank == 0)
                            std::cout << "RICH_ITS_AUTOTUNE param=max_bin_spread"
                                      << " action=probe_revert_slow old_k=" << tuner_old_k
                                      << " new_k=" << tuner_new_k
                                      << " tau=" << window_tau
                                      << " base_tau=" << step_auto_tune.spread_probe_base_tau
                                      << " cooldown=" << step_auto_tune.spread_cooldown_cycles
                                      << " cycle=" << step_cycle << std::endl;
                    }
                }
            }
            else if(safety_trigger)
            {
                tuner_new_k = std::max(2, tuner_old_k - 1);
                step_auto_tune.spread_k = tuner_new_k;
                step_auto_tune.spread_cooldown_cycles =
                    std::max<std::uint64_t>(step_auto_tune.spread_cooldown_cycles, 2);
                if(tuner_new_k != tuner_old_k && this->rank == 0)
                    std::cout << "RICH_ITS_AUTOTUNE param=max_bin_spread"
                              << " action=safety_downshift old_k=" << tuner_old_k
                              << " new_k=" << tuner_new_k
                              << " rad=" << (rad_trigger ? 1 : 0)
                              << " overrun_ratio=" << step_auto_tune.window_worst_overrun_ratio
                              << " fallbacks=" << step_auto_tune.window_partial_fallbacks
                              << " cooldown=" << step_auto_tune.spread_cooldown_cycles
                              << " cycle=" << step_cycle << std::endl;
            }
            else if(step_auto_tune.spread_cooldown_cycles > 0)
            {
                --step_auto_tune.spread_cooldown_cycles;
            }
            else if(tuner_old_k < k_upper && window_tau > 0.0 &&
                    total_finite > 0 && capped_wanting * 100 >= total_finite * 15)
            {
                tuner_new_k = tuner_old_k + 1;
                step_auto_tune.spread_probing = true;
                step_auto_tune.spread_probe_active_cycle = false;
                step_auto_tune.spread_probe_wait_cycles = 0;
                step_auto_tune.spread_probe_base_k = tuner_old_k;
                step_auto_tune.spread_probe_base_tau = window_tau;
                step_auto_tune.spread_k = tuner_new_k;
                if(this->rank == 0)
                    std::cout << "RICH_ITS_AUTOTUNE param=max_bin_spread"
                              << " action=probe_start old_k=" << tuner_old_k
                              << " new_k=" << tuner_new_k
                              << " base_tau=" << window_tau
                              << " k_cfl=" << step_auto_tune.spread_k_cfl
                              << " capped_frac="
                              << (static_cast<double>(capped_wanting) /
                                  static_cast<double>(total_finite))
                              << " cycle=" << step_cycle << std::endl;
            }

            if(tuner_new_k != tuner_old_k)
            {
                this->individualScheduler->setRuntimeMaximumBinSpread(tuner_new_k);
                if(tuner_new_k < tuner_old_k)
                {
                    this->individualScheduler->applyCurrentBinSpreadCap(true);
                    StampIndividualCellTimeSteps(this->individualScheduler.get(), this->cells);
                    std::uint64_t tuner_next_tick = this->individualScheduler->nextEventTick();
#ifdef RICH_MPI
                    MPI_Allreduce(MPI_IN_PLACE, &tuner_next_tick, 1, MPI_UINT64_T,
                                  MPI_MIN, MPI_COMM_WORLD);
#endif
                    double const tuner_next_dt =
                        tuner_next_tick == std::numeric_limits<std::uint64_t>::max()
                            ? std::numeric_limits<double>::infinity()
                            : this->individualScheduler->timeQuantum() *
                                static_cast<double>(
                                    tuner_next_tick - this->individualScheduler->currentTick());
                    this->tsc->SetTimeStep(tuner_next_dt);
                    output.next_event_dt = tuner_next_dt;
                }
            }
            step_auto_tune.resetSpreadWindow();
        }
    }
    WriteRuntimeStep(this->rank, detailed_runtime_log,
                     runtime_color_enabled, output);
    if(individual_amr_applied)
        this->ReportRuntimeAMREvent(
            "individual", step_cycle, context.event_time,
            local_amr_cells_before, local_amr_added_cells,
            local_amr_removed_cells,
            static_cast<std::uint64_t>(this->cells.size()));
    if(individualStateHashEnabled())
    {
        // Collective (CommittedGeneratorPoints and the reduction).
        std::vector<Vector3D> const generators = this->CommittedGeneratorPoints();
        std::vector<CellTimeState> const& time_states = this->individualScheduler->states();
        std::array<std::uint64_t, 2> hashes{{0, 0}}; // state, ownership
        std::uint64_t const rank_hash = MixStateHash(static_cast<std::uint64_t>(this->rank) + 1);
        for(std::size_t i = 0; i < this->cells.size(); ++i)
        {
            hashes[0] += CellStateHash(this->cells[i], i < this->extensives.size() ? &this->extensives[i] : nullptr,
                i < time_states.size() ? &time_states[i] : nullptr, i < generators.size() ? &generators[i] : nullptr);
            hashes[1] += MixStateHash(static_cast<std::uint64_t>(this->cells[i].ID) ^ rank_hash);
        }
        // Canonical conserved totals (gate 5 budgets): mass, momentum, total, internal and radiation energy,
        // and the radiation group energies.  Local sums in index order, then MPI_SUM: reproducible for a fixed
        // layout, which the replay settings keep.
        std::size_t const group_count = this->extensives.empty() ? 0 : this->extensives.front().Eg.size();
        std::vector<double> totals(7 + group_count, 0.0);
        for(Conserved3D const& extensive : this->extensives)
        {
            totals[0] += extensive.mass;
            totals[1] += extensive.momentum.x;
            totals[2] += extensive.momentum.y;
            totals[3] += extensive.momentum.z;
            totals[4] += extensive.energy;
            totals[5] += extensive.internal_energy;
            totals[6] += extensive.Erad;
            for(std::size_t g = 0; g < std::min(group_count, extensive.Eg.size()); ++g)
                totals[7 + g] += extensive.Eg[g];
        }
#ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, hashes.data(), 2, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
        {
            // Every rank must reduce the same length: agree on the group count first.
            unsigned long long groups = group_count;
            MPI_Allreduce(MPI_IN_PLACE, &groups, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
            totals.resize(7 + static_cast<std::size_t>(groups), 0.0);
            MPI_Allreduce(MPI_IN_PLACE, totals.data(), static_cast<int>(totals.size()), MPI_DOUBLE, MPI_SUM,
                          MPI_COMM_WORLD);
        }
#endif
        if(this->rank == 0)
        {
            std::streamsize const saved_precision = std::cout.precision();
            std::cout << "INDIVIDUAL_STATE_HASH cycle=" << step_cycle << " event_tick=" << context.event_tick
                      << " active=" << global_active_cells << " total=" << global_total_cells << " active_hash="
                      << std::hex << global_cell_counts[2] << " state_hash=" << hashes[0] << " ownership_hash="
                      << hashes[1] << std::dec << std::setprecision(17) << " mass=" << totals[0] << " momentum="
                      << totals[1] << "," << totals[2] << "," << totals[3] << " energy=" << totals[4]
                      << " internal_energy=" << totals[5] << " erad=" << totals[6] << " eg=";
            for(std::size_t g = 7; g < totals.size(); ++g)
                std::cout << (g > 7 ? "," : "") << totals[g];
            std::cout << std::endl;
            std::cout.precision(saved_precision);
        }
    }
    this->tracker.updateCycle();
    this->lastStepAdvance = output.event_dt;
    this->lastStepSecondsMax = output.step_seconds;
}

#ifdef RICH_MPI
void Simulation::storeLoadBalance(const std::string &name, std::shared_ptr<LoadBalancer<Vector3D>> lb)
{
    this->loads[name] = lb;
}

void Simulation::PresetLoadBalance(const std::string &name)
{
    this->currentLoad = this->tess.GetLoadBalancer();
    this->loads[name] = this->currentLoad;
    this->currentLB = name;
}

void Simulation::setCurrentLoadBalance(const std::string &name)
{
    MeshBuildTiming ignored_mesh_build_timing;
    this->setCurrentLoadBalance(name, ignored_mesh_build_timing);
}

void Simulation::setCurrentLoadBalance(
    const std::string &name, MeshBuildTiming& mesh_build_timing)
{
    if(name.empty())
    {
        return;
    }
    auto it = this->loads.find(name);
    if(it == this->loads.end())
    {
        UniversalError eo("setCurrentLoadBalance: unknown load balance");
        eo.addEntry("Name", name);
        throw eo;
    }

    size_t Ntotal = this->tess.GetPointNo();
    #ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, &Ntotal, 1, MPI_UNSIGNED_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
    #endif // RICH_MPI

    if(Ntotal == 0)
    {
        this->tess.PresetLoadBalancer(it->second);
    }
    else
    {
        const auto switchStart = std::chrono::high_resolution_clock::now();
        {
            MeshBuildTimer mesh_build_timer(mesh_build_timing);
            this->tess.SetLoadBalancer(it->second);
        }
        const auto tessDone = std::chrono::high_resolution_clock::now();
        this->buildDataTransfer();
        const auto transferDone = std::chrono::high_resolution_clock::now();
        if(RuntimeLogDetailed() && this->rank == 0)
            std::cout << "Load balance switch to " << name << ": tess.SetLoadBalancer "
                      << std::chrono::duration<double>(tessDone - switchStart).count() << " s, buildDataTransfer "
                      << std::chrono::duration<double>(transferDone - tessDone).count() << " s" << std::endl;
    }

    std::shared_ptr<LoadBalancer<Vector3D>> load = this->tess.GetLoadBalancer();
    this->loads[name] = load;
    this->currentLoad = load;
    this->currentLB = name;

    if(RuntimeLogDetailed() && this->rank == 0)
    {
        std::cout << "Changed load balance" << std::endl;
        //this->currentLoad->printInfo();
    }
}

std::vector<std::pair<std::string, std::shared_ptr<LoadBalancer<Vector3D>>>> Simulation::GetLoads(void) const
{
    return std::vector<std::pair<std::string, std::shared_ptr<LoadBalancer<Vector3D>>>>(this->loads.begin(), this->loads.end());
}
#endif // RICH_MPI
