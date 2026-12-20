#include "Simulation.hpp"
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
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <spatial_ds/OctTree/OctTree.hpp>
#ifdef RICH_MPI
#include <MeshDecomposer3D/load_balancing/InterleavedHilbertLoadBalancer.hpp>
#include <mpi_utils/mpi_alltoall.hpp>
#include <mpi_utils/mpi_exchange.hpp>
#include <spatial_ds/DistributedOctTree/DistributedOctTree.hpp>
#include <sys/resource.h>
#include <unistd.h>
#endif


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
    this->physics.push_back(physicsStep);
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
}

void Simulation::SetTimeStep(double dt)
{
    this->tsc->SetTimeStep(dt);
    for(const std::shared_ptr<PhysicsStep> &physicsStep : this->physics)
        physicsStep->onTimeStepSet(dt);
}

double Simulation::GetTimeStep(void) const
{
    return this->tsc->GetTimeStep();
}

#ifdef RICH_MPI
    void Simulation::buildDataTransfer(bool ghostCells)
    {
        this->recordExchange();
        MPI_exchange_data(this->tess, this->extensives, false);
        MPI_exchange_data(this->tess, this->cells, false);
        if(ghostCells)
        {
            ComputationalCell3D cdummy;
            MPI_exchange_data(this->tess, this->cells, true, 1, &cdummy);
        }
        for(MigrationBuffer &buff : this->migrationBuffers)
        {
            if(not buff.active or buff.active())
            {
                buff.transfer();
            }
        }
        if(not ghostCells)
        {
            this->cells.resize(this->tess.GetPointNo());
            this->extensives.resize(this->tess.GetPointNo());
        }
    }

    void Simulation::buildDataTransfer(const ExchangeChain &chain)
    {
        if(not chain.Started())
        {
            return;
        }
        this->recordExchange(chain);
        for(MigrationBuffer &buff : this->migrationBuffers)
        {
            if(not buff.active or buff.active())
            {
                buff.transferChain(chain);
            }
        }
    }

    // A load balance's chain starts at the first exchange recorded after its steps were added: before it, the cells
    // stood where they had always been, so where its steps last left them
    void Simulation::startExchangeChains(const size_t pointsBefore)
    {
        for(const std::shared_ptr<PhysicsStep> &step : this->physics)
        {
            const std::string LB = step->getRequiredLB();
            if(not LB.empty() and this->exchangeChains.count(LB) == 0)
            {
                this->exchangeChains[LB].chain.Reset(pointsBefore);
            }
        }
    }

    void Simulation::recordExchange(void)
    {
        const std::vector<int> ranks = this->tess.GetSentProcs();
        const std::vector<std::vector<size_t>> &sent = this->tess.GetSentPoints();
        const std::vector<size_t> &kept = this->tess.GetSelfIndex();
        this->startExchangeChains(ExchangeChain::PointsBefore(sent, kept));
        for(auto &[name, pending] : this->exchangeChains)
        {
            pending.chain.Exchange(ranks, sent, kept);
            pending.moved = true;
        }
    }

    void Simulation::recordExchange(const ExchangeChain &chain)
    {
        this->startExchangeChains(chain.GetNorg());
        for(auto &[name, pending] : this->exchangeChains)
        {
            pending.chain.Append(chain);
            pending.moved = true;
        }
    }

    void Simulation::deliverExchanges(const std::string &LB)
    {
        const auto found = this->exchangeChains.find(LB);
        if(found == this->exchangeChains.end() or not found->second.moved)
        {
            return;
        }
        // With no step of LB to hand it to, the chain keeps accumulating (a step that wraps others keeps its
        // steps' data itself, between partial meshes whose point counts are not the cells')
        bool hasRecipient = false;
        for(const std::shared_ptr<PhysicsStep> &step : this->physics)
        {
            if(step && step->getRequiredLB() == LB)
            {
                hasRecipient = true;
                break;
            }
        }
        if(not hasRecipient)
        {
            return;
        }
        ExchangeChain chain = std::move(found->second.chain);
        this->exchangeChains.erase(found);
        for(const std::shared_ptr<PhysicsStep> &step : this->physics)
        {
            if(step && step->getRequiredLB() == LB)
            {
                step->afterExchange(chain);
            }
        }
    }
#endif // RICH_MPI

#ifdef RICH_MPI
    void Simulation::recordLoadBalance(const std::string &name)
    {
        this->lastRebalanceCycle = this->tracker.getCycle();
        this->currentLoad = this->tess.GetLoadBalancer();
        this->loads[name] = this->currentLoad;
        this->currentLB = name;
    }

    void Simulation::resetExchangeChains(void)
    {
        this->exchangeChains.clear();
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

void Simulation::runPhysicsStep(const std::shared_ptr<PhysicsStep> &physics)
{
    bool const detailed_runtime_log = this->stepAccumulation.detailedLog;
    bool const runtime_color_enabled = this->stepAccumulation.colorEnabled;
    RuntimeStepOutput const retry_output = this->stepAccumulation.retryOutput;
    SourceStepTiming &local_source_timing = this->stepAccumulation.sourceTiming;
    MeshBuildTiming &local_mesh_build_timing = this->stepAccumulation.meshBuildTiming;
    double &loadBalanceSwitchSeconds = this->stepAccumulation.loadBalanceSwitchSeconds;
    double &next_time_step = this->stepAccumulation.nextTimeStep;
    (void)loadBalanceSwitchSeconds;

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
        if(!LB.empty() && load)
        {
            this->loads[LB] = load;
            this->currentLoad = load;
            this->currentLB = LB;
        }
    #endif // RICH_MPI

    double dt = this->tsc->GetTimeStep();
    if(detailed_runtime_log && this->rank == 0)
        std::cout << "Running " << name << " with dt " << dt << std::endl;
    if(detailed_runtime_log)
        std::cout.flush();
    double dt_before = dt;

    MEMORY_DEBUG_PRINT("Before " + name);
    #ifdef RICH_MPI
        this->deliverExchanges(LB);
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
            std::shared_ptr<LoadBalancer<Vector3D>> refreshedLoad = this->tess.GetLoadBalancer();
            if(!LB.empty() && refreshedLoad)
            {
                this->loads[LB] = refreshedLoad;
                this->currentLoad = refreshedLoad;
                this->currentLB = LB;
            }
        }
    #endif // RICH_MPI

    #ifdef RICH_MPI
        std::pair<Vector3D, Vector3D> newBox = this->tess.GetBoxCoordinates();
        if(newBox != this->currentBox)
        {
            this->currentBox = newBox;
            for(auto &entry : this->loads)
            {
                if(entry.second)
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

void Simulation::step(void)
{
    ValidateRuntimeLogConfiguration();
    bool const detailed_runtime_log = RuntimeLogDetailed();
    bool const runtime_color_enabled = RuntimeColorEnabled();

    MEMORY_DEBUG_PRINT("Simulation::step START cycle=" + std::to_string(this->tracker.getCycle()));
    this->lastPhysicsTimes.clear();
    this->lastLocalPhysicsTimes.clear();
    auto stepWallStart = std::chrono::high_resolution_clock::now();
    std::size_t const step_cycle = this->tracker.getCycle();
    double const step_start_time = this->tracker.getTime();
    std::uint64_t const local_step_active_cells =
        static_cast<std::uint64_t>(this->tess.GetPointNo());
    this->stepAccumulation = StepAccumulation();
    this->stepAccumulation.detailedLog = detailed_runtime_log;
    this->stepAccumulation.colorEnabled = runtime_color_enabled;
    RuntimeStepOutput &retry_output = this->stepAccumulation.retryOutput;
    retry_output.mode = "global";
    retry_output.cycle = step_cycle;
    retry_output.active_cells = RuntimeSum(local_step_active_cells);
    retry_output.active_bins = "global";
    #ifdef RICH_MPI
        if(this->rank == 0)
    #endif // RICH_MPI
    if(detailed_runtime_log)
    {
        std::cout << "\nCycle " << this->tracker.getCycle() << " at time " << this->tracker.getTime() << std::endl;
    }

    for(const std::shared_ptr<PhysicsStep> &physics : this->physics)
    {
        this->runPhysicsStep(physics);
    }
    double const next_time_step = this->stepAccumulation.nextTimeStep;
    SourceStepTiming const &local_source_timing = this->stepAccumulation.sourceTiming;
    MeshBuildTiming const &local_mesh_build_timing = this->stepAccumulation.meshBuildTiming;
    double const loadBalanceSwitchSeconds = this->stepAccumulation.loadBalanceSwitchSeconds;
#ifdef RICH_MPI
    // Between steps, the data of the current load balance's steps is where its cells are now (the caller may touch
    // it, as the photons of a thermostat)
    this->deliverExchanges(this->currentLB);
#endif // RICH_MPI

    // A step that keeps its own clock (advancesTime) already moved the time; the time step it leaves is the next one
    bool clockKept = false;
    bool ownStepLog = false;
    for(const std::shared_ptr<PhysicsStep> &physics : this->physics)
    {
        clockKept = clockKept or physics->advancesTime();
        ownStepLog = ownStepLog or physics->writesOwnStepLog();
    }
    double dt_used = this->tsc->GetTimeStep();
    if(detailed_runtime_log && this->rank == 0)
        std::cout << "Advancing time by dt=" << dt_used << ", next suggested dt=" << next_time_step << std::endl;
    if(not clockKept)
    {
        if(std::isfinite(dt_used) && dt_used > 0.0)
        {
            for(ComputationalCell3D& cell : this->cells)
                cell.dt = dt_used;
        }
        this->tracker.updateTime(dt_used);
    }
    this->tsc->SetTimeStep(next_time_step);
    // The run's global post-step work follows the completed cycle, as in a
    // global driver's main loop, and is part of the timed step so that the
    // controller measures it as it measures the individual callbacks.  Before
    // the controller acts: a switch at the end of this step must not skip it.
    this->tracker.updateCycle();
    if(not clockKept && this->globalPostStep)
    {
        this->globalPostStep();
    }

    double const local_step_seconds = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - stepWallStart).count();
    this->wallclockTime += local_step_seconds;
    if(detailed_runtime_log && this->rank == 0)
        std::cout << "Step wall time: " << local_step_seconds << " s (load balance switches " << loadBalanceSwitchSeconds << " s)" << std::endl;

    if(not ownStepLog)
    {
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
        this->lastStepSecondsMax = output.step_seconds;
        WriteRuntimeStep(this->rank, detailed_runtime_log,
                         runtime_color_enabled, output);
    }
    else if(not clockKept)
    {
        this->lastStepSecondsMax = RuntimeMaximum(local_step_seconds);
    }
    for(const std::shared_ptr<PhysicsStep> &physics : this->physics)
    {
        physics->afterStep();
    }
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
