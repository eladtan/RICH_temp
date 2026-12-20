#ifndef PHYSICS_STEP_HPP
#define PHYSICS_STEP_HPP

#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef RICH_MPI
#include "mpi/ExchangeChain.hpp"
#endif // RICH_MPI
#include "newtonian/three_dimensional/simulation/IndividualTimeStep.hpp"
#include "newtonian/three_dimensional/simulation/StepDiagnostics.hpp"

class PhysicsStep
{
public:
    virtual ~PhysicsStep(){};

    virtual void step(double) = 0;

    virtual double suggestTimeStep(void) const = 0;

    virtual void onTimeStepSet(double /*dt*/) {}

    virtual bool supportsIndividualTimeSteps(void) const
    {
        return false;
    }

    virtual std::string individualTimeStepUnsupportedReason(void) const
    {
        return std::string();
    }

    virtual void stepIndividual(const IndividualStepContext &)
    {
        throw std::runtime_error("Physics step does not support individual timesteps");
    }

    virtual void suggestIndividualTimeSteps(const IndividualStepContext &context,
                                            std::vector<double> &time_step_limits) const
    {
        const double limit = suggestTimeStep();
        for(std::size_t index : context.active_indices)
            time_step_limits.at(index) = std::min(time_step_limits.at(index), limit);
    }

    virtual void suggestIndividualWakeDeadlines(
        const IndividualStepContext &,
        std::vector<double> &) const
    {}

    // Conserved-change wakes: for each passive cell that must end its
    // interval at the next scheduled event, raise change_ratios[index] to the
    // measured change ratio (entries stay 0 otherwise).
    virtual void suggestIndividualChangeWakes(
        const IndividualStepContext &,
        std::vector<double> &) const
    {}

    // The scheduler has just been initialized for an individual phase whose
    // preceding global steps took global_time_step each.
    virtual void onIndividualSchedulerStart(double /*global_time_step*/)
    {}

    // Global -> individual switch, on the global state (full mesh, ghost
    // primitives present): prepare what the first individual intervals need
    // from it; next_time_step is the step a global step would take.
    virtual void prepareIndividualEntry(double /*next_time_step*/)
    {}

    // After the scheduler's initialization: the first-interval generator
    // velocities by stable ID (false: none from this step).
    // The tightest individual per-cell limit on the switch state (0: none).
    virtual double individualEntryReferenceStep(void) const
    {
        return 0;
    }

    // Bound on the first interval, after the owned-only resize and before the
    // scheduler's initialization: the tightest synchronized per-cell limit
    // (wave speed, sources, mesh drift) on the switch state (0: none).
    // Collective.
    virtual double individualEntryIntervalBound(void)
    {
        return 0;
    }

    virtual bool takeIndividualEntryPointVelocities(
        std::vector<std::pair<std::size_t, Vector3D> >& /*velocities*/)
    {
        return false;
    }

    virtual bool getIndividualGeneratorPoints(
        std::vector<Vector3D>&) const
    {
        return false;
    }

    virtual bool getIndividualCellCentroids(
        std::vector<Vector3D>&) const
    {
        return false;
    }

    virtual bool contributesIndividualHydrodynamicSignal(void) const
    {
        return false;
    }

    // Cadence diagnostic: per canonical cell, which of this step's own limits
    // set its latest timestep suggestion (step-defined codes, 0 = none).
    virtual bool getIndividualLimitReasons(
        std::vector<unsigned char>&) const
    {
        return false;
    }

    // Per-cell timestep limits of the current full mesh, one per owned cell,
    // for judging the potential gain of individual timesteps while stepping
    // globally.  A step that only knows a global limit returns false and is
    // applied as a cap through suggestTimeStep() instead.
    virtual bool collectCellTimeStepLimits(std::vector<double>&) const
    {
        return false;
    }

    // Per-cell stability limits of a synchronized individual state whose mesh
    // changed outside an event (a box growth), before it advances: one per
    // owned cell, in mesh order, with `point_velocities` the velocities each
    // generator moves with through its next interval.  A step that keeps the
    // individual acceleration cache refreshes it into `accelerations` (one
    // per owned cell; empty otherwise).  Collective under MPI for a step that
    // overrides it; the default supplies none.
    virtual bool synchronizedCellTimeStepLimits(
        std::vector<Vector3D> const& /*point_velocities*/,
        std::vector<double>& /*limits*/,
        std::vector<Vector3D>& /*accelerations*/) const
    {
        return false;
    }

    // The individual acceleration of every owned cell on the current full
    // mesh (owned cells in mesh order), for refreshing the acceleration cache
    // after a topology change.  Collective under MPI for a step that
    // overrides it; the default supplies none.
    virtual bool refreshIndividualAccelerations(
        std::vector<Vector3D>& /*accelerations*/) const
    {
        return false;
    }

    // True when the limits are the step's own evaluation carried to the
    // current cells by ID (radiation), not evaluated on the current state.
    virtual bool cellTimeStepLimitsCached(void) const
    {
        return false;
    }

    // True when the step can supply per-cell limits but its cached inputs no
    // longer belong to the current mesh (it was rebuilt after they were set),
    // so collectCellTimeStepLimits fails.  The gain bound is then skipped and
    // retried, not formed with this step as a uniform cap.
    virtual bool cellTimeStepLimitsStale(void) const
    {
        return false;
    }

    // Cells the last collectCellTimeStepLimits call could not resolve and
    // left without a limit.
    virtual std::size_t cellTimeStepLimitFallbacks(void) const
    {
        return 0;
    }

    // Smallest limit of the step's own evaluation on this rank, including
    // cells collectCellTimeStepLimits could not resolve here (a cached step's
    // migrated cells), so that the reduced minimum is the step's global one.
    virtual double cellTimeStepLimitMinimum(void) const
    {
        return std::numeric_limits<double>::infinity();
    }


    // Invalidate topology-dependent state after a committed AMR change.
    virtual void afterIndividualAMR(void)
    {}

    // After afterIndividualAMR, or after afterLB of an applied individual migration: adjacency records captured on
    // the mesh that pass left, one per owned cell in canonical order (may be moved from).  Returns true when this
    // step installed them.
    virtual bool installIndividualAMRAdjacency(std::vector<IndividualAMRChangeSet::AdjacencyEntry>& entries)
    {
        (void)entries;
        return false;
    }

    // Drop storage that belongs only to the pre-latch partial-active layout.
    // The all-active latch is permanent, so this storage cannot be reused.
    virtual void onIndividualForceAllActiveLatch(void) noexcept
    {}

    // Drop topology-sized scratch storage before a committed ownership change.
    // This is distinct from beforeLB(): every physics package sees this hook,
    // while only the selected load-balancing package owns beforeLB()/afterLB().
    virtual void beforeIndividualRebalance(void) noexcept
    {}

    virtual std::string getName(void) const = 0;

    //! \brief The steps this one runs itself (a wrapper of other steps), which the simulation runs only through it
    virtual std::vector<std::shared_ptr<PhysicsStep>> getInnerSteps(void) const
    {
        return std::vector<std::shared_ptr<PhysicsStep>>();
    }

    //! \brief The step moved the simulation clock itself, so the simulation does not add the time step
    virtual bool advancesTime(void) const
    {
        return false;
    }

    //! \brief The step wrote this step's RICH_STEP record itself, so the simulation does not
    virtual bool writesOwnStepLog(void) const
    {
        return false;
    }

    //! \brief Collective. Runs after the whole simulation step committed (time, cycle, post-step callback)
    virtual void afterStep(void)
    {}

    virtual std::map<std::string, double>
    getIndividualPerformanceCounters(void) const
    {
        return {};
    }

    virtual SourceStepTiming getSourceStepTiming(void) const
    {
        return SourceStepTiming();
    }

    virtual MeshBuildTiming getMeshBuildTiming(void) const
    {
        return MeshBuildTiming();
    }

    // Under MPI, a retry is collective: every rank must report each rejection
    // in the same order and count because the installed reporter reduces it.
    // Rank-local diagnostics must not use this interface.
    void setStepRetryReporter(
        std::function<void(StepRetryRecord const&)> reporter)
    {
        retry_reporter_ = std::move(reporter);
    }

#ifdef RICH_MPI
    virtual bool allowRebalance(void) = 0;

    virtual std::string getRequiredLB(void) const = 0;

    virtual std::vector<double> getLoadBalanceWeights(void) = 0;

    virtual void beforeLB(void)
    {}

    virtual void afterLB(void)
    {}

    /*! \brief For a step that keeps its own per-cell data (Simulation moves the cells and the migration buffers):
        where the cells went since the steps of this step's load balance last ran, through every exchange in between
        (balance switches, rebalances, the exchanges steps report through GetExchangeChain, this step's own
        included). Called on every step of that load balance right before one of them runs, and at the end of each
        Simulation::step for the current load balance, so the caller sees its steps' data where the cells are.
        Collective. */
    virtual void afterExchange(const ExchangeChain &/*chain*/)
    {}

    // a physics is required to exchange points, as long it loggs the changes in an 'ExchangeChain'
    virtual ExchangeChain GetExchangeChain(void)
    {
        return ExchangeChain();
    }

    virtual void dumpCost(size_t /*cycle*/) const {}
#endif // RICH_MPI

protected:
    void reportStepRetry(StepRetryRecord const& retry) const
    {
        if(retry_reporter_)
            retry_reporter_(retry);
    }

private:
    std::function<void(StepRetryRecord const&)> retry_reporter_;
};

#endif// PHYSICS_STEP_HPP
