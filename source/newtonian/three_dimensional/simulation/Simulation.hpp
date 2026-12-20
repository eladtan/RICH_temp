#ifndef SIMULATION_HPP
#define SIMULATION_HPP

#include <functional>
#include <cstdint>
#include <limits>
#include <vector>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include "ProgressTracker.hpp"
#include "3D/tessellation/Tessellation3D.hpp"
#include <MeshDecomposer3D/load_balancing/LoadBalancer.hpp>
#include "newtonian/three_dimensional/computational_cell.hpp"
#include "newtonian/three_dimensional/conserved_3d.hpp"
#include "newtonian/three_dimensional/simulation/steps/PhysicsStep.hpp"
#include "newtonian/three_dimensional/simulation/RuntimeLog.hpp"
#include "newtonian/three_dimensional/time_step_function3D.hpp"
#include "utils/debug/vtune.h"

#ifdef RICH_MPI
    #include <mpi.h>
    #include "mpi/mpi_commands.hpp"
    #include "mpi/ExchangeChain.hpp"
#endif // RICH_MPI

class Simulation
{
public:
    Simulation(Tessellation3D &tess, const std::vector<ComputationalCell3D> &cells, EquationOfState &eos, bool new_start = true);

    inline ProgressTracker &getTracker(void){return this->tracker;};

    size_t& GetMaxID(void);
    const size_t& GetMaxID(void) const;

    void initializeCellIDs(void);
    void recomputeMaxID(void);

    inline void SetTimeStepFunction(std::shared_ptr<TimeStepFunction3D> tsc){this->tsc = tsc;};

    inline std::shared_ptr<TimeStepFunction3D> &getTimeStepFunction(void){return this->tsc;};

    inline Tessellation3D &getTessellation(void){return this->tess;};

    inline const Tessellation3D &getTessellation(void) const{return this->tess;};

    inline std::vector<ComputationalCell3D> &getCells(void){return this->cells;};

    inline std::vector<Conserved3D> &getExtensives(void){return this->extensives;};

    inline const std::vector<ComputationalCell3D> &getCells(void) const{return this->cells;};

    inline const std::vector<Conserved3D> &getExtensives(void) const{return this->extensives;};

    inline EquationOfState &getEquationOfState(void){return this->eos;};

    inline const std::vector<std::shared_ptr<PhysicsStep>> &getPhysicsSteps(void) const{return this->physics;};

    inline std::vector<std::shared_ptr<PhysicsStep>> &getPhysicsSteps(void){return this->physics;};

    inline const std::map<std::string, double> &getLastPhysicsTimes(void) const{return this->lastPhysicsTimes;};
    inline const std::map<std::string, double> &getLastLocalPhysicsTimes(void) const{return this->lastLocalPhysicsTimes;};
    inline std::map<std::string, double> &getLastPhysicsTimes(void){return this->lastPhysicsTimes;};
    inline std::map<std::string, double> &getLastLocalPhysicsTimes(void){return this->lastLocalPhysicsTimes;};

    void SetTimeStep(double dt);

    double GetTimeStep(void) const;

    /** Run a collective, run-specific update after every global step, once
     * the step is committed and before the adaptive controller acts: the
     * global-path counterpart of SetIndividualAMR/SetIndividualPostPhysics.
     * Its time counts toward the step.  Register it on every rank or none.
     */
    void SetGlobalPostStep(std::function<void()> callback)
    {this->globalPostStep = std::move(callback);};

    inline double getLastStepSecondsMax(void) const {return this->lastStepSecondsMax;};

    void step(void);

    /**
     * Runs one physics step as step() runs each of its steps: switches to the step's load balance (rebalancing when
     * the step allows it), runs it with the current time step, records its time and suggested next time step, and
     * moves the migration buffers along the exchanges it reports.  A step that wraps others runs them through this.
     */
    void runPhysicsStep(const std::shared_ptr<PhysicsStep> &physics);

    inline bool isInitializedFromRestart(void) const {return this->initializedFromRestart;};

    void addPhysics(std::shared_ptr<PhysicsStep> physics);

    double GetTime(void) const;

    size_t GetCycle(void) const;

    void SetCycle(size_t cycle);

    void SetTime(double time);

    double GetWallclockTime(void) const;

    void SetWallclockTime(double t);

    #ifdef RICH_MPI
        //! \brief Moves the cells' data after the tessellation exchanged points; without ghostCells, cells and extensives stay owned only
        void buildDataTransfer(bool ghostCells = true);

        void buildDataTransfer(const ExchangeChain &chain);

        //! \brief Hands the steps of load balance LB where the cells went since they last ran (afterExchange)
        void deliverExchanges(const std::string &LB);

        /**
         * Adds a buffer that should be transferred between mesh movements (only while `active()`, when given)
         */
        template<typename T>
        void addMigrationBuffer(std::vector<T> &buffer, std::function<bool()> active = std::function<bool()>());

        inline size_t migrationBufferCount(void) const {return this->migrationBuffers.size();};

        //! \brief Stores the tessellation's load balancer as `name` and makes it current (after a step rebalanced)
        void recordLoadBalance(const std::string &name);

        //! \brief Forgets the exchanges recorded so far (after the cells were renumbered)
        void resetExchangeChains(void);

        void storeLoadBalance(const std::string &name, std::shared_ptr<LoadBalancer<Vector3D>> lb);

        void setCurrentLoadBalance(const std::string &name);

        void setCurrentLoadBalance(const std::string& name, MeshBuildTiming& meshBuildTiming);

        void PresetLoadBalance(const std::string &name);

        std::vector<std::pair<std::string, std::shared_ptr<LoadBalancer<Vector3D>>>> GetLoads(void) const;

        inline const std::string &getCurrentLB() const{return this->currentLB;};

        inline void setForceRebalanceSteps(size_t n){this->forceRebalanceSteps = n;};

        inline size_t getForceRebalanceSteps(void) const{return this->forceRebalanceSteps;};

        inline size_t getLastRebalanceCycle(void) const{return this->lastRebalanceCycle;};

    #endif // RICH_MPI

private:
    // What the physics steps of the current step() accumulate
    struct StepAccumulation
    {
        bool detailedLog = false;
        bool colorEnabled = false;
        RuntimeStepOutput retryOutput;
        SourceStepTiming sourceTiming;
        MeshBuildTiming meshBuildTiming;
        double loadBalanceSwitchSeconds = 0;
        double nextTimeStep = std::numeric_limits<double>::max();
    };
    StepAccumulation stepAccumulation;


    int rank, size;
    Tessellation3D &tess;
    std::vector<std::shared_ptr<PhysicsStep>> physics;
    std::vector<ComputationalCell3D> cells;
    std::vector<Conserved3D> extensives;
    ProgressTracker tracker;
    EquationOfState &eos;
    size_t Max_ID;
    double wallclockTime;
    bool initializedFromRestart;
    std::shared_ptr<TimeStepFunction3D> tsc; // todo: why?
    std::map<std::string, double> lastPhysicsTimes;
    std::map<std::string, double> lastLocalPhysicsTimes;
    std::function<void()> globalPostStep;
    double lastStepSecondsMax = 0;

#ifdef RICH_MPI
    std::shared_ptr<LoadBalancer<Vector3D>> currentLoad;

    struct MigrationBuffer
    {
        std::any ref;
        std::function<void(void)> transfer;
        std::function<void(const ExchangeChain &chain)> transferChain;
        std::function<bool(void)> active;
    };

    std::vector<MigrationBuffer> migrationBuffers; // buffers that need to be moved after each call to 'BuildParallel'

    //! \brief Per load balance (by name): every exchange since its steps last ran, and whether there was one
    struct PendingExchanges
    {
        ExchangeChain chain;
        bool moved = false;
    };
    std::map<std::string, PendingExchanges> exchangeChains;

    //! \brief Starts the chains of the load balances that have none, on this rank's pointsBefore cells
    void startExchangeChains(size_t pointsBefore);
    
    //! \brief Appends the tessellation's last exchange, or a step's chain, to every load balance's chain
    void recordExchange(void);

    void recordExchange(const ExchangeChain &chain);

    std::string currentLB;
    std::map<std::string, std::shared_ptr<LoadBalancer<Vector3D>>> loads;
    size_t forceRebalanceSteps = 0;
    std::pair<Vector3D, Vector3D> currentBox;
    size_t lastRebalanceCycle = std::numeric_limits<size_t>::max();
#endif // RICH_MPI
};


#ifdef RICH_MPI
    template<typename T>
    void Simulation::addMigrationBuffer(std::vector<T> &buffer, std::function<bool()> active)
    {
        MigrationBuffer buff;
        buff.active = std::move(active);
        buff.ref = std::ref(buffer);
        buff.transfer = [&buffer, this](void)
        {
            // A restart can register per-cell buffers before the tessellation is
            // restored, leaving them empty until the first data transfer.
            if(buffer.empty())
            {
                size_t originalSize = 0;
                for(size_t index : this->tess.GetSelfIndex())
                {
                    if(index >= originalSize)
                    {
                        originalSize = index + 1;
                    }
                }
                const std::vector<std::vector<size_t>> &sentPoints = this->tess.GetSentPoints();
                for(const std::vector<size_t> &indices : sentPoints)
                {
                    for(size_t index : indices)
                    {
                        if(index >= originalSize)
                        {
                            originalSize = index + 1;
                        }
                    }
                }
                if(originalSize > 0)
                {
                    buffer.resize(originalSize);
                }
            }
            MPI_exchange_data<T>(this->tess, buffer, false);
        };
        buff.transferChain = [&buffer](const ExchangeChain &chain)
        {
            if(buffer.empty() && chain.GetNorg() > 0)
            {
                buffer.resize(chain.GetNorg());
            }
            MPI_exchange_data<T>(chain, buffer);
        };
        this->migrationBuffers.push_back(buff);
    }
#endif // RICH_MPI

#endif // SIMULATION_HPP
