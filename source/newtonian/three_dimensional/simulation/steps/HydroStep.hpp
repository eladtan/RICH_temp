#ifndef HYDRO_STEP_HPP
#define HYDRO_STEP_HPP

#include "PhysicsStep.hpp"
#include "newtonian/three_dimensional/hdsim_3d.hpp"
#include "newtonian/three_dimensional/CostCalculator3D.hpp"

class HydroStep : public PhysicsStep
{
public:
    static constexpr const char *step_name = "hydro";

    //! \brief The HDSim3D time advance a step runs
    enum StepType
    {
        TIMEADVANCE,                //!< first order (timeAdvance)
        TIMEADVANCE_2,              //!< second order (timeAdvance2)
        TIMEADVANCE_1D_LAGRANGIAN,  //!< second order with Lagrangian x-boundaries (LagrangianHydroStep)
        TIMEADVANCE_3,              //!< third order (timeAdvance3)
        TIMEADVANCE_32,             //!< third order (timeAdvance32)
        TIMEADVANCE_33,             //!< third order (timeAdvance33)
        TIMEADVANCE_4               //!< fourth order (timeAdvance4)
    };

    HydroStep(HDSim3D &sim, StepType stepType);

    void step(double dt) override;

    double suggestTimeStep(void) const override;

    bool supportsIndividualTimeSteps(void) const override
    {return stepType == StepType::TIMEADVANCE_2 && sim.supportsIndividualTimeSteps();}

    void stepIndividual(const IndividualStepContext &context) override;

    void suggestIndividualTimeSteps(const IndividualStepContext &context,
                                    std::vector<double> &time_step_limits) const override;
    void suggestIndividualChangeWakes(const IndividualStepContext &context,
                                      std::vector<double> &change_ratios) const override;

    void onIndividualSchedulerStart(double global_time_step) override
    {this->sim.SetIndividualGlobalStepReference(global_time_step);}

    void prepareIndividualEntry(double next_time_step) override
    {this->sim.PrepareIndividualEntryPointVelocities(next_time_step);}

    double individualEntryReferenceStep(void) const override
    {return this->sim.IndividualEntryReferenceStep();}

    double individualEntryIntervalBound(void) override
    {return this->sim.ComputeIndividualEntryIntervalBound();}

    bool takeIndividualEntryPointVelocities(
        std::vector<std::pair<std::size_t, Vector3D> >& velocities) override
    {return this->sim.TakeIndividualEntryPointVelocities(velocities);}

    bool getIndividualGeneratorPoints(
        std::vector<Vector3D>& points) const override;

    bool getIndividualCellCentroids(
        std::vector<Vector3D>& centroids) const override;

    bool contributesIndividualHydrodynamicSignal(void) const override
    {return true;}

    // 1 CFL/source, 2 mesh drift, 3 mass loss, 4 thermal loss (HDSim3D).
    bool getIndividualLimitReasons(
        std::vector<unsigned char>& reasons) const override;

    bool collectCellTimeStepLimits(std::vector<double>& limits) const override
    {return sim.CollectCellTimeStepLimits(limits);}

    bool cellTimeStepLimitsStale(void) const override
    {return sim.CellTimeStepLimitsStale();}

    bool synchronizedCellTimeStepLimits(
        std::vector<Vector3D> const& point_velocities,
        std::vector<double>& limits,
        std::vector<Vector3D>& accelerations) const override
    {return sim.SynchronizedTimeStepLimits(point_velocities, limits,
                                           accelerations);}

    bool refreshIndividualAccelerations(
        std::vector<Vector3D>& accelerations) const override
    {return sim.RefreshIndividualAccelerations(accelerations);}

    const std::vector<size_t>& getIndividualMeshTargetIDs(void) const
    {return sim.GetIndividualMeshTargetIDs();}

    void restoreIndividualMeshTargetIDs(
        const std::vector<size_t>& target_ids)
    {sim.RestoreIndividualMeshTargetIDs(target_ids);}

    void afterIndividualAMR(void) override;

    bool installIndividualAMRAdjacency(std::vector<IndividualAMRChangeSet::AdjacencyEntry>& entries) override;

    void onIndividualForceAllActiveLatch(void) noexcept override;

    void beforeIndividualRebalance(void) noexcept override;

    std::string getName(void) const override { return step_name; }

    SourceStepTiming getSourceStepTiming(void) const override
    {return sim.GetLastSourceStepTiming();}

    MeshBuildTiming getMeshBuildTiming(void) const override
    {return sim.GetLastMeshBuildTiming();}

    inline const Tessellation3D &getTessellation(void) const{return sim.getTessellation();};
    inline Tessellation3D &getTessellation(void){return sim.getTessellation();};
    inline const std::vector<ComputationalCell3D> &getCells(void) const{return sim.getCells();};
    
    inline std::vector<ComputationalCell3D> &getCells(void){return sim.getCells();};

    #ifdef RICH_MPI
        bool allowRebalance(void) override;

        std::string getRequiredLB(void) const override;

        std::vector<double> getLoadBalanceWeights(void) override;

        void beforeLB(void) override;

        void afterLB(void) override;

        std::shared_ptr<CostCalculator3D> getCost(void);

        void setCost(std::shared_ptr<CostCalculator3D> newCost);

        ExchangeChain GetExchangeChain(void) override;
    #endif // RICH_MPI

protected:
    HDSim3D &sim;

private:
    StepType stepType;
};

#endif // HYDRO_STEP_HPP
