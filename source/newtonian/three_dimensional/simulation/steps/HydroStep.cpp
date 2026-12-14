#include "HydroStep.hpp"

HydroStep::HydroStep(HDSim3D &sim, StepType stepType) : sim(sim), stepType(stepType) {}

void HydroStep::step(double /*dt*/)
{
    switch(this->stepType)
    {
        case StepType::TIMEADVANCE:
            this->sim.timeAdvance();
            break;
        case StepType::TIMEADVANCE_2:
            this->sim.timeAdvance2();
            break;
        case StepType::TIMEADVANCE_3:
            this->sim.timeAdvance3();
            break;
        case StepType::TIMEADVANCE_32:
            this->sim.timeAdvance32();
            break;
        case StepType::TIMEADVANCE_33:
            this->sim.timeAdvance33();
            break;
        case StepType::TIMEADVANCE_4:
            this->sim.timeAdvance4();
            break;
        case StepType::TIMEADVANCE_1D_LAGRANGIAN:
            throw std::runtime_error("HydroStep: TIMEADVANCE_1D_LAGRANGIAN needs the boundary states; use LagrangianHydroStep");
        default:
            throw std::runtime_error("Invalid step type");
    }
}

double HydroStep::suggestTimeStep(void) const
{
    return this->sim.suggestTimeStep();
}

void HydroStep::stepIndividual(const IndividualStepContext &context)
{
    if(this->stepType != StepType::TIMEADVANCE_2)
        throw std::logic_error("Only TIMEADVANCE_2 supports individual timesteps");
    this->sim.timeAdvanceIndividual(context);
}

void HydroStep::suggestIndividualTimeSteps(
    const IndividualStepContext &context,
    std::vector<double> &time_step_limits) const
{
    this->sim.suggestIndividualTimeSteps(context, time_step_limits);
}

void HydroStep::suggestIndividualChangeWakes(
    const IndividualStepContext &context,
    std::vector<double> &change_ratios) const
{
    this->sim.suggestIndividualChangeWakes(context, change_ratios);
}

bool HydroStep::getIndividualGeneratorPoints(
    std::vector<Vector3D>& points) const
{
    std::vector<Vector3D> const& canonical =
        this->sim.GetIndividualGeneratorPoints();
    if(canonical.empty())
        return false;
    points = canonical;
    return true;
}

bool HydroStep::getIndividualLimitReasons(
    std::vector<unsigned char>& reasons) const
{
    std::vector<unsigned char> const& canonical =
        this->sim.GetIndividualLimitReasons();
    if(canonical.empty())
        return false;
    reasons = canonical;
    return true;
}

bool HydroStep::getIndividualCellCentroids(
    std::vector<Vector3D>& centroids) const
{
    std::vector<Vector3D> const& canonical =
        this->sim.GetIndividualCellCentroids();
    if(canonical.empty())
        return false;
    centroids = canonical;
    return true;
}

void HydroStep::afterIndividualAMR(void)
{
    this->sim.ResetIndividualMeshState();
}

bool HydroStep::installIndividualAMRAdjacency(std::vector<IndividualAMRChangeSet::AdjacencyEntry>& entries)
{
    return this->sim.InstallIndividualAMRAdjacency(entries);
}

void HydroStep::onIndividualForceAllActiveLatch(void) noexcept
{
    this->sim.ReleaseIndividualPartialMeshScratch();
}

void HydroStep::beforeIndividualRebalance(void) noexcept
{
    this->sim.ReleaseIndividualRebalanceScratch();
}

#ifdef RICH_MPI
    bool HydroStep::allowRebalance(void)
    {
        return true;
    }

    std::string HydroStep::getRequiredLB(void) const
    {
        return "hydro";
    }

    std::vector<double> HydroStep::getLoadBalanceWeights(void)
    {
        return this->sim.cost_calc_->CalculateCost(this->sim.getTessellation(), this->sim.getCells());
    }

    void HydroStep::beforeLB(void)
    {
        return;
    }

    void HydroStep::afterLB(void)
    {
        this->sim.ResetIndividualMeshState();
    }

    std::shared_ptr<CostCalculator3D> HydroStep::getCost(void)
    {
        return this->sim.cost_calc_;
    }

    void HydroStep::setCost(std::shared_ptr<CostCalculator3D> newCost)
    {
        this->sim.cost_calc_ = newCost;
    }

    ExchangeChain HydroStep::GetExchangeChain(void)
    {
        return this->sim.GetExchangeChain();
    }
#endif // RICH_MPI
