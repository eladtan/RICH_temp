#include "RadiationMCStep.hpp"
#include "3D/radiation/MonteCarloPhysics3D.hpp"
#include "3D/radiation/RadiationIMC.hpp"
#ifdef RICH_MPI
#include "monte/manager/MonteCarloManagerFactory.hpp"
#endif // RICH_MPI
#include "utils/rma/RMAFactory.hpp"
#include "misc/universal_error.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iterator>
#include <limits>
#include <utility>
#include <vector>

namespace
{
    void SyncParticleCellIDs(
        const std::vector<ComputationalCell3D> &cells,
        std::vector<Particle3D> &particles,
        const std::string &where)
    {
        for(Particle3D &p : particles)
        {
            if(p.cellIndex >= cells.size())
            {
                UniversalError eo(where + ": particle cellIndex out of cell range");
                eo.addEntry("Particle", p);
                eo.addEntry("cellIndex", p.cellIndex);
                eo.addEntry("cells.size()", cells.size());
                throw eo;
            }

            p.cellID = cells[p.cellIndex].ID;
        }
    }
}

RadiationMCStep::RadiationMCStep(const Tessellation3D &tess,
                                std::vector<ComputationalCell3D> &cells,
                                std::vector<Conserved3D> &extensives,
                                std::shared_ptr<MonteCarloRadiationPhysics3D> physics,
                                std::shared_ptr<PopulationControl<Vector3D, Tessellation3D>> popControl,
                                std::shared_ptr<BoundaryCondition<Vector3D, Tessellation3D>> boundaryCond,
                                const std::vector<Particle3D> &particles,
                                size_t initialParticlesPerCell,
                                bool withHydro
                                #ifdef RICH_MPI
                                    , ManagerType managerType
                                    , std::shared_ptr<CostCalculator3D> cost
                                    , const MonteCarloConfig &monteCarloConfig
                                #endif // RICH_MPI
                            ) : tess(tess), cells(cells), extensives(extensives), popControl(popControl), boundaryCond(boundaryCond), physics(physics), withHydro(withHydro)
                                #ifdef RICH_MPI
                                , managerType(managerType), cost(cost)
                                #endif // RICH_MPI
{
    this->stepCounter = 0;
    this->suggested_dt = std::numeric_limits<double>::max();
    #ifdef RICH_MPI
        std::shared_ptr<::RadiationIMC> concreteIMC =
            std::dynamic_pointer_cast<::RadiationIMC>(physics);
        STORM::ManagerType strategy = STORM::ManagerType::RDMA;
        STORM::RDMAEngine backend = STORM::RDMAEngine::OFI;
        switch(this->managerType)
        {
            case ManagerType::P2P:
                strategy = STORM::ManagerType::P2P;
                break;
            case ManagerType::LEGACY_MPI_RMA:
                backend = STORM::RDMAEngine::MPI;
                break;
            case ManagerType::LEGACY_IBV_RDMA:
            case ManagerType::RDMA_IBV:
                backend = STORM::RDMAEngine::IBV;
                break;
            case ManagerType::LEGACY_AUTO_RDMA:
            case ManagerType::RDMA:
                strategy = STORM::ManagerType::Auto;
                break;
        }
        std::unique_ptr<STORM::CommunicationEngine<Vector3D>> engine = STORM::CreateCommunicationEngine<Vector3D>(
            tess, strategy, backend, monteCarloConfig, MPI_COMM_WORLD);
        if(concreteIMC)
        {
            this->manager = std::make_shared<MonteCarloManager3D>(
                tess, concreteIMC, popControl, boundaryCond, monteCarloConfig, std::move(engine));
        }
        else
        {
            this->manager = std::make_shared<MonteCarloManager3D>(
                tess, physics, popControl, boundaryCond, monteCarloConfig, std::move(engine));
        }
    #else // RICH_MPI
        this->manager = std::make_shared<MonteCarloManager3D>(tess, physics, popControl, boundaryCond);
    #endif // RICH_MPI

    this->manager->getParticles() = particles;
    if(std::as_const(*this->manager).getParticles().empty())
    {
        this->manager->getParticles() =
            this->physics->generateInitialParticles(initialParticlesPerCell);
        int rank = 0;
        #ifdef RICH_MPI
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        #endif
        if(rank == 0)
        {
            std::cout << "RadiationMCStep: generated " << std::as_const(*this->manager).getParticles().size() << " initial photon particles" << std::endl;
        }
    }
}

std::vector<Particle3D> &RadiationMCStep::getParticles(void)
{
    return this->manager->getParticles();
}

const std::vector<Particle3D> &RadiationMCStep::getParticles(void) const
{
    return std::as_const(*this->manager).getParticles();
}

double RadiationMCStep::suggestTimeStep(void) const
{
    return suggested_dt;
}

void RadiationMCStep::afterMeshChange(void)
{
    // Same hazard as afterLB: the cells vector was resized and renumbered, so the
    // manager's cached pointer into it must not be dereferenced.
    this->manager->invalidateCellCache();
    std::vector<Particle3D> &particles = this->manager->getParticles();
    // Cell-ID matching keeps photons whose cell survived unchanged, the face walk
    // fixes photons whose stale index now points at a neighbour, and the tree
    // search (plus an inter-rank exchange under MPI) handles the rest.
    UpdateNewCells(this->tess, particles, this->cells);
    SyncParticleCellIDs(this->cells, particles, "RadiationMCStep::afterMeshChange");
    size_t const N = this->tess.GetPointNo();
    this->manager->GetCellsStepsCounters().resize(N, 0);
    // The physics reassigns its per-cell tallies at the next step; until then keep
    // them at the cell count so outputs taken in between see consistent sizes.
    this->physics->getEradTimeAvg().resize(N, 0.0);
    this->physics->getEgTimeAvg().resize(N);
}

void RadiationMCStep::step(double dt)
{
    this->stepCounter++;
    auto radiationStepStart = std::chrono::high_resolution_clock::now();

    size_t N = tess.GetPointNo();
    if(cells.size() < N)
    {
        UniversalError eo("RadiationMCStep: cells.size() < tess.GetPointNo()");
        eo.addEntry("cells.size()", cells.size());
        eo.addEntry("tess.GetPointNo()", N);
        throw eo;
    }

    std::vector<double> old_Erad(N), old_temperature(N);
    for(size_t i = 0; i < N; ++i)
    {
        old_Erad[i] = cells[i].Erad * cells[i].density;
        old_temperature[i] = cells[i].temperature;
    }

    auto preManagerStart = std::chrono::high_resolution_clock::now();
    if(this->withHydro)
    {
        UpdateNewCells(this->tess, this->manager->getParticles(), this->cells);
    }
    if(this->physics->requiresHostParticleAdjustment())
    {
        // adjustExistingParticles calls UNC itself when required.
        this->physics->adjustExistingParticles(this->manager->getParticles(), dt);
    }
    double preManagerTime = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - preManagerStart).count();

    auto managerStart = std::chrono::high_resolution_clock::now();
    this->manager->step(this->cells, dt);
    double managerTime = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - managerStart).count();

    int rank = 0;
    int worldSize = 1;
    #ifdef RICH_MPI
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &worldSize);
    #endif

    unsigned long long initialParticles = static_cast<unsigned long long>(this->manager->GetInitialParticleCount());
    unsigned long long preStepParticles = static_cast<unsigned long long>(this->manager->GetPreStepParticleCount());
    unsigned long long activeAfterPreStepParticles = static_cast<unsigned long long>(this->manager->GetStartParticleCount());
    unsigned long long censusParticles = static_cast<unsigned long long>(this->manager->GetEndParticleCount());
    const unsigned long long localActiveAfterPreStepParticles = activeAfterPreStepParticles;
    unsigned long long maxActiveAfterPreStepParticles = localActiveAfterPreStepParticles;
    int maxActiveAfterPreStepRank = rank;
    #ifdef RICH_MPI
        std::vector<unsigned long long> activeAfterPreStepByRank;
        if(rank == 0)
        {
            activeAfterPreStepByRank.resize(static_cast<size_t>(worldSize));
        }
        MPI_Gather(&localActiveAfterPreStepParticles, 1, MPI_UNSIGNED_LONG_LONG,
                   rank == 0 ? activeAfterPreStepByRank.data() : nullptr, 1,
                   MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
        if(rank == 0)
        {
            const auto maxParticleIt = std::max_element(
                activeAfterPreStepByRank.cbegin(),
                activeAfterPreStepByRank.cend());
            maxActiveAfterPreStepParticles = *maxParticleIt;
            maxActiveAfterPreStepRank = static_cast<int>(std::distance(
                activeAfterPreStepByRank.cbegin(), maxParticleIt));
        }
        MPI_Reduce((rank == 0) ? MPI_IN_PLACE : &initialParticles, &initialParticles, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce((rank == 0) ? MPI_IN_PLACE : &preStepParticles, &preStepParticles, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce((rank == 0) ? MPI_IN_PLACE : &activeAfterPreStepParticles, &activeAfterPreStepParticles, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce((rank == 0) ? MPI_IN_PLACE : &censusParticles, &censusParticles, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    #endif
    if(rank == 0)
    {
        const double averageActiveAfterPreStepParticles =
            static_cast<double>(activeAfterPreStepParticles) /
            static_cast<double>(worldSize);
        const double maxToAverage = averageActiveAfterPreStepParticles > 0
            ? static_cast<double>(maxActiveAfterPreStepParticles) /
                averageActiveAfterPreStepParticles
            : 0.0;
        std::cout << "MC particle counts:"
                  << " initial=" << initialParticles
                  << " prestep_generated=" << preStepParticles
                  << " active_after_prestep=" << activeAfterPreStepParticles
                  << " census=" << censusParticles
                  << " active_after_prestep_max=" << maxActiveAfterPreStepParticles
                  << " (rank " << maxActiveAfterPreStepRank << ")"
                  << " active_after_prestep_avg=" << averageActiveAfterPreStepParticles
                  << " max/avg=" << maxToAverage
                  << std::endl;
    }

    auto postManagerStart = std::chrono::high_resolution_clock::now();

    double reductionArray[2] = {std::numeric_limits<double>::lowest(), std::numeric_limits<double>::lowest()};

    double &max_Erad = reductionArray[0];
    max_Erad = N > 0 ? *std::max_element(old_Erad.begin(), old_Erad.end()) : std::numeric_limits<double>::lowest();
    double &max_temperature = reductionArray[1];
    max_temperature = N > 0 ? *std::max_element(old_temperature.begin(), old_temperature.end()) : std::numeric_limits<double>::lowest();

    #ifdef RICH_MPI
        MPI_Allreduce(MPI_IN_PLACE, reductionArray, 2, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    #endif

    double max_Erad_diff = 0.0;
    double max_temperature_diff = 0.0;
    int max_Erad_loc = 0, max_temperature_loc = 0;
    for(size_t i = 0; i < N; ++i)
    {
        double const er_new = cells[i].Erad * cells[i].density;
        double Erad_diff = std::abs(er_new - old_Erad[i])
            / (er_new + 0.02 * max_Erad + 1e-30);
        double temperature_diff = std::abs(cells[i].temperature - old_temperature[i])
            / (cells[i].temperature + 0.02 * max_temperature + 1e-30);
        if(Erad_diff > max_Erad_diff)
        {
            max_Erad_diff = Erad_diff;
            max_Erad_loc = i;
        }
        if(temperature_diff > max_temperature_diff)
        {
            max_temperature_diff = temperature_diff;
            max_temperature_loc = i;
        }
    }
    max_Erad_diff *= 0.5;

    double max_diff = max_temperature_diff; // TODO: change later
    // double max_diff = std::max(max_Erad_diff, max_temperature_diff);
    constexpr double min_rel_diff = 1e-12;
    max_diff = std::max(max_diff, min_rel_diff);
    #ifdef RICH_MPI
        rank_t max_diff_rank = rank;
        std::tie(max_diff_rank, max_diff) = MPI_Max_loc(max_diff, MPI_COMM_WORLD);
        max_diff = std::max(max_diff, min_rel_diff);
    #endif // RICH_MPI

    std::cout.flush();
    #ifdef RICH_MPI
        MPI_Barrier(MPI_COMM_WORLD);
        if(rank == max_diff_rank and N > 0)
    #endif // RICH_MPI
    {
        size_t max_loc = max_temperature_loc; // TODO: (max_Erad_diff > max_temperature_diff) ? max_Erad_loc : max_temperature_loc;
        double fleckFactor = std::numeric_limits<double>::quiet_NaN();
        if(const auto *imc = dynamic_cast<const ::RadiationIMC *>(this->physics.get()); imc != nullptr)
        {
            const auto &fleck = imc->getFactorFleck();
            if(max_loc < fleck.size())
                fleckFactor = fleck[max_loc];
        }
        std::cout << "MC Radiation time step ID " << cells[max_loc].ID
            << " old temperature " << old_temperature[max_loc] << " new temperature " << cells[max_loc].temperature
			<< " old Erad " << old_Erad[max_loc] << " new Erad "
			<< cells[max_loc].Erad * cells[max_loc].density
            << " diff " << max_diff << " Tgas " << cells[max_loc].temperature
            << " max_Erad " << max_Erad << " max_temperature " << max_temperature << " rank " << rank
            << " density " << cells[max_loc].density
            << " width " << tess.GetWidth(max_loc)
            << " fleck " << fleckFactor
            << " location " << tess.GetMeshPoint(max_loc) << std::endl;
        std::cout<<cells[max_loc]<<std::endl;
        std::cout << "Next MC time step is " << dt * std::min(1.25, 0.15 / max_diff) << std::endl;
    }
    std::cout.flush();
    #ifdef RICH_MPI
        MPI_Barrier(MPI_COMM_WORLD);
    #endif // RICH_MPI

    double postManagerTime = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - postManagerStart).count();
    double radiationStepTotal = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - radiationStepStart).count();

    #ifdef RICH_MPI
        double reductionArray2[4] = {std::numeric_limits<double>::lowest(), std::numeric_limits<double>::lowest(), std::numeric_limits<double>::lowest(), std::numeric_limits<double>::lowest()};
        reductionArray2[0] = preManagerTime;
        reductionArray2 [1] = managerTime;
        reductionArray2[2] = postManagerTime;
        reductionArray2[3] = radiationStepTotal;
        MPI_Reduce((rank == 0) ? MPI_IN_PLACE : reductionArray2, reductionArray2, 4, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
    #endif
    if(rank == 0)
    {
        std::cout << "RadiationMCStep breakdown (max): preManager=" << preManagerTime
                  << "s, manager=" << managerTime << "s, postManager=" << postManagerTime
                  << "s, total=" << radiationStepTotal << "s" << std::endl;
    }

    this->suggested_dt = dt * std::min(1.25, 0.15 / max_diff);
}

#ifdef RICH_MPI
    ExchangeChain RadiationMCStep::GetExchangeChain(void)
    {
        return ExchangeChain(); // no point movement in radiation MC
    }

    bool RadiationMCStep::allowRebalance(void)
    {
        // The MC partition goes stale fast when the load is concentrated in a
        // few cells: the balancer fixes a 30x weight imbalance whenever it is
        // asked, but by the tenth step the work has drifted back. Drivers with
        // a moving hotspot should ask every step.
        if(this->rebalanceInterval == 0)
        {
            return false;
        }
        return (this->stepCounter % this->rebalanceInterval == 0) and this->stepCounter != 0;
    }

    void RadiationMCStep::setRebalanceInterval(size_t interval)
    {
        this->rebalanceInterval = interval;
    }

    std::string RadiationMCStep::getRequiredLB(void) const
    {
        return "radiation-mc";
    }

    std::vector<double> RadiationMCStep::getLoadBalanceWeights(void)
    {
        return (this->cost)? this->cost->CalculateCost(this->tess, this->cells) : std::vector<double>(this->tess.GetPointNo(), 1.0);
    }

    void RadiationMCStep::beforeLB(void)
    {
        if(this->withHydro)
        {
            // update to current cells first
            this->manager->UpdateNewCells(this->cells);
        }
    }

    void RadiationMCStep::afterLB(void)
    {
        // The rebalance renumbered the cells, so the manager's cached pointer
        // to the pre-rebalance cells no longer matches the particles' cell
        // indices. Drop it before touching the particles: indexing it here is
        // out of bounds, and the manager re-stamps every cellID against the
        // live cells anyway.
        this->manager->invalidateCellCache();
        // The census stays where the transport keeps it (GPU to GPU) unless
        // this step brings it to the host before transport anyway (hydro's
        // UpdateNewCells, host particle adjustment)
        const bool onDevice = not this->withHydro and not this->physics->requiresHostParticleAdjustment();
        this->manager->UpdateNewCellsAfterExchange(this->cells, onDevice);
    }

    void RadiationMCStep::dumpCost(size_t cycle) const
    {
        if(this->cost)
            this->cost->Dump(cycle);
    }

#endif // RICH_MPI
