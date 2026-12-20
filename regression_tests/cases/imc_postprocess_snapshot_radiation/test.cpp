// imc_postprocess_snapshot_radiation: the post-process settings follow the
// radiation the snapshot carries (SnapshotRadiation.hpp).
//
//  1. ResolveSnapshotRadiation: for each snapshot type (multigroup, grey,
//     group mismatch, none) the auto settings, the allowed explicit ones, and
//     every refused combination.
//  2. ClassifySnapshotRadiation from cells, and CountSnapshotGroupDatasets on
//     small HDF5 files (per-rank and root layout, and a path that is not a
//     file).
//  3. BuildLteRadiation on a snapshot without radiation: conserve-energy keeps
//     rho e_gas(T) + a T^4 equal to the snapshot's rho e and lowers T;
//     gas-temperature keeps T; E_g is the Planck split of E_rad.
//
// Serial, no transport; built with --energy_groups_num=4.

#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "source/3D/radiation/postprocess/PostProcessCommandLine.hpp"
#include "source/3D/radiation/postprocess/SnapshotRadiation.hpp"
#include "source/Radiation/conj_grad_solve.hpp"
#include "source/misc/universal_error.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/utils/hdf5/HDF5Writer.hpp"

#ifdef RICH_MPI
#include <mpi.h>
#endif

static_assert(ENERGY_GROUPS_NUM >= 4,
              "imc_postprocess_snapshot_radiation requires ENERGY_GROUPS_NUM >= 4");

namespace
{
using namespace imc_postprocess_tde;

constexpr double kGamma = 5.0 / 3.0;
constexpr double kMuMp = 0.6 * 1.6726e-24;
double SpecificHeatF() { return CG::boltzmann_constant / ((kGamma - 1.0) * kMuMp); }

SnapshotRadiationInfo Info(SnapshotRadiationType type, size_t snapshotGroups)
{
    SnapshotRadiationInfo info;
    info.type = type;
    info.snapshotGroups = snapshotGroups;
    info.tableGroups = 4;
    info.fromFile = true;
    return info;
}

SnapshotRadiationRequest Request(
    OpacityScaleMode scaling,
    FluxSourceFaceFlux faces,
    MissingRadiation missing = MissingRadiation::Auto,
    size_t relaxIterations = PostProcessIMC::kAutoTemperatureRelaxationIterations)
{
    SnapshotRadiationRequest request;
    request.scaling = scaling;
    request.faceFlux = faces;
    request.missingRadiation = missing;
    request.fluxSource = true;
    request.temperatureRelaxationIterations = relaxIterations;
    return request;
}

ComputationalCell3D Cell(double density, double temperature, double erad, double eg)
{
    ComputationalCell3D cell;
    cell.density = density;
    cell.temperature = temperature;
    cell.internal_energy = SpecificHeatF() * temperature;
    cell.Erad = erad;
    for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
        cell.Eg[g] = eg;
    return cell;
}

} // namespace

int main(int argc, char* argv[])
{
    int rank = 0;
#ifdef RICH_MPI
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#else
    (void)argc;
    (void)argv;
#endif
    std::ofstream metrics;
    if (rank == 0) {
        metrics.open("imc_postprocess_snapshot_radiation_metrics.txt");
        metrics << std::setprecision(17);
    }
    bool pass = true;
    auto check = [&](bool ok, std::string const& what) {
        if (rank == 0)
            std::cout << (ok ? "PASS " : "FAIL ") << what << std::endl;
        pass = pass && ok;
    };
    // True when `call` throws UniversalError whose message contains `text`.
    auto refuses = [](std::function<void()> const& call, std::string const& text) {
        try {
            call();
        } catch (UniversalError const& eo) {
            return eo.getErrorMessage().find(text) != std::string::npos;
        }
        return false;
    };

    try {
        using S = OpacityScaleMode;
        using F = FluxSourceFaceFlux;
        using M = MissingRadiation;

        // ---- 1. resolution ----------------------------------------------
        {
            auto const mg = Info(SnapshotRadiationType::Multigroup, 4);
            auto const grey = Info(SnapshotRadiationType::Grey, 0);
            auto const mismatch = Info(SnapshotRadiationType::GroupMismatch, 3);
            auto const none = Info(SnapshotRadiationType::None, 0);

            size_t const kAutoRelax = PostProcessIMC::kAutoTemperatureRelaxationIterations;
            size_t const kDefaultRelax = PostProcessIMC::kDefaultAutoTemperatureRelaxationIterations;

            auto r = ResolveSnapshotRadiation(mg, Request(S::Auto, F::Auto));
            check(r.scaling == S::None && r.faceFlux == F::HydroMultigroup && r.groupEnergyUsable &&
                  r.lteRadiation == M::Auto && r.temperatureRelaxationIterations == 0,
                  "multigroup auto: scaling none, hydro-multigroup faces, group energies usable, temp-relax 0");
            check(ResolveSnapshotRadiation(mg, Request(S::Auto, F::Auto, M::Auto, 6))
                      .temperatureRelaxationIterations == 6,
                  "multigroup allows explicit temperature-relaxation iterations");
            check(refuses([&] { ResolveSnapshotRadiation(mg, Request(S::Planck, F::Auto)); }, "opacity-scaling.mode planck"),
                  "multigroup refuses planck scaling");
            check(refuses([&] { ResolveSnapshotRadiation(mg, Request(S::Rosseland, F::Auto)); }, "opacity-scaling.mode rosseland"),
                  "multigroup refuses rosseland scaling");
            r = ResolveSnapshotRadiation(mg, Request(S::None, F::Hydro));
            check(r.scaling == S::None && r.faceFlux == F::Hydro && r.temperatureRelaxationIterations == 0,
                  "multigroup allows explicit none scaling and the grey hydro face flux");
            check(refuses([&] { ResolveSnapshotRadiation(mg, Request(S::Auto, F::Auto, M::ConserveEnergy)); },
                          "input.missing-radiation conserve-energy"),
                  "multigroup refuses missing-radiation");

            r = ResolveSnapshotRadiation(grey, Request(S::Auto, F::Auto));
            check(r.scaling == S::None && r.faceFlux == F::Hydro && !r.groupEnergyUsable &&
                  r.temperatureRelaxationIterations == kDefaultRelax,
                  "grey auto: none scaling, hydro faces, auto temp-relax enabled (" +
                  std::to_string(kDefaultRelax) + " iterations)");
            r = ResolveSnapshotRadiation(grey, Request(S::Planck, F::Auto));
            check(r.scaling == S::Planck && r.temperatureRelaxationIterations == 0,
                  "grey explicit planck scaling disables auto temp-relax");
            r = ResolveSnapshotRadiation(grey, Request(S::Rosseland, F::CellAverage));
            check(r.scaling == S::Rosseland && r.faceFlux == F::CellAverage &&
                  r.temperatureRelaxationIterations == 0,
                  "grey allows rosseland scaling and cell-average faces (auto temp-relax 0)");
            r = ResolveSnapshotRadiation(grey, Request(S::Auto, F::Auto, M::Auto, 0));
            check(r.scaling == S::None && r.faceFlux == F::Hydro &&
                  r.temperatureRelaxationIterations == 0,
                  "grey allows explicit temperature-relaxation.iterations=0 override");
            r = ResolveSnapshotRadiation(grey, Request(S::Planck, F::Auto, M::Auto, 4));
            check(r.scaling == S::Planck && r.temperatureRelaxationIterations == 4,
                  "grey explicit planck with explicit temp-relax iterations respects override");
            check(refuses([&] { ResolveSnapshotRadiation(grey, Request(S::Auto, F::HydroMultigroup)); },
                          "flux-source.face-flux hydro-multigroup"),
                  "grey refuses hydro-multigroup faces");
            check(refuses([&] { ResolveSnapshotRadiation(grey, Request(S::Auto, F::Auto, M::GasTemperature)); },
                          "input.missing-radiation gas-temperature"),
                  "grey refuses missing-radiation");

            r = ResolveSnapshotRadiation(mismatch, Request(S::Auto, F::Auto));
            check(r.scaling == S::None && r.faceFlux == F::Hydro && !r.groupEnergyUsable &&
                  r.temperatureRelaxationIterations == kDefaultRelax,
                  "group mismatch auto: none scaling, hydro faces, auto temp-relax enabled");
            r = ResolveSnapshotRadiation(mismatch, Request(S::Planck, F::Auto));
            check(r.scaling == S::Planck && r.temperatureRelaxationIterations == 0,
                  "group mismatch explicit planck disables auto temp-relax");
            check(refuses([&] { ResolveSnapshotRadiation(mismatch, Request(S::Auto, F::HydroMultigroup)); },
                          "flux-source.face-flux hydro-multigroup"),
                  "group mismatch refuses hydro-multigroup faces");

            r = ResolveSnapshotRadiation(none, Request(S::Auto, F::Auto));
            check(r.scaling == S::None && r.faceFlux == F::Hydro && r.lteRadiation == M::ConserveEnergy &&
                  r.groupEnergyUsable && r.temperatureRelaxationIterations == kDefaultRelax,
                  "no radiation auto: LTE conserve-energy, none scaling, hydro faces, auto temp-relax enabled");
            r = ResolveSnapshotRadiation(none, Request(S::Planck, F::HydroMultigroup, M::GasTemperature));
            check(r.scaling == S::Planck && r.faceFlux == F::HydroMultigroup &&
                  r.lteRadiation == M::GasTemperature && r.temperatureRelaxationIterations == 0,
                  "no radiation: scaling, faces and LTE mode are the user's choice");

            SnapshotRadiationRequest noSource = Request(S::Auto, F::Auto);
            noSource.fluxSource = false;
            check(ResolveSnapshotRadiation(mg, noSource).faceFlux == F::Hydro &&
                  ResolveSnapshotRadiation(mg, noSource).temperatureRelaxationIterations == 0,
                  "without the flux source multigroup resolves face flux to hydro and temp-relax to 0");
            check(ResolveSnapshotRadiation(grey, noSource).temperatureRelaxationIterations == 0,
                  "without the flux source grey auto temp-relax resolves to 0");

            SnapshotRadiationInfo greySingleGroup = grey;
            greySingleGroup.tableGroups = 1;
            check(ResolveSnapshotRadiation(greySingleGroup, Request(S::Auto, F::Auto))
                      .temperatureRelaxationIterations == 0,
                  "single-group table resolves auto temp-relax to 0");

            // CLI default & parsing checks for auto temperature-relaxation options
            PostProcessIMC::PostProcessConfig cliCfg;
            check(cliCfg.opacityScaling.mode == S::Auto &&
                  cliCfg.temperatureRelaxation.iterations == kAutoRelax &&
                  cliCfg.temperatureRelaxation.packetsPerIteration == 0 &&
                  cliCfg.temperatureRelaxation.cerFlux == PostProcessIMC::TemperatureRelaxationCerFlux::Auto,
                  "PostProcessConfig defaults: opacity=auto, temp-relax iters=auto, packets=0(auto), cer-flux=auto");
            std::string arg0 = "test", arg1 = "--temperature-relaxation.iterations", arg2 = "0",
                        arg3 = "--temperature-relaxation.packets-per-iteration", arg4 = "123456";
            char* argvZero[] = {arg0.data(), arg1.data(), arg2.data(), arg3.data(), arg4.data()};
            check(PostProcessIMC::ParseCommandLine(5, argvZero, cliCfg, rank) == PostProcessIMC::CommandLineAction::Run &&
                  cliCfg.temperatureRelaxation.iterations == 0 &&
                  cliCfg.temperatureRelaxation.packetsPerIteration == 123456,
                  "CLI parses explicit --temperature-relaxation.iterations 0 and packets-per-iteration");
            std::string argAuto = "auto";
            char* argvAuto[] = {arg0.data(), arg1.data(), argAuto.data()};
            check(PostProcessIMC::ParseCommandLine(3, argvAuto, cliCfg, rank) == PostProcessIMC::CommandLineAction::Run &&
                  cliCfg.temperatureRelaxation.iterations == kAutoRelax,
                  "CLI parses --temperature-relaxation.iterations auto");
            std::string argBad = "-1";
            char* argvBad[] = {arg0.data(), arg1.data(), argBad.data()};
            check(PostProcessIMC::ParseCommandLine(3, argvBad, cliCfg, rank) == PostProcessIMC::CommandLineAction::Error,
                  "CLI rejects negative --temperature-relaxation.iterations");
        }

        // ---- 2. classification -------------------------------------------
        {
            double const eqShare = 1.0 / static_cast<double>(ENERGY_GROUPS_NUM);
            std::vector<ComputationalCell3D> cells = {Cell(1e-10, 1e5, 1.0, eqShare), Cell(1e-10, 1e5, 1.0, eqShare)};
            auto info = ClassifySnapshotRadiation(cells, kNotASnapshotFile, ENERGY_GROUPS_NUM);
            check(info.type == SnapshotRadiationType::Multigroup && info.snapshotGroups == ENERGY_GROUPS_NUM && !info.fromFile,
                  "built snapshot with E_g is multigroup with the table's groups");
            info = ClassifySnapshotRadiation(cells, 3, ENERGY_GROUPS_NUM);
            check(info.type == SnapshotRadiationType::GroupMismatch && info.snapshotGroups == 3,
                  "a file with 3 groups against a multigroup table is a group mismatch");
            cells = {Cell(1e-10, 1e5, 1.0, 0.0), Cell(1e-10, 1e5, 0.0, 0.0)};
            check(ClassifySnapshotRadiation(cells, kNotASnapshotFile, ENERGY_GROUPS_NUM).type == SnapshotRadiationType::Grey,
                  "E_rad without E_g is grey");
            cells = {Cell(1e-10, 1e5, 0.0, 0.0)};
            check(ClassifySnapshotRadiation(cells, 0, ENERGY_GROUPS_NUM).type == SnapshotRadiationType::None,
                  "no radiation anywhere is none");
            cells = {Cell(1e-10, 1e5, 0.0, eqShare)};
            check(refuses([&] { ClassifySnapshotRadiation(cells, kNotASnapshotFile, ENERGY_GROUPS_NUM); }, "no E_rad"),
                  "E_g without E_rad is refused");
            cells = {Cell(1e-10, 1e5, 1.0, eqShare * 1.2)};
            check(refuses([&] { ClassifySnapshotRadiation(cells, kNotASnapshotFile, ENERGY_GROUPS_NUM); },
                          "E_rad is not the sum of the group energies"),
                  "a multigroup snapshot whose E_rad is not the sum of E_g is refused");
            cells = {Cell(1e-10, 1e5, 1.0, eqShare * 1.2)};
            check(ClassifySnapshotRadiation(cells, 3, ENERGY_GROUPS_NUM).type == SnapshotRadiationType::GroupMismatch,
                  "the sum check applies only when the groups match the table");

            std::string const perRank = "imc_postprocess_snapshot_radiation_output/per_rank.h5";
            std::string const root = "imc_postprocess_snapshot_radiation_output/root.h5";
            if (rank == 0) {
                std::filesystem::create_directories("imc_postprocess_snapshot_radiation_output");
                {
                    HDF5Writer writer(perRank);
                    for (int g = 0; g < 3; ++g)
                        writer.WriteElement("/rank0/Eg_" + std::to_string(g), std::vector<double>{1.0, 2.0});
                    writer.WriteElement("/rank0/Erad", std::vector<double>{1.0, 2.0});
                }
                {
                    HDF5Writer writer(root);
                    for (int g = 0; g < 2; ++g)
                        writer.WriteElement("/Eg_" + std::to_string(g), std::vector<double>{1.0});
                }
            }
#ifdef RICH_MPI
            MPI_Barrier(MPI_COMM_WORLD);
#endif
            size_t const perRankGroups = CountSnapshotGroupDatasets(perRank, rank);
            size_t const rootGroups = CountSnapshotGroupDatasets(root, rank);
            size_t const missing = CountSnapshotGroupDatasets("synthetic-not-a-file", rank);
            if (rank == 0)
                metrics << "file_groups " << perRankGroups << " " << rootGroups << "\n";
            check(perRankGroups == 3, "per-rank file: 3 Eg datasets counted in /rank0");
            check(rootGroups == 2, "root-layout file: 2 Eg datasets counted");
            check(missing == kNotASnapshotFile, "a snapshot name that is not a file is reported as built");
        }

        // ---- 3. LTE radiation --------------------------------------------
        {
            IdealGas const idealGas(kGamma, SpecificHeatF(), 1.0, 0.0);
            EquationOfState const& eos = idealGas;  // the base declares the default tracer arguments
            double const a = CG::radiation_constant;
            // Group edges in erg (about 6 meV - 6 keV), wide enough to hold
            // the spectrum at these temperatures.
#if ENERGY_GROUPS_NUM == 4
            std::vector<double> const edges = {1e-14, 1e-12, 1e-11, 1e-10, 1e-8};
#else
            std::vector<double> edges(ENERGY_GROUPS_NUM + 1);
            for (size_t g = 0; g <= ENERGY_GROUPS_NUM; ++g) {
                double const t = static_cast<double>(g) / static_cast<double>(ENERGY_GROUPS_NUM);
                edges[g] = 1e-14 * std::pow(1e6, t);
            }
#endif
            // Radiation dominated (rho e ~ 20 erg/cm^3 vs aT^4 ~ 8e5) and gas
            // dominated (rho e ~ 2e12 vs aT^4 ~ 76).
            std::vector<ComputationalCell3D> cells = {Cell(1e-12, 1e5, 0.0, 0.0), Cell(1.0, 1e4, 0.0, 0.0)};
            std::vector<ComputationalCell3D> const snapshot = cells;
            LteRadiationSummary const summary =
                BuildLteRadiation(cells, eos, MissingRadiation::ConserveEnergy, edges);
            double worstEnergy = 0.0;
            double worstSplit = 0.0;
            bool cooled = true;
            for (size_t i = 0; i < cells.size(); ++i) {
                ComputationalCell3D const& c = cells[i];
                double const target = snapshot[i].density * snapshot[i].internal_energy;
                double const total = c.density * eos.dT2e(c.density, c.temperature) + a * std::pow(c.temperature, 4);
                worstEnergy = std::max(worstEnergy, std::abs(total - target) / target);
                cooled = cooled && c.temperature < snapshot[i].temperature &&
                         std::abs(c.Erad * c.density - a * std::pow(c.temperature, 4)) <=
                             1e-12 * a * std::pow(c.temperature, 4) &&
                         std::abs(c.internal_energy - eos.dT2e(c.density, c.temperature)) <= 1e-12 * c.internal_energy;
                double split = 0.0;
                for (size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
                    split += c.Eg[g];
                worstSplit = std::max(worstSplit, std::abs(split - c.Erad) / c.Erad);
            }
            if (rank == 0) {
                metrics << "lte_conserve_T " << cells[0].temperature << " " << cells[1].temperature << "\n";
                metrics << "lte_energy_rel_error " << worstEnergy << " " << summary.maxEnergyError << "\n";
            }
            check(worstEnergy < 1e-10 && summary.maxEnergyError < 1e-10,
                  "conserve-energy: rho e_gas(T) + a T^4 equals the snapshot rho e");
            check(cooled, "conserve-energy: T lowered, E_rad = aT^4/rho, internal energy from the EOS at T");
            check(worstSplit < 1e-12, "LTE E_g sums to E_rad");
            check(cells[0].temperature < 0.2 * snapshot[0].temperature &&
                      cells[1].temperature > (1.0 - 1e-6) * snapshot[1].temperature,
                  "radiation-dominated cell cools a lot, gas-dominated cell hardly at all");
            check(cells[1].Eg[0] < cells[1].Eg[1] && cells[1].Eg[ENERGY_GROUPS_NUM - 1] < 1e-20 * cells[1].Erad,
                  "LTE E_g follows the Planck spectrum at 1e4 K (peak near 2.4 eV, nothing at keV)");

            std::vector<ComputationalCell3D> kept = snapshot;
            BuildLteRadiation(kept, eos, MissingRadiation::GasTemperature, edges);
            check(kept[0].temperature == snapshot[0].temperature &&
                      std::abs(kept[0].Erad * kept[0].density - a * std::pow(1e5, 4)) <= 1e-12 * a * std::pow(1e5, 4),
                  "gas-temperature: T kept, E_rad = a T_gas^4 / rho");

            std::vector<ComputationalCell3D> bad = {Cell(1e-12, 1e5, 0.0, 0.0)};
            bad[0].internal_energy = 0.0;
            check(refuses([&] { BuildLteRadiation(bad, eos, MissingRadiation::ConserveEnergy, edges); },
                          "non-positive internal energy"),
                  "conserve-energy refuses a cell without internal energy");
        }
    } catch (UniversalError const& eo) {
        if (rank == 0)
            std::cout << "FAIL unexpected UniversalError: " << eo.getErrorMessage() << std::endl;
        pass = false;
    } catch (std::exception const& e) {
        if (rank == 0)
            std::cout << "FAIL unexpected exception: " << e.what() << std::endl;
        pass = false;
    }

    int passFlag = pass ? 1 : 0;
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &passFlag, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
    if (rank == 0) {
        metrics << "pass " << passFlag << "\n";
        std::cout << (passFlag ? "imc_postprocess_snapshot_radiation PASSED" : "imc_postprocess_snapshot_radiation FAILED")
                  << std::endl;
    }
#ifdef RICH_MPI
    MPI_Finalize();
#endif
    return passFlag ? 0 : 1;
}
