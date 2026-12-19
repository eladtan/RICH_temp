#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/newtonian/three_dimensional/hdsim_3d.hpp"
#include "source/newtonian/three_dimensional/simulation/Simulation.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/IndividualStep.hpp"
#include "source/misc/mesh_generator3D.hpp"
#include "source/newtonian/three_dimensional/LinearGauss3D.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/Hllc3D.hpp"
#include "source/misc/simple_io.hpp"
#include "source/newtonian/three_dimensional/eulerian_3d.hpp"
#include "source/newtonian/three_dimensional/default_cell_updater.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "source/newtonian/three_dimensional/ConditionExtensiveUpdater3D.hpp"
#include "source/newtonian/three_dimensional/CourantFriedrichsLewy.hpp"
#include "source/newtonian/three_dimensional/Ghost3D.hpp"
#include "source/Radiation/Diffusion.hpp"
#include "source/Radiation/DiffusionForce.hpp"
#include "source/newtonian/three_dimensional/simulation/steps/RadiationStep.hpp"
#include <fstream>
#include <iomanip>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <fenv.h>
#include <libgen.h>
#include <string.h>

// Problem 1: Krief & McClarren (2024) Test 2
// kappa_R = 100*(T/keV)^{-3}, kappa_P = 0.001*kappa_R
// u(T) = 6.860085e14*(T/keV)^4, rho=1, uniform grid
// T_bath(t) = 1.008038*(t/ns)^{1/3} keV

namespace
{
	size_t EnvironmentSize(char const* name, size_t fallback)
	{
		char const* value = std::getenv(name);
		if(value == nullptr || value[0] == '\0')
			return fallback;
		char* end = nullptr;
		unsigned long long const parsed = std::strtoull(value, &end, 10);
		if(end == value || *end != '\0' || parsed == 0)
			throw std::invalid_argument(std::string("Invalid positive integer in ") + name);
		return static_cast<size_t>(parsed);
	}

	bool EnvironmentFlag(char const* name)
	{
		char const* value = std::getenv(name);
		return value != nullptr && value[0] != '\0' && std::string(value) != "0";
	}

	std::string ParseIndividualMode()
	{
		char const* value = std::getenv("RICH_INDIVIDUAL_MODE");
		if(value == nullptr || value[0] == '\0')
			return std::string();
		std::string mode(value);
		if(mode == "global")
			return std::string();
		if(mode != "full" && mode != "full-variable" && mode != "partial")
			throw std::invalid_argument(
				"RICH_INDIVIDUAL_MODE must be 'global', 'full', 'full-variable', or 'partial'");
		return mode;
	}

	bool PrepareIndividualTerminalEvent(Simulation& simulation, double final_time)
	{
		IndividualTimeStepScheduler* scheduler =
			GetIndividualTimeStepScheduler(simulation);
		if(scheduler == nullptr || !scheduler->initialized())
			return true;

		long double const origin = static_cast<long double>(scheduler->timeOrigin());
		long double const quantum = static_cast<long double>(scheduler->timeQuantum());
		long double const target = static_cast<long double>(final_time);
		if(!(std::isfinite(origin) && std::isfinite(quantum) && quantum > 0 &&
			 std::isfinite(target)))
			throw std::runtime_error(
				"invalid individual timeline parameters for terminal clamp");
		if(target <= origin)
			return false;
		long double const relative_tick = (target - origin) / quantum;
		if(!(std::isfinite(relative_tick) && relative_tick >= 0) ||
		   relative_tick > static_cast<long double>(
			   std::numeric_limits<std::uint64_t>::max() - 4096))
			throw std::runtime_error(
				"requested final time is outside the individual tick timeline");
		std::uint64_t const terminal_tick = static_cast<std::uint64_t>(
			std::round(relative_tick));
		if(terminal_tick <= scheduler->currentTick())
			return false;
		scheduler->clampToTerminalTick(terminal_tick);
		return true;
	}
}

int main(void)
{
	feclearexcept(FE_ALL_EXCEPT);
	feenableexcept(FE_DIVBYZERO | FE_INVALID | FE_OVERFLOW);

	double const keV_K = 1.602176634e-9 / 1.380649e-16;

	// EOS: e = f * T^beta * rho^{-mu}, u = rho*e = f*T^beta*rho^{1-mu}
	// u(T) = 6.860085e14 * (T/keV_K)^4 => f = 6.860085e14/keV_K^4, beta=4, mu=0
	double const f_eos = 6.860085e14 / std::pow(keV_K, 4.0);
	IdealGas eos(1.4, f_eos, 4.0, 0.0);

	// Opacity: kappa_R = 100*(keV_K/T)^3
	// D = c/(3*kappa_R) = c*T^3/(300*keV_K^3)
	// kappa_P = 0.001*kappa_R = 0.1*keV_K^3*T^{-3}
	double const D0 = CG::speed_of_light / (300.0 * std::pow(keV_K, 3.0));
	double const planck0 = 0.1 * std::pow(keV_K, 3.0);
	PowerLawOpacity opacity(D0, 0, 3, planck0, 0, -3);

	size_t const Nx = EnvironmentSize("RICH_TEST_POINT_COUNT", 512);
	double const width = 0.2;
	double const dy = width / Nx;
	Vector3D ll(0, 0, 0), ur(width, dy, dy);
	Voronoi3D tess(ll, ur);

	std::vector<Vector3D> points = CartesianMesh(Nx, 1, 1, ll, ur);
	try {
		tess.Build(points);
	} catch (UniversalError const& eo) {
		reportError(eo);
		throw;
	}

	double const T_init = 1e-3 * keV_K;
	ComputationalCell3D init_cell;
	init_cell.density = 1.0;
	init_cell.temperature = T_init;
	init_cell.internal_energy = eos.dT2e(init_cell.density, init_cell.temperature,
		init_cell.tracers, ComputationalCell3D::tracerNames);
	init_cell.pressure = eos.de2p(init_cell.density, init_cell.internal_energy,
		init_cell.tracers, ComputationalCell3D::tracerNames);
	init_cell.Erad = CG::radiation_constant * std::pow(T_init, 4) / init_cell.density;

	std::vector<ComputationalCell3D> cells(tess.GetPointNo(), init_cell);

	Hllc3D rs;
	RigidWallGenerator3D ghost;
	LinearGauss3D interp(eos, ghost, true, 0.2, 0.25, 0.75);
	Eulerian3D pm;

	double const T_bath_init = 1.008038 * std::pow(1e-15 / 1e-9, 1.0 / 3.0) * keV_K;
	DiffusionSideBoundary D_boundary(T_bath_init);
	Diffusion diffusion(opacity, D_boundary, eos, std::vector<std::string>(),
		false, false, false);
	ZeroForce3D force;

	DefaultCellUpdater cu(false, 0, true, 0, &diffusion);

	RigidWallFlux3D rigidflux(rs);
	RegularFlux3D *regular_flux = new RegularFlux3D(rs);
	IsBoundaryFace3D *boundary_face = new IsBoundaryFace3D();
	IsBulkFace3D *bulk_face = new IsBulkFace3D();
	std::vector<std::pair<const ConditionActionFlux1::Condition3D *,
		const ConditionActionFlux1::Action3D *>> flux_vector;
	flux_vector.push_back({boundary_face, &rigidflux});
	flux_vector.push_back({bulk_face, regular_flux});
	ConditionActionFlux1 fc(flux_vector, interp);

	std::vector<std::pair<const ConditionExtensiveUpdater3D::Condition3D *,
		const ConditionExtensiveUpdater3D::Action3D *>> eu_sequence;
	ConditionExtensiveUpdater3D eu(eu_sequence);

	auto tsf = std::make_shared<CourantFriedrichsLewy>(0.25, 1, force);

	Simulation simulation(tess, cells, eos);
	simulation.SetTimeStepFunction(tsf);
	HDSim3D sim(tess, simulation.getCells(), simulation.getExtensives(), eos, simulation.getTracker(), pm, *tsf, fc, cu, eu, force,
		std::make_pair(ComputationalCell3D::tracerNames, ComputationalCell3D::stickerNames));

	double const tf = 1e-9;
	double old_dt = 1e-15;

	auto radStep = std::make_shared<RadiationStep>(tess, simulation.getCells(), simulation.getExtensives(),
		simulation.getTracker(),
#ifdef RICH_MPI
		nullptr,
#endif
		diffusion, true);
	simulation.addPhysics(radStep);
	simulation.SetTimeStep(old_dt);

	std::string const individual_mode_name = ParseIndividualMode();
	bool const individual_enabled = !individual_mode_name.empty();
	if(individual_enabled)
	{
		IndividualTimeStepOptions options;
		bool const synchronized = individual_mode_name == "full";
		bool const auto_partial = individual_mode_name == "partial";
		int constexpr start_bin = 10;
		options.maximum_bin = 20;
		options.initial_bin = options.maximum_bin;
		options.force_synchronized = synchronized;
		options.time_quantum = std::ldexp(old_dt, -start_bin);
		options.mesh_build_policy = auto_partial ?
			IndividualMeshBuildPolicy::AutoPartial :
			IndividualMeshBuildPolicy::FullReference;
		options.verify_partial_build = EnvironmentFlag(
			"RICH_VERIFY_PARTIAL_BUILD");
		EnableIndividualTimeSteps(simulation, options);

		if(EnvironmentFlag("RICH_TEST_SPARSE_INITIAL_BIN"))
		{
			if(synchronized)
				throw std::invalid_argument(
					"RICH_TEST_SPARSE_INITIAL_BIN requires variable individual timesteps");
			IndividualTimeStepScheduler* scheduler =
				GetIndividualTimeStepScheduler(simulation);
			scheduler->initialize(simulation.getCells(), simulation.GetTime(),
							  simulation.GetTimeStep());
			std::vector<CellTimeState>& states = scheduler->states();
			if(states.empty())
				throw std::logic_error(
					"RICH_TEST_SPARSE_INITIAL_BIN requires at least one cell");
			CellTimeState& sparse_state = states[states.size() / 2];
			if(sparse_state.time_bin < 2)
				throw std::invalid_argument(
					"RICH_TEST_SPARSE_INITIAL_BIN requires initial time bin >= 2");
			sparse_state.time_bin = static_cast<std::uint8_t>(
				sparse_state.time_bin - 2);
			sparse_state.end_tick = std::uint64_t(1) << sparse_state.time_bin;
		}
	}

	size_t const maximum_cycles = EnvironmentSize(
		"RICH_TEST_MAX_CYCLES", std::numeric_limits<size_t>::max());

	while (simulation.GetTime() < tf &&
		   simulation.GetCycle() < maximum_cycles)
	{
		double const t_now = std::max(simulation.GetTime(), 1e-15);
		double const T_bath = 1.008038 * std::pow(t_now / 1e-9, 1.0 / 3.0) * keV_K;
		D_boundary.SetTemperature(T_bath);

		try
		{
			if(individual_enabled)
			{
				if(!PrepareIndividualTerminalEvent(simulation, tf))
					break;
			}
			else
				simulation.SetTimeStep(old_dt);
			double const previous_time = simulation.GetTime();
			simulation.step();
			if(individual_enabled)
				old_dt = simulation.GetTime() - previous_time;
			else
			{
				double new_dt = radStep->suggestTimeStep();
				new_dt = std::min(std::max(1e-15, simulation.GetTime() * 1e-3), new_dt);
				old_dt = new_dt;
			}
		}
		catch (UniversalError const &eo)
		{
			reportError(eo);
			throw;
		}

		std::cout << "\nCycle " << simulation.GetCycle() << " Time " << simulation.GetTime()
			<< " dt " << old_dt << "\n" << std::endl;
	}

	const char *artifact_dir = getenv("THUNDER_ARTIFACT_DIR");
	std::string dir_path;
	if(artifact_dir && artifact_dir[0] != '\0')
	{
		dir_path = artifact_dir;
	}
	else
	{
		char cwd_buf[4096];
		getcwd(cwd_buf, sizeof(cwd_buf));
		dir_path = cwd_buf;
	}
	std::string profile_path = dir_path + "/marshak_profile.txt";

	{
		std::vector<Vector3D> const final_points =
			CommittedGeneratorPoints(simulation);
		size_t const N = final_points.size();
		std::vector<size_t> idx(N);
		std::iota(idx.begin(), idx.end(), 0);
		std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
			return final_points[a].x < final_points[b].x;
		});

		auto const& final_cells = simulation.getCells();
		std::ofstream out(profile_path);
		out << std::scientific << std::setprecision(12);
		for (size_t i = 0; i < N; ++i)
		{
			size_t const k = idx[i];
			double const Trad = std::pow(final_cells[k].Erad * final_cells[k].density
				/ CG::radiation_constant, 0.25);
			out << final_points[k].x << " "
				<< final_cells[k].temperature << " "
				<< Trad << "\n";
		}
	}

	{
		std::ofstream pf(dir_path + "/problem_number.txt");
		pf << "1\n";
	}

	std::cout << "Done" << std::endl;
	return 0;
}
