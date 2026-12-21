#include "source/3D/tessellation/voronoi/Voronoi3D.hpp"
#include "source/misc/mesh_generator3D.hpp"
#include "source/misc/universal_error.hpp"
#include "source/misc/utils.hpp"
#include "source/newtonian/common/ideal_gas.hpp"
#include "source/newtonian/three_dimensional/ConditionActionFlux1.hpp"
#include "source/newtonian/three_dimensional/Ghost3D.hpp"
#include "source/newtonian/three_dimensional/Hllc3D.hpp"
#include "source/newtonian/three_dimensional/LinearGauss3D.hpp"
#include "source/newtonian/three_dimensional/MassTransferTracker.hpp"
#include "source/newtonian/three_dimensional/PassiveFateTracers.hpp"
#include "source/newtonian/three_dimensional/default_cell_updater.hpp"
#include "source/newtonian/three_dimensional/default_extensive_updater.hpp"
#include "source/newtonian/three_dimensional/eulerian_3d.hpp"
#include "source/newtonian/three_dimensional/simulation/IndividualTimeStep.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef RICH_MPI
#include <mpi.h>
#include "source/mpi/mpi_commands.hpp"
#endif

namespace
{

void AssertTrue(bool cond, std::string const& msg)
{
	if(!cond)
		throw std::runtime_error("ASSERTION FAILED: " + msg);
}

bool SameDoubleBits(double a, double b)
{
	std::uint64_t ua = 0;
	std::uint64_t ub = 0;
	std::memcpy(&ua, &a, sizeof(ua));
	std::memcpy(&ub, &b, sizeof(ub));
	return ua == ub;
}

bool SameConservedBits(Conserved3D const& a, Conserved3D const& b)
{
	if(!SameDoubleBits(a.mass, b.mass) ||
	   !SameDoubleBits(a.momentum.x, b.momentum.x) ||
	   !SameDoubleBits(a.momentum.y, b.momentum.y) ||
	   !SameDoubleBits(a.momentum.z, b.momentum.z) ||
	   !SameDoubleBits(a.energy, b.energy) ||
	   !SameDoubleBits(a.internal_energy, b.internal_energy) ||
	   !SameDoubleBits(a.Erad, b.Erad) ||
	   !SameDoubleBits(a.Erad_dt, b.Erad_dt) ||
	   !SameDoubleBits(a.Erad_dt_dt, b.Erad_dt_dt))
		return false;
	for(std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
		if(!SameDoubleBits(a.Eg[g], b.Eg[g]))
			return false;
	for(std::size_t tr = 0; tr < MAX_TRACERS; ++tr)
		if(!SameDoubleBits(a.tracers[tr], b.tracers[tr]))
			return false;
	return true;
}

double GlobalSumDouble(double local_val)
{
	double res = local_val;
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &res, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
	return res;
}

std::uint64_t GlobalSumU64(std::uint64_t local_val)
{
	std::uint64_t res = local_val;
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &res, 1, MPI_UINT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
	return res;
}

int GlobalMinInt(int local_val)
{
	int res = local_val;
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &res, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
#endif
	return res;
}

std::size_t GeometricCellID(
	Vector3D const& pos,
	Vector3D const& ll,
	Vector3D const& ur,
	std::size_t nx,
	std::size_t ny,
	std::size_t nz)
{
	double const fx = (pos.x - ll.x) / (ur.x - ll.x) * static_cast<double>(nx) - 0.5;
	double const fy = (pos.y - ll.y) / (ur.y - ll.y) * static_cast<double>(ny) - 0.5;
	double const fz = (pos.z - ll.z) / (ur.z - ll.z) * static_cast<double>(nz) - 0.5;
	std::size_t const ix = static_cast<std::size_t>(std::clamp<long long>(std::llround(fx), 0, static_cast<long long>(nx - 1)));
	std::size_t const iy = static_cast<std::size_t>(std::clamp<long long>(std::llround(fy), 0, static_cast<long long>(ny - 1)));
	std::size_t const iz = static_cast<std::size_t>(std::clamp<long long>(std::llround(fz), 0, static_cast<long long>(nz - 1)));
	return 1 + ix + nx * (iy + ny * iz);
}

void BuildCartesianVoronoi(
	Voronoi3D& tess,
	Vector3D const& ll,
	Vector3D const& ur,
	std::size_t nx,
	std::size_t ny,
	std::size_t nz,
	bool periodic,
	int rank)
{
	std::vector<Vector3D> points;
	if(rank == 0)
		points = CartesianMesh(nx, ny, nz, ll, ur);
#ifdef RICH_MPI
	points = MPI_Spread(points, 0, MPI_COMM_WORLD);
#endif
	if(periodic)
		tess.SetPeriodic(true, true, true);
#ifdef RICH_MPI
	tess.BuildParallel(points);
#else
	tess.Build(points);
#endif
}

void InitUniformExtensives(
	Tessellation3D const& tess,
	std::vector<ComputationalCell3D> const& cells,
	std::vector<Conserved3D>& extensives)
{
	std::size_t const n = tess.GetPointNo();
	extensives.resize(n);
	for(std::size_t i = 0; i < n; ++i)
	{
		double const m = cells[i].density * tess.GetVolume(i);
		extensives[i].mass = m;
		extensives[i].momentum = cells[i].velocity * m;
		extensives[i].internal_energy = cells[i].internal_energy * m;
		extensives[i].energy = extensives[i].internal_energy +
			0.5 * ScalarProd(cells[i].velocity, cells[i].velocity) * m;
		extensives[i].Erad = 0.0;
		extensives[i].Erad_dt = 0.0;
		extensives[i].Erad_dt_dt = 0.0;
		for(std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
			extensives[i].Eg[g] = 0.0;
		extensives[i].tracers.fill(0.0);
		for(std::size_t tr = 0; tr < ComputationalCell3D::tracerNames.size(); ++tr)
			extensives[i].tracers[tr] = cells[i].tracers[tr] * m;
	}
}

void BuildConstantAdvectionFluxes(
	Tessellation3D const& tess,
	double rho0,
	Vector3D const& rel_vel,
	double p0,
	double e0,
	std::vector<Conserved3D>& fluxes)
{
	std::size_t const nfaces = tess.GetTotalFacesNumber();
	fluxes.assign(nfaces, Conserved3D());
	for(std::size_t f = 0; f < nfaces; ++f)
	{
		auto const nb = tess.GetFaceNeighbors(f);
		Vector3D const n_hat = normalize(tess.GetMeshPoint(nb.second) - tess.GetMeshPoint(nb.first));
		double const vn = ScalarProd(rel_vel, n_hat);
		Conserved3D fl;
		fl.mass = rho0 * vn;
		fl.momentum = rel_vel * fl.mass + n_hat * p0;
		fl.internal_energy = 0.0;
		fl.energy = (e0 + 0.5 * ScalarProd(rel_vel, rel_vel) + p0 / rho0) * fl.mass;
		fluxes[f] = fl;
	}
}

// ============================================================================
// Test 1: Uniform Advection (ALE Moving Faces + RK2 stage_weight + Open BCs)
// ============================================================================
struct ParityDigest
{
	double adv_total_mass = 0.0;
	std::array<double, MassTransferTracker::kFateCount> adv_class_mass{};
	double adv_mean_dx = 0.0;
	double adv_bnd_outflow = 0.0;
	double vortex_matrix_mean = 0.0;
	double vortex_mc_mean = 0.0;
	double vortex_mixing_var = 0.0;
	double vortex_mixing_ent = 0.0;
	double individual_transferred_mass = 0.0;
};

void TestUniformAdvection(int rank, int nprocs, ParityDigest& digest)
{
	ComputationalCell3D::tracerNames.clear();
	ComputationalCell3D::stickerNames.clear();
	PassiveFateTracers::Reset();

	Vector3D const ll(0.0, 0.0, 0.0);
	Vector3D const ur(1.0, 1.0, 1.0);
	std::size_t const nx = 8, ny = 4, nz = 4;

	Voronoi3D tess(ll, ur);
	BuildCartesianVoronoi(tess, ll, ur, nx, ny, nz, true, rank);

	IdealGas eos(5.0 / 3.0);
	double const rho0 = 2.0;
	double const p0 = 1.0;
	Vector3D const v_fluid(1.0, 0.0, 0.0);
	Vector3D const w_face(0.3, 0.0, 0.0); // Moving-face ALE frame: v_rel = (0.7, 0, 0)
	Vector3D const v_rel = v_fluid - w_face;
	double const e0 = static_cast<EquationOfState const&>(eos).dp2e(rho0, p0);

	std::size_t const n_owned = tess.GetPointNo();
	std::vector<ComputationalCell3D> cells(n_owned);
	std::unordered_map<std::uint64_t, double> init_cell_masses;
	for(std::size_t i = 0; i < n_owned; ++i)
	{
		Vector3D const pos = tess.GetMeshPoint(i);
		cells[i].ID = GeometricCellID(pos, ll, ur, nx, ny, nz);
		cells[i].density = rho0;
		cells[i].pressure = p0;
		cells[i].internal_energy = e0;
		cells[i].velocity = v_fluid;
		init_cell_masses[static_cast<std::uint64_t>(cells[i].ID)] = rho0 * tess.GetVolume(i);
	}
#ifdef RICH_MPI
	MPI_exchange_data(tess, cells, true);
#endif

	std::vector<Conserved3D> ext_ctrl;
	InitUniformExtensives(tess, cells, ext_ctrl);
	std::vector<Conserved3D> ext_tracked = ext_ctrl;

	std::vector<Conserved3D> fluxes;
	BuildConstantAdvectionFluxes(tess, rho0, v_rel, p0, e0, fluxes);
	std::vector<Vector3D> const face_vel(tess.GetTotalFacesNumber(), w_face);
	std::vector<Vector3D> const point_vel(n_owned, w_face);
	std::vector<std::pair<ComputationalCell3D, ComputationalCell3D>> const dummy_interp;

	// Seed 64 tracers per cell with deterministic geometric fate classes
	std::size_t const n_per_cell = 64;
	MassTransferTracker tracker(0x13579bdf2468ace0ULL);
	tracker.setRecordMatrixLedger(true);
	tracker.setAutoCommit(false);
	tracker.seedTracersUniformPerCell(tess, cells, ext_tracked, n_per_cell,
		[](std::size_t /*idx*/, ComputationalCell3D const& c, std::size_t /*k*/) -> MassFateClass
		{
			return static_cast<MassFateClass>(c.ID % MassTransferTracker::kFateCount);
		});

	MassBudgetSummary const budget_init = tracker.computeGlobalMassBudget();
	double const total_hydro_mass_init = GlobalSumDouble(
		std::accumulate(ext_tracked.begin(), ext_tracked.end(), 0.0,
			[](double acc, Conserved3D const& c) { return acc + c.mass; }));
	AssertTrue(std::abs(budget_init.total_mass - total_hydro_mass_init) / total_hydro_mass_init < 1e-14,
		"UniformAdvection initial tracer mass != hydro mass");

	DefaultExtensiveUpdater eu_ctrl;
	DefaultExtensiveUpdater eu_tracked;
	eu_tracked.SetMassTransferTracker(&tracker);
	eu_tracked.SetMassTransferStageWeight(0.5); // Test RK2 0.5 + 0.5 stage weighting

	double const dt = 0.02;
	std::size_t const n_steps = 20;
	for(std::size_t step = 0; step < n_steps; ++step)
	{
		double const t = static_cast<double>(step) * dt;
		// Two 0.5-weighted stages inside one committed transaction (models RK2!)
		std::vector<Conserved3D> ctrl_mid = ext_ctrl;
		eu_ctrl(fluxes, tess, dt, cells, ctrl_mid, t, face_vel, point_vel, dummy_interp);
		eu_ctrl(fluxes, tess, dt, cells, ctrl_mid, t + dt, face_vel, point_vel, dummy_interp);
		for(std::size_t i = 0; i < n_owned; ++i)
			ext_ctrl[i] = 0.5 * (ext_ctrl[i] + ctrl_mid[i]);

		tracker.beginTransaction();
		std::vector<Conserved3D> tracked_mid = ext_tracked;
		eu_tracked(fluxes, tess, dt, cells, tracked_mid, t, face_vel, point_vel, dummy_interp);
		eu_tracked(fluxes, tess, dt, cells, tracked_mid, t + dt, face_vel, point_vel, dummy_interp);
		for(std::size_t i = 0; i < n_owned; ++i)
			ext_tracked[i] = 0.5 * (ext_tracked[i] + tracked_mid[i]);
		tracker.commitTransaction(t, dt);
	}

	// Verify 0 bit differences between tracker-OFF and tracker-ON hydro extensives
	for(std::size_t i = 0; i < n_owned; ++i)
		AssertTrue(SameConservedBits(ext_ctrl[i], ext_tracked[i]),
			"UniformAdvection: attaching MassTransferTracker altered hydro extensives!");

	MassBudgetSummary const budget_end = tracker.computeGlobalMassBudget();
	AssertTrue(budget_end.active_tracer_count == nx * ny * nz * n_per_cell,
		"UniformAdvection: periodic active tracer count mismatch");
	AssertTrue(budget_end.exited_tracer_count == 0,
		"UniformAdvection: unexpected boundary exit on periodic mesh");
	AssertTrue(std::abs(budget_end.total_mass - budget_init.total_mass) / budget_init.total_mass < 1e-14,
		"UniformAdvection: total mass conservation violated");
	for(std::size_t c = 0; c < MassTransferTracker::kFateCount; ++c)
	{
		AssertTrue(std::abs(budget_end.total_class_mass[c] - budget_init.total_class_mass[c]) / budget_init.total_mass < 1e-14,
			"UniformAdvection: class-resolved mass conservation violated");
	}

	std::uint64_t const total_mpi_mig = GlobalSumU64(tracker.stats().mpi_migrated_tracers);
	if(nprocs > 1)
		AssertTrue(total_mpi_mig > 0, "UniformAdvection: expected cross-rank MPI tracer migration on np > 1");

	// Verify exact 1D +x lattice trajectory on every single tracer & unwrapped mean displacement <dx>
	double const dx_cell = (ur.x - ll.x) / static_cast<double>(nx);
	double local_dx_sum = 0.0;
	double local_m_sum = 0.0;
	for(MassTracer const& tr : tracker.tracers())
	{
		std::uint64_t const p0_id = tr.parent_cell_id - 1ULL;
		std::uint64_t const h0_id = tr.host_cell_id - 1ULL;
		std::size_t const pix = static_cast<std::size_t>(p0_id % nx);
		std::size_t const piy = static_cast<std::size_t>((p0_id / nx) % ny);
		std::size_t const piz = static_cast<std::size_t>(p0_id / (nx * ny));
		std::size_t const hix = static_cast<std::size_t>(h0_id % nx);
		std::size_t const hiy = static_cast<std::size_t>((h0_id / nx) % ny);
		std::size_t const hiz = static_cast<std::size_t>(h0_id / (nx * ny));
		AssertTrue(hiy == piy && hiz == piz,
			"UniformAdvection: unexpected transverse tracer hop in y/z");
		AssertTrue(((pix + static_cast<std::size_t>(tr.hop_count)) % nx) == hix,
			"UniformAdvection: tracer host ix inconsistent with +x hop_count");
		double const dx_unwrapped = static_cast<double>(tr.hop_count) * dx_cell;
		local_dx_sum += tr.mass * dx_unwrapped;
		local_m_sum += tr.mass;
	}
	double const mean_dx = GlobalSumDouble(local_dx_sum) / GlobalSumDouble(local_m_sum);
	double const expected_dx = v_rel.x * dt * static_cast<double>(n_steps); // 0.7 * 0.4 = 0.28
	AssertTrue(std::abs(mean_dx - expected_dx) < 0.01,
		"UniformAdvection: mean tracer displacement mismatch: got " + std::to_string(mean_dx) +
		", expected " + std::to_string(expected_dx));

	// Verify exact forward-backward matrix duality on periodic advection
	std::unordered_map<std::uint64_t, double> term_ind;
	for(std::size_t i = 0; i < n_owned; ++i)
		term_ind[static_cast<std::uint64_t>(cells[i].ID)] = (tess.GetMeshPoint(i).x >= 0.5) ? 1.0 : 0.0;
	std::unordered_map<std::uint64_t, double> const back_ind = tracker.propagateBackward(term_ind, 0.0);
	std::unordered_map<std::uint64_t, double> const fwd_mass = tracker.propagateForwardExtensive(init_cell_masses, 0.0, 0.0);
	double lhs_local = 0.0;
	double rhs_local = 0.0;
	for(auto const& kv : init_cell_masses)
		lhs_local += kv.second * back_ind.at(kv.first);
	for(auto const& kv : term_ind)
		rhs_local += fwd_mass.at(kv.first) * kv.second;
	double const duality_err = std::abs(GlobalSumDouble(lhs_local) - GlobalSumDouble(rhs_local)) / budget_init.total_mass;
	AssertTrue(duality_err < 1e-13, "UniformAdvection: forward-backward duality error = " + std::to_string(duality_err));

	// Part 1B: Non-periodic open boundary inflow/outflow + boundary exit tracking
	Voronoi3D open_tess(ll, ur);
	BuildCartesianVoronoi(open_tess, ll, ur, nx, ny, nz, false, rank);
	std::size_t const n_open = open_tess.GetPointNo();
	std::vector<ComputationalCell3D> open_cells(n_open);
	for(std::size_t i = 0; i < n_open; ++i)
	{
		Vector3D const pos = open_tess.GetMeshPoint(i);
		open_cells[i].ID = GeometricCellID(pos, ll, ur, nx, ny, nz);
		open_cells[i].density = rho0;
		open_cells[i].pressure = p0;
		open_cells[i].internal_energy = e0;
		open_cells[i].velocity = v_fluid;
	}
#ifdef RICH_MPI
	MPI_exchange_data(open_tess, open_cells, true);
#endif
	std::vector<Conserved3D> open_ext;
	InitUniformExtensives(open_tess, open_cells, open_ext);
	std::vector<Conserved3D> open_fluxes;
	BuildConstantAdvectionFluxes(open_tess, rho0, v_fluid, p0, e0, open_fluxes);
	std::vector<Vector3D> const open_zero_fvel(open_tess.GetTotalFacesNumber(), Vector3D(0.0, 0.0, 0.0));
	std::vector<Vector3D> const open_zero_pvel(n_open, Vector3D(0.0, 0.0, 0.0));

	MassTransferTracker open_tracker(0xabcdef0123456789ULL);
	open_tracker.setAutoCommit(true);
	open_tracker.seedTracersUniformPerCell(open_tess, open_cells, open_ext, 32);
	MassBudgetSummary const open_init = open_tracker.computeGlobalMassBudget();

	DefaultExtensiveUpdater open_eu;
	open_eu.SetMassTransferTracker(&open_tracker);
	double const open_dt = 0.025;
	std::size_t const open_steps = 12;
	for(std::size_t s = 0; s < open_steps; ++s)
		open_eu(open_fluxes, open_tess, open_dt, open_cells, open_ext,
			static_cast<double>(s) * open_dt, open_zero_fvel, open_zero_pvel, dummy_interp);

	MassBudgetSummary const open_end = open_tracker.computeGlobalMassBudget();
	AssertTrue(open_end.active_tracer_count + open_end.exited_tracer_count == open_init.active_tracer_count,
		"OpenBoundary: tracer count not conserved across boundary exits");
	AssertTrue(open_end.exited_tracer_count > 0,
		"OpenBoundary: expected tracers to exit +x boundary");
	AssertTrue(std::abs(open_end.total_mass - open_init.total_mass) / open_init.total_mass < 1e-14,
		"OpenBoundary: active + exited tracer mass not conserved");
	for(MassTracer const& ex : open_tracker.exitedTracers())
	{
		AssertTrue(ex.status == static_cast<std::uint8_t>(MassTracerStatus::ExitedBoundary),
			"OpenBoundary: exited tracer status invalid");
		AssertTrue(ex.exit_boundary_tag == 1u, "OpenBoundary: expected +x boundary tag (1)");
		AssertTrue(std::abs(ex.exit_position.x - 1.0) < 1e-10, "OpenBoundary: exit position x != 1.0");
	}
	double const total_bnd_out = GlobalSumDouble(open_tracker.stats().total_boundary_outflow_mass);
	double const total_bnd_in = GlobalSumDouble(open_tracker.stats().total_boundary_inflow_mass);
	double const analytic_bnd_mass = rho0 * v_fluid.x * 1.0 * (open_dt * static_cast<double>(open_steps));
	AssertTrue(std::abs(total_bnd_out - analytic_bnd_mass) / analytic_bnd_mass < 1e-13,
		"OpenBoundary: recorded boundary outflow mass mismatch");
	AssertTrue(std::abs(total_bnd_in - analytic_bnd_mass) / analytic_bnd_mass < 1e-13,
		"OpenBoundary: recorded boundary inflow mass mismatch");

	digest.adv_total_mass = budget_end.total_mass;
	digest.adv_class_mass = budget_end.total_class_mass;
	digest.adv_mean_dx = mean_dx;
	digest.adv_bnd_outflow = total_bnd_out;

	if(rank == 0)
	{
		std::cout << std::setprecision(12)
			<< "[PASS] Test 1 (Uniform Advection ALE + RK2 + Open Boundary)"
			<< " | total_mass=" << budget_end.total_mass
			<< " | mean_dx=" << mean_dx << " (expected=" << expected_dx << ")"
			<< " | duality_err=" << duality_err
			<< " | mpi_migrated=" << total_mpi_mig
			<< " | bnd_exited_tracers=" << open_end.exited_tracer_count
			<< " | bnd_outflow_mass=" << total_bnd_out
			<< " | hydro_bitwise=EXACT" << std::endl;
	}
}

// ============================================================================
// Test 2: Circulating 3D Vortex (MC vs Transposed Matrix + Sub-Cell Mixing)
// ============================================================================
void TestCirculatingVortex(int rank, int nprocs, ParityDigest& digest)
{
	std::vector<std::string> const base_names{"Entropy"};
	std::vector<std::string> const fate_names{
		"fate_cap", "fate_esc", "fate_inj", "fate_int", "fate_ret", "fate_unk"};
	ComputationalCell3D::tracerNames = PassiveFateTracers::BuildSortedTracerNames(base_names, fate_names);
	ComputationalCell3D::stickerNames.clear();
	PassiveFateTracers::Configure(ComputationalCell3D::tracerNames);

	auto find_tracer = [](std::string const& name) -> std::size_t
	{
		auto it = binary_find(ComputationalCell3D::tracerNames.begin(),
			ComputationalCell3D::tracerNames.end(), name);
		AssertTrue(it != ComputationalCell3D::tracerNames.end(), "Missing tracer " + name);
		return static_cast<std::size_t>(it - ComputationalCell3D::tracerNames.begin());
	};
	std::size_t const ent_idx = find_tracer("Entropy");
	std::array<std::size_t, MassTransferTracker::kFateCount> fate_idx{
		find_tracer("fate_cap"), find_tracer("fate_esc"), find_tracer("fate_inj"),
		find_tracer("fate_int"), find_tracer("fate_ret"), find_tracer("fate_unk")};
	std::size_t const ret_idx = fate_idx[static_cast<std::size_t>(MassFateClass::Ret)];
	std::size_t const esc_idx = fate_idx[static_cast<std::size_t>(MassFateClass::Esc)];

	Vector3D const ll(0.0, 0.0, 0.0);
	Vector3D const ur(1.0, 1.0, 0.25);
	std::size_t const nx = 8, ny = 8, nz = 2;

	Voronoi3D tess(ll, ur);
	BuildCartesianVoronoi(tess, ll, ur, nx, ny, nz, false, rank);

	IdealGas eos(5.0 / 3.0);
	std::size_t const n_owned = tess.GetPointNo();
	std::vector<ComputationalCell3D> cells(n_owned);
	constexpr double kPi = 3.14159265358979323846;

	std::unordered_map<std::uint64_t, double> init_cell_masses;
	std::unordered_map<std::uint64_t, double> init_ret_masses;
	for(std::size_t i = 0; i < n_owned; ++i)
	{
		Vector3D const p = tess.GetMeshPoint(i);
		cells[i].ID = GeometricCellID(p, ll, ur, nx, ny, nz);
		cells[i].density = 1.0;
		double const vx = 0.6 * std::sin(kPi * p.x) * std::cos(kPi * p.y);
		double const vy = -0.6 * std::cos(kPi * p.x) * std::sin(kPi * p.y);
		cells[i].velocity = Vector3D(vx, vy, 0.0);
		cells[i].pressure = 5.0 + 0.09 * (std::cos(2.0 * kPi * p.x) + std::cos(2.0 * kPi * p.y));
		cells[i].internal_energy = static_cast<EquationOfState const&>(eos).dp2e(cells[i].density, cells[i].pressure);
		cells[i].tracers.fill(0.0);
		cells[i].tracers[ent_idx] = static_cast<EquationOfState const&>(eos).dp2s(cells[i].density, cells[i].pressure);
		bool const is_ret = (p.x < 0.5);
		cells[i].tracers[ret_idx] = is_ret ? 1.0 : 0.0;
		cells[i].tracers[esc_idx] = is_ret ? 0.0 : 1.0;

		double const m = cells[i].density * tess.GetVolume(i);
		init_cell_masses[static_cast<std::uint64_t>(cells[i].ID)] = m;
		init_ret_masses[static_cast<std::uint64_t>(cells[i].ID)] = m * cells[i].tracers[ret_idx];
	}
#ifdef RICH_MPI
	MPI_exchange_data(tess, cells, true);
#endif

	std::vector<Conserved3D> extensives;
	InitUniformExtensives(tess, cells, extensives);

	Hllc3D rs;
	RigidWallGenerator3D ghost;
	LinearGauss3D interp(eos, ghost, true, 0.2, 0.25, 0.75, false, fate_names);
	IsBoundaryFace3D is_bnd;
	IsBulkFace3D is_bulk;
	RegularFlux3D reg_flux(rs);
	RigidWallFlux3D wall_flux(rs);
	std::vector<std::pair<ConditionActionFlux1::Condition3D const*, ConditionActionFlux1::Action3D const*>> seq{
		{&is_bnd, &wall_flux},
		{&is_bulk, &reg_flux}
	};
	ConditionActionFlux1 flux_calc(seq, interp);
	DefaultCellUpdater cu(false, 0.0, false, 0.0, nullptr);
	DefaultExtensiveUpdater eu;

	MassTransferTracker tracker(0x20260404deadbeefULL);
	tracker.setRecordMatrixLedger(true);
	tracker.setAutoCommit(false);
	tracker.seedTracersFromFateFractions(tess, cells, extensives, 64, fate_idx);
	eu.SetMassTransferTracker(&tracker);

	MassBudgetSummary const budget_init = tracker.computeGlobalMassBudget();
	std::vector<Vector3D> const zero_fvel(tess.GetTotalFacesNumber(), Vector3D(0.0, 0.0, 0.0));
	std::vector<Vector3D> const zero_pvel(n_owned, Vector3D(0.0, 0.0, 0.0));
	std::vector<Conserved3D> fluxes;
	std::vector<std::pair<ComputationalCell3D, ComputationalCell3D>> face_vals;

	double const dt = 0.015;
	std::size_t const n_steps = 25;
	for(std::size_t s = 0; s < n_steps; ++s)
	{
		double const t = static_cast<double>(s) * dt;
		flux_calc.Calculate(fluxes, tess, zero_fvel, cells, extensives, eos, t, dt, face_vals);
		tracker.beginTransaction();
		eu(fluxes, tess, dt, cells, extensives, t, zero_fvel, zero_pvel, face_vals);
		tracker.commitTransaction(t, dt);
		cu(cells, eos, tess, extensives);
#ifdef RICH_MPI
		MPI_exchange_data(tess, cells, true);
#endif
	}

	MassBudgetSummary const budget_end = tracker.computeGlobalMassBudget();
	AssertTrue(std::abs(budget_end.total_mass - budget_init.total_mass) / budget_init.total_mass < 1e-13,
		"CirculatingVortex: total mass conservation violated");
	AssertTrue(budget_end.exited_tracer_count == 0,
		"CirculatingVortex: rigid-wall box should have 0 boundary exits");

	// Terminal indicator: upper half of the vortex box (y > 0.5)
	std::unordered_map<std::uint64_t, double> terminal_ind;
	std::unordered_map<std::uint64_t, double> ones_ind;
	double local_euler_ret_mass = 0.0;
	for(std::size_t i = 0; i < n_owned; ++i)
	{
		std::uint64_t const cid = static_cast<std::uint64_t>(cells[i].ID);
		terminal_ind[cid] = (tess.GetMeshPoint(i).y > 0.5) ? 1.0 : 0.0;
		ones_ind[cid] = 1.0;
		local_euler_ret_mass += extensives[i].tracers[ret_idx];
	}

	// Exact constant-field backward preservation
	std::unordered_map<std::uint64_t, double> const back_ones = tracker.propagateBackward(ones_ind, 1.0);
	double max_ones_err = 0.0;
	for(auto const& kv : init_cell_masses)
		max_ones_err = std::max(max_ones_err, std::abs(back_ones.at(kv.first) - 1.0));
	AssertTrue(max_ones_err < 1e-13, "CirculatingVortex: backward constant preservation failed");

	// Forward-backward adjoint duality
	std::unordered_map<std::uint64_t, double> const back_term = tracker.propagateBackward(terminal_ind, 0.0);
	std::unordered_map<std::uint64_t, double> const fwd_total = tracker.propagateForwardExtensive(init_cell_masses, 0.0, 0.0);
	std::unordered_map<std::uint64_t, double> const fwd_ret = tracker.propagateForwardExtensive(init_ret_masses, 0.0, 0.0);
	double lhs_loc = 0.0, rhs_loc = 0.0, fwd_ret_sum_loc = 0.0;
	for(auto const& kv : init_cell_masses)
		lhs_loc += kv.second * back_term.at(kv.first);
	for(auto const& kv : terminal_ind)
	{
		rhs_loc += fwd_total.at(kv.first) * kv.second;
		fwd_ret_sum_loc += fwd_ret.at(kv.first);
	}
	double const duality_err = std::abs(GlobalSumDouble(lhs_loc) - GlobalSumDouble(rhs_loc)) / budget_init.total_mass;
	AssertTrue(duality_err < 1e-13, "CirculatingVortex: forward-backward duality error = " + std::to_string(duality_err));

	// Total Eulerian fate_ret mass vs forward matrix fate_ret mass vs MC tracer fate_ret mass
	double const euler_ret_mass = GlobalSumDouble(local_euler_ret_mass);
	double const matrix_ret_mass = GlobalSumDouble(fwd_ret_sum_loc);
	double const mc_ret_mass = budget_end.total_class_mass[static_cast<std::size_t>(MassFateClass::Ret)];
	AssertTrue(std::abs(euler_ret_mass - matrix_ret_mass) / budget_init.total_mass < 1e-13,
		"CirculatingVortex: Eulerian vs matrix fate_ret total mass mismatch");
	AssertTrue(std::abs(mc_ret_mass - matrix_ret_mass) / budget_init.total_mass < 1e-13,
		"CirculatingVortex: MC vs matrix fate_ret total mass mismatch");

	// Step 4.4 quantitative sub-cell mixing audit: MC tracers vs exact transposed matrix
	SubCellMixingMetrics const mix = tracker.computeSubCellMixingMetrics(init_cell_masses, terminal_ind, 0.0, 0.05);
	AssertTrue(std::abs(mix.mc_weighted_mean - mix.matrix_weighted_mean) < 0.015,
		"CirculatingVortex: MC weighted mean diverged from exact transposed matrix");
	AssertTrue(mix.mixing_variance > 0.005 && mix.mixing_entropy_bits > 0.02,
		"CirculatingVortex: expected measurable sub-cell mixing in circulating flow");
	AssertTrue(mix.rms_cell_diff < 2.0 * mix.expected_binomial_rms + 1e-3,
		"CirculatingVortex: MC cell RMS exceeded binomial sampling expectation");

	std::uint64_t const mpi_mig = GlobalSumU64(tracker.stats().mpi_migrated_tracers);
	if(nprocs > 1)
		AssertTrue(mpi_mig > 0, "CirculatingVortex: expected cross-rank tracer migration on np > 1");

	digest.vortex_matrix_mean = mix.matrix_weighted_mean;
	digest.vortex_mc_mean = mix.mc_weighted_mean;
	digest.vortex_mixing_var = mix.mixing_variance;
	digest.vortex_mixing_ent = mix.mixing_entropy_bits;

	if(rank == 0)
	{
		std::cout << std::setprecision(10)
			<< "[PASS] Test 2 (Circulating 3D Vortex + Step 4.4 Mixing Audit)"
			<< " | matrix_mean=" << mix.matrix_weighted_mean
			<< " | mc_mean=" << mix.mc_weighted_mean
			<< " | rms_diff=" << mix.rms_cell_diff
			<< " (binomial_exp=" << mix.expected_binomial_rms << ")"
			<< " | mix_var=" << mix.mixing_variance
			<< " | mix_entropy_bits=" << mix.mixing_entropy_bits
			<< " | mixed_mass_frac=" << mix.mixed_mass_fraction
			<< " | duality_err=" << duality_err
			<< " | mpi_migrated=" << mpi_mig << std::endl;
	}
	PassiveFateTracers::Reset();
}

// ============================================================================
// Test 3: AMR Split, MPI-Aware AMR Merge/Removal, and Density-Floor Addition
// ============================================================================
void TestAMRSplitMergeAndFloor(int rank, int nprocs)
{
	ComputationalCell3D::tracerNames.clear();
	ComputationalCell3D::stickerNames.clear();
	PassiveFateTracers::Reset();

	Vector3D const ll(0.0, 0.0, 0.0);
	Vector3D const ur(1.0, 1.0, 1.0);
	std::size_t const nx = 6, ny = 4, nz = 4;

	Voronoi3D tess(ll, ur);
	BuildCartesianVoronoi(tess, ll, ur, nx, ny, nz, false, rank);

	std::size_t const n_owned = tess.GetPointNo();
	std::vector<ComputationalCell3D> cells(n_owned);
	std::unordered_map<std::uint64_t, double> init_cell_masses;
	for(std::size_t i = 0; i < n_owned; ++i)
	{
		Vector3D const p = tess.GetMeshPoint(i);
		cells[i].ID = GeometricCellID(p, ll, ur, nx, ny, nz);
		cells[i].density = 1.5;
		cells[i].pressure = 1.0;
		cells[i].internal_energy = 1.0;
		cells[i].velocity = Vector3D(0.0, 0.0, 0.0);
		init_cell_masses[static_cast<std::uint64_t>(cells[i].ID)] = 1.5 * tess.GetVolume(i);
	}
#ifdef RICH_MPI
	MPI_exchange_data(tess, cells, true);
#endif
	std::vector<Conserved3D> extensives;
	InitUniformExtensives(tess, cells, extensives);

	MassTransferTracker tracker(0x3141592653589793ULL);
	tracker.setRecordMatrixLedger(true);
	tracker.setAutoCommit(false);
	std::size_t const n_per_cell = 100;
	tracker.seedTracersUniformPerCell(tess, cells, extensives, n_per_cell,
		[](std::size_t /*idx*/, ComputationalCell3D const& c, std::size_t k) -> MassFateClass
		{
			return ((c.ID + k) % 2 == 0) ? MassFateClass::Ret : MassFateClass::Esc;
		});
	MassBudgetSummary const budget_0 = tracker.computeGlobalMassBudget();

	// 3A. AMR Cell Split: split cell ID 10 (wherever it lives) into 3 children (20%, 30%, 50%)
	// with child 0 reusing parent ID 10 and children 1, 2 receiving new IDs 10001, 10002.
	std::uint64_t const split_parent_id = 10;
	std::vector<AMRSplitEvent> split_events;
	double split_parent_mass = 0.0;
	for(std::size_t i = 0; i < n_owned; ++i)
	{
		if(static_cast<std::uint64_t>(cells[i].ID) == split_parent_id)
		{
			split_parent_mass = extensives[i].mass;
			AMRSplitEvent ev;
			ev.parent_cell_id = split_parent_id;
			ev.parent_mass = split_parent_mass;
			ev.children.push_back(AMRSplitChild{split_parent_id, 0.20 * split_parent_mass, rank});
			ev.children.push_back(AMRSplitChild{10001ULL, 0.30 * split_parent_mass, rank});
			ev.children.push_back(AMRSplitChild{10002ULL, 0.50 * split_parent_mass, rank});
			split_events.push_back(ev);
		}
	}

	tracker.beginTransaction();
	tracker.recordAMRSplit(split_events, 0.1);
	tracker.commitTransaction(0.1, 0.0);

	MassBudgetSummary const budget_after_split = tracker.computeGlobalMassBudget();
	AssertTrue(budget_after_split.active_tracer_count == budget_0.active_tracer_count,
		"AMRSplit: active tracer count changed");
	AssertTrue(std::abs(budget_after_split.total_mass - budget_0.total_mass) / budget_0.total_mass < 1e-14,
		"AMRSplit: total mass not conserved");
	for(std::size_t c = 0; c < MassTransferTracker::kFateCount; ++c)
		AssertTrue(std::abs(budget_after_split.total_class_mass[c] - budget_0.total_class_mass[c]) / budget_0.total_mass < 1e-14,
			"AMRSplit: class-resolved mass not conserved");

	// Verify child distribution & parent_cell_id immutability
	std::array<std::uint64_t, 3> child_counts{0, 0, 0};
	for(MassTracer const& tr : tracker.tracers())
	{
		if(tr.parent_cell_id == split_parent_id)
		{
			if(tr.host_cell_id == split_parent_id) ++child_counts[0];
			else if(tr.host_cell_id == 10001ULL) ++child_counts[1];
			else if(tr.host_cell_id == 10002ULL) ++child_counts[2];
			else AssertTrue(false, "AMRSplit: tracer assigned to unexpected child ID");
		}
	}
	std::uint64_t const c0 = GlobalSumU64(child_counts[0]);
	std::uint64_t const c1 = GlobalSumU64(child_counts[1]);
	std::uint64_t const c2 = GlobalSumU64(child_counts[2]);
	AssertTrue(c0 + c1 + c2 == n_per_cell, "AMRSplit: missing split parent tracers");
	AssertTrue(c0 > 0 && c1 > 0 && c2 > 0, "AMRSplit: expected non-zero tracer counts in all 3 children");

	// 3B. MPI-Aware AMR Merge / Removal:
	// Choose a cell (preferring a cross-rank boundary cell on np > 1) and redistribute its mass
	// across one local neighbor (40%) and one remote-rank neighbor (60% on np > 1, or second local on np == 1).
	int local_has_cross = 0;
	std::uint64_t cand_removed_id = 0;
	double cand_removed_mass = 0.0;
	std::uint64_t cand_nb_local_id = 0;
	std::uint64_t cand_nb_remote_id = 0;
	int cand_nb_remote_rank = rank;

	std::size_t const pt_count = tess.getMeshPoints().size();
	std::vector<int> pt_owner(pt_count, -1);
	for(std::size_t i = 0; i < n_owned && i < pt_count; ++i)
		pt_owner[i] = rank;
#ifdef RICH_MPI
	{
		auto const& dup_procs = tess.GetDuplicatedProcs();
		auto const& ghost_idx = tess.GetGhostIndeces();
		for(std::size_t p = 0; p < dup_procs.size() && p < ghost_idx.size(); ++p)
			for(std::size_t g : ghost_idx[p])
				if(g < pt_count)
					pt_owner[g] = dup_procs[p];
	}
#endif

	for(std::size_t i = 0; i < n_owned && local_has_cross == 0; ++i)
	{
		if(static_cast<std::uint64_t>(cells[i].ID) == split_parent_id)
			continue;
		std::vector<std::size_t> nbs = tess.GetNeighbors(i);
		std::uint64_t found_local = 0;
		std::uint64_t found_remote = 0;
		int found_remote_rank = -1;
		for(std::size_t nb : nbs)
		{
			if(nb >= cells.size() || tess.IsPointOutsideBox(nb))
				continue;
			std::uint64_t const nb_id = static_cast<std::uint64_t>(cells[nb].ID);
			if(nb_id == split_parent_id)
				continue;
			if(nb < n_owned && found_local == 0)
				found_local = nb_id;
			else if(nb >= n_owned && nb < pt_count && pt_owner[nb] >= 0 && pt_owner[nb] != rank && found_remote == 0)
			{
				found_remote = nb_id;
				found_remote_rank = pt_owner[nb];
			}
		}
		if(found_local != 0 && found_remote != 0)
		{
			local_has_cross = 1;
			cand_removed_id = static_cast<std::uint64_t>(cells[i].ID);
			cand_removed_mass = extensives[i].mass;
			cand_nb_local_id = found_local;
			cand_nb_remote_id = found_remote;
			cand_nb_remote_rank = found_remote_rank;
		}
	}

	// Pick the lowest rank that found a cross-rank merge candidate (or rank 0 local fallback on np == 1)
	int const candidate_rank = (local_has_cross != 0) ? rank : nprocs;
	int const merge_owner_rank = GlobalMinInt(candidate_rank);
	std::vector<AMRMergeEvent> merge_events;
	if(merge_owner_rank < nprocs && rank == merge_owner_rank)
	{
		AMRMergeEvent mev;
		mev.removed_cell_id = cand_removed_id;
		mev.removed_mass = cand_removed_mass;
		mev.neighbors.push_back(AMRMergeNeighbor{cand_nb_local_id, 0.40 * cand_removed_mass, rank});
		mev.neighbors.push_back(AMRMergeNeighbor{cand_nb_remote_id, 0.60 * cand_removed_mass, cand_nb_remote_rank});
		merge_events.push_back(mev);
	}
	else if(merge_owner_rank >= nprocs && rank == 0)
	{
		// Single-rank fallback: pick two distinct local neighbors of a non-split cell
		for(std::size_t i = 0; i < n_owned; ++i)
		{
			if(static_cast<std::uint64_t>(cells[i].ID) == split_parent_id)
				continue;
			std::vector<std::size_t> nbs = tess.GetNeighbors(i);
			std::vector<std::uint64_t> valid_nbs;
			for(std::size_t nb : nbs)
			{
				if(nb < n_owned && static_cast<std::uint64_t>(cells[nb].ID) != split_parent_id)
					valid_nbs.push_back(static_cast<std::uint64_t>(cells[nb].ID));
			}
			if(valid_nbs.size() >= 2)
			{
				AMRMergeEvent mev;
				mev.removed_cell_id = static_cast<std::uint64_t>(cells[i].ID);
				mev.removed_mass = extensives[i].mass;
				mev.neighbors.push_back(AMRMergeNeighbor{valid_nbs[0], 0.40 * extensives[i].mass, rank});
				mev.neighbors.push_back(AMRMergeNeighbor{valid_nbs[1], 0.60 * extensives[i].mass, rank});
				merge_events.push_back(mev);
				break;
			}
		}
	}

	std::uint64_t const mig_before = GlobalSumU64(tracker.stats().mpi_migrated_tracers);
	tracker.beginTransaction();
	tracker.recordAMRMerge(merge_events, 0.2);
	tracker.commitTransaction(0.2, 0.0);
	std::uint64_t const mig_after = GlobalSumU64(tracker.stats().mpi_migrated_tracers);

	MassBudgetSummary const budget_after_merge = tracker.computeGlobalMassBudget();
	AssertTrue(budget_after_merge.active_tracer_count == budget_0.active_tracer_count,
		"AMRMerge: active tracer count changed");
	AssertTrue(std::abs(budget_after_merge.total_mass - budget_0.total_mass) / budget_0.total_mass < 1e-14,
		"AMRMerge: total mass not conserved");
	for(std::size_t c = 0; c < MassTransferTracker::kFateCount; ++c)
		AssertTrue(std::abs(budget_after_merge.total_class_mass[c] - budget_0.total_class_mass[c]) / budget_0.total_mass < 1e-14,
			"AMRMerge: class-resolved mass not conserved");
	if(nprocs > 1 && merge_owner_rank < nprocs)
		AssertTrue(mig_after > mig_before,
			"AMRMerge: expected MPI cross-rank tracer migration to remote merge neighbor");

	// 3C. Density-floor addition (strictly credited to MassFateClass::Unk) on a live non-removed cell
	double const floor_add_mass = 0.05;
	std::uint64_t const removed_id_local = merge_events.empty() ? 0ULL : merge_events[0].removed_cell_id;
	std::vector<DensityFloorEvent> floor_events;
	if(rank == 0 && n_owned > 0)
	{
		std::size_t floor_idx = 0;
		for(std::size_t i = 0; i < n_owned; ++i)
		{
			std::uint64_t const cid = static_cast<std::uint64_t>(cells[i].ID);
			if(cid != removed_id_local && cid != split_parent_id)
			{
				floor_idx = i;
				break;
			}
		}
		DensityFloorEvent fev;
		fev.cell_id = static_cast<std::uint64_t>(cells[floor_idx].ID);
		fev.pre_mass = extensives[floor_idx].mass;
		fev.added_mass = floor_add_mass;
		fev.spawn_unknown_tracers = false;
		floor_events.push_back(fev);
	}
	tracker.beginTransaction();
	tracker.recordDensityFloor(floor_events, 0.3);
	tracker.commitTransaction(0.3, 0.0);

	MassBudgetSummary const budget_after_floor = tracker.computeGlobalMassBudget();
	std::size_t const unk_slot = static_cast<std::size_t>(MassFateClass::Unk);
	AssertTrue(std::abs(budget_after_floor.floor_mass_added - floor_add_mass) < 1e-15,
		"DensityFloor: floor_mass_added mismatch");
	AssertTrue(std::abs((budget_after_floor.total_mass - budget_after_merge.total_mass) - floor_add_mass) < 1e-14,
		"DensityFloor: total mass did not increase by exact floor mass");
	AssertTrue(std::abs((budget_after_floor.total_class_mass[unk_slot] - budget_after_merge.total_class_mass[unk_slot]) - floor_add_mass) < 1e-14,
		"DensityFloor: 100% of floor mass must be credited to fate_unk");
	for(std::size_t c = 0; c < MassTransferTracker::kFateCount; ++c)
	{
		if(c == unk_slot) continue;
		AssertTrue(SameDoubleBits(budget_after_floor.total_class_mass[c], budget_after_merge.total_class_mass[c]),
			"DensityFloor: non-unknown fate class was modified by density floor!");
	}

	// Verify exact forward/backward matrix duality across Split + Merge + DensityFloor
	std::unordered_map<std::uint64_t, double> const fwd_total_no_floor =
		tracker.propagateForwardExtensive(init_cell_masses, 0.0, 0.0);
	std::unordered_map<std::uint64_t, double> const fwd_total_with_floor =
		tracker.propagateForwardExtensive(init_cell_masses, 0.0, 1.0);
	double sum_no_floor = 0.0;
	double sum_with_floor = 0.0;
	std::unordered_map<std::uint64_t, double> term_pattern;
	for(auto const& kv : fwd_total_no_floor)
	{
		sum_no_floor += kv.second;
		term_pattern[kv.first] = (kv.first % 3 == 0) ? 1.0 : 0.25;
	}
	for(auto const& kv : fwd_total_with_floor)
		sum_with_floor += kv.second;
	AssertTrue(fwd_total_no_floor.size() == nx * ny * nz + 1,
		"AMR+Floor: expected exact live cell count 97 after +2 split and -1 merge");
	AssertTrue(std::abs(sum_no_floor - budget_0.total_mass) / budget_0.total_mass < 1e-14,
		"AMR+Floor: forward no-floor mass not conserved: sum_no_floor=" + std::to_string(sum_no_floor) +
		" budget_0=" + std::to_string(budget_0.total_mass) +
		" fwd_size=" + std::to_string(fwd_total_no_floor.size()) +
		" init_size=" + std::to_string(init_cell_masses.size()) +
		" steps=" + std::to_string(tracker.committedSteps().size()));
	AssertTrue(std::abs((sum_with_floor - sum_no_floor) - floor_add_mass) < 1e-14,
		"AMR+Floor: forward floor_fraction=1 did not add exact floor mass");

	std::unordered_map<std::uint64_t, double> const back_pattern = tracker.propagateBackward(term_pattern, 0.0);
	double lhs_loc = 0.0;
	for(auto const& kv : init_cell_masses)
		lhs_loc += kv.second * back_pattern.at(kv.first);
	double rhs_global = 0.0;
	for(auto const& kv : fwd_total_no_floor)
		rhs_global += kv.second * term_pattern.at(kv.first);
	double const amr_duality_err = std::abs(GlobalSumDouble(lhs_loc) - rhs_global) / budget_0.total_mass;
	AssertTrue(amr_duality_err < 1e-14, "AMR+Floor: forward-backward duality failed");

	if(rank == 0)
	{
		std::cout << std::setprecision(10)
			<< "[PASS] Test 3 (AMR Split + MPI AMR Merge + Density Floor)"
			<< " | split_children=(" << c0 << "," << c1 << "," << c2 << ")"
			<< " | merge_mpi_migrated=" << (mig_after - mig_before)
			<< " | floor_to_unk=" << floor_add_mass
			<< " | duality_err=" << amr_duality_err << std::endl;
	}
}

// ============================================================================
// Test 4 & Test 5: Simulated RadiationStep Retry (Rollback) & Binary Checkpoint
// ============================================================================
void TestRetryRollbackAndCheckpoints(int rank, int nprocs)
{
	ComputationalCell3D::tracerNames.clear();
	ComputationalCell3D::stickerNames.clear();
	PassiveFateTracers::Reset();

	Vector3D const ll(0.0, 0.0, 0.0);
	Vector3D const ur(1.0, 1.0, 1.0);
	std::size_t const nx = 6, ny = 4, nz = 4;

	Voronoi3D tess(ll, ur);
	BuildCartesianVoronoi(tess, ll, ur, nx, ny, nz, true, rank);

	IdealGas eos(5.0 / 3.0);
	double const rho0 = 1.2;
	double const p0 = 1.0;
	Vector3D const v0(0.8, -0.3, 0.2);
	double const e0 = static_cast<EquationOfState const&>(eos).dp2e(rho0, p0);

	std::size_t const n_owned = tess.GetPointNo();
	std::vector<ComputationalCell3D> cells(n_owned);
	for(std::size_t i = 0; i < n_owned; ++i)
	{
		cells[i].ID = GeometricCellID(tess.GetMeshPoint(i), ll, ur, nx, ny, nz);
		cells[i].density = rho0;
		cells[i].pressure = p0;
		cells[i].internal_energy = e0;
		cells[i].velocity = v0;
	}
#ifdef RICH_MPI
	MPI_exchange_data(tess, cells, true);
#endif
	std::vector<Conserved3D> ext_a;
	InitUniformExtensives(tess, cells, ext_a);
	std::vector<Conserved3D> fluxes;
	BuildConstantAdvectionFluxes(tess, rho0, v0, p0, e0, fluxes);
	std::vector<Vector3D> const fvel(tess.GetTotalFacesNumber(), Vector3D(0.0, 0.0, 0.0));
	std::vector<Vector3D> const pvel(n_owned, Vector3D(0.0, 0.0, 0.0));
	std::vector<std::pair<ComputationalCell3D, ComputationalCell3D>> const dummy_interp;

	MassTransferTracker tracker_a(0xfeedfacecafebeefULL);
	tracker_a.setRecordMatrixLedger(true);
	tracker_a.setAutoCommit(false);
	tracker_a.seedTracersUniformPerCell(tess, cells, ext_a, 24);

	DefaultExtensiveUpdater eu_a;
	eu_a.SetMassTransferTracker(&tracker_a);
	double const dt = 0.02;

	// Advance 3 clean steps
	for(std::size_t s = 0; s < 3; ++s)
	{
		tracker_a.beginTransaction();
		eu_a(fluxes, tess, dt, cells, ext_a, static_cast<double>(s) * dt, fvel, pvel, dummy_interp);
		tracker_a.commitTransaction(static_cast<double>(s) * dt, dt);
	}

	// Snapshot full binary checkpoint before simulated RadiationStep retry
	std::vector<std::uint8_t> const snap_before = tracker_a.serializeCheckpoint();
	std::vector<Conserved3D> const ext_before = ext_a;

	// Create clean twin tracker_b restored from snap_before (will NOT undergo failed retry)
	MassTransferTracker tracker_b;
	tracker_b.deserializeCheckpoint(snap_before);
	AssertTrue(tracker_b.serializeCheckpoint() == snap_before,
		"Checkpoint in-memory deserialize mismatch before retry");

	// Simulate TWO failed RadiationStep candidate retries on tracker_a:
	// Stage hydro + density floor + AMR split, then rollback!
	for(int retry = 0; retry < 2; ++retry)
	{
		std::vector<Conserved3D> ext_cand = ext_before;
		tracker_a.beginTransaction();
		eu_a(fluxes, tess, dt * 1.5, cells, ext_cand, 3.0 * dt, fvel, pvel, dummy_interp);
		if(rank == 0 && n_owned > 0)
		{
			tracker_a.recordDensityFloor(
				DensityFloorEvent{static_cast<std::uint64_t>(cells[0].ID), ext_cand[0].mass, 0.123, false},
				3.0 * dt);
		}
		tracker_a.rollbackTransaction();

		std::vector<std::uint8_t> const snap_after_rb = tracker_a.serializeCheckpoint();
		AssertTrue(snap_after_rb == snap_before,
			"RollbackTransaction failed bitwise invariance on retry " + std::to_string(retry));
	}
	AssertTrue(tracker_a.rollbackCount() == 2, "Expected rollbackCount() == 2");

	// Now commit the accepted step on BOTH tracker_a (after rollbacks) and tracker_b (clean control)
	std::vector<Conserved3D> ext_b = ext_before;
	DefaultExtensiveUpdater eu_b;
	eu_b.SetMassTransferTracker(&tracker_b);

	tracker_a.beginTransaction();
	eu_a(fluxes, tess, dt, cells, ext_a, 3.0 * dt, fvel, pvel, dummy_interp);
	tracker_a.commitTransaction(3.0 * dt, dt);

	tracker_b.beginTransaction();
	eu_b(fluxes, tess, dt, cells, ext_b, 3.0 * dt, fvel, pvel, dummy_interp);
	tracker_b.commitTransaction(3.0 * dt, dt);

	std::vector<std::uint8_t> const bytes_a_step4 = tracker_a.serializeCheckpoint();
	std::vector<std::uint8_t> const bytes_b_step4 = tracker_b.serializeCheckpoint();
	AssertTrue(bytes_a_step4 == bytes_b_step4,
		"Post-retry committed state differed bitwise from clean control!");

	// Test 5: Save multi-rank binary checkpoint archive to disk, continue tracker_a 5 more steps,
	// reload tracker_c from disk and advance same 5 steps -> assert 0 byte differences!
	std::string const ckpt_path = "/tmp/rich_mass_transfer_tracker_test_np" + std::to_string(nprocs) + ".ckpt";
	tracker_a.saveCheckpointFile(ckpt_path);

	MassTransferTracker tracker_c;
	tracker_c.loadCheckpointFile(ckpt_path);
	AssertTrue(tracker_c.serializeCheckpoint() == bytes_a_step4,
		"Checkpoint file reload differed bitwise immediately after load!");

	DefaultExtensiveUpdater eu_c;
	eu_c.SetMassTransferTracker(&tracker_c);
	std::vector<Conserved3D> ext_c = ext_a;

	for(std::size_t s = 4; s < 9; ++s)
	{
		double const t = static_cast<double>(s) * dt;
		tracker_a.beginTransaction();
		eu_a(fluxes, tess, dt, cells, ext_a, t, fvel, pvel, dummy_interp);
		tracker_a.commitTransaction(t, dt);

		tracker_c.beginTransaction();
		eu_c(fluxes, tess, dt, cells, ext_c, t, fvel, pvel, dummy_interp);
		tracker_c.commitTransaction(t, dt);
	}

	std::vector<std::uint8_t> const final_a = tracker_a.serializeCheckpoint();
	std::vector<std::uint8_t> const final_c = tracker_c.serializeCheckpoint();
	AssertTrue(final_a == final_c,
		"Post-checkpoint continued evolution differed bitwise from uninterrupted run!");

#ifdef RICH_MPI
	MPI_Barrier(MPI_COMM_WORLD);
#endif
	if(rank == 0)
		std::remove(ckpt_path.c_str());

	if(rank == 0)
	{
		std::cout << "[PASS] Test 4 & 5 (Simulated RadiationStep Retry Rollback + Binary Checkpoint)"
			<< " | rollback_byte_diffs=0"
			<< " | post_retry_byte_diffs=0"
			<< " | checkpoint_bytes=" << bytes_a_step4.size()
			<< " | reload_5step_byte_diffs=0" << std::endl;
	}
}

// ============================================================================
// Test 6: DefaultExtensiveUpdater::UpdateIndividual (Streaming Partial,
//         local_deltas + MPI IndividualHydroDelta, and AllActiveIdentity Fast Path)
// ============================================================================
void TestIndividualExtensiveUpdaterPaths(int rank, int nprocs, ParityDigest& digest)
{
	ComputationalCell3D::tracerNames.clear();
	ComputationalCell3D::stickerNames.clear();
	PassiveFateTracers::Reset();

	Vector3D const ll(0.0, 0.0, 0.0);
	Vector3D const ur(1.0, 1.0, 1.0);
	std::size_t const nx = 6, ny = 4, nz = 4;

	Voronoi3D tess(ll, ur);
	BuildCartesianVoronoi(tess, ll, ur, nx, ny, nz, false, rank);

	IdealGas eos(5.0 / 3.0);
	double const rho0 = 1.5;
	double const p0 = 1.0;
	Vector3D const v0(0.9, 0.25, -0.15);
	double const e0 = static_cast<EquationOfState const&>(eos).dp2e(rho0, p0);

	std::size_t const n_owned = tess.GetPointNo();
	std::vector<ComputationalCell3D> cells(n_owned);
	std::unordered_map<std::uint64_t, double> init_masses;
	for(std::size_t i = 0; i < n_owned; ++i)
	{
		Vector3D const p = tess.GetMeshPoint(i);
		cells[i].ID = GeometricCellID(p, ll, ur, nx, ny, nz);
		cells[i].density = rho0;
		cells[i].pressure = p0;
		cells[i].internal_energy = e0;
		cells[i].velocity = v0;
		init_masses[static_cast<std::uint64_t>(cells[i].ID)] = rho0 * tess.GetVolume(i);
	}
#ifdef RICH_MPI
	MPI_exchange_data(tess, cells, true);
#endif
	std::vector<Conserved3D> base_ext;
	InitUniformExtensives(tess, cells, base_ext);

	std::vector<Conserved3D> fluxes;
	BuildConstantAdvectionFluxes(tess, rho0, v0, p0, e0, fluxes);
	std::vector<Vector3D> const fvel(tess.GetTotalFacesNumber(), Vector3D(0.0, 0.0, 0.0));
	std::vector<Vector3D> const pvel(n_owned, Vector3D(0.0, 0.0, 0.0));
	std::vector<std::pair<ComputationalCell3D, ComputationalCell3D>> const dummy_interp;

	double const dt_fast = 0.01;
	double const dt_slow = 0.02;

	// Build an IndividualStepContext with partial active mask (x < 0.5 active at dt_fast,
	// x >= 0.5 inactive at dt_slow) -> exercises cross-rank active/passive faces!
	std::size_t const total_pts = tess.GetTotalPointNumber();
	IndividualStepContext ctx_partial;
	ctx_partial.previous_event_time = 0.0;
	ctx_partial.event_time = dt_fast;
	ctx_partial.time_quantum = dt_fast;
	ctx_partial.anchor_time_step = dt_slow;
	ctx_partial.previous_event_tick = 0;
	ctx_partial.event_tick = 1;
	ctx_partial.active_mask.assign(total_pts, 0u);
	ctx_partial.cell_time_steps.assign(total_pts, dt_slow);
	ctx_partial.cell_time_bins.assign(total_pts, 1u);
	ctx_partial.primitive_ticks.assign(total_pts, 0);
	for(std::size_t i = 0; i < n_owned; ++i)
	{
		if(tess.GetMeshPoint(i).x < 0.5)
		{
			ctx_partial.active_mask[i] = 1u;
			ctx_partial.cell_time_steps[i] = dt_fast;
			ctx_partial.cell_time_bins[i] = 0u;
		}
	}
#ifdef RICH_MPI
	{
		unsigned char zero_u8 = 0u;
		double zero_d = dt_slow;
		std::uint64_t zero_tick = 0ULL;
		MPI_exchange_data(tess, ctx_partial.active_mask, true, 1, &zero_u8);
		MPI_exchange_data(tess, ctx_partial.cell_time_steps, true, 1, &zero_d);
		MPI_exchange_data(tess, ctx_partial.primitive_ticks, true, 1, &zero_tick);
	}
#endif

	// 6A. Streaming Partial Path (canonical_cells != nullptr, AllActiveIdentity = false)
	std::vector<ComputationalCell3D> canonical_cells_a(cells.begin(), cells.begin() + static_cast<std::ptrdiff_t>(n_owned));
	std::vector<Conserved3D> canonical_ext_a = base_ext;
	std::vector<Conserved3D> work_ext_a = base_ext;

	MassTransferTracker tracker_stream(0x55aa55aa11223344ULL);
	tracker_stream.setRecordMatrixLedger(true);
	tracker_stream.setAutoCommit(false);
	tracker_stream.seedTracersUniformPerCell(tess, cells, work_ext_a, 32);

	DefaultExtensiveUpdater eu_stream;
	eu_stream.SetAllActiveIdentity(false);
	eu_stream.SetMassTransferTracker(&tracker_stream);
	tracker_stream.beginTransaction();
	eu_stream.UpdateIndividual(fluxes, tess, ctx_partial, cells, work_ext_a, 0.0,
		fvel, pvel, dummy_interp, &canonical_cells_a, &canonical_ext_a);
	tracker_stream.commitTransaction(0.0, dt_fast);

	// 6B. Non-streaming local_deltas + MPI IndividualHydroDelta Path (canonical_cells == nullptr)
	std::vector<Conserved3D> work_ext_b = base_ext;
	MassTransferTracker tracker_deltas(0x55aa55aa11223344ULL);
	tracker_deltas.setRecordMatrixLedger(true);
	tracker_deltas.setAutoCommit(false);
	tracker_deltas.seedTracersUniformPerCell(tess, cells, work_ext_b, 32);

	DefaultExtensiveUpdater eu_deltas;
	eu_deltas.SetAllActiveIdentity(false);
	eu_deltas.SetMassTransferTracker(&tracker_deltas);
	tracker_deltas.beginTransaction();
	eu_deltas.UpdateIndividual(fluxes, tess, ctx_partial, cells, work_ext_b, 0.0,
		fvel, pvel, dummy_interp, nullptr, nullptr);
	tracker_deltas.commitTransaction(0.0, dt_fast);

	// Streaming partial vs local_deltas path must record IDENTICAL total interior + boundary masses!
	double const stream_int_m = GlobalSumDouble(tracker_stream.stats().total_interior_mass_transferred);
	double const deltas_int_m = GlobalSumDouble(tracker_deltas.stats().total_interior_mass_transferred);
	double const stream_bout_m = GlobalSumDouble(tracker_stream.stats().total_boundary_outflow_mass);
	double const deltas_bout_m = GlobalSumDouble(tracker_deltas.stats().total_boundary_outflow_mass);
	double const stream_bin_m = GlobalSumDouble(tracker_stream.stats().total_boundary_inflow_mass);
	double const deltas_bin_m = GlobalSumDouble(tracker_deltas.stats().total_boundary_inflow_mass);

	AssertTrue(stream_int_m > 0.0, "UpdateIndividual: expected positive interior mass transfer");
	AssertTrue(std::abs(stream_int_m - deltas_int_m) / stream_int_m < 1e-14,
		"UpdateIndividual: streaming vs local_deltas interior mass mismatch");
	AssertTrue(std::abs(stream_bout_m - deltas_bout_m) < 1e-14,
		"UpdateIndividual: streaming vs local_deltas boundary outflow mismatch");
	AssertTrue(std::abs(stream_bin_m - deltas_bin_m) < 1e-14,
		"UpdateIndividual: streaming vs local_deltas boundary inflow mismatch");

	// Verify exact cell-by-cell forward matrix mass equals actual hydro post-step extensive mass!
	std::unordered_map<std::uint64_t, double> const fwd_stream =
		tracker_stream.propagateForwardExtensive(init_masses, 1.0, 0.0);
	double max_cell_mass_err = 0.0;
	for(std::size_t i = 0; i < n_owned; ++i)
	{
		std::uint64_t const cid = static_cast<std::uint64_t>(cells[i].ID);
		max_cell_mass_err = std::max(max_cell_mass_err,
			std::abs(fwd_stream.at(cid) - work_ext_a[i].mass));
	}
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &max_cell_mass_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
	AssertTrue(max_cell_mass_err < 1e-13,
		"UpdateIndividual: matrix-propagated cell mass != hydro extensive mass (possible face double-count!): err=" +
		std::to_string(max_cell_mass_err));

	// 6C. All-Active Identity Fast Path (Branch 2A)
	IndividualStepContext ctx_all = ctx_partial;
	ctx_all.active_mask.assign(total_pts, 1u);
	ctx_all.cell_time_steps.assign(total_pts, dt_fast);
	ctx_all.cell_time_bins.assign(total_pts, 0u);

	std::vector<ComputationalCell3D> canonical_cells_c(cells.begin(), cells.begin() + static_cast<std::ptrdiff_t>(n_owned));
	std::vector<Conserved3D> canonical_ext_c = base_ext;
	std::vector<Conserved3D> work_ext_c = base_ext;

	MassTransferTracker tracker_fast(0x55aa55aa11223344ULL);
	tracker_fast.setRecordMatrixLedger(true);
	tracker_fast.setAutoCommit(false);
	tracker_fast.seedTracersUniformPerCell(tess, cells, work_ext_c, 32);

	DefaultExtensiveUpdater eu_fast;
	eu_fast.SetAllActiveIdentity(true);
	eu_fast.SetMassTransferTracker(&tracker_fast);
	tracker_fast.beginTransaction();
	eu_fast.UpdateIndividual(fluxes, tess, ctx_all, cells, work_ext_c, 0.0,
		fvel, pvel, dummy_interp, &canonical_cells_c, &canonical_ext_c);
	tracker_fast.commitTransaction(0.0, dt_fast);

	std::unordered_map<std::uint64_t, double> const fwd_fast =
		tracker_fast.propagateForwardExtensive(init_masses, 1.0, 0.0);
	double max_fast_err = 0.0;
	for(std::size_t i = 0; i < n_owned; ++i)
	{
		std::uint64_t const cid = static_cast<std::uint64_t>(cells[i].ID);
		max_fast_err = std::max(max_fast_err,
			std::abs(fwd_fast.at(cid) - work_ext_c[i].mass));
	}
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, &max_fast_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
	AssertTrue(max_fast_err < 1e-13,
		"UpdateIndividual(AllActiveIdentity): matrix mass != hydro mass: err=" + std::to_string(max_fast_err));

	std::uint64_t const ind_mpi_mig = GlobalSumU64(tracker_fast.stats().mpi_migrated_tracers);
	if(nprocs > 1)
		AssertTrue(ind_mpi_mig > 0, "UpdateIndividual: expected cross-rank tracer migration on np > 1");

	digest.individual_transferred_mass = stream_int_m;

	if(rank == 0)
	{
		std::cout << std::setprecision(12)
			<< "[PASS] Test 6 (UpdateIndividual: Streaming + IndividualHydroDelta + AllActiveIdentity)"
			<< " | partial_interior_mass=" << stream_int_m
			<< " | partial_cell_mass_err=" << max_cell_mass_err
			<< " | fast_cell_mass_err=" << max_fast_err
			<< " | fast_mpi_migrated=" << ind_mpi_mig << std::endl;
	}
}

} // namespace

int main(int argc, char** argv)
{
	int rank = 0;
	int nprocs = 1;
#ifdef RICH_MPI
	MPI_Init(&argc, &argv);
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
#else
	(void)argc;
	(void)argv;
#endif

	try
	{
		ParityDigest digest;
		TestUniformAdvection(rank, nprocs, digest);
		TestCirculatingVortex(rank, nprocs, digest);
		TestAMRSplitMergeAndFloor(rank, nprocs);
		TestRetryRollbackAndCheckpoints(rank, nprocs);
		TestIndividualExtensiveUpdaterPaths(rank, nprocs, digest);

		if(rank == 0)
		{
			std::cout << std::setprecision(15)
				<< "PARITY_DIGEST np=" << nprocs
				<< " adv_total_mass=" << digest.adv_total_mass
				<< " adv_mean_dx=" << digest.adv_mean_dx
				<< " adv_bnd_out=" << digest.adv_bnd_outflow
				<< " vortex_mat_mean=" << digest.vortex_matrix_mean
				<< " vortex_mc_mean=" << digest.vortex_mc_mean
				<< " vortex_mix_var=" << digest.vortex_mixing_var
				<< " vortex_mix_ent=" << digest.vortex_mixing_ent
				<< " ind_int_mass=" << digest.individual_transferred_mass
				<< " classes=[";
			for(std::size_t c = 0; c < MassTransferTracker::kFateCount; ++c)
				std::cout << (c > 0 ? "," : "") << digest.adv_class_mass[c];
			std::cout << "]" << std::endl;
			std::cout << "ALL MASS TRANSFER TRACKER CHECKS PASSED (np=" << nprocs << ")." << std::endl;
		}
	}
	catch(UniversalError const& eo)
	{
		reportError(eo);
#ifdef RICH_MPI
		MPI_Abort(MPI_COMM_WORLD, 1);
#endif
		return 1;
	}
	catch(std::exception const& ex)
	{
		std::cerr << "Rank " << rank << " FAILED: " << ex.what() << std::endl;
#ifdef RICH_MPI
		MPI_Abort(MPI_COMM_WORLD, 1);
#endif
		return 1;
	}

#ifdef RICH_MPI
	MPI_Finalize();
#endif
	return 0;
}
