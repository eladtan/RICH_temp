#include "QuadrupoleGravity3D.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include "../../misc/simple_io.hpp"
#include "VOLT/Host.hpp"
#ifdef RICH_MPI
#include <mpi.h>
#endif

namespace
{
	double LinearInterp(const vector<double> &x, const vector<double> &y, double xi, size_t &index)
	{
		if (xi <= x.front())
		{
			index = 1;
			return y.front();
		}
		if (xi >= x.back())
		{
			index = x.size() - 1;
			return y.back();
		}
		vector<double>::const_iterator it = std::upper_bound(x.begin(), x.end(), xi);
		if (it == x.begin())
		{
			index = 1;
			return y.front();
		}
		if (it == x.end())
		{
			index = x.size() - 1;
			return y.back();
		}
		index = static_cast<size_t>(it - x.begin());
		double const denom = x[index - 1] - x[index];
		if (denom == 0.0)
			return y[index];
		return y[index] + (xi - x[index]) * (y[index - 1] - y[index]) / denom;
	}

	double LinearInterp2(const vector<double> &x, const vector<double> &y, double xi, size_t index)
	{
		double const x_lo = x[index - 1];
		double const x_hi = x[index];
		double const x_clamped = std::min(std::max(xi, x_lo), x_hi);
		double const denom = x_hi - x_lo;
		if (!(denom > 0.0))
			return y[index];
		return y[index - 1] + (x_clamped - x_lo) * (y[index] - y[index - 1]) / denom;
	}

	double SafeInvR5(double r)
	{
		double const r5 = r * r * r * r * r;
		return (r5 >= std::numeric_limits<double>::min()) ? (1.0 / r5) : 0.0;
	}

	Vector3D CalcQuadGrad(vector<double> const& r_list, vector<double> const& Q20In, vector<double> const& Q21InR,
		vector<double> const& Q22InR, vector<double> const& Q20Out, vector<double> const& Q21OutR, vector<double> const& Q22OutR,
		vector<double> const& Q21InI, vector<double> const& Q22InI, vector<double> const& Q21OutI, vector<double> const& Q22OutI,
		Vector3D point)
	{
		Vector3D acc(0.0, 0.0, 0.0);
		size_t index = 1;
		double r = abs(point);
		if (!(r > 0.0))
			return acc;
		LinearInterp(r_list, Q20In, r, index);
		double small = 1e-5;
		double dx = small*(r_list[index] - r_list.at(index-1));
		if (!(dx > 0.0) || r <= dx)
			return acc;
		point.x += 0.5*dx;
		r = abs(point);
		double Phi = -LinearInterp2(r_list, Q20In, r, index)*(2 * point.z*point.z - point.x*point.x - point.y*point.y) * SafeInvR5(r);
		point.x -= dx;
		r = abs(point);
		Phi += LinearInterp2(r_list, Q20In, r, index)*(2 * point.z*point.z - point.x *point.x - point.y * point.y) * SafeInvR5(r);
		point.x += dx;
		r = abs(point);
		Phi -= LinearInterp2(r_list, Q20Out, r, index)*(2 * point.z*point.z - point.x * point.x - point.y * point.y);
		point.x -= dx;
		r = abs(point);
		Phi += LinearInterp2(r_list, Q20Out, r, index)*(2 * point.z*point.z - point.x * point.x - point.y * point.y);
		point.x += dx;
		r = abs(point);
		Phi += 2 * LinearInterp2(r_list, Q21InR, r, index)*point.x*point.z * SafeInvR5(r);
		point.x -= dx;
		r = abs(point);
		Phi -= 2 * LinearInterp2(r_list, Q21InR, r, index)*point.x*point.z * SafeInvR5(r);
		point.x += dx;
		r = abs(point);
		Phi += 2 * LinearInterp2(r_list, Q21InI, r, index)*point.y*point.z * SafeInvR5(r);
		point.x -= dx;
		r = abs(point);
		Phi -= 2 * LinearInterp2(r_list, Q21InI, r, index)*point.y*point.z * SafeInvR5(r);
		point.x += dx;
		r = abs(point);
		Phi += 2 * LinearInterp2(r_list, Q21OutR, r, index)*point.x*point.z;
		point.x -= dx;
		r = abs(point);
		Phi -= 2 * LinearInterp2(r_list, Q21OutR, r, index)*point.x*point.z;
		point.x += dx;
		r = abs(point);
		Phi += 2 * LinearInterp2(r_list, Q21OutI, r, index)*point.y*point.z;
		point.x -= dx;
		r = abs(point);
		Phi -= 2 * LinearInterp2(r_list, Q21OutI, r, index)*point.y*point.z;
		point.x += dx;
		r = abs(point);
		Phi -= 2 * LinearInterp2(r_list, Q22InR, r, index)*(point.x*point.x - point.y*point.y) * SafeInvR5(r);
		point.x -= dx;
		r = abs(point);
		Phi += 2 * LinearInterp2(r_list, Q22InR, r, index)*(point.x*point.x - point.y*point.y) * SafeInvR5(r);
		point.x += dx;
		r = abs(point);
		Phi -= 4 * LinearInterp2(r_list, Q22InI, r, index)*point.y*point.x * SafeInvR5(r);
		point.x -= dx;
		r = abs(point);
		Phi += 4 * LinearInterp2(r_list, Q22InI, r, index)*point.y*point.x * SafeInvR5(r);
		point.x += dx;
		r = abs(point);
		Phi -= 2 * LinearInterp2(r_list, Q22OutR, r, index)*(point.x*point.x - point.y*point.y);
		point.x -= dx;
		r = abs(point);
		Phi += 2 * LinearInterp2(r_list, Q22OutR, r, index)*(point.x*point.x - point.y*point.y);
		point.x += dx;
		r = abs(point);
		Phi -= 4 * LinearInterp2(r_list, Q22OutI, r, index)*point.y*point.x;
		point.x -= dx;
		r = abs(point);
		Phi += 4 * LinearInterp2(r_list, Q22OutI, r, index)*point.y*point.x;

		acc.x = Phi / dx;
		point.x += 0.5*dx;

		point.y += 0.5*dx;
		r = abs(point);
		double inv_r5 = SafeInvR5(r);
		Phi = -LinearInterp2(r_list, Q20In, r, index)*(2 * point.z*point.z - point.x * point.x - point.y * point.y) * inv_r5;
		Phi -= LinearInterp2(r_list, Q20Out, r, index)*(2 * point.z*point.z - point.x * point.x - point.y * point.y);
		Phi += 2 * LinearInterp2(r_list, Q21InR, r, index)*point.x*point.z * inv_r5;
		Phi += 2 * LinearInterp2(r_list, Q21InI, r, index)*point.y*point.z * inv_r5;
		Phi += 2 * LinearInterp2(r_list, Q21OutR, r, index)*point.x*point.z;
		Phi += 2 * LinearInterp2(r_list, Q21OutI, r, index)*point.y*point.z;
		Phi -= 2 * LinearInterp2(r_list, Q22InR, r, index)*(point.x*point.x - point.y*point.y) * inv_r5;
		Phi -= 4 * LinearInterp2(r_list, Q22InI, r, index)*point.y*point.x * inv_r5;
		Phi -= 2 * LinearInterp2(r_list, Q22OutR, r, index)*(point.x*point.x - point.y*point.y);
		Phi -= 4 * LinearInterp2(r_list, Q22OutI, r, index)*point.y*point.x;

		point.y -= dx;
		r = abs(point);
		inv_r5 = SafeInvR5(r);

		Phi += LinearInterp2(r_list, Q20In, r, index)*(2 * point.z*point.z - point.x * point.x - point.y * point.y) * inv_r5;
		Phi += LinearInterp2(r_list, Q20Out, r, index)*(2 * point.z*point.z - point.x * point.x - point.y * point.y);
		Phi -= 2 * LinearInterp2(r_list, Q21InR, r, index)*point.x*point.z * inv_r5;
		Phi -= 2 * LinearInterp2(r_list, Q21InI, r, index)*point.y*point.z * inv_r5;
		Phi -= 2 * LinearInterp2(r_list, Q21OutR, r, index)*point.x*point.z;
		Phi -= 2 * LinearInterp2(r_list, Q21OutI, r, index)*point.y*point.z;
		Phi += 2 * LinearInterp2(r_list, Q22InR, r, index)*(point.x*point.x - point.y*point.y) * inv_r5;
		Phi += 4 * LinearInterp2(r_list, Q22InI, r, index)*point.y*point.x * inv_r5;
		Phi += 2 * LinearInterp2(r_list, Q22OutR, r, index)*(point.x*point.x - point.y*point.y);
		Phi += 4 * LinearInterp2(r_list, Q22OutI, r, index)*point.y*point.x;
		acc.y = Phi / dx;
		point.y += 0.5*dx;

		point.z += 0.5*dx;
		r = abs(point);
		inv_r5 = SafeInvR5(r);
		Phi = -LinearInterp2(r_list, Q20In, r, index)*(2 * point.z*point.z - point.x * point.x - point.y * point.y) * inv_r5;
		Phi -= LinearInterp2(r_list, Q20Out, r, index)*(2 * point.z*point.z - point.x * point.x - point.y * point.y);
		Phi += 2 * LinearInterp2(r_list, Q21InR, r, index)*point.x*point.z * inv_r5;
		Phi += 2 * LinearInterp2(r_list, Q21InI, r, index)*point.y*point.z * inv_r5;
		Phi += 2 * LinearInterp2(r_list, Q21OutR, r, index)*point.x*point.z;
		Phi += 2 * LinearInterp2(r_list, Q21OutI, r, index)*point.y*point.z;
		Phi -= 2 * LinearInterp2(r_list, Q22InR, r, index)*(point.x*point.x - point.y*point.y) * inv_r5;
		Phi -= 4 * LinearInterp2(r_list, Q22InI, r, index)*point.y*point.x * inv_r5;
		Phi -= 2 * LinearInterp2(r_list, Q22OutR, r, index)*(point.x*point.x - point.y*point.y);
		Phi -= 4 * LinearInterp2(r_list, Q22OutI, r, index)*point.y*point.x;

		point.z -= dx;
		r = abs(point);
		inv_r5 = SafeInvR5(r);

		Phi += LinearInterp2(r_list, Q20In, r, index)*(2 * point.z*point.z - point.x * point.x - point.y * point.y) * inv_r5;
		Phi += LinearInterp2(r_list, Q20Out, r, index)*(2 * point.z*point.z - point.x * point.x - point.y * point.y);
		Phi -= 2 * LinearInterp2(r_list, Q21InR, r, index)*point.x*point.z * inv_r5;
		Phi -= 2 * LinearInterp2(r_list, Q21InI, r, index)*point.y*point.z * inv_r5;
		Phi -= 2 * LinearInterp2(r_list, Q21OutR, r, index)*point.x*point.z;
		Phi -= 2 * LinearInterp2(r_list, Q21OutI, r, index)*point.y*point.z;
		Phi += 2 * LinearInterp2(r_list, Q22InR, r, index)*(point.x*point.x - point.y*point.y) * inv_r5;
		Phi += 4 * LinearInterp2(r_list, Q22InI, r, index)*point.y*point.x * inv_r5;
		Phi += 2 * LinearInterp2(r_list, Q22OutR, r, index)*(point.x*point.x - point.y*point.y);
		Phi += 4 * LinearInterp2(r_list, Q22OutI, r, index)*point.y*point.x;
		acc.z = Phi / dx;

		return acc;
	}
}

QuadrupoleGravity3D::QuadrupoleGravity3D(size_t res, double smoothlength,bool output)
	:edges_(vector<double>(std::max<size_t>(res, 2) + 1, -1)),
	 smoothlength_(smoothlength),output_(output),potential(vector<double>()){}

void QuadrupoleGravity3D::operator()(const Tessellation3D& tess, const vector<ComputationalCell3D>& cells,
	const vector<Conserved3D>& /*fluxes*/, const double /*time*/,
	vector<Vector3D> &acc) const
{
	size_t N = tess.GetPointNo();
	Vector3D CM;
	double M = 0;
	for (size_t i = 0; i < N; ++i)
	{
		double m = tess.GetVolume(i)*cells[i].density;
		M += m;
		CM += tess.GetCellCM(i)*m;
	}
	double Mtot = M;
	Vector3D CMtot = CM;
#ifdef RICH_MPI
	double cm_send[4] = {M, CM.x, CM.y, CM.z};
	double cm_recv[4] = {0.0, 0.0, 0.0, 0.0};
	MPI_Allreduce(cm_send, cm_recv, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	Mtot = cm_recv[0];
	CMtot.x = cm_recv[1];
	CMtot.y = cm_recv[2];
	CMtot.z = cm_recv[3];
#endif
	if (!(Mtot > 0.0))
	{
		acc.assign(N, Vector3D(0.0, 0.0, 0.0));
		if (output_)
			potential.assign(N, 0.0);
		return;
	}
	CMtot *= (1.0 / Mtot);

	double const h = std::max(smoothlength_, 0.0);
	double const h2 = h * h;
	double const h3 = h2 * h;
	double const h5 = h2 * h2 * h;

	double local_max_r = 0.0;
	for (size_t i = 0; i < N; ++i)
		local_max_r = std::max(local_max_r, abs(tess.GetCellCM(i) - CMtot));
	double global_max_r = local_max_r;
#ifdef RICH_MPI
	MPI_Allreduce(&local_max_r, &global_max_r, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
	double const box_diag = abs(tess.GetBoxCoordinates().first - tess.GetBoxCoordinates().second);
	double const required_rmax = std::max(box_diag, global_max_r * (1.0 + 1e-12));
	if (!(required_rmax > 0.0))
	{
		acc.assign(N, Vector3D(0.0, 0.0, 0.0));
		if (output_)
			potential.assign(N, 0.0);
		return;
	}

	// GetCM, assume center for now
	size_t Nmid = edges_.size()-1;
	vector<double> mr2(Nmid+1, 0), Mrtot(Nmid + 1, 0), dr_all(Nmid-1, 0);
	if (edges_[0] < 0)
	{
		edges_[0] = 0;
		edges_.back() = required_rmax;
		for (size_t i = 1; i < Nmid; ++i)
			edges_[i] = static_cast<double>(i)*edges_.back() / static_cast<double>(Nmid);
	}
	else if (edges_.back() < required_rmax)
	{
		edges_.back() = required_rmax;
	}
	for (size_t j = 0; j < 3; ++j)
	{
		Mrtot.assign(Nmid + 1, 0);
		mr2.assign(Nmid + 1, 0);
		for (size_t i = 0; i < N; ++i)
		{
			double r_temp = abs(tess.GetCellCM(i) - CMtot);
			size_t index = static_cast<size_t>(std::lower_bound(edges_.begin(), edges_.end(), r_temp) - edges_.begin());
			if (index > Nmid)
				index = Nmid;
			double const denom = r_temp * r_temp + h2;
			if (index > 0 && denom > 0.0)
				mr2[index] += tess.GetVolume(i)*cells[i].density/denom;
		}
#ifdef RICH_MPI
		MPI_Allreduce(MPI_IN_PLACE, mr2.data(), static_cast<int>(Nmid + 1), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
		double total_w = 0.0;
		for (size_t i = 1; i < Nmid + 1; ++i)
			total_w += mr2[i];
		if (!(total_w > 0.0))
			break;
		double const eps_w = 1e-7 * total_w / static_cast<double>(Nmid);
		for (size_t i = 1; i < Nmid + 1; ++i)
			Mrtot[i] = Mrtot[i - 1] + mr2[i] + eps_w;
		double dr = Mrtot[Nmid]/static_cast<double>(Nmid);
		for (size_t i = 0; i < (Nmid-1); ++i)
			dr_all[i] = static_cast<double>(i + 1)*dr;
		vector<double> const temp = edges_;
		for (size_t i = 1; i < Nmid; ++i)
		{
			size_t dummy = 1;
			edges_[i] = LinearInterp(Mrtot, temp, dr_all[i-1], dummy);
		}
	}

	size_t resolution = Nmid;
	vector<double> m_radius(resolution+1,0), QIn20(resolution+1,0), QIn21_real(resolution+1,0),
		QIn21_I(resolution+1,0), QOut20(resolution+1,0), QOut21_real(resolution+1,0), QOut21_I(resolution+1,0),
		QOut22_I(resolution+1,0), QOut22_real(resolution+1,0), QIn22_I(resolution+1,0), QIn22_real(resolution+1,0);
	double A21 = 3.0 / 2.0, A22 = 0.25*A21;
	// Find mass and Q moments in radius
	Vector3D diff;

	for (size_t i = 0; i < N; ++i)
	{
		diff = tess.GetCellCM(i);
		diff -= CMtot;
		double m = tess.GetVolume(i)*cells[i].density;
		double r = abs(diff);
		size_t whole = static_cast<size_t>(std::lower_bound(edges_.begin(), edges_.end(), r) - edges_.begin());
		if (whole > resolution)
			whole = resolution;
		m_radius[whole] += m;
		if (whole > 0)
		{
			double const denom = r*r*r*r*r + h5;
			double const r_inv = (denom >= std::numeric_limits<double>::min()) ? (1.0 / denom) : 0.0;
			QIn20[whole] += 0.25*m*(2 * diff.z*diff.z - diff.x*diff.x - diff.y*diff.y);
			QIn21_I[whole] -= m*A21*diff.y*diff.z;
			QIn21_real[whole] -= m*A21*diff.z*diff.x;
			QIn22_real[whole] += m*A22*(diff.x*diff.x - diff.y*diff.y);
			QIn22_I[whole] += 2 * m*A22*(diff.x*diff.y);
			whole--;
			QOut20[whole] += m*0.25*(2 * diff.z*diff.z - diff.x*diff.x - diff.y*diff.y)*r_inv;
			QOut21_I[whole] -= m*A21*diff.y*diff.z*r_inv;
			QOut21_real[whole] -= m*A21*diff.z*diff.x*r_inv;
			QOut22_real[whole] += m*A22*(diff.x*diff.x - diff.y*diff.y)*r_inv;
			QOut22_I[whole] += 2 * m*A22*(diff.x*diff.y)*r_inv;
		}
	}
	++resolution;
	// Sum up all the mass and moments in a single fused MPI_Allreduce (zero barriers)
#ifdef RICH_MPI
	vector<double>* const arrays[11] = {
		&m_radius, &QIn20, &QIn21_I, &QIn21_real, &QOut20, &QOut21_I,
		&QOut21_real, &QOut22_real, &QOut22_I, &QIn22_I, &QIn22_real
	};
	vector<double> packed(11 * resolution, 0.0);
	for (size_t k = 0; k < 11; ++k)
		std::copy(arrays[k]->begin(), arrays[k]->end(), packed.begin() + static_cast<std::ptrdiff_t>(k * resolution));
	MPI_Allreduce(MPI_IN_PLACE, packed.data(), static_cast<int>(packed.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
	for (size_t k = 0; k < 11; ++k)
		std::copy(packed.begin() + static_cast<std::ptrdiff_t>(k * resolution),
			packed.begin() + static_cast<std::ptrdiff_t>((k + 1) * resolution), arrays[k]->begin());
#endif
	for (size_t i = 1; i < resolution; ++i)
		m_radius[i] += m_radius[i - 1];
	
	for (size_t i = 1; i < resolution; ++i)
		QIn20[i] += QIn20[i - 1];

	for (size_t i = 1; i < resolution; ++i)
		QIn21_I[i] += QIn21_I[i - 1];

	for (size_t i = 1; i < resolution; ++i)
		QIn21_real[i] += QIn21_real[i - 1];

	for (size_t i = 1; i < resolution; ++i)
		QIn22_I[i] += QIn22_I[i - 1];

	for (size_t i = 1; i < resolution; ++i)
		QIn22_real[i] += QIn22_real[i - 1];

	for (size_t i = 1; i < resolution; ++i)
		QOut20[resolution -i -1] += QOut20[resolution-i];

	for (size_t i = 1; i < resolution; ++i)
		QOut21_I[resolution - i - 1] += QOut21_I[resolution - i];

	for (size_t i = 1; i < resolution; ++i)
		QOut21_real[resolution - i - 1] += QOut21_real[resolution - i];

	for (size_t i = 1; i < resolution; ++i)
		QOut22_I[resolution - i - 1] += QOut22_I[resolution - i];

	for (size_t i = 1; i < resolution; ++i)
		QOut22_real[resolution - i - 1] += QOut22_real[resolution - i];

	// Calc acceleration in parallel
	acc.resize(N);

	VOLT::HostParallelFor("rich.gravity.walk", N, [&](size_t i)
	{
		Vector3D const point = tess.GetCellCM(i) - CMtot;
		double const r = abs(point);
		size_t dummy_idx = 1;
		double const m = LinearInterp(edges_, m_radius, r, dummy_idx);
		if (!(r > 0.0))
		{
			acc[i] = Vector3D(0.0, 0.0, 0.0);
			return;
		}
		double const r3 = r * r * r;
		double const denom = (r > 2.0 * h) ? r3 : (r3 + h3);
		if (denom >= std::numeric_limits<double>::min())
			acc[i] = point * (m * (-1.0 / denom));
		else
			acc[i] = Vector3D(0.0, 0.0, 0.0);
		Vector3D const qadd = CalcQuadGrad(edges_, QIn20, QIn21_real, QIn22_real, QOut20, QOut21_real, QOut22_real, QIn21_I,
			QIn22_I, QOut21_I, QOut22_I, point);
		acc[i] -= qadd;
	});

	if (output_)
	{
		size_t Np = edges_.size();
		potential.resize(N);
		vector<double> phis(Np, 0);
		phis.back() = -Mtot / edges_.back();
		for (size_t i = 1; i < Np-1; ++i)
			phis[Np - i - 1] = phis[Np - i] + m_radius[Np - i] * (1.0/edges_[Np - i] - 1.0/edges_[Np-i-1]);
		phis[0] = phis[1];
		VOLT::HostParallelFor("rich.gravity.walk", N, [&](size_t i)
		{
			Vector3D const point = tess.GetCellCM(i) - CMtot;
			double const r = abs(point);
			size_t index = 1;
			double const phi_m = LinearInterp(edges_, phis, r, index);
			double Phi = 0.0;
			double const r5 = r * r * r * r * r;
			if (r5 >= std::numeric_limits<double>::min())
			{
				double const inv_r5 = 1.0 / r5;
				Phi -= LinearInterp2(edges_, QIn20, r, index)*(2 * point.z*point.z - point.x * point.x - point.y * point.y) * inv_r5;
				Phi += 2 * LinearInterp2(edges_, QIn21_real, r, index)*point.x*point.z * inv_r5;
				Phi += 2 * LinearInterp2(edges_, QIn21_I, r, index)*point.y*point.z * inv_r5;
				Phi -= 2 * LinearInterp2(edges_, QIn22_real, r, index)*(point.x*point.x - point.y*point.y) * inv_r5;
				Phi -= 4 * LinearInterp2(edges_, QIn22_I, r, index)*point.y*point.x * inv_r5;
			}
			Phi -= LinearInterp2(edges_, QOut20, r, index)*(2 * point.z*point.z - point.x * point.x - point.y * point.y);
			Phi += 2 * LinearInterp2(edges_, QOut21_real, r, index)*point.x*point.z;
			Phi += 2 * LinearInterp2(edges_, QOut21_I, r, index)*point.y*point.z;
			Phi -= 2 * LinearInterp2(edges_, QOut22_real, r, index)*(point.x*point.x - point.y*point.y);
			Phi -= 4 * LinearInterp2(edges_, QOut22_I, r, index)*point.y*point.x;
			potential[i] = phi_m + Phi;
		});
	}
}
