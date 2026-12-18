#include "MonopoleSelfGravity3D.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include "VOLT/Host.hpp"
#ifdef RICH_MPI
#include <mpi.h>
#endif

MonopoleSelfGravity3D::MonopoleSelfGravity3D(size_t resolution,double smoothlength) :resolution_(resolution),
smoothlength_(smoothlength){}

void MonopoleSelfGravity3D::operator()(const Tessellation3D& tess, const vector<ComputationalCell3D>& cells,
				       const vector<Conserved3D>& /*fluxes*/, const double /*time*/,
	vector<Vector3D> &acc) const
{
	size_t const N = tess.GetPointNo();
	Vector3D CM(0.0, 0.0, 0.0);
	double M = 0.0;
	for (size_t i = 0; i < N; ++i)
	{
		double const m = tess.GetVolume(i) * cells[i].density;
		M += m;
		CM += tess.GetCellCM(i) * m;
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
		return;
	}
	CMtot *= (1.0 / Mtot);
	// Find max radius from CMtot to any box corner or cell centroid
	std::pair<Vector3D, Vector3D> const box = tess.GetBoxCoordinates();
	double const dx_max = std::max(std::abs(box.first.x - CMtot.x), std::abs(box.second.x - CMtot.x));
	double const dy_max = std::max(std::abs(box.first.y - CMtot.y), std::abs(box.second.y - CMtot.y));
	double const dz_max = std::max(std::abs(box.first.z - CMtot.z), std::abs(box.second.z - CMtot.z));
	double Rmax = std::sqrt(dx_max * dx_max + dy_max * dy_max + dz_max * dz_max);
	double local_max_r = 0.0;
	for (size_t i = 0; i < N; ++i)
		local_max_r = std::max(local_max_r, abs(tess.GetCellCM(i) - CMtot));
	double global_max_r = local_max_r;
#ifdef RICH_MPI
	MPI_Allreduce(&local_max_r, &global_max_r, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#endif
	Rmax = std::max(Rmax, global_max_r);
	if (!(Rmax > 0.0))
	{
		acc.assign(N, Vector3D(0.0, 0.0, 0.0));
		return;
	}

	size_t const res = std::max<size_t>(resolution_, 2);
	double const dr = Rmax / static_cast<double>(res - 1);
	// Bin mass deterministically into radial shells (r_{k-1}, r_k]
	vector<double> m_radius(res, 0.0);
	for (size_t i = 0; i < N; ++i)
	{
		double const r = abs(tess.GetCellCM(i) - CMtot);
		double const m = tess.GetVolume(i) * cells[i].density;
		if (r <= 0.0)
			m_radius[0] += m;
		else if (r >= Rmax)
			m_radius[res - 1] += m;
		else
		{
			size_t idx = static_cast<size_t>(std::ceil(r / dr));
			if (idx < 1)
				idx = 1;
			else if (idx >= res)
				idx = res - 1;
			m_radius[idx] += m;
		}
	}
	// Sum up all the mass
#ifdef RICH_MPI
	MPI_Allreduce(MPI_IN_PLACE, m_radius.data(), static_cast<int>(res), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif
	for (size_t i = 1; i < res; ++i)
		m_radius[i] += m_radius[i - 1];

	// Calc acceleration in parallel
	acc.resize(N);
	double const h = std::max(smoothlength_, 0.0);
	double const h3 = h * h * h;
	double const dr3 = dr * dr * dr;
	constexpr double min_normal = std::numeric_limits<double>::min();
	VOLT::HostParallelFor("rich.gravity.walk", N, [&](size_t i)
	{
		Vector3D const point = tess.GetCellCM(i) - CMtot;
		double const r = abs(point);
		double const r3 = r * r * r;
		if (!(r > 0.0))
		{
			acc[i] = Vector3D(0.0, 0.0, 0.0);
			return;
		}
		if (r < dr)
		{
			double const frac = r / dr;
			double const dm1 = m_radius[1] - m_radius[0];
			if (r > h && r3 >= min_normal)
			{
				double const m_over_r3 = (m_radius[0] != 0.0 ? (m_radius[0] / r3) : 0.0)
					+ (dr3 >= min_normal ? (dm1 / dr3) : 0.0);
				acc[i] = point * (-m_over_r3);
			}
			else if (h > 0.0 && h3 >= min_normal)
			{
				double const m = m_radius[0] + (frac * frac * frac) * dm1;
				acc[i] = point * (m * (-1.0 / h3));
			}
			else
				acc[i] = Vector3D(0.0, 0.0, 0.0);
			return;
		}
		double m = Mtot;
		if (r < Rmax)
		{
			double const pos = r / dr;
			size_t const idx = std::min(static_cast<size_t>(pos), res - 2);
			double const frac = pos - static_cast<double>(idx);
			m = m_radius[idx] + frac * (m_radius[idx + 1] - m_radius[idx]);
		}
		if (r > h && r3 >= min_normal)
			acc[i] = point * (m * (-1.0 / r3));
		else if (h > 0.0 && h3 >= min_normal)
			acc[i] = point * (m * (-1.0 / h3));
		else
			acc[i] = Vector3D(0.0, 0.0, 0.0);
	});
}
