#include "ConservativeForce3D.hpp"
#include "VOLT/Host.hpp"
#ifdef RICH_MPI
#include <mpi.h>
#endif

namespace
{
	Vector3D MassFlux(Tessellation3D const& tess, size_t point,vector<Conserved3D> const& fluxes)
	{
		Vector3D dm;
		Vector3D center = tess.GetMeshPoint(point);
		face_vec const& faces = tess.GetCellFaces(point);
		size_t Nfaces = faces.size();

		for (size_t i = 0; i < Nfaces; ++i)
		{
			if (point == tess.GetFaceNeighbors(faces[i]).first)
				dm -= tess.GetArea(faces[i])*fluxes[faces[i]].mass*(center -
					tess.GetMeshPoint(tess.GetFaceNeighbors(faces[i]).second));
			else
				dm += tess.GetArea(faces[i])*fluxes[faces[i]].mass*(center -
					tess.GetMeshPoint(tess.GetFaceNeighbors(faces[i]).first));
		}
		return dm;
	}
}

ConservativeForce3D::ConservativeForce3D(const Acceleration3D& acc,bool mass_flux) : acc_(acc),mass_flux_(mass_flux),dt_(0) {}

ConservativeForce3D::~ConservativeForce3D(void) {}

void ConservativeForce3D::operator()(const Tessellation3D& tess,const vector<ComputationalCell3D>& cells,
	const vector<Conserved3D>& fluxes,const vector<Vector3D>& point_velocities,const double t,double dt,
	vector<Conserved3D> & extensives) const
{
	size_t N = tess.GetPointNo();
	acc_buf_.clear();
	acc_(tess, cells, fluxes, t, acc_buf_);
	dt_ = 0;
	size_t loc = 0;
	int rank = 0;
 #ifdef RICH_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
	// Each cell's update and inverse time step on the host's threads, then the largest, in order, as one loop over
	// the cells finds it
	vector<double> inverse_dt(N);
	VOLT::HostParallelFor("rich.hydro.sources", N, [&](size_t i)
	{
		inverse_dt[i] = fastsqrt(fastabs(acc_buf_[i])/ tess.GetWidth(i));
		double volume = tess.GetVolume(i);
		double Ek = 0.5 * ScalarProd(extensives[i].momentum, extensives[i].momentum) / extensives[i].mass;
		extensives[i].momentum += volume*cells[i].density*acc_buf_[i]*dt;
		if (mass_flux_ && (fastabs(acc_buf_[i])*tess.GetWidth(i)*cells[i].density)<(0.5*cells[i].pressure))
		{
			double part0 = volume*cells[i].density*ScalarProd(point_velocities[i], acc_buf_[i]);
			double part1 = 0.5*ScalarProd(MassFlux(tess, i, fluxes), acc_buf_[i]);
			extensives[i].energy += (part0+part1)*dt;
		}
		else
		{
			double Eknew = 0.5 * ScalarProd(extensives[i].momentum, extensives[i].momentum) / extensives[i].mass;
			extensives[i].energy += Eknew - Ek;
		}
	});
	for (size_t i = 0; i < N; ++i)
	{
		if (inverse_dt[i] > dt_)
		{
			dt_ = inverse_dt[i];
			loc = i;
		}
	}
	struct
		{
			double val;
			int mpi_id;
		}max_data;
		max_data.mpi_id = rank;
		max_data.val = dt_;
#ifdef RICH_MPI   
    MPI_Allreduce(MPI_IN_PLACE, &max_data, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD);
    dt_ = max_data.val;
#endif
    if(rank == max_data.mpi_id)
        std::cout<<"ConservativeForce3D dt ID "<<cells[loc].ID<<" width "<< tess.GetWidth(loc)<<" r "<<fastabs(tess.GetMeshPoint(loc))<<" acc "<<fastabs(acc_buf_[loc])<<" next dt "<<dt_<<std::endl;

}

Acceleration3D::~Acceleration3D(void) {}

double ConservativeForce3D::SuggestInverseTimeStep(void)const
{
	return dt_;
}

ConstantAcceleration3D::ConstantAcceleration3D(Vector3D const g): g_(g){}

void ConstantAcceleration3D::operator()(const Tessellation3D& tess, 
	const vector<ComputationalCell3D>& /*cells*/, const vector<Conserved3D>& 
	/*fluxes*/, const double /*time*/, vector<Vector3D>& acc) const
{
	size_t const N = tess.GetPointNo();
	acc.resize(N);
	VOLT::HostParallelFor("rich.hydro.sources", N, [&](size_t i)
	{
		acc[i] = g_;
	});
}
