/*! \file ExtensiveUpdaterKernels.hpp
  \brief ConditionExtensiveUpdater3D's update of the extensives on flat arrays: the only implementation, used on the
  host, the host's threads and a device. With threads or a device, each cell gathers its faces in increasing face index,
  which is the order the original loop over faces added them; one thread runs that loop over faces itself, with the
  same functions. The arithmetic follows Conserved3D's term by term, so that results are identical bit for bit.
*/
#ifndef EXTENSIVE_UPDATER_KERNELS_HPP
#define EXTENSIVE_UPDATER_KERNELS_HPP 1

#include <cstddef>
#include <cstdint>
#include "VOLT/Host.hpp"
#include "computational_cell.hpp"

namespace extensive
{
//! \brief The fields of a Conserved3D, in this order; the energy groups and the tracers follow
enum Field : std::size_t
{
	Mass = 0,
	MomentumX,
	MomentumY,
	MomentumZ,
	Energy,
	InternalEnergy,
	Erad,
	EradDt,
	EradDtDt,
	FirstGroup
};

constexpr std::size_t FirstTracer = FirstGroup + ENERGY_GROUPS_NUM;
constexpr std::size_t fields = FirstTracer + MAX_TRACERS;

//! \brief A cell's check after its update (as the original loop's, in the same order)
enum Status : std::uint8_t
{
	Ok = 0,
	NegativeGroup,
	BadCell
};

//! \brief A face's change of its neighbors' extensives, in place of its flux: delta = flux * dt * area (no internal energy)
VOLT_INLINE_FUNCTION void FaceDelta(double *flux, double dt, double area)
{
	for(std::size_t k = 0; k < fields; ++k)
	{
		flux[k] = flux[k] * dt * area;
	}
	flux[InternalEnergy] = 0;
}

/*! \brief One face's update of a cell's extensives e: e -= delta if the cell is the face's first neighbor, e += delta
  if its second, then the internal energy's correction by the cell's velocity v. Adding -delta is subtracting delta
  exactly (IEEE 754 defines x - y as x + (-y)).
*/
VOLT_INLINE_FUNCTION void ApplyFace(double *e, const double *delta, double vx, double vy, double vz, bool first)
{
	const double correction = delta[Energy] - (vx * delta[MomentumX] + vy * delta[MomentumY] + vz * delta[MomentumZ]) +
		0.5 * (vx * vx + vy * vy + vz * vz) * delta[Mass];
	const double sign = first ? -1.0 : 1.0;
	for(std::size_t k = 0; k < fields; ++k)
	{
		e[k] += sign * delta[k];
	}
	e[InternalEnergy] += sign * correction;
}

//! \brief The internal energy as the total minus the kinetic
VOLT_INLINE_FUNCTION void FixEnergy(double *e)
{
	const double Eknew = 0.5 * (e[MomentumX] * e[MomentumX] + e[MomentumY] * e[MomentumY] + e[MomentumZ] * e[MomentumZ]) /
		e[Mass];
	e[InternalEnergy] = e[Energy] - Eknew;
}

//! \brief Whether an updated cell is physical (with an "Entropy" tracer, its internal energy may be negative)
VOLT_INLINE_FUNCTION std::uint8_t CheckCell(const double *e, bool entropy, std::size_t entropyTracer)
{
	for(std::size_t j = 0; j < ENERGY_GROUPS_NUM; ++j)
	{
		if(e[FirstGroup + j] < 0 && e[Mass] > 0)
		{
			return NegativeGroup;
		}
	}
	const double momentum = VOLT::Sqrt(e[MomentumX] * e[MomentumX] + e[MomentumY] * e[MomentumY] +
		e[MomentumZ] * e[MomentumZ]);
	if(!(e[Mass] > 0) || !(e[Energy] > 0) || (!(e[InternalEnergy] > 0) && (!entropy)) || (!VOLT::IsFinite(momentum)) ||
		(entropy && e[FirstTracer + entropyTracer] < 0))
	{
		return BadCell;
	}
	return Ok;
}

//! \brief A cell's end of the update: fixes its internal energy and (with check) checks it
VOLT_INLINE_FUNCTION std::uint8_t FinishCell(double *e, bool check, bool entropy, std::size_t entropyTracer)
{
	FixEnergy(e);
	return check ? CheckCell(e, entropy, entropyTracer) : static_cast<std::uint8_t>(Ok);
}

//! \brief Updates each cell's extensives by its faces' fluxes, then FinishCell
struct CellUpdates
{
	const std::size_t *faceOffsets = nullptr; // cell c's faces: entries faceOffsets[c] ... faceOffsets[c + 1] - 1
	const std::size_t *faces = nullptr; // per entry: the face
	const std::uint8_t *first = nullptr; // per entry: whether the cell is the face's first neighbor
	const double *deltas = nullptr; // `fields` per face (FaceDelta)
	const double *velocities = nullptr; // 3 per cell
	double *extensives = nullptr; // `fields` per cell
	std::uint8_t *status = nullptr; // per cell
	bool check = true;
	bool entropy = false;
	std::size_t entropyTracer = 0;

	VOLT_INLINE_FUNCTION void operator()(std::size_t cell) const
	{
		// the cell's extensives stay local while its faces are added
		double *out = this->extensives + cell * fields;
		double e[fields];
		for(std::size_t k = 0; k < fields; ++k)
		{
			e[k] = out[k];
		}
		const double *v = this->velocities + 3 * cell;
		for(std::size_t k = this->faceOffsets[cell]; k < this->faceOffsets[cell + 1]; ++k)
		{
			const std::size_t face = this->faces[k];
			ApplyFace(e, this->deltas + face * fields, v[0], v[1], v[2], this->first[k] != 0);
		}
		this->status[cell] = FinishCell(e, this->check, this->entropy, this->entropyTracer);
		for(std::size_t k = 0; k < fields; ++k)
		{
			out[k] = e[k];
		}
	}
};

//! \brief DefaultExtensiveUpdater's full-mesh update: adds each cell's faces in ascending face order, then applies the 0.95-1.05 dual-energy sync
struct DefaultCellUpdates
{
	const std::size_t *faceOffsets = nullptr; // cell c's faces: entries faceOffsets[c] ... faceOffsets[c + 1] - 1
	const std::size_t *faces = nullptr; // per entry: the face
	const std::uint8_t *first = nullptr; // per entry: whether the cell is the face's first neighbor
	const double *deltas = nullptr; // `fields` per face (FaceDelta)
	const double *velocities = nullptr; // 3 per cell
	double *extensives = nullptr; // `fields` per cell

	VOLT_INLINE_FUNCTION void operator()(std::size_t cell) const
	{
		double *out = this->extensives + cell * fields;
		double e[fields];
		for(std::size_t k = 0; k < fields; ++k)
		{
			e[k] = out[k];
		}
		const double oldEk = 0.5 * (e[MomentumX] * e[MomentumX] + e[MomentumY] * e[MomentumY] + e[MomentumZ] * e[MomentumZ]) / e[Mass];
		const double oldEtherm = e[InternalEnergy];
		const double oldE = e[Energy];
		const double *v = this->velocities + 3 * cell;
		for(std::size_t k = this->faceOffsets[cell]; k < this->faceOffsets[cell + 1]; ++k)
		{
			const std::size_t face = this->faces[k];
			ApplyFace(e, this->deltas + face * fields, v[0], v[1], v[2], this->first[k] != 0);
		}
		const double dEtherm = e[InternalEnergy] - oldEtherm;
		const double Eknew = 0.5 * (e[MomentumX] * e[MomentumX] + e[MomentumY] * e[MomentumY] + e[MomentumZ] * e[MomentumZ]) / e[Mass];
		const double dEk = Eknew - oldEk;
		const double dE = e[Energy] - oldE;
		if(dEtherm * (dE - dEk) > 0 &&
			VOLT::Abs(dEtherm) > 0.95 * VOLT::Abs(dE - dEk) &&
			VOLT::Abs(dEtherm) < 1.05 * VOLT::Abs(dE - dEk))
		{
			e[InternalEnergy] = e[Energy] - Eknew;
		}
		else
		{
			e[Energy] = e[InternalEnergy] + Eknew;
		}
		for(std::size_t k = 0; k < fields; ++k)
		{
			out[k] = e[k];
		}
	}
};

//! \brief Bitmask matching IndividualHydroInvalidComponentMask: Erad=1, Erad_dt=2, Erad_dt_dt=4, Eg=8, mass=16, energy=32, internal_energy=64, momentum=128
VOLT_INLINE_FUNCTION std::uint64_t IndividualInvalidMask(const double *e)
{
	std::uint64_t mask = 0;
	if(!VOLT::IsFinite(e[Erad]) || e[Erad] < 0) mask |= 1;
	if(!VOLT::IsFinite(e[EradDt])) mask |= 2;
	if(!VOLT::IsFinite(e[EradDtDt])) mask |= 4;
	for(std::size_t g = 0; g < ENERGY_GROUPS_NUM; ++g)
	{
		if(!VOLT::IsFinite(e[FirstGroup + g]) || e[FirstGroup + g] < 0)
		{
			mask |= 8;
		}
	}
	if(!VOLT::IsFinite(e[Mass]) || !(e[Mass] > 0)) mask |= 16;
	if(!VOLT::IsFinite(e[Energy])) mask |= 32;
	if(!VOLT::IsFinite(e[InternalEnergy])) mask |= 64;
	if(!VOLT::IsFinite(e[MomentumX]) || !VOLT::IsFinite(e[MomentumY]) || !VOLT::IsFinite(e[MomentumZ]))
	{
		mask |= 128;
	}
	return mask;
}

//! \brief ITS Stage 1: records pre-update energies, applies CSR deltas in exact local-face then ascending-rank order, and checks validity
struct IndividualApplyAndCheck
{
	const std::size_t *deltaOffsets = nullptr; // touched cell t's deltas: deltaIndices[deltaOffsets[t] .. deltaOffsets[t + 1] - 1]
	const std::size_t *deltaIndices = nullptr; // indices into `deltas`
	const double *deltas = nullptr; // `fields` per delta entry (already scaled by radiation limiter)
	double *extensives = nullptr; // `fields` per touched cell t
	double *oldEk = nullptr; // per touched cell t
	double *oldEtherm = nullptr; // per touched cell t
	double *oldE = nullptr; // per touched cell t
	std::uint64_t *invalidMask = nullptr; // per touched cell t

	VOLT_INLINE_FUNCTION void operator()(std::size_t t) const
	{
		double *out = this->extensives + t * fields;
		double e[fields];
		for(std::size_t k = 0; k < fields; ++k)
		{
			e[k] = out[k];
		}
		this->oldEk[t] = 0.5 * (e[MomentumX] * e[MomentumX] + e[MomentumY] * e[MomentumY] + e[MomentumZ] * e[MomentumZ]) / e[Mass];
		this->oldEtherm[t] = e[InternalEnergy];
		this->oldE[t] = e[Energy];
		for(std::size_t pos = this->deltaOffsets[t]; pos < this->deltaOffsets[t + 1]; ++pos)
		{
			const double *d = this->deltas + this->deltaIndices[pos] * fields;
			for(std::size_t k = 0; k < fields; ++k)
			{
				e[k] += d[k];
			}
		}
		this->invalidMask[t] = IndividualInvalidMask(e);
		for(std::size_t k = 0; k < fields; ++k)
		{
			out[k] = e[k];
		}
	}
};

//! \brief ITS Stage 2: applies exact 0.95-1.05 dual-energy synchronization and re-checks validity
struct IndividualSyncDualEnergy
{
	const double *oldEk = nullptr; // per touched cell t
	const double *oldEtherm = nullptr; // per touched cell t
	const double *oldE = nullptr; // per touched cell t
	double *extensives = nullptr; // `fields` per touched cell t
	std::uint64_t *invalidMask = nullptr; // per touched cell t

	VOLT_INLINE_FUNCTION void operator()(std::size_t t) const
	{
		double *e = this->extensives + t * fields;
		const double dEtherm = e[InternalEnergy] - this->oldEtherm[t];
		const double Eknew = 0.5 * (e[MomentumX] * e[MomentumX] + e[MomentumY] * e[MomentumY] + e[MomentumZ] * e[MomentumZ]) / e[Mass];
		const double dEk = Eknew - this->oldEk[t];
		const double dE = e[Energy] - this->oldE[t];
		if(dEtherm * (dE - dEk) > 0 &&
			VOLT::Abs(dEtherm) > 0.95 * VOLT::Abs(dE - dEk) &&
			VOLT::Abs(dEtherm) < 1.05 * VOLT::Abs(dE - dEk))
		{
			const double synchronized_internal_energy = e[Energy] - Eknew;
			if(synchronized_internal_energy > 0 && VOLT::IsFinite(synchronized_internal_energy))
			{
				e[InternalEnergy] = synchronized_internal_energy;
			}
		}
		this->invalidMask[t] = IndividualInvalidMask(e);
	}
};
} // namespace extensive

#endif // EXTENSIVE_UPDATER_KERNELS_HPP
