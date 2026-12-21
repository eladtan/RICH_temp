/*! \file default_extensive_updater.hpp
  \brief Generates extensive conserved variables
  \author Almog Yalinewich
 */

#ifndef DEFAULT_EXTENSIVE_UPDATER_HPP
#define DEFAULT_EXTENSIVE_UPDATER_HPP 1

#include "conserved_3d.hpp"
#include "extensive_updater3d.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <typeinfo>
#include <vector>

// The flat VOLT arrays of DefaultExtensiveUpdater (default_extensive_updater.cpp)
struct DefaultExtensiveUpdaterArrays;
class MassTransferTracker;

// Bits: Erad=1, radiation derivatives=2/4, groups=8, mass=16,
// nonfinite total energy=32, tracked thermal energy=64, momentum=128.
// Negative finite thermal energy remains eligible for entropy recovery.
std::uint64_t IndividualHydroInvalidComponentMask(Conserved3D const& state);

void PersistIndividualHydroDiagnosticRecord(const std::string& record_id,
	const std::string& record);

//! \brief A canonical cell written by an individual extensive update, with the conserved values it held before the write.
struct IndividualCanonicalWrite
{
    std::size_t CanonicalIndex;
    double Mass;
    double Energy;
    double InternalEnergy;
};

/*! \brief An extensive updater that logs the canonical cells its UpdateIndividual call writes.
  \details The individual hydro step finds it with dynamic_cast, so any updater can offer its log.
*/
class IndividualCanonicalWriteLog
{
public:
    virtual ~IndividualCanonicalWriteLog(void) = default;

    /*! \brief True when a completed UpdateIndividual call with canonical arrays logs every canonical cell that it, or
      anything it calls, may change, so that a canonical cell absent from the log kept its value bit for bit.  The
      same on every rank; may be collective on its first call, so every rank must call it.
    */
    virtual bool ForwardsCanonicalWrites(void) const = 0;

    //! \brief The log of the last UpdateIndividual call, or nullptr when that call did not complete with a full log.
    virtual std::vector<IndividualCanonicalWrite> const* LastForwardedCanonicalWrites(void) const = 0;

    /*! \brief Hint for the next UpdateIndividual calls: true enables the all-active identity transaction (set to the
      same value on every rank, and only on an event the hydro step agreed is all-active with identity targets); false
      when unsupported.
    */
    virtual bool SetAllActiveIdentity(bool /*Enabled*/) const {return false;}
};

//! \brief Generates a list of conserved variables
class DefaultExtensiveUpdater: public ExtensiveUpdater3D, public IndividualCanonicalWriteLog
{
public:

  /*! \brief Class constructor
   */
	DefaultExtensiveUpdater(void);

	void operator()(const vector<Conserved3D>& fluxes, const Tessellation3D& tess,
		const double dt, const vector<ComputationalCell3D>& cells, vector<Conserved3D>& extensives, double time, const vector<Vector3D>& edge_velocities,
		const vector<Vector3D>& point_velocities,
		std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> > const& interp_values) const override;

	bool SupportsIndividualTimeSteps(void) const override{return true;}

	void UpdateIndividual(const vector<Conserved3D>& fluxes,
		const Tessellation3D& tess,
		const IndividualStepContext& context,
		const vector<ComputationalCell3D>& cells,
		vector<Conserved3D>& extensives,
		double time,
		const vector<Vector3D>& edge_velocities,
		const vector<Vector3D>& point_velocities,
		const std::vector<std::pair<ComputationalCell3D, ComputationalCell3D> >& interp_values,
		const vector<ComputationalCell3D>* canonical_cells = nullptr,
		vector<Conserved3D>* canonical_extensives = nullptr) const override;

	//! \brief A canonical cell written by UpdateIndividual, with the conserved values it held before the write.
	using CanonicalWrite = IndividualCanonicalWrite;

	/*! \brief Every canonical cell the last UpdateIndividual call wrote, once each, in write order.
	  \details Meaningful only when LastCanonicalWritesComplete() is true.  A canonical cell absent from the list
	  kept its value bitwise.  Before writing anything the call throws (on every rank) if a canonical cell outside
	  the owned targets, or the work copy of an owned target, has a non-finite mass, energy or thermal energy; the
	  individual hydro step gathers those work copies from the canonical array, so then every canonical cell
	  entered the call finite.
	*/
	std::vector<CanonicalWrite> const& GetLastCanonicalWrites(void) const {return LastCanonicalWrites_;}

	//! \brief True when the last UpdateIndividual call received canonical arrays and returned normally.
	bool LastCanonicalWritesComplete(void) const {return LastCanonicalWritesComplete_;}

    //! \brief Only for this exact type: a derived class may write canonical cells outside the log.
    bool ForwardsCanonicalWrites(void) const override {return typeid(*this) == typeid(DefaultExtensiveUpdater);}

    std::vector<IndividualCanonicalWrite> const* LastForwardedCanonicalWrites(void) const override
    {
        return LastCanonicalWritesComplete_ ? &LastCanonicalWrites_ : nullptr;
    }

    bool SetAllActiveIdentity(bool Enabled) const override
    {
        AllActiveIdentity_ = Enabled;
        return true;
    }

    //! \brief Attach an optional passive committed mass-transfer tracker (nullptr disables with zero overhead).
    void SetMassTransferTracker(MassTransferTracker* tracker) const noexcept
    {
        mass_transfer_tracker_ = tracker;
    }

    //! \brief Return the currently attached MassTransferTracker, or nullptr when disabled.
    MassTransferTracker* GetMassTransferTracker(void) const noexcept
    {
        return mass_transfer_tracker_;
    }

    //! \brief Set global operator() stage weight for mass-transfer recording (default 1.0; e.g. 0.5 for RK2 stages).
    void SetMassTransferStageWeight(double stage_weight) const noexcept
    {
        mass_transfer_stage_weight_ = stage_weight;
    }

    //! \brief Return the global operator() stage weight for mass-transfer recording.
    double GetMassTransferStageWeight(void) const noexcept
    {
        return mass_transfer_stage_weight_;
    }
private:
    mutable bool AllActiveIdentity_ = false;
	mutable std::vector<double> oldEk_, oldEtherm_, oldE_;
	mutable std::vector<CanonicalWrite> LastCanonicalWrites_;
	mutable bool LastCanonicalWritesComplete_ = false;
	mutable std::shared_ptr<DefaultExtensiveUpdaterArrays> arrays_;
	mutable MassTransferTracker* mass_transfer_tracker_ = nullptr;
	mutable double mass_transfer_stage_weight_ = 1.0;
};

#endif // DEFAULT_EXTENSIVE_UPDATER_HPP
