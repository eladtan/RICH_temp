#ifndef DIFFUSION_HPP
#define DIFFUSION_HPP 1

#include <typeinfo>
#include <cmath>

#include "conj_grad_solve.hpp"
#include "RadiationDriver.hpp"
#include "newtonian/common/equation_of_state.hpp"
#include "OpacityCalculator.hpp"


using namespace CG;

namespace CG
{
    double CalcSingleFluxLimiter(Vector3D const& grad, double const D, double const cell_value);

    double FleckFactor(double const dt, double const beta, double const sigma_a);

}

//! \brief Class for assigning boundary conditions for diffusion
class DiffusionBoundaryCalculator
{
    public:
    /*!
\brief Sets the boundary values for the matrix build in A*x=b
\param tess The tesselation
\param index The index of the cell that is adjacent to a boundary
\param outside_point The index of the cell that is outside
\param cell The primitve cells
\param A the value in the A matrix to change, given as input and output
\param b the value in the b vector to change, given as input and output
\param Area The area of the interface between the two cells
\param dt The time step
\param face_index The index of the interface
    */
virtual void SetBoundaryValues(Tessellation3D const& tess, size_t const index, size_t const outside_point, double const dt,
    std::vector<ComputationalCell3D> const& cells, double const Area, double& A, double &b, size_t const face_index)const = 0;
    /*!
\brief Sets the outside values for the Froce calcualtion if needed
\param tess The tesselation
\param index The index of the cell that is adjacent to a boundary
\param outside_point The index of the cell that is outside
\param cell The primitve cells
\param E_outside The value of the energy in the outside cell, given as output
\param v_outside The value of the velocity, given as output
\param new_E The values of the new energy after the CG step
    */
virtual void GetOutSideValues(Tessellation3D const& tess, std::vector<ComputationalCell3D> const& cells, size_t const index, size_t const outside_point,
    std::vector<double> const& new_E, double& E_outside, Vector3D& v_outside)const = 0;
   /*!
\brief Sets the boundary values for the matrix build for the momentum term
\param tess The tesselation
\param index The index of the cell that is adjacent to a boundary
\param outside_point The index of the cell that is outside
\param cell The primitve cell
\param A the value in the A matrix to change, given as input and output
\param b the value in the b vector to change, given as input and output
\param Area The area of the interface between the two cells
\param dt The time step
\param face_index The index of the interface
\param fleck_factor The fleck factor
\param flux_limiter The flux limiter
\param D The diffusion coefficient
\param sigma_planck The planck opacity
    */
virtual void SetMomentumTermBoundary(Tessellation3D const& tess, size_t const index, size_t const outside_point, double const dt,
    ComputationalCell3D const& cell, double const Area, double& A, double &b, size_t const face_index, 
    double const fleck_factor, double const flux_limiter, double const D, double const sigma_planck)const = 0;
};

//! \brief Class with constant blackbody temperature on the left x side and zero flux on other sides
class DiffusionSideBoundary : public DiffusionBoundaryCalculator
{
    public:
    /*!
    \brief Class constructor
    \param T Boundary temperature, in kelvin
    */
    DiffusionSideBoundary(double const T): T_(T){}

    void SetTemperature(double T) { T_ = T; }

    void SetBoundaryValues(Tessellation3D const& tess, size_t const index, size_t const outside_point, double const dt,
        std::vector<ComputationalCell3D> const& cells, double const Area, double& A, double &b, size_t const face_index)const override;

    void GetOutSideValues(Tessellation3D const& tess, std::vector<ComputationalCell3D> const& cells, size_t const index, size_t const outside_point,
        std::vector<double> const& new_E, double& E_outside, Vector3D& v_outside)const override;

    void SetMomentumTermBoundary(Tessellation3D const& tess, size_t const index, size_t const outside_point, double const dt,
        ComputationalCell3D const& cell, double const Area, double& A, double &b, size_t const face_index, 
        double const fleck_factor, double const flux_limiter, double const D, double const sigma_planck)const override;

    private:
        double T_;
};

//! \brief Left x-side true Dirichlet boundary for radiation energy.
//!
//! Enforces Er(face) = a*T_left^4 on the left x boundary.
//! Non-left boundaries are treated as zero normal diffusive flux.
class DiffusionDirichletBoundary : public DiffusionBoundaryCalculator
{
    public:
    /*!
    \brief Class constructor
    \param T Boundary temperature, in kelvin
    \param D_calc Opacity calculator for diffusion coefficient
    */
    DiffusionDirichletBoundary(double const T, OpacityCalculator const& D_calc): T_(T), D_calc_(D_calc){}

    void SetTemperature(double T) { T_ = T; }

    void SetBoundaryValues(Tessellation3D const& tess, size_t const index, size_t const outside_point, double const dt,
        std::vector<ComputationalCell3D> const& cells, double const Area, double& A, double &b, size_t const face_index)const override;

    void GetOutSideValues(Tessellation3D const& tess, std::vector<ComputationalCell3D> const& cells, size_t const index, size_t const outside_point,
        std::vector<double> const& new_E, double& E_outside, Vector3D& v_outside)const override;

    void SetMomentumTermBoundary(Tessellation3D const& tess, size_t const index, size_t const outside_point, double const dt,
        ComputationalCell3D const& cell, double const Area, double& A, double &b, size_t const face_index, 
        double const fleck_factor, double const flux_limiter, double const D, double const sigma_planck)const override;

    private:
        double T_;
        OpacityCalculator const& D_calc_;

        bool IsLeftXBoundary(Tessellation3D const& tess, size_t index, size_t outside_point) const;
        double BoundaryEnergyDensity() const;
        double CalcFaceDiffusionCoefficient(std::vector<ComputationalCell3D> const& cells, size_t index) const;
};

//! \brief Class with constant blackbody temperature on the left x side and zero flux on other sides
class DiffusionClosedBox : public DiffusionBoundaryCalculator
{
    public:
    void SetBoundaryValues(Tessellation3D const& tess, size_t const index, size_t const outside_point, double const dt,
        std::vector<ComputationalCell3D> const& cells, double const Area, double& A, double &b, size_t const face_index)const override;
    
    void GetOutSideValues(Tessellation3D const& tess, std::vector<ComputationalCell3D> const& cells, size_t const index, size_t const outside_point,
        std::vector<double> const& new_E, double& E_outside, Vector3D& v_outside)const override;

    void SetMomentumTermBoundary(Tessellation3D const& tess, size_t const index, size_t const outside_point, double const dt,
        ComputationalCell3D const& cell, double const Area, double& A, double &b, size_t const face_index, 
        double const fleck_factor, double const flux_limiter, double const D, double const sigma_planck)const override;
};

//! \brief Marshak boundary for a moving mesh / moving radiation boundary face.
//!
//! Left x side is a blackbody bath with mixed-frame moving-face correction.
//! Non-left boundaries are closed / reflecting by default.
class DiffusionMovingMarshakBoundary : public DiffusionBoundaryCalculator
{
public:
    explicit DiffusionMovingMarshakBoundary(double const T_bath)
        : T_bath_(T_bath),
          left_face_velocity_(0.0, 0.0, 0.0),
          right_face_velocity_(0.0, 0.0, 0.0),
          enable_right_boundary_(false),
          debug_(false)
    {}

    void SetTemperature(double const T_bath) { T_bath_ = T_bath; }

    void SetLeftFaceVelocity(Vector3D const& v_face) { left_face_velocity_ = v_face; }

    void SetRightFaceVelocity(Vector3D const& v_face) { right_face_velocity_ = v_face; }

    void EnableRightBoundary(bool const value) { enable_right_boundary_ = value; }

    void SetDebug(bool const value) { debug_ = value; }

    void SetBoundaryValues(Tessellation3D const& tess, size_t const index, size_t const outside_point, double const dt,
        std::vector<ComputationalCell3D> const& cells, double const Area, double& A, double &b, size_t const face_index)const override;

    void GetOutSideValues(Tessellation3D const& tess, std::vector<ComputationalCell3D> const& cells, size_t const index, size_t const outside_point,
        std::vector<double> const& new_E, double& E_outside, Vector3D& v_outside)const override;

    void SetMomentumTermBoundary(Tessellation3D const& tess, size_t const index, size_t const outside_point, double const dt,
        ComputationalCell3D const& cell, double const Area, double& A, double &b, size_t const face_index,
        double const fleck_factor, double const flux_limiter, double const D, double const sigma_planck)const override;

private:
    double T_bath_;
    Vector3D left_face_velocity_;
    Vector3D right_face_velocity_;
    bool enable_right_boundary_;
    bool debug_;

    double BoundaryEnergyDensity() const;
    bool IsLeftXBoundary(Tessellation3D const& tess, size_t index, size_t outside_point) const;
    bool IsRightXBoundary(Tessellation3D const& tess, size_t index, size_t outside_point) const;
    bool IsActiveBathBoundary(Tessellation3D const& tess, size_t index, size_t outside_point) const;
    Vector3D FaceVelocity(Tessellation3D const& tess, size_t index, size_t outside_point) const;
};

//! \brief Class for calculating diffusion matrix data for the CG solver
class Diffusion : public RadiationDriver
{
public:
/*!
\brief Class constructor
\param D_coefficient_calc Class for calcualting the diffusion coefficients
\param eos The equation of state
\param boundary_calc Class to calcualte the values for the boundary conditions
*/
    Diffusion(OpacityCalculator const& D_coefficient_calc, 
              DiffusionBoundaryCalculator const& boundary_calc,
              EquationOfState const& eos, 
              std::vector<std::string> const zero_cells = std::vector<std::string> (), 
              bool const flux_limiter = true, 
              bool const hydro_on = true, 
              bool const compton_on = false,
              bool const cooling_time_limiter_on = false,
              double const max_planck_opacity_factor = 100.0);
    
    ~Diffusion() = default;

    double GetLengthScale() const override {return length_scale_;}

    double GetConvergenceFloorFactor() const override { return convergence_floor_factor_; }

    bool supportsIndividualTimeSteps() const override { return !implicit_enthalpy_advection_; }

    bool supportsAllActiveIndividualGlobalStep() const override { return !implicit_enthalpy_advection_; }

    bool prestep(Tessellation3D const& tess,
                 std::vector<ComputationalCell3D> const& cells) const override;

    // Uses the base stepIndividual, whose single canonical write is journalled.
    // Exact type only: a subclass may override stepIndividual and must opt in itself.
    bool JournalsAllCanonicalWrites() const override { return typeid(*this) == typeid(Diffusion); }
    // Diffusion::PostCG skips every inactive row (individualCellActive) and writes only row i.
    bool PostCGWritesActiveRowsOnly() const override { return typeid(*this) == typeid(Diffusion); }
    bool prestepIndividual(
        Tessellation3D const& tess,
        std::vector<ComputationalCell3D> const& cells,
        IndividualStepContext const& context) const override;

    void prepareIndividualCandidate(
        Tessellation3D const& tess,
        std::vector<ComputationalCell3D> const& cells) const override;

    bool step(double const tolerance, 
              int& total_iters, 
              Tessellation3D const& tess, 
              std::vector<ComputationalCell3D>& cells,
              std::vector<Conserved3D>& extensives,
              double const dt,
              double const time) const override;

    bool poststep() const override;

    double calculate_dt(double const dt,
                        Tessellation3D& tess,
                        std::vector<ComputationalCell3D>& cells) const override;

    std::vector<double> const* lastCellTimeStepLimits() const override
    {
        return &last_cell_dt_limits_;
    }

    void calculateIndividualTimeSteps(
        IndividualStepContext const& context,
        Tessellation3D& tess,
        std::vector<ComputationalCell3D>& cells,
        std::vector<double>& time_step_limits,
        std::vector<ComputationalCell3D> const* canonical_owned_cells,
        std::vector<std::size_t> const* local_to_global) const override;


    void BuildMatrix(Tessellation3D const& tess, mat& A, size_t_mat& A_indeces, std::vector<ComputationalCell3D> const& cells, 
            double const dt, std::vector<double>& b, std::vector<double>& x0, double const current_time) const override;

    void PostCG(Tessellation3D const& tess, std::vector<Conserved3D>& extensives, double const dt, std::vector<ComputationalCell3D>& cells,
        std::vector<double>const& CG_result, std::vector<double> const&  full_CG_result) const override;

    double GetSingleFleckFactor(ComputationalCell3D const& cell, double const dt) const;

    virtual void PrintDebugData(size_t const index) const
    {
        std::cout<<"Diffusion debug data:"<<std::endl;
        std::cout<<"sigma_planck "<<sigma_planck[index]<<" sigma_s "<<sigma_s[index]<<
        " fleck_factor "<<fleck_factor[index]<<" D "<<D[index]<<" cell_flux_limiter "<<
        cell_flux_limiter[index]<<std::endl;
    }

    OpacityCalculator const& D_coefficient_calcualtor;
    DiffusionBoundaryCalculator const& boundary_calc_;
    
    mutable std::vector<double> sigma_planck;
    mutable std::vector<double> sigma_s;
    mutable std::vector<double> fleck_factor; 
    mutable std::vector<double> D; 
    mutable std::vector<double> R2; 
    mutable std::vector<double> cell_flux_limiter;
    // RICH_RADIATION_MOMENTUM_POSITIVITY: per owned cell and GetCellFaces slot,
    // the lumped fraction w of the face's velocity term (0: central face value);
    // rebuilt by every BuildMatrix, consumed by the following PostCG.
    mutable std::vector<std::vector<double> > momentum_face_weight_;
    // Per owned cell: the matrix's v_ratio (PostCG reuses it so both sides
    // carry the same alpha) and whether the row has a boundary face.
    mutable std::vector<double> momentum_v_ratio_;
    mutable std::vector<char> momentum_row_boundary_;
    // Per owned cell and face slot: the assembled velocity coefficient T_f (0 on
    // boundary faces), for PostCG's independent closure check.
    mutable std::vector<std::vector<double> > momentum_face_term_;
    // Per owned cell and face slot: the lumped excess e moved to the diagonal,
    // stored on the first face of its column (0 elsewhere).
    mutable std::vector<std::vector<double> > momentum_face_excess_;
    // Smallest physical verification RHS of the last individual candidate
    // (interior rows; +inf when none), reported with the exchange record.
    mutable double momentum_minimum_verification_rhs_ = std::numeric_limits<double>::infinity();
    mutable bool momentum_positivity_reject_ = false;
    mutable std::string momentum_positivity_reason_;
    mutable std::size_t momentum_positivity_reject_cell_ = std::numeric_limits<std::size_t>::max();
    mutable std::vector<double> new_Er;
    mutable std::vector<double> new_Er_full;
	    mutable std::vector<double> old_Er;
	    mutable std::vector<double> old_T;
	    // Event baselines remain fixed across accepted fractional retry
	    // candidates. BuildMatrix rebuilds all grey coefficients from the latest
	    // accepted cells for every candidate.
	    mutable std::vector<double> individual_event_old_Er;
	    mutable std::vector<double> individual_event_old_T;
	    // calculate_dt's limit per owned cell, dt * 0.15 / diff (lastCellTimeStepLimits).
	    mutable std::vector<double> last_cell_dt_limits_;
    mutable std::vector<ComputationalCell3D> cells_temp;
    mutable std::vector<Conserved3D> extensives_temp;
    mutable CG::BiCGSTABWorkspace cg_workspace_;
    bool const cooling_time_limiter_on_;
    double const max_planck_opacity_factor_;
    //! \brief Solver convergence floor (see CG::MatrixBuilder::GetConvergenceFloorFactor); 4e-5 keeps the old behavior
    double convergence_floor_factor_ = 4e-5;
    /*! \brief Off by default. When set, a negative conservative solution (new_Er_full = x + r/V) whose magnitude is
        below the solver's floor (convergence_floor_factor_ * max E_rad, i.e. a value the solve does not resolve) is
        replaced by the clamped solver value new_Er. Such cells otherwise get a negative stored E_rad, which PostCG
        rejects at every retry. One rank-0 line per step reports the number of cells and the summed change.
    */
    bool clamp_conservative_negative_ = false;
    /*! \brief Tracer index that must exceed 0.5 for the implicit Compton term in the matrix ("prevented compton cooling on
    fluff", 2024: tracer 1 was the fluff flag of those runs); -1 applies it in every cell. The energy update after the solve
    applies Compton in every cell either way, so a run whose tracer 1 is not such a flag should set -1.
    */
    int compton_tracer_gate_ = 1;
    /*! \brief Off by default (global-step opt-in only; throws if enabled with individual time steps). When set, the
    radiation enthalpy flux (the isotropic radiation pressure carried by the gas, (1 - R2) / 2 E v.n per face, upwind,
    with the lab-frame gas velocity; the hydro step already advects E with the mass) is part of the implicit solve in
    BuildMatrix, and DiffusionForce does not apply its explicit version.
    */
    bool implicit_enthalpy_advection_ = false;

    void ReleaseDormantGlobalSolverStorage() const override;

    bool validateIndividualCoefficients(
        IndividualStepContext const& context,
        std::vector<ComputationalCell3D> const& cells) const override
    {
        for(std::size_t i : context.active_indices)
            if(!std::isfinite(fleck_factor.at(i)) || fleck_factor.at(i) <= 0) {
                setStepFailure("non-positive grey Fleck factor", cells.at(i).ID);
                return false;
            }
        // RICH_RADIATION_MOMENTUM_POSITIVITY: the last BuildMatrix could not
        // certify the assembled matrix (a positive coupling the velocity term
        // does not explain, or a non-positive row sum).
        if(momentum_positivity_reject_) {
            setStepFailure(momentum_positivity_reason_, momentum_positivity_reject_cell_);
            return false;
        }
        return true;
    }

    // RICH_RADIATION_MOMENTUM_POSITIVITY: the certificate also needs a
    // non-negative physical right-hand side on every certified (interior-only)
    // row; rows with boundary faces are excluded from the certificate.
    bool validateIndividualVerificationRhs(
        std::vector<std::size_t> const& local_to_global,
        std::size_t const unknowns_per_cell,
        std::vector<double> const& verification_rhs,
        std::vector<ComputationalCell3D> const& cells) const override
    {
        if(momentum_row_boundary_.empty() || unknowns_per_cell == 0)
            return true;
        std::size_t failing_cell = std::numeric_limits<std::size_t>::max();
        for(std::size_t row = 0; row < local_to_global.size() && row < verification_rhs.size(); ++row) {
            std::size_t const cell = local_to_global[row] / unknowns_per_cell;
            if(cell >= momentum_row_boundary_.size() || momentum_row_boundary_[cell] != 0)
                continue;
            momentum_minimum_verification_rhs_ = std::min(momentum_minimum_verification_rhs_, verification_rhs[row]);
            if(!(verification_rhs[row] >= 0) && failing_cell == std::numeric_limits<std::size_t>::max())
                failing_cell = cell;
        }
        if(failing_cell == std::numeric_limits<std::size_t>::max())
            return true;
        setStepFailure("momentum positivity: negative physical right-hand side",
            failing_cell < cells.size() ? cells[failing_cell].ID : std::numeric_limits<std::size_t>::max());
        return false;
    }

    bool MatrixBuildRejected() const override;

    // RICH_RADIATION_MOMENTUM_POSITIVITY=0|1 (default on): positivity-preserving,
    // energy-consistent treatment of the velocity (momentum/relativity) term
    // of the gray matrix on interior faces with hydro on.  Agreed across ranks
    // at first (collective) use.  See docs/fixes/radiation-momentum-positivity-design-2026-09-30.md.
    static bool MomentumPositivityEnabled();

private:
    bool PrestepCore(Tessellation3D const& tess, std::vector<ComputationalCell3D> const& cells,
        bool const AllocateStepTemps) const;

    void BuildMatrixReference(Tessellation3D const& tess, mat& A, size_t_mat& A_indeces,
        std::vector<ComputationalCell3D> const& cells, double const dt, std::vector<double>& b,
        std::vector<double>& x0, double const current_time) const;

    void BuildMatrixFast(Tessellation3D const& tess, mat& A, size_t_mat& A_indeces,
        std::vector<ComputationalCell3D> const& cells, double const dt, std::vector<double>& b,
        std::vector<double>& x0, double const current_time) const;
};

//! D=D0*rho^alpha*T^beta, sigma_planck=sigma_planck0*rho^alpha_planck*T^beta_planck
class PowerLawOpacity: public OpacityCalculator
{
private:
    double const D0_, alpha_, beta_, planck0_, alpha_planck_, beta_planck_;
public:
    PowerLawOpacity(double const D0, double const alpha, double const beta,
        double const planck0, double const alpha_planck, double const beta_planck)
        : D0_(D0), alpha_(alpha), beta_(beta), planck0_(planck0), alpha_planck_(alpha_planck),
        beta_planck_(beta_planck){}

    double CalcDiffusionCoefficient(ComputationalCell3D const& cell) const override;

    double CalcPlanckOpacity(ComputationalCell3D const& cell) const override;
    double CalcPlanckOpacityAtTemperature(ComputationalCell3D const& cell, double temperature) const override;
};
//! \brief Class with constant states on the x sides and zero flux on other sides
class DiffusionXInflowBoundary : public DiffusionBoundaryCalculator
{
    public:
    /*!
    \brief Class constructor
    \param T Boundary temperature, in kelvin
    */
    DiffusionXInflowBoundary(ComputationalCell3D const& left_state, ComputationalCell3D const& right_state,
        OpacityCalculator const& D_calc): left_state_(left_state), right_state_(right_state), D_calc_(D_calc){}

    void SetBoundaryValues(Tessellation3D const& tess, size_t const index, size_t const outside_point, double const dt,
        std::vector<ComputationalCell3D> const& cells, double const Area, double& A, double &b, size_t const face_index)const override;
    
    void GetOutSideValues(Tessellation3D const& tess, std::vector<ComputationalCell3D> const& cells, size_t const index, size_t const outside_point,
        std::vector<double> const& new_E, double& E_outside, Vector3D& v_outside)const override;
    
   void SetMomentumTermBoundary(Tessellation3D const& tess, size_t const index, size_t const outside_point, double const dt,
        ComputationalCell3D const& cell, double const Area, double& A, double &b, size_t const face_index, 
        double const fleck_factor, double const flux_limiter, double const D, double const sigma_planck)const override;

    private:
        ComputationalCell3D const& left_state_, right_state_;
        OpacityCalculator const& D_calc_;
};

class DiffusionOpenBoundary : public DiffusionBoundaryCalculator
{
    public:
    void SetBoundaryValues(Tessellation3D const& tess, size_t const index, size_t const outside_point, double const dt,
        std::vector<ComputationalCell3D> const& cells, double const Area, double& A, double &b, size_t const face_index)const override;
    
    void GetOutSideValues(Tessellation3D const& tess, std::vector<ComputationalCell3D> const& cells, size_t const index, size_t const outside_point,
        std::vector<double> const& new_E, double& E_outside, Vector3D& v_outside)const override;
    
   void SetMomentumTermBoundary(Tessellation3D const& tess, size_t const index, size_t const outside_point, double const dt,
        ComputationalCell3D const& cell, double const Area, double& A, double &b, size_t const face_index, 
        double const fleck_factor, double const flux_limiter, double const D, double const sigma_planck)const override;
};
#endif
