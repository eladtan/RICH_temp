/*! \brief Base class for equation of state
  \file equation_of_state.hpp
  \author Almog Yalinewich
 */

#ifndef EQUATION_OF_STATE_HPP
#define EQUATION_OF_STATE_HPP 1

#include <string>
#include <array>
#include <cstddef>
#include <cstdint>
#include "../two_dimensional/computational_cell_2d.hpp"
#include <string_view>
#include "VOLT/Host.hpp"

/** typedef for tracer vector */
//typedef std::array<double,MAX_TRACERS> tvector;
/** typedef for string vector */
//typedef std::array<bool, MAX_STICKERS> svector;
using std::string;
using std::vector;

/*! \brief The arrays an equation of state works on all at once. Item i's inputs are in `values`: its density at
  i * stride + density, its second argument at i * stride + second, and its tracers from i * stride + tracers on. Its
  result goes to result[i * resultStride + resultOffset]. The call runs where the VOLT feature `feature` runs, and the
  arrays follow it.
*/
struct EosArrays
{
	//! \brief The arrays (status may be null: no item is skipped or marked)
	EosArrays(const VOLT::vector<double> &values_, VOLT::vector<double> &result_, VOLT::vector<std::uint8_t> *status_) :
		values(&values_), result(&result_), status(status_) {}

	//! \brief The number of items
	std::size_t n = 0;
	const VOLT::vector<double> *values;
	//! \brief The distance between two items' inputs, in doubles
	std::size_t stride = 1;
	std::size_t density = 0;
	//! \brief The call's second argument: pressure or internal energy
	std::size_t second = 0;
	//! \brief Each item's first tracer, followed by its others (tracersNum of them)
	std::size_t tracers = 0;
	std::size_t tracersNum = 0;
	//! \brief The tracers' names, for the scalar forms (null for none)
	const vector<string> *tracerNames = nullptr;
	VOLT::vector<double> *result;
	std::size_t resultOffset = 0;
	//! \brief The distance between two items' results, in doubles
	std::size_t resultStride = 1;
	//! \brief Per item, or null: an item whose status is not 0 is skipped; one where the call fails is set to `failure`
	VOLT::vector<std::uint8_t> *status;
	std::uint8_t failure = 1;
	//! \brief The VOLT feature the call runs as
	std::string_view feature;
};

//! \brief Base class for equation of state
class EquationOfState
{
public:

  /*! \brief Calculates the thermal energy per unit mass
    \param d Density
    \param p Pressure
    \param tracers Tracers
	\param tracernames The names of the tracers
    \return Thermal energy per unit mass
   */
  virtual double dp2e(double d, double p, tvector const& tracers = tvector(),vector<string> const& tracernames = vector<string>())
	  const = 0;

  /*! \brief Calculates the pressure
    \param d Density
    \param e Specific thermal energy
    \param tracers Tracers
	\param tracernames The names of the tracers
    \return Presusre
   */
  virtual double de2p(double d, double e,
	  tvector const& tracers = tvector(), vector<string> const& tracernames = vector<string>()) const = 0;

  /*! \brief Calculates the speed of sound
    \param d Density
    \param e Specific thermal energy
    \param tracers Tracers
	\param tracernames The names of the tracers
    \return Speed of sound
  */
  virtual double de2c(double d, double e,
	  tvector const& tracers = tvector(), vector<string> const& tracernames = vector<string>()) const = 0;

  /*! \brief Calculates the speed of sound
    \param d Density
    \param p Pressure
    \param tracers Tracers
	\param tracernames The names of the tracers
    \return Speed of sound
   */
  virtual double dp2c(double d, double p,
	  tvector const& tracers = tvector(), vector<string> const& tracernames = vector<string>()) const = 0;

  /*! \brief Calculates the entropy per unit mass
    \param d Density
    \param p Pressure
    \param tracers Tracers
	\param tracernames The names of the tracers
    \return Entropy
  */
  virtual double dp2s(double d, double p,
	  tvector const& tracers = tvector(), vector<string> const& tracernames = vector<string>()) const = 0;

  /*! \brief Calculates the pressure from the netropy
    \param s Entropy
    \param d Density
    \param tracers Tracers
	\param tracernames The names of the tracers
    \return Entropy
  */
  virtual double sd2p(double s, double d,
	  tvector const& tracers = tvector(), vector<string> const& tracernames = vector<string>()) const = 0;

/*! \brief Calculates the heat capacity (Cv) per unit volume
    \param d Density
    \param T Temperature
    \param tracers Tracers
	\param tracernames The names of the tracers
    \return Heat capacity per unit volume
  */
  virtual double dT2cv(double const d, double const T,
	  tvector const& tracers = tvector(), vector<string> const& tracernames = vector<string>()) const;

/*! \brief Calculates the temperature
    \param d Density
    \param e Thermal energy per unit mass
    \param tracers Tracers
	\param tracernames The names of the tracers
    \return The temperature
  */
  virtual double de2T(double const d, double const e,
	  tvector const& tracers = tvector(), vector<string> const& tracernames = vector<string>()) const;

/*! \brief Calculates the internal energy
    \param d Density
    \param T temperature
    \param tracers Tracers
	\param tracernames The names of the tracers
    \return Thermal energy per unit mass
  */
  virtual double dT2e(double const d, double const T,
	  tvector const& tracers = tvector(), vector<string> const& tracernames = vector<string>()) const;

  /*! \brief dp2e of every item: the thermal energies from densities and pressures. By default, calls dp2e for each
      item on the host (on the host's threads if ThreadSafe()); an equation of state of plain formulas overrides it
      with a VOLT loop, which runs where arrays.feature runs.
    \param arrays The items
  */
  virtual void dp2eArrays(EosArrays const& arrays) const;

  //! \brief de2p of every item: the pressures from densities and thermal energies (as dp2eArrays)
  virtual void de2pArrays(EosArrays const& arrays) const;

  //! \brief dp2c of every item: the sound speeds from densities and pressures (as dp2eArrays)
  virtual void dp2cArrays(EosArrays const& arrays) const;

  //! \brief de2c of every item: the sound speeds from densities and thermal energies (as dp2eArrays)
  virtual void de2cArrays(EosArrays const& arrays) const;

  /*! \brief Whether the methods may be called from several threads at once (no state changes in a call)
    \return False unless the equation of state says so
  */
  virtual bool ThreadSafe(void) const
  {
	  return false;
  }

  virtual ~EquationOfState(void);
};

#endif
