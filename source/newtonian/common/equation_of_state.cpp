#include "equation_of_state.hpp"
#include "source/misc/universal_error.hpp"

namespace
{
	/* Calls a scalar form for each item, on the host (on its threads when the equation of state is thread safe). A
	   failing item is marked failed when there is a status array; otherwise the exception propagates (the lowest
	   item's). */
	template<typename Scalar>
	void ForEachItem(EosArrays const& arrays, bool threadSafe, Scalar const& scalar)
	{
		const vector<string> noNames;
		const vector<string> &names = arrays.tracerNames != nullptr ? *arrays.tracerNames : noNames;
		const double *values = arrays.values->data();
		double *result = arrays.result->data();
		std::uint8_t *status = arrays.status != nullptr and not arrays.status->empty() ? arrays.status->data()
			: nullptr;
		VOLT::HostParallelFor(arrays.feature, arrays.n, [&](std::size_t i)
		{
			if(status != nullptr and status[i] != 0)
			{
				return;
			}
			const std::size_t k = i * arrays.stride;
			tvector tracers{};
			for(std::size_t j = 0; j < arrays.tracersNum; ++j)
			{
				tracers[j] = values[k + arrays.tracers + j];
			}
			try
			{
				result[i * arrays.resultStride + arrays.resultOffset] = scalar(values[k + arrays.density],
					values[k + arrays.second], tracers, names);
			}
			catch(...)
			{
				if(status == nullptr)
				{
					throw;
				}
				status[i] = arrays.failure;
			}
		}, threadSafe);
	}
}

EquationOfState::~EquationOfState(void) {}

void EquationOfState::dp2eArrays(EosArrays const& arrays) const
{
	ForEachItem(arrays, this->ThreadSafe(), [this](double d, double p, tvector const& tracers, vector<string> const& names)
		{ return this->dp2e(d, p, tracers, names); });
}

void EquationOfState::de2pArrays(EosArrays const& arrays) const
{
	ForEachItem(arrays, this->ThreadSafe(), [this](double d, double e, tvector const& tracers, vector<string> const& names)
		{ return this->de2p(d, e, tracers, names); });
}

void EquationOfState::dp2cArrays(EosArrays const& arrays) const
{
	ForEachItem(arrays, this->ThreadSafe(), [this](double d, double p, tvector const& tracers, vector<string> const& names)
		{ return this->dp2c(d, p, tracers, names); });
}

void EquationOfState::de2cArrays(EosArrays const& arrays) const
{
	ForEachItem(arrays, this->ThreadSafe(), [this](double d, double e, tvector const& tracers, vector<string> const& names)
		{ return this->de2c(d, e, tracers, names); });
}

double EquationOfState::dT2cv(double const /*d*/, double const /*T*/,
	  tvector const& /*tracers*/, vector<string> const& /*tracernames*/) const
{
    throw UniversalError("dT2cv not implemented");
    return 0;
}

double EquationOfState::de2T(double const /*d*/, double const /*e*/,
	  tvector const& /*tracers*/, vector<string> const& /*tracernames*/) const
{
    throw UniversalError("de2T not implemented");
    return 0;
}

double EquationOfState::dT2e(double const /*d*/, double const /*T*/,
	  tvector const& /*tracers*/, vector<string> const& /*tracernames*/) const
{
   throw UniversalError("dT2e not implemented");
   return 0;
}