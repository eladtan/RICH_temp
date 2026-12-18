#include "utils.hpp"
#if defined(_MSC_VER)
/* Microsoft C/C++-compatible compiler */
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <x86intrin.h>
#endif
#include <cfloat>
#include <cmath>

bool close2zero(const double x)
{
  constexpr double lowest_double = std::numeric_limits<double>::min();
  return std::abs(x)<lowest_double;
}

bool is_nan(double x)
{
  int b1 = (x>=0);
  int b2 = (x<0);
  return (1 != b1+b2);
}

vector<double> linspace(double xl, double xh, int n)
{
  vector<double> res(static_cast<size_t>(n),0);
  for(size_t i=0;i<size_t(n);++i)
    res[i] = xl + (xh-xl)*static_cast<double>(i)/
      static_cast<double>(n-1);
  return res;
}

vector<double> arange(double x_min, double x_max, double dx)
{
  assert((x_max-x_min)/dx>0 && "dx has wrong sign");
  vector<double> res(static_cast<size_t>((x_max-x_min)/dx));
  double x = x_min-dx;
  std::generate(res.begin(),
		res.end(),
		[&x,&dx]() mutable {x+=dx; return x;});
  /*
  vector<double> res;
  for(double x=x_min;x<x_max;x+=dx)
    res.push_back(x);
  */
  return res;
}

double min(vector<double> const& v)
{
  double res = v[0];
  const size_t N = v.size();
  const double* __restrict__ ptr = v.data();
// icpx 2024.2.0 ICEs in VPlan parseMinMaxReduction under -fp-speculation=safe
// on "#pragma omp simd reduction(min/max)"; skip the pragma on Intel LLVM.
#if defined(__INTEL_COMPILER) && !defined(__INTEL_LLVM_COMPILER)
#pragma omp simd reduction(min:res)
#endif
  for(size_t i=1;i<N;++i)
    res = std::min(res,ptr[i]);
  return res;
}

double max(vector<double> const& v)
{
  double res = v[0];
  const size_t N = v.size();
  const double* __restrict__ ptr = v.data();
#if defined(__INTEL_COMPILER) && !defined(__INTEL_LLVM_COMPILER)
#pragma omp simd reduction(max:res)
#endif
  for(size_t i=1;i<N;++i)
    res = std::max(res,ptr[i]);
  return res;
}

double fastsqrt(double x)
{
  if (x<static_cast<double>(FLT_MIN) || x > static_cast<double>(FLT_MAX))
		return std::sqrt(x);
#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
	double res = static_cast<double>(_mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(static_cast<float>(x)))));
	return x*res*(1.5 - 0.5*res*res*x);
#else
	// No SSE rsqrt estimate on this architecture (e.g. aarch64)
	return std::sqrt(x);
#endif
}

double Interpolate2DTable(double const x, double const y, std::vector<double> const& x_vec, std::vector<double> const& y_vec, std::vector<std::vector<double>> const& data,
        double const x_vec_high_slope, size_t const slope_length)
{
    // Check if the size of x_vec or y_vec is less than or equal to slope_length
    if(x_vec.size() <= slope_length || y_vec.size() <= slope_length)
        throw UniversalError("Interpolate2DTable: x_vec.size() <= slope_length || y__vec.size() <= slope_length");

    // Handle cases where x or y is less than the minimum value in x_vec or y_vec
    if(x < x_vec[0])
    {
        if(y < y_vec[0])
        {
            // Calculate the slope for y and x
            double const y_slope = (data[0][slope_length - 1] -data[0][0]) / (y_vec[slope_length - 1] - y_vec[0]);
            double const x_vec_slope = (data[slope_length - 1][0] -data[0][0]) / (x_vec[slope_length - 1] - x_vec[0]);

            // Perform interpolation using the calculated slopes
            return std::exp(data[0][0] + y_slope * (y - y_vec[0]) + x_vec_slope * (x - x_vec[0]));
        }
        else
        {
            // Calculate the interpolated value at x_vec[0] * 1.00001 and y
            double const data_x0 = BiLinearInterpolation(x_vec, y_vec, data, x_vec[0] * 1.00001, y);

            // Calculate the slope for x
            double const x_vec_slope = (BiLinearInterpolation(x_vec, y_vec, data, x_vec[slope_length - 1], y) - data_x0) / (x_vec[slope_length - 1] - x_vec[0]);

            // Perform interpolation using the calculated slope
            return std::exp(BiLinearInterpolation(x_vec, y_vec, data, x_vec[0] * 1.00001, y) + x_vec_slope * (x - x_vec[0]));
        }
    }

    // Handle cases where x is greater than the maximum value in x_vec
    if(x > x_vec.back())
    {
        if(y < y_vec[0])
        {
            // Calculate the slope for y
            double const y_slope = (data[x_vec.size() - 1][slope_length - 1] -data[x_vec.size() - 1][0]) / (y_vec[slope_length - 1] - y_vec[0]);

            // Perform interpolation using the calculated slope and x_vec_high_slope
            return std::exp(data[x_vec.size() - 1][0] + y_slope * (y - y_vec[0]) + x_vec_high_slope * (x - x_vec.back()));
        }
        else
            // Perform interpolation using the calculated slope and x_vec_high_slope
            return std::exp(BiLinearInterpolation(x_vec, y_vec, data, x_vec.back() * 0.99999, y) + x_vec_high_slope * (x - x_vec.back()));
    }

    // Handle cases where y is less than the minimum value in y_vec
    if(y < y_vec[0])
    {
        // Calculate the interpolated value at x and y_vec[0] * 0.9999
        double const data_y0 = BiLinearInterpolation(x_vec, y_vec, data, x, y_vec[0] * 0.9999);

        // Calculate the slope for y
        double const y_slope =(BiLinearInterpolation(x_vec, y_vec, data, x, y_vec[slope_length - 1]) - data_y0) / (y_vec[slope_length - 1] - y_vec[0]);

        // Perform interpolation using the calculated slope
        return std::exp(BiLinearInterpolation(x_vec, y_vec, data, x, y_vec[0] * 0.9999) + y_slope * (y - y_vec[0]));
    }

    // Perform interpolation using BiLinearInterpolation
    return std::exp(BiLinearInterpolation(x_vec, y_vec, data, x, y));
}