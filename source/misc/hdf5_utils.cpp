#include "hdf5_utils.hpp"
#include "utils.hpp"
#include <cfenv>

namespace
{
// HDF5 >= 1.14.3 runtime float-type probing (H5T__init_native_float_types) runs
// during libhdf5_cpp static initialization before main() and can leave sticky
// x87 IE/PE/ES exception flags set. Clear all pending FP flags right before
// main() so drivers calling feenableexcept() do not trap on the first
// subsequent long-double instruction.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((constructor(65535), used))
void clear_startup_fpu_exceptions()
{
	std::feclearexcept(FE_ALL_EXCEPT);
}
#else
struct ClearStartupFpuExceptions
{
	ClearStartupFpuExceptions() { std::feclearexcept(FE_ALL_EXCEPT); }
} const clear_startup_fpu_exceptions{};
#endif
}

using namespace H5;

HDF5Shortcut::HDF5Shortcut(const string& fname) :
	fname_(fname), double_data_(), int_data_() {}

HDF5Shortcut& HDF5Shortcut::operator()(const string& field_name,
	const vector<double>& data_set)
{
	double_data_.push_back(pair<string, vector<double> >
		(field_name, data_set));
	return *this;
}

HDF5Shortcut& HDF5Shortcut::operator()(const string& field_name,
	const vector<int>& data_set)
{
	int_data_.push_back(pair<string, vector<int> >
		(field_name, data_set));
	return *this;
}

void write_std_vector_to_hdf5
(const Group& file,
	const vector<double>& data,
	const string& caption)
{
	FloatType datatype(PredType::NATIVE_DOUBLE);
	datatype.setOrder(H5T_ORDER_LE);
	write_std_vector_to_hdf5
	(file,
		data,
		caption,
		datatype);
}

void write_std_vector_to_hdf5
(const Group& file,
	const vector<int>& data,
	const string& caption)
{
	IntType datatype(PredType::NATIVE_INT);
	datatype.setOrder(H5T_ORDER_LE);
	write_std_vector_to_hdf5
	(file,
		data,
		caption,
		datatype);
}

void write_std_vector_to_hdf5(const Group& file, const vector<size_t>& data, const string& caption)
{
	IntType datatype(PredType::NATIVE_ULLONG);
	datatype.setOrder(H5T_ORDER_LE);
	write_std_vector_to_hdf5(file, data, caption, datatype);
}


HDF5Shortcut::~HDF5Shortcut(void)
{
	H5File file(H5std_string(fname_), H5F_ACC_TRUNC);
	for (size_t i = 0; i < double_data_.size(); ++i)
		write_std_vector_to_hdf5(file, double_data_[i].second, double_data_[i].first);
	for (size_t i = 0; i < int_data_.size(); ++i)
		write_std_vector_to_hdf5(file, int_data_[i].second, int_data_[i].first);
}
