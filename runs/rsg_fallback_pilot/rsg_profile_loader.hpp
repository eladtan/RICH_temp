#ifndef RSG_FALLBACK_PILOT_PROFILE_LOADER_HPP
#define RSG_FALLBACK_PILOT_PROFILE_LOADER_HPP

#include "3D/elementary/Vector3D.hpp"

#include <hdf5.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef RICH_MPI
#include <mpi.h>
#endif

namespace rsg_pilot
{

inline constexpr double kGravitationalConstant = 6.67430e-8;       // cm^3 g^-1 s^-2
inline constexpr double kBoltzmannConstant = 1.380649e-16;         // erg K^-1
inline constexpr double kPlanckConstant = 6.62607015e-27;          // erg s
inline constexpr double kElectronMass = 9.1093837015e-28;          // g
inline constexpr double kProtonMass = 1.67262192369e-24;           // g
inline constexpr double kSpeedOfLight = 2.99792458e10;             // cm s^-1
inline constexpr double kRadiationConstant = 7.565732690980505e-15;// erg cm^-3 K^-4
inline constexpr double kSolarMass = 1.988409870698051e33;         // g
inline constexpr double kEvToErg = 1.602176634e-12;                // erg / eV
inline constexpr double kPi = 3.14159265358979323846;

inline constexpr std::size_t kFateCount = 6;
inline const std::array<std::string, kFateCount> kSortedFateNames = {
    "fate_cap", "fate_esc", "fate_inj", "fate_int", "fate_ret", "fate_unk"
};

struct RSGProfile1D
{
    std::string source_path;
    std::string model_name;
    std::string family;
    std::string description;

    double M_star_Msun = 0.0;
    double R_star_cm = 0.0;
    double R_dust_cm = 0.0;
    double T_eff_K = 0.0;
    double X_H = 0.7145;
    double Y_He = 0.2685;
    double Z_met = 0.017;
    double kappa_es_cgs = 0.3416;
    std::int64_t idx_R_star = 0;

    // 1D radial arrays (monotonically increasing r_cm)
    std::vector<double> r_cm;
    std::vector<double> log_r;
    std::vector<double> rho_cgs;
    std::vector<double> log_rho;
    std::vector<double> T_K;
    std::vector<double> log_T;
    std::vector<double> P_gas_cgs;
    std::vector<double> log_P_gas;
    std::vector<double> P_tot_cgs;
    std::vector<double> log_P_tot;
    std::vector<double> v_r_cms;
    std::vector<double> v_puls_cms;
    std::vector<double> M_enc_g;
    std::vector<double> log_M_enc;
    std::vector<double> tau_es;

    // 6-class passive fate fractions in sorted order:
    // [0]=fate_cap, [1]=fate_esc, [2]=fate_inj, [3]=fate_int, [4]=fate_ret, [5]=fate_unk
    std::array<std::vector<double>, kFateCount> fates;

    // Optional deterministic 3D spherical-harmonic plume/clump realization
    bool has_3d_plumes = false;
    std::int32_t l_max = 0;
    double sigma_ln_max = 0.0;
    double vel_disp_3d_kms = 0.0;
    std::int64_t plume_seed = 0;
    double clumping_C_at_2e14 = 1.0;
    double est_cont_pol_pct = 0.0;
    double plume_amplitude_scale = 1.0;
    std::vector<std::int32_t> modes_l;
    std::vector<std::int32_t> modes_m;
    std::vector<double> a_lm;
    std::vector<double> radial_envelope_w_r;
    std::vector<double> solid_angle_norm_r;
};

struct RSGSample3D
{
    double r_cm = 0.0;
    double rho_cgs = 0.0;
    double T_K = 0.0;
    double P_gas_cgs = 0.0;
    double P_tot_cgs = 0.0;
    double v_r_cms = 0.0;
    double M_enc_g = 0.0;
    double x_e = 0.0; // electron fraction in [0, 1] relative to fully ionized H/He
    double plume_factor = 1.0;
    std::array<double, kFateCount> fates{};
};

namespace detail
{

inline double ReadH5AttrDouble(hid_t obj_id, char const* name, double fallback, bool required)
{
    if (H5Aexists(obj_id, name) <= 0)
    {
        if (required)
            throw std::runtime_error(std::string("Missing required HDF5 double attribute: ") + name);
        return fallback;
    }
    hid_t attr = H5Aopen(obj_id, name, H5P_DEFAULT);
    if (attr < 0)
        throw std::runtime_error(std::string("Failed to open HDF5 attribute: ") + name);
    double val = fallback;
    herr_t status = H5Aread(attr, H5T_NATIVE_DOUBLE, &val);
    H5Aclose(attr);
    if (status < 0)
        throw std::runtime_error(std::string("Failed to read HDF5 double attribute: ") + name);
    return val;
}

inline std::int64_t ReadH5AttrInt64(hid_t obj_id, char const* name, std::int64_t fallback, bool required)
{
    if (H5Aexists(obj_id, name) <= 0)
    {
        if (required)
            throw std::runtime_error(std::string("Missing required HDF5 integer attribute: ") + name);
        return fallback;
    }
    hid_t attr = H5Aopen(obj_id, name, H5P_DEFAULT);
    if (attr < 0)
        throw std::runtime_error(std::string("Failed to open HDF5 integer attribute: ") + name);
    long long val = static_cast<long long>(fallback);
    herr_t status = H5Aread(attr, H5T_NATIVE_LLONG, &val);
    H5Aclose(attr);
    if (status < 0)
        throw std::runtime_error(std::string("Failed to read HDF5 integer attribute: ") + name);
    return static_cast<std::int64_t>(val);
}

inline std::string ReadH5AttrString(hid_t obj_id, char const* name, std::string const& fallback)
{
    if (H5Aexists(obj_id, name) <= 0)
        return fallback;
    hid_t attr = H5Aopen(obj_id, name, H5P_DEFAULT);
    if (attr < 0)
        return fallback;
    hid_t atype = H5Aget_type(attr);
    if (atype < 0)
    {
        H5Aclose(attr);
        return fallback;
    }
    std::string result = fallback;
    if (H5Tis_variable_str(atype) > 0)
    {
        hid_t memtype = H5Tcopy(H5T_C_S1);
        H5Tset_size(memtype, H5T_VARIABLE);
        H5Tset_cset(memtype, H5Tget_cset(atype));
        char* raw_ptr = nullptr;
        if (H5Aread(attr, memtype, &raw_ptr) >= 0 && raw_ptr != nullptr)
            result.assign(raw_ptr);
        if (raw_ptr != nullptr)
        {
            hid_t space = H5Aget_space(attr);
            H5Dvlen_reclaim(memtype, space, H5P_DEFAULT, &raw_ptr);
            H5Sclose(space);
        }
        H5Tclose(memtype);
    }
    else
    {
        std::size_t const str_size = H5Tget_size(atype);
        if (str_size > 0)
        {
            std::vector<char> buf(str_size + 1, '\0');
            hid_t memtype = H5Tcopy(H5T_C_S1);
            H5Tset_size(memtype, str_size);
            H5Tset_cset(memtype, H5Tget_cset(atype));
            if (H5Aread(attr, memtype, buf.data()) >= 0)
            {
                std::size_t len = 0;
                while (len < str_size && buf[len] != '\0')
                    ++len;
                result.assign(buf.data(), len);
            }
            H5Tclose(memtype);
        }
    }
    H5Tclose(atype);
    H5Aclose(attr);
    return result;
}

inline std::vector<double> ReadH5Dataset1DDouble(hid_t group_id, char const* name, bool required)
{
    if (H5Lexists(group_id, name, H5P_DEFAULT) <= 0)
    {
        if (required)
            throw std::runtime_error(std::string("Missing required HDF5 dataset: ") + name);
        return {};
    }
    hid_t dset = H5Dopen2(group_id, name, H5P_DEFAULT);
    if (dset < 0)
        throw std::runtime_error(std::string("Failed to open HDF5 dataset: ") + name);
    hid_t space = H5Dget_space(dset);
    int const ndims = H5Sget_simple_extent_ndims(space);
    if (ndims != 1)
    {
        H5Sclose(space);
        H5Dclose(dset);
        throw std::runtime_error(std::string("Expected 1D dataset for: ") + name);
    }
    hsize_t dims[1] = {0};
    H5Sget_simple_extent_dims(space, dims, nullptr);
    std::vector<double> out(static_cast<std::size_t>(dims[0]), 0.0);
    if (!out.empty())
    {
        herr_t status = H5Dread(dset, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
        if (status < 0)
        {
            H5Sclose(space);
            H5Dclose(dset);
            throw std::runtime_error(std::string("Failed to read 1D double dataset: ") + name);
        }
    }
    H5Sclose(space);
    H5Dclose(dset);
    return out;
}

inline std::vector<std::int32_t> ReadH5Dataset1DInt32(hid_t group_id, char const* name, bool required)
{
    if (H5Lexists(group_id, name, H5P_DEFAULT) <= 0)
    {
        if (required)
            throw std::runtime_error(std::string("Missing required HDF5 int32 dataset: ") + name);
        return {};
    }
    hid_t dset = H5Dopen2(group_id, name, H5P_DEFAULT);
    if (dset < 0)
        throw std::runtime_error(std::string("Failed to open HDF5 int32 dataset: ") + name);
    hid_t space = H5Dget_space(dset);
    int const ndims = H5Sget_simple_extent_ndims(space);
    if (ndims != 1)
    {
        H5Sclose(space);
        H5Dclose(dset);
        throw std::runtime_error(std::string("Expected 1D int32 dataset for: ") + name);
    }
    hsize_t dims[1] = {0};
    H5Sget_simple_extent_dims(space, dims, nullptr);
    std::vector<std::int32_t> out(static_cast<std::size_t>(dims[0]), 0);
    if (!out.empty())
    {
        herr_t status = H5Dread(dset, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
        if (status < 0)
        {
            H5Sclose(space);
            H5Dclose(dset);
            throw std::runtime_error(std::string("Failed to read 1D int32 dataset: ") + name);
        }
    }
    H5Sclose(space);
    H5Dclose(dset);
    return out;
}

inline std::string ExtractModelBasename(std::string const& path)
{
    std::size_t const slash = path.find_last_of("/\\");
    std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    std::size_t const dot = base.find_last_of('.');
    if (dot != std::string::npos)
        base.resize(dot);
    return base;
}

inline void PopulateLogCachesAndValidate(RSGProfile1D& prof)
{
    std::size_t const n = prof.r_cm.size();
    if (n < 2)
        throw std::runtime_error("RSGProfile1D: r_cm must contain at least 2 radial knots");
    if (prof.rho_cgs.size() != n || prof.T_K.size() != n || prof.P_gas_cgs.size() != n ||
        prof.P_tot_cgs.size() != n || prof.v_r_cms.size() != n || prof.M_enc_g.size() != n)
        throw std::runtime_error("RSGProfile1D: inconsistent 1D radial dataset lengths");
    for (std::size_t k = 0; k < kFateCount; ++k)
    {
        if (prof.fates[k].size() != n)
            throw std::runtime_error("RSGProfile1D: inconsistent fate dataset length for " + kSortedFateNames[k]);
    }
    if (prof.v_puls_cms.size() != n)
        prof.v_puls_cms.assign(n, 0.0);
    if (prof.tau_es.size() != n)
        prof.tau_es.assign(n, 0.0);

    prof.log_r.resize(n);
    prof.log_rho.resize(n);
    prof.log_T.resize(n);
    prof.log_P_gas.resize(n);
    prof.log_P_tot.resize(n);
    prof.log_M_enc.resize(n);

    for (std::size_t i = 0; i < n; ++i)
    {
        if (!std::isfinite(prof.r_cm[i]) || prof.r_cm[i] <= 0.0)
            throw std::runtime_error("RSGProfile1D: non-positive or non-finite r_cm");
        if (i > 0 && !(prof.r_cm[i] > prof.r_cm[i - 1]))
            throw std::runtime_error("RSGProfile1D: r_cm is not strictly increasing");
        if (!std::isfinite(prof.rho_cgs[i]) || prof.rho_cgs[i] <= 0.0)
            throw std::runtime_error("RSGProfile1D: non-positive or non-finite rho_cgs");
        if (!std::isfinite(prof.T_K[i]) || prof.T_K[i] <= 0.0)
            throw std::runtime_error("RSGProfile1D: non-positive or non-finite T_K");
        if (!std::isfinite(prof.P_gas_cgs[i]) || prof.P_gas_cgs[i] <= 0.0)
            throw std::runtime_error("RSGProfile1D: non-positive or non-finite P_gas_cgs");
        if (!std::isfinite(prof.P_tot_cgs[i]) || prof.P_tot_cgs[i] <= 0.0)
            throw std::runtime_error("RSGProfile1D: non-positive or non-finite P_tot_cgs");
        if (!std::isfinite(prof.M_enc_g[i]) || prof.M_enc_g[i] <= 0.0)
            throw std::runtime_error("RSGProfile1D: non-positive or non-finite M_enc_g");
        if (!std::isfinite(prof.v_r_cms[i]))
            throw std::runtime_error("RSGProfile1D: non-finite v_r_cms");

        double fate_sum = 0.0;
        for (std::size_t k = 0; k < kFateCount; ++k)
        {
            double const fk = prof.fates[k][i];
            if (!std::isfinite(fk) || fk < -1e-12)
                throw std::runtime_error("RSGProfile1D: invalid passive fate value");
            fate_sum += fk;
        }
        if (std::abs(fate_sum - 1.0) > 1e-6)
            throw std::runtime_error("RSGProfile1D: passive fate simplex sum drifted > 1e-6");

        prof.log_r[i] = std::log(prof.r_cm[i]);
        prof.log_rho[i] = std::log(prof.rho_cgs[i]);
        prof.log_T[i] = std::log(prof.T_K[i]);
        prof.log_P_gas[i] = std::log(prof.P_gas_cgs[i]);
        prof.log_P_tot[i] = std::log(prof.P_tot_cgs[i]);
        prof.log_M_enc[i] = std::log(prof.M_enc_g[i]);
    }

    if (prof.has_3d_plumes)
    {
        if (prof.modes_l.size() != prof.modes_m.size() || prof.modes_l.size() != prof.a_lm.size() ||
            prof.radial_envelope_w_r.size() != n || prof.solid_angle_norm_r.size() != n)
        {
            throw std::runtime_error("RSGProfile1D: inconsistent voronoi_3d_realization dataset lengths");
        }
    }
}

#ifdef RICH_MPI
inline void BcastString(std::string& s, MPI_Comm comm)
{
    std::uint64_t len = static_cast<std::uint64_t>(s.size());
    MPI_Bcast(&len, 1, MPI_UINT64_T, 0, comm);
    s.resize(static_cast<std::size_t>(len));
    if (len > 0)
        MPI_Bcast(s.data(), static_cast<int>(len), MPI_CHAR, 0, comm);
}

inline void BcastDoubleVec(std::vector<double>& v, MPI_Comm comm)
{
    std::uint64_t len = static_cast<std::uint64_t>(v.size());
    MPI_Bcast(&len, 1, MPI_UINT64_T, 0, comm);
    v.resize(static_cast<std::size_t>(len));
    if (len > 0)
        MPI_Bcast(v.data(), static_cast<int>(len), MPI_DOUBLE, 0, comm);
}

inline void BcastInt32Vec(std::vector<std::int32_t>& v, MPI_Comm comm)
{
    std::uint64_t len = static_cast<std::uint64_t>(v.size());
    MPI_Bcast(&len, 1, MPI_UINT64_T, 0, comm);
    v.resize(static_cast<std::size_t>(len));
    if (len > 0)
        MPI_Bcast(v.data(), static_cast<int>(len), MPI_INT32_T, 0, comm);
}
#endif

} // namespace detail

// Load a 1D + optional 3D Voronoi realization RSG/CSM HDF5 profile from disk.
// Under MPI, rank 0 reads the file and broadcasts the validated structure to all ranks.
inline RSGProfile1D LoadRSGProfileHDF5(std::string const& h5_path
#ifdef RICH_MPI
    , MPI_Comm comm = MPI_COMM_WORLD
#endif
)
{
    int rank = 0;
#ifdef RICH_MPI
    MPI_Comm_rank(comm, &rank);
#endif
    RSGProfile1D prof;

    if (rank == 0)
    {
        prof.source_path = h5_path;
        prof.model_name = detail::ExtractModelBasename(h5_path);

        hid_t file_id = H5Fopen(h5_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        if (file_id < 0)
            throw std::runtime_error("Failed to open RSG HDF5 profile: " + h5_path);

        try
        {
            prof.M_star_Msun = detail::ReadH5AttrDouble(file_id, "M_star_Msun", 0.0, true);
            prof.R_star_cm = detail::ReadH5AttrDouble(file_id, "R_star_cm", 0.0, true);
            prof.R_dust_cm = detail::ReadH5AttrDouble(file_id, "R_dust_cm", 0.0, false);
            prof.T_eff_K = detail::ReadH5AttrDouble(file_id, "T_eff_K", 3331.0, false);
            prof.X_H = detail::ReadH5AttrDouble(file_id, "X_H", 0.7145, false);
            prof.Y_He = detail::ReadH5AttrDouble(file_id, "Y_He", 0.2685, false);
            prof.Z_met = detail::ReadH5AttrDouble(file_id, "Z_met", 0.017, false);
            prof.kappa_es_cgs = detail::ReadH5AttrDouble(file_id, "kappa_es_cgs", 0.3416, false);
            prof.idx_R_star = detail::ReadH5AttrInt64(file_id, "idx_R_star", 0, false);
            prof.family = detail::ReadH5AttrString(file_id, "family", "unknown");
            prof.description = detail::ReadH5AttrString(file_id, "description", "");

            hid_t rad_grp = H5Gopen2(file_id, "radial_1d", H5P_DEFAULT);
            if (rad_grp < 0)
                throw std::runtime_error("Missing radial_1d group in " + h5_path);
            prof.r_cm = detail::ReadH5Dataset1DDouble(rad_grp, "r_cm", true);
            prof.rho_cgs = detail::ReadH5Dataset1DDouble(rad_grp, "rho_cgs", true);
            prof.T_K = detail::ReadH5Dataset1DDouble(rad_grp, "T_K", true);
            prof.P_gas_cgs = detail::ReadH5Dataset1DDouble(rad_grp, "P_gas_cgs", true);
            prof.P_tot_cgs = detail::ReadH5Dataset1DDouble(rad_grp, "P_tot_cgs", false);
            if (prof.P_tot_cgs.empty())
                prof.P_tot_cgs = prof.P_gas_cgs;
            prof.v_r_cms = detail::ReadH5Dataset1DDouble(rad_grp, "v_r_cms", true);
            prof.v_puls_cms = detail::ReadH5Dataset1DDouble(rad_grp, "v_puls_cms", false);
            prof.M_enc_g = detail::ReadH5Dataset1DDouble(rad_grp, "M_enc_g", true);
            prof.tau_es = detail::ReadH5Dataset1DDouble(rad_grp, "tau_es", false);
            H5Gclose(rad_grp);

            hid_t fate_grp = H5Gopen2(file_id, "passive_fates", H5P_DEFAULT);
            if (fate_grp < 0)
                throw std::runtime_error("Missing passive_fates group in " + h5_path);
            for (std::size_t k = 0; k < kFateCount; ++k)
                prof.fates[k] = detail::ReadH5Dataset1DDouble(fate_grp, kSortedFateNames[k].c_str(), true);
            H5Gclose(fate_grp);

            if (H5Lexists(file_id, "voronoi_3d_realization", H5P_DEFAULT) > 0)
            {
                hid_t v3d_grp = H5Gopen2(file_id, "voronoi_3d_realization", H5P_DEFAULT);
                if (v3d_grp >= 0)
                {
                    prof.has_3d_plumes = true;
                    prof.l_max = static_cast<std::int32_t>(detail::ReadH5AttrInt64(v3d_grp, "l_max", 0, false));
                    prof.sigma_ln_max = detail::ReadH5AttrDouble(v3d_grp, "sigma_ln_max", 0.0, false);
                    prof.vel_disp_3d_kms = detail::ReadH5AttrDouble(v3d_grp, "vel_disp_3d_kms", 0.0, false);
                    prof.plume_seed = detail::ReadH5AttrInt64(v3d_grp, "seed", 0, false);
                    prof.clumping_C_at_2e14 = detail::ReadH5AttrDouble(v3d_grp, "clumping_C_at_2e14", 1.0, false);
                    prof.est_cont_pol_pct = detail::ReadH5AttrDouble(v3d_grp, "est_cont_pol_pct", 0.0, false);
                    prof.modes_l = detail::ReadH5Dataset1DInt32(v3d_grp, "modes_l", true);
                    prof.modes_m = detail::ReadH5Dataset1DInt32(v3d_grp, "modes_m", true);
                    prof.a_lm = detail::ReadH5Dataset1DDouble(v3d_grp, "a_lm", true);
                    prof.radial_envelope_w_r = detail::ReadH5Dataset1DDouble(v3d_grp, "radial_envelope_w_r", true);
                    prof.solid_angle_norm_r = detail::ReadH5Dataset1DDouble(v3d_grp, "solid_angle_norm_r", true);
                    H5Gclose(v3d_grp);
                }
            }
        }
        catch (...)
        {
            H5Fclose(file_id);
            throw;
        }
        H5Fclose(file_id);
    }

#ifdef RICH_MPI
    detail::BcastString(prof.source_path, comm);
    detail::BcastString(prof.model_name, comm);
    detail::BcastString(prof.family, comm);
    detail::BcastString(prof.description, comm);

    std::array<double, 12> scalars{};
    std::array<std::int64_t, 4> ints{};
    if (rank == 0)
    {
        scalars = {
            prof.M_star_Msun, prof.R_star_cm, prof.R_dust_cm, prof.T_eff_K,
            prof.X_H, prof.Y_He, prof.Z_met, prof.kappa_es_cgs,
            prof.sigma_ln_max, prof.vel_disp_3d_kms, prof.clumping_C_at_2e14,
            prof.est_cont_pol_pct
        };
        ints = {
            prof.idx_R_star,
            prof.has_3d_plumes ? 1 : 0,
            static_cast<std::int64_t>(prof.l_max),
            prof.plume_seed
        };
    }
    MPI_Bcast(scalars.data(), static_cast<int>(scalars.size()), MPI_DOUBLE, 0, comm);
    MPI_Bcast(ints.data(), static_cast<int>(ints.size()), MPI_INT64_T, 0, comm);
    if (rank != 0)
    {
        prof.M_star_Msun = scalars[0];
        prof.R_star_cm = scalars[1];
        prof.R_dust_cm = scalars[2];
        prof.T_eff_K = scalars[3];
        prof.X_H = scalars[4];
        prof.Y_He = scalars[5];
        prof.Z_met = scalars[6];
        prof.kappa_es_cgs = scalars[7];
        prof.sigma_ln_max = scalars[8];
        prof.vel_disp_3d_kms = scalars[9];
        prof.clumping_C_at_2e14 = scalars[10];
        prof.est_cont_pol_pct = scalars[11];
        prof.idx_R_star = ints[0];
        prof.has_3d_plumes = (ints[1] != 0);
        prof.l_max = static_cast<std::int32_t>(ints[2]);
        prof.plume_seed = ints[3];
    }

    detail::BcastDoubleVec(prof.r_cm, comm);
    detail::BcastDoubleVec(prof.rho_cgs, comm);
    detail::BcastDoubleVec(prof.T_K, comm);
    detail::BcastDoubleVec(prof.P_gas_cgs, comm);
    detail::BcastDoubleVec(prof.P_tot_cgs, comm);
    detail::BcastDoubleVec(prof.v_r_cms, comm);
    detail::BcastDoubleVec(prof.v_puls_cms, comm);
    detail::BcastDoubleVec(prof.M_enc_g, comm);
    detail::BcastDoubleVec(prof.tau_es, comm);
    for (std::size_t k = 0; k < kFateCount; ++k)
        detail::BcastDoubleVec(prof.fates[k], comm);

    if (prof.has_3d_plumes)
    {
        detail::BcastInt32Vec(prof.modes_l, comm);
        detail::BcastInt32Vec(prof.modes_m, comm);
        detail::BcastDoubleVec(prof.a_lm, comm);
        detail::BcastDoubleVec(prof.radial_envelope_w_r, comm);
        detail::BcastDoubleVec(prof.solid_angle_norm_r, comm);
    }
#endif

    detail::PopulateLogCachesAndValidate(prof);
    return prof;
}

// Optional override of 3D plume/clump modulation parameters from a lightweight JSON file
// (supports keys "plume_amplitude_scale", "sigma_ln_max", and "vel_disp_3d_kms").
inline void ApplyPlumeJsonParameters(RSGProfile1D& prof, std::string const& json_path)
{
    if (json_path.empty())
        return;
    std::ifstream in(json_path);
    if (!in)
        throw std::runtime_error("Failed to open plume JSON parameter file: " + json_path);
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string const text = ss.str();

    auto parse_number = [&](char const* key, double& target) {
        std::regex re(std::string("\"") + key + "\"\\s*:\\s*([-+]?[0-9]*\\.?[0-9]+([eE][-+]?[0-9]+)?)");
        std::smatch match;
        if (std::regex_search(text, match, re) && match.size() >= 2)
            target = std::stod(match[1].str());
    };

    double requested_sigma = prof.sigma_ln_max;
    double explicit_scale = -1.0;
    parse_number("sigma_ln_max", requested_sigma);
    parse_number("plume_amplitude_scale", explicit_scale);
    parse_number("vel_disp_3d_kms", prof.vel_disp_3d_kms);

    if (explicit_scale >= 0.0 && std::isfinite(explicit_scale))
    {
        prof.plume_amplitude_scale = explicit_scale;
    }
    else if (prof.sigma_ln_max > 0.0 && requested_sigma >= 0.0 && std::isfinite(requested_sigma))
    {
        prof.plume_amplitude_scale = requested_sigma / prof.sigma_ln_max;
        prof.sigma_ln_max = requested_sigma;
    }
}

// Orthonormal real spherical harmonic Y_{ell, m}^real(cos_theta, phi) matching
// build_rsg_csm_profiles.py (unit L2 norm over the sphere: integral |Y|^2 dOmega = 1).
inline double EvalRealSphericalHarmonic(int ell, int m, double cos_theta, double phi)
{
    int const am = std::abs(m);
    if (ell < 0 || am > ell)
        return 0.0;
    double const x = std::clamp(cos_theta, -1.0, 1.0);
    double const sin_theta = std::sqrt(std::max(0.0, 1.0 - x * x));

    // Un-Condon-Shortley associated Legendre P_l^{|m|}(x):
    // matches (-1)^m * scipy.special.sph_harm convention in build_rsg_csm_profiles.py.
    double pmm = 1.0;
    if (am > 0)
    {
        double fact = 1.0;
        for (int i = 1; i <= am; ++i)
        {
            pmm *= fact * sin_theta;
            fact += 2.0;
        }
    }
    double plm = pmm;
    if (ell > am)
    {
        double pmmp1 = x * static_cast<double>(2 * am + 1) * pmm;
        if (ell == am + 1)
        {
            plm = pmmp1;
        }
        else
        {
            double prev2 = pmm;
            double prev1 = pmmp1;
            for (int ll = am + 2; ll <= ell; ++ll)
            {
                plm = (static_cast<double>(2 * ll - 1) * x * prev1 -
                       static_cast<double>(ll + am - 1) * prev2) /
                      static_cast<double>(ll - am);
                prev2 = prev1;
                prev1 = plm;
            }
        }
    }

    // Normalization N_{l,|m|} = sqrt((2l+1)/(4*pi) * (l-|m|)! / (l+|m|)!)
    double ratio = 1.0;
    for (int k = ell - am + 1; k <= ell + am; ++k)
        ratio /= static_cast<double>(k);
    double const norm = std::sqrt((static_cast<double>(2 * ell + 1) / (4.0 * kPi)) * ratio);

    if (m == 0)
        return norm * plm;
    if (m > 0)
        return std::sqrt(2.0) * norm * plm * std::cos(static_cast<double>(am) * phi);
    return std::sqrt(2.0) * norm * plm * std::sin(static_cast<double>(am) * phi);
}

// Smooth physical Saha electron fraction x_e in [1e-6, 1.0] relative to fully ionized H/He.
inline double ComputeElectronFractionSaha(double rho_cgs, double T_K, double X_H, double Y_He)
{
    double const rho = std::max(rho_cgs, 1e-30);
    double const T = std::max(T_K, 100.0);
    double const n_H = std::max(X_H * rho / kProtonMass, 1e-30);
    double const n_He = std::max(0.25 * Y_He * rho / kProtonMass, 0.0);
    double const n_e_max = std::max(n_H + 2.0 * n_He, 1e-30);

    double const thermal_factor =
        std::pow((2.0 * kPi * kElectronMass * kBoltzmannConstant * T) /
                     (kPlanckConstant * kPlanckConstant),
                 1.5);

    auto solve_ion = [&](double chi_ev, double g_ratio, double n_species) -> double {
        double const arg = (chi_ev * kEvToErg) / (kBoltzmannConstant * T);
        if (arg > 600.0)
            return 0.0;
        double const S = g_ratio * thermal_factor * std::exp(-arg);
        double const q = S / std::max(n_species, 1e-30);
        if (q > 1e8)
            return 1.0;
        double const x = 0.5 * (-q + std::sqrt(q * q + 4.0 * q));
        return std::clamp(x, 0.0, 1.0);
    };

    double const x_HII = solve_ion(13.5984, 1.0, n_H);
    double const x_HeII = solve_ion(24.5874, 4.0, std::max(n_H * x_HII + n_He, 1e-30));
    double const x_HeIII = x_HeII * solve_ion(54.4178, 1.0, std::max(n_H * x_HII + n_He * x_HeII, 1e-30));
    double const n_e = n_H * x_HII + n_He * (x_HeII + x_HeIII);
    return std::clamp(n_e / n_e_max, 1e-6, 1.0);
}

// Smoothly interpolate enclosed gravitational mass M_enc(r) [g] in log r.
inline double InterpolateEnclosedMass(RSGProfile1D const& prof, double r_cm)
{
    double const r_min = prof.r_cm.front();
    double const r_max = prof.r_cm.back();
    if (r_cm <= 0.0)
        return 0.0;
    if (r_cm <= r_min)
    {
        double const frac = r_cm / r_min;
        return prof.M_enc_g.front() * frac * frac * frac;
    }
    if (r_cm >= r_max)
        return prof.M_enc_g.back();

    double const lr = std::log(r_cm);
    auto it = std::upper_bound(prof.log_r.begin(), prof.log_r.end(), lr);
    std::size_t const i1 = static_cast<std::size_t>(std::distance(prof.log_r.begin(), it));
    std::size_t const i0 = i1 - 1;
    double const w = (lr - prof.log_r[i0]) / (prof.log_r[i1] - prof.log_r[i0]);
    return std::exp((1.0 - w) * prof.log_M_enc[i0] + w * prof.log_M_enc[i1]);
}

// Interpolate the RSG + CSM profile smoothly in log(r) onto an arbitrary 3D position,
// optionally applying the profile's mass-conserving 3D real spherical-harmonic plume field.
inline RSGSample3D SampleRSGProfile3D(
    RSGProfile1D const& prof,
    Vector3D const& pos,
    bool enable_3d_plumes = false)
{
    RSGSample3D out;
    double const r = std::sqrt(pos.x * pos.x + pos.y * pos.y + pos.z * pos.z);
    out.r_cm = r;

    double const r_min = prof.r_cm.front();
    double const r_max = prof.r_cm.back();
    double w_env = 0.0;
    double norm_ang = 1.0;

    if (r <= r_min)
    {
        double const frac = (r_min > 0.0) ? (r / r_min) : 0.0;
        out.rho_cgs = prof.rho_cgs.front();
        out.T_K = prof.T_K.front();
        out.P_gas_cgs = prof.P_gas_cgs.front();
        out.P_tot_cgs = prof.P_tot_cgs.front();
        out.v_r_cms = prof.v_r_cms.front() * frac;
        out.M_enc_g = prof.M_enc_g.front() * frac * frac * frac;
        for (std::size_t k = 0; k < kFateCount; ++k)
            out.fates[k] = prof.fates[k].front();
        if (prof.has_3d_plumes)
        {
            w_env = prof.radial_envelope_w_r.front();
            norm_ang = prof.solid_angle_norm_r.front();
        }
    }
    else if (r >= r_max)
    {
        double const ratio = r_max / r;
        double const rho_scale = ratio * ratio;
        out.rho_cgs = prof.rho_cgs.back() * rho_scale;
        out.T_K = prof.T_K.back();
        out.P_gas_cgs = prof.P_gas_cgs.back() * rho_scale;
        out.P_tot_cgs = prof.P_tot_cgs.back() * rho_scale;
        out.v_r_cms = prof.v_r_cms.back();
        out.M_enc_g = prof.M_enc_g.back();
        for (std::size_t k = 0; k < kFateCount; ++k)
            out.fates[k] = prof.fates[k].back();
        if (prof.has_3d_plumes)
        {
            w_env = prof.radial_envelope_w_r.back();
            norm_ang = prof.solid_angle_norm_r.back();
        }
    }
    else
    {
        double const lr = std::log(r);
        auto it = std::upper_bound(prof.log_r.begin(), prof.log_r.end(), lr);
        std::size_t const i1 = static_cast<std::size_t>(std::distance(prof.log_r.begin(), it));
        std::size_t const i0 = i1 - 1;
        double const w = (lr - prof.log_r[i0]) / (prof.log_r[i1] - prof.log_r[i0]);
        double const omw = 1.0 - w;

        out.rho_cgs = std::exp(omw * prof.log_rho[i0] + w * prof.log_rho[i1]);
        out.T_K = std::exp(omw * prof.log_T[i0] + w * prof.log_T[i1]);
        out.P_gas_cgs = std::exp(omw * prof.log_P_gas[i0] + w * prof.log_P_gas[i1]);
        out.P_tot_cgs = std::exp(omw * prof.log_P_tot[i0] + w * prof.log_P_tot[i1]);
        out.v_r_cms = omw * prof.v_r_cms[i0] + w * prof.v_r_cms[i1];
        out.M_enc_g = std::exp(omw * prof.log_M_enc[i0] + w * prof.log_M_enc[i1]);
        for (std::size_t k = 0; k < kFateCount; ++k)
            out.fates[k] = std::max(0.0, omw * prof.fates[k][i0] + w * prof.fates[k][i1]);
        if (prof.has_3d_plumes)
        {
            w_env = omw * prof.radial_envelope_w_r[i0] + w * prof.radial_envelope_w_r[i1];
            norm_ang = omw * prof.solid_angle_norm_r[i0] + w * prof.solid_angle_norm_r[i1];
        }
    }

    // Renormalize passive fates to exact unit simplex.
    double fsum = 0.0;
    for (double& fk : out.fates)
    {
        fk = std::max(0.0, fk);
        fsum += fk;
    }
    if (fsum > 0.0)
    {
        for (double& fk : out.fates)
            fk /= fsum;
    }
    else
    {
        out.fates = {0.0, 0.0, 0.0, 0.0, 0.0, 1.0};
    }

    // Optional mass-conserving 3D real spherical-harmonic plume/clump density modulation.
    if (enable_3d_plumes && prof.has_3d_plumes && r > 0.0 && w_env > 0.0 && prof.plume_amplitude_scale > 0.0)
    {
        double const cos_theta = std::clamp(pos.z / r, -1.0, 1.0);
        double const phi = std::atan2(pos.y, pos.x);
        double delta = 0.0;
        for (std::size_t k = 0; k < prof.a_lm.size(); ++k)
        {
            delta += prof.a_lm[k] *
                     EvalRealSphericalHarmonic(prof.modes_l[k], prof.modes_m[k], cos_theta, phi);
        }
        double const exponent = std::clamp(prof.plume_amplitude_scale * w_env * delta, -6.0, 6.0);
        double const denom = (std::abs(prof.plume_amplitude_scale - 1.0) < 1e-12)
                                 ? std::max(norm_ang, 1e-12)
                                 : std::pow(std::max(norm_ang, 1e-12),
                                            prof.plume_amplitude_scale * prof.plume_amplitude_scale);
        out.plume_factor = std::exp(exponent) / denom;
        out.rho_cgs *= out.plume_factor;
        out.P_gas_cgs *= out.plume_factor;
        out.P_tot_cgs *= out.plume_factor;
    }

    out.x_e = ComputeElectronFractionSaha(out.rho_cgs, out.T_K, prof.X_H, prof.Y_He);
    return out;
}

} // namespace rsg_pilot

#endif // RSG_FALLBACK_PILOT_PROFILE_LOADER_HPP
