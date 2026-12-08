#include "STAgreyOpacity.hpp"

STAgreyOpacity::STAgreyOpacity(std::string file_directory)
{
    size_t const Nmatrix = 128;
    std::vector<double> temp = read_vector(file_directory + "ross.txt");
    rossland_.resize(Nmatrix);
    for(size_t i = 0; i < Nmatrix; ++i)
    {
        rossland_[i].resize(Nmatrix);
        for(size_t j = 0; j < Nmatrix; ++j)
            rossland_[i][j] = temp[i * Nmatrix + j];
    }
    temp = read_vector(file_directory +"planck.txt");
    planck_.resize(Nmatrix);
    for(size_t i = 0; i < Nmatrix; ++i)
    {
        planck_[i].resize(Nmatrix);
        for(size_t j = 0; j < Nmatrix; ++j)
            planck_[i][j] = temp[i * Nmatrix + j];
    }
    temp = read_vector(file_directory +"scatter.txt");
    scatter_.resize(Nmatrix);
    for(size_t i = 0; i < Nmatrix; ++i)
    {
        scatter_[i].resize(Nmatrix);
        for(size_t j = 0; j < Nmatrix; ++j)
            scatter_[i][j] = temp[i * Nmatrix + j];
    }
    T_ = read_vector(file_directory +"T.txt");
    rho_ = read_vector(file_directory +"rho.txt");
    NMatrix_ = Nmatrix;
    FlatRossland_.resize(Nmatrix * Nmatrix);
    FlatPlanck_.resize(Nmatrix * Nmatrix);
    FlatScatter_.resize(Nmatrix * Nmatrix);
    for(size_t i = 0; i < Nmatrix; ++i)
        for(size_t j = 0; j < Nmatrix; ++j) {
            FlatRossland_[i * Nmatrix + j] = rossland_[i][j];
            FlatPlanck_[i * Nmatrix + j] = planck_[i][j];
            FlatScatter_[i * Nmatrix + j] = scatter_[i][j];
        }
    if(!rho_.empty()) {
        ExpRhoMin_ = std::exp(rho_[0]);
        ExpRhoMax_ = std::exp(rho_.back());
    }
    if(T_.size() > 1 && T_.back() > T_[0])
        InvDT_ = static_cast<double>(T_.size() - 1) / (T_.back() - T_[0]);
    if(rho_.size() > 1 && rho_.back() > rho_[0])
        InvDRho_ = static_cast<double>(rho_.size() - 1) / (rho_.back() - rho_[0]);
}

namespace {

inline std::size_t FindUpperIndexFast(double const Xi, std::vector<double> const& Axis, double const InvStep,
    char const* const TooLargeMsg, char const* const TooSmallMsg)
{
    std::size_t const Count = Axis.size();
    if(Xi > Axis.back())
        throw UniversalError(TooLargeMsg);
    if(!(Xi >= Axis[0]))
        throw UniversalError(TooSmallMsg);
    std::size_t Idx = 1;
    if(InvStep > 0.0 && Count > 2) {
        double const Pos = (Xi - Axis[0]) * InvStep;
        if(Pos >= static_cast<double>(Count - 1))
            Idx = Count - 1;
        else if(Pos > 0.0)
            Idx = static_cast<std::size_t>(Pos) + 1;
    }
    while(Idx > 1 && Xi < Axis[Idx - 1])
        --Idx;
    while(Idx + 1 < Count && !(Xi < Axis[Idx]))
        ++Idx;
    return Idx;
}

inline double BiLinearFlatFast(double const Xi, double const Yi, std::vector<double> const& X, double const InvDx,
    std::vector<double> const& Y, double const InvDy, double const* const FlatData, std::size_t const Ny)
{
    std::size_t const Idx = FindUpperIndexFast(Xi, X, InvDx,
        "X too large in BiLinearInterpolation", "X too small in BiLinearInterpolation");
    std::size_t const Idy = FindUpperIndexFast(Yi, Y, InvDy,
        "Y too large in BiLinearInterpolation", "Y too small in BiLinearInterpolation");
    double const X0 = X[Idx - 1];
    double const X1 = X[Idx];
    double const Y0 = Y[Idy - 1];
    double const Y1 = Y[Idy];
    double const Delta = 1.0 / ((X1 - X0) * (Y1 - Y0));
    double const* const Row0 = FlatData + (Idx - 1) * Ny;
    double const* const Row1 = FlatData + Idx * Ny;
    return (Row0[Idy - 1] * (X1 - Xi) * (Y1 - Yi) + Row1[Idy - 1] * (Xi - X0) * (Y1 - Yi) +
            Row0[Idy] * (X1 - Xi) * (Yi - Y0) + Row1[Idy] * (Xi - X0) * (Yi - Y0)) * Delta;
}

} // namespace

double STAgreyOpacity::Interpolate2DFlatFast(double const X, double const Y, std::vector<double> const& FlatData,
    double const XHighSlope, std::size_t const SlopeLength) const
{
    if(T_.size() <= SlopeLength || rho_.size() <= SlopeLength)
        throw UniversalError("Interpolate2DTable: x_vec.size() <= slope_length || y__vec.size() <= slope_length");
    double const* const Data = FlatData.data();
    std::size_t const Ny = NMatrix_;
    if(X < T_[0]) {
        if(Y < rho_[0]) {
            double const YSlope = (Data[SlopeLength - 1] - Data[0]) / (rho_[SlopeLength - 1] - rho_[0]);
            double const XSlope = (Data[(SlopeLength - 1) * Ny] - Data[0]) / (T_[SlopeLength - 1] - T_[0]);
            return std::exp(Data[0] + YSlope * (Y - rho_[0]) + XSlope * (X - T_[0]));
        }
        double const DataX0 = BiLinearFlatFast(T_[0] * 1.00001, Y, T_, InvDT_, rho_, InvDRho_, Data, Ny);
        double const XSlope = (BiLinearFlatFast(T_[SlopeLength - 1], Y, T_, InvDT_, rho_, InvDRho_, Data, Ny) -
            DataX0) / (T_[SlopeLength - 1] - T_[0]);
        return std::exp(DataX0 + XSlope * (X - T_[0]));
    }
    if(X > T_.back()) {
        std::size_t const LastRow = (T_.size() - 1) * Ny;
        if(Y < rho_[0]) {
            double const YSlope = (Data[LastRow + SlopeLength - 1] - Data[LastRow]) /
                (rho_[SlopeLength - 1] - rho_[0]);
            return std::exp(Data[LastRow] + YSlope * (Y - rho_[0]) + XHighSlope * (X - T_.back()));
        }
        return std::exp(BiLinearFlatFast(T_.back() * 0.99999, Y, T_, InvDT_, rho_, InvDRho_, Data, Ny) +
            XHighSlope * (X - T_.back()));
    }
    if(Y < rho_[0]) {
        double const DataY0 = BiLinearFlatFast(X, rho_[0] * 0.9999, T_, InvDT_, rho_, InvDRho_, Data, Ny);
        double const YSlope = (BiLinearFlatFast(X, rho_[SlopeLength - 1], T_, InvDT_, rho_, InvDRho_, Data, Ny) -
            DataY0) / (rho_[SlopeLength - 1] - rho_[0]);
        return std::exp(DataY0 + YSlope * (Y - rho_[0]));
    }
    return std::exp(BiLinearFlatFast(X, Y, T_, InvDT_, rho_, InvDRho_, Data, Ny));
}

double STAgreyOpacity::CalcDiffusionCoefficientFast(double const Density, double const LogDensity,
    double const LogTemperature) const
{
    double D = LogDensity;
    double DRatio = 1.0;
    if(D < rho_[0]) {
        double const Scattering = CalcScatteringOpacityFast(Density, LogDensity, LogTemperature);
        double const SigmaRossland = Interpolate2DFlatFast(LogTemperature, D, FlatRossland_);
        return CG::speed_of_light / (3 * std::max(SigmaRossland, Scattering));
    }
    if(D > rho_.back()) {
        DRatio = Density / ExpRhoMax_;
        D = rho_.back();
    }
    return CG::speed_of_light / (3 * Interpolate2DFlatFast(LogTemperature, D, FlatRossland_) * DRatio);
}

double STAgreyOpacity::CalcPlanckOpacityFast(double const Density, double const LogDensity,
    double const LogTemperature) const
{
    double D = LogDensity;
    double DRatio = 1.0;
    double DSlope = 2.0;
    if(D < rho_[0]) {
        if(LogTemperature > T_[0] && LogTemperature < T_.back()) {
            std::size_t Idx = 0;
            std::size_t const Count = T_.size();
            if(InvDT_ > 0.0 && Count > 1) {
                double const Pos = (LogTemperature - T_[0]) * InvDT_;
                if(Pos >= static_cast<double>(Count))
                    Idx = Count - 1;
                else if(Pos > 0.0)
                    Idx = static_cast<std::size_t>(Pos);
            }
            while(Idx > 0 && !(T_[Idx - 1] < LogTemperature))
                --Idx;
            while(Idx < Count && T_[Idx] < LogTemperature)
                ++Idx;
            DSlope = (FlatPlanck_[Idx * NMatrix_ + 10] - FlatPlanck_[Idx * NMatrix_]) / (rho_[10] - rho_[0]);
            if(DSlope < 0.35 || DSlope > 2.75) {
                std::cout << "planck slope " << DSlope << " T " << LogTemperature << " idx " << Idx << std::endl;
                throw UniversalError("Planck opacity interpolation failed");
            }
        }
        DRatio = Density / ExpRhoMin_;
        D = rho_[0];
    }
    if(D > rho_.back()) {
        DRatio = Density / ExpRhoMax_;
        D = rho_.back();
    }
    return Interpolate2DFlatFast(LogTemperature, D, FlatPlanck_, -3.5) * std::pow(DRatio, DSlope);
}

double STAgreyOpacity::CalcScatteringOpacityFast(double const Density, double const LogDensity,
    double const LogTemperature) const
{
    double D = LogDensity;
    double DRatio = 1.0;
    if(D < rho_[0]) {
        DRatio = Density / ExpRhoMin_;
        D = rho_[0];
    }
    if(D > rho_.back()) {
        DRatio = Density / ExpRhoMax_;
        D = rho_.back();
    }
    return Interpolate2DFlatFast(LogTemperature, D, FlatScatter_) * DRatio;
}

double STAgreyOpacity::CalcDiffusionCoefficient(ComputationalCell3D const& cell) const 
{
    double const T = std::log(cell.temperature);
    double d = std::log(cell.density);
    double d_ratio = 1;
    if(d < rho_[0])
    {
        double const scattering = CalcScatteringOpacity(cell);
        double sigma_rossland = Interpolate2DTable(T, d, T_, rho_, rossland_);
        return CG::speed_of_light / (3 * std::max(sigma_rossland, scattering));
    }
    if(d > rho_.back())
    {
        d_ratio = cell.density / std::exp(rho_.back());
        d = rho_.back();
    }
    return CG::speed_of_light / (3 * Interpolate2DTable(T, d, T_, rho_, rossland_) * d_ratio);
}

double STAgreyOpacity::CalcPlanckOpacity(const ComputationalCell3D &cell) const
{
    return CalcPlanckOpacityAtTemperature(cell, cell.temperature);
}

double STAgreyOpacity::CalcPlanckOpacityAtTemperature(const ComputationalCell3D &cell, double temperature) const
{
    double const T = std::log(temperature);
    double d = std::log(cell.density);
    double d_ratio = 1;
    double d_slope = 2;
    if(d < rho_[0])
    {
        if(T > T_[0] && T < T_.back())
        {
            auto it = std::lower_bound(T_.begin(), T_.end(), T);
            auto idx = std::distance(T_.begin(), it);
            d_slope = (planck_[idx][10] - planck_[idx][0]) / (rho_[10] - rho_[0]);
            // d_slope = (planck_[10][idx] - planck_[0][idx]) / (rho_[10] - rho_[0]);
            if(d_slope < 0.35 || d_slope > 2.75)
            {
                std::cout<<"planck slope "<<d_slope<<" T "<<T<<" idx "<<idx<<std::endl;
                throw UniversalError("Planck opacity interpolation failed");
            }
        }
        d_ratio = cell.density / std::exp(rho_[0]);
        d = rho_[0];
    }
    if(d > rho_.back())
    {
        d_ratio = cell.density / std::exp(rho_.back());
        d = rho_.back();
    }
    return Interpolate2DTable(T, d, T_, rho_, planck_, -3.5) * std::pow(d_ratio, d_slope);
}

double STAgreyOpacity::CalcScatteringOpacity(const ComputationalCell3D &cell) const
{
    return CalcScatteringOpacityAtTemperature(cell, cell.temperature);
}

double STAgreyOpacity::CalcScatteringOpacityAtTemperature(const ComputationalCell3D &cell, double temperature) const
{
    double const T = std::log(temperature);
    double d = std::log(cell.density);
    double d_ratio = 1;
    if(d < rho_[0])
    {
        d_ratio = cell.density / std::exp(rho_[0]);
        d = rho_[0];
    }
    if(d > rho_.back())
    {
        d_ratio = cell.density / std::exp(rho_.back());
        d = rho_.back();
    }
    return Interpolate2DTable(T, d, T_, rho_, scatter_) * d_ratio;
}