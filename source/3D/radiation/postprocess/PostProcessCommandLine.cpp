#include <algorithm>
#include "PostProcessCommandLine.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace PostProcessIMC
{

std::string OptionValueName(OpacityScaleMode mode)
{
    switch (mode) {
    case OpacityScaleMode::None: return "none";
    case OpacityScaleMode::Rosseland: return "rosseland";
    case OpacityScaleMode::Planck: return "planck";
    case OpacityScaleMode::Auto: return "auto";
    }
    return "unknown";
}

std::string OptionValueName(FluxSourceFaceFlux mode)
{
    switch (mode) {
    case FluxSourceFaceFlux::Hydro: return "hydro";
    case FluxSourceFaceFlux::CellAverage: return "cell-average";
    case FluxSourceFaceFlux::HydroMultigroup: return "hydro-multigroup";
    case FluxSourceFaceFlux::Auto: return "auto";
    }
    return "unknown";
}

std::string OptionValueName(FluxSourceBoundaryMode mode)
{
    switch (mode) {
    case FluxSourceBoundaryMode::NetReflective: return "net-reflective";
    case FluxSourceBoundaryMode::Marshak: return "marshak";
    case FluxSourceBoundaryMode::LegacyClipped: return "legacy-clipped";
    }
    return "unknown";
}

std::string OptionValueName(CoolingLimitTimeMode mode)
{
    switch (mode) {
    case CoolingLimitTimeMode::Auto: return "auto";
    case CoolingLimitTimeMode::Snapshot: return "snapshot";
    case CoolingLimitTimeMode::ItsRung: return "its-rung";
    case CoolingLimitTimeMode::LocalCourant: return "local-courant";
    case CoolingLimitTimeMode::GlobalCourant: return "global-courant";
    }
    return "unknown";
}

std::string OptionValueName(MissingRadiation mode)
{
    switch (mode) {
    case MissingRadiation::Auto: return "auto";
    case MissingRadiation::ConserveEnergy: return "conserve-energy";
    case MissingRadiation::GasTemperature: return "gas-temperature";
    }
    return "unknown";
}

std::string OptionValueName(TemperatureRelaxationCerFlux mode)
{
    switch (mode) {
    case TemperatureRelaxationCerFlux::Auto: return "auto";
    case TemperatureRelaxationCerFlux::Fld: return "fld";
    case TemperatureRelaxationCerFlux::Hydro: return "hydro";
    }
    return "unknown";
}

namespace
{

struct Option
{
    std::string name;
    std::string type;
    std::string help;
    std::function<bool(std::string const&, std::string&)> set;
    std::function<std::string()> value;
};

bool ParseBool(std::string const& text, bool& value)
{
    if (text == "true") {
        value = true;
        return true;
    }
    if (text == "false") {
        value = false;
        return true;
    }
    return false;
}

// A finite number, or also +-infinity ("inf") when allowInfinity is set.
bool ParseDouble(std::string const& text, double& value, bool allowInfinity = false)
{
    errno = 0;
    char* end = nullptr;
    double const parsed = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || *end != '\0' || std::isnan(parsed))
        return false;
    if (std::isinf(parsed) ? !allowInfinity : errno == ERANGE)
        return false;
    value = parsed;
    return true;
}

bool ParseSize(std::string const& text, size_t& value)
{
    // Digits only: strtoull would accept leading spaces and a sign (" -1"
    // becomes the largest value).
    if (text.empty() || !std::all_of(text.begin(), text.end(),
                                     [](unsigned char c) { return c >= '0' && c <= '9'; }))
        return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long const parsed = std::strtoull(text.c_str(), &end, 10);
    if (errno == ERANGE || end == text.c_str() || *end != '\0' ||
        parsed > std::numeric_limits<size_t>::max())
        return false;
    value = static_cast<size_t>(parsed);
    return true;
}

bool ParseInt(std::string const& text, int& value)
{
    errno = 0;
    char* end = nullptr;
    long const parsed = std::strtol(text.c_str(), &end, 10);
    if (errno == ERANGE || end == text.c_str() || *end != '\0' ||
        parsed < std::numeric_limits<int>::min() ||
        parsed > std::numeric_limits<int>::max())
        return false;
    value = static_cast<int>(parsed);
    return true;
}

std::string FormatDouble(double value)
{
    std::ostringstream stream;
    stream << std::setprecision(17) << value;
    return stream.str();
}

void AddString(std::vector<Option>& options, std::string name,
               std::string help, std::string& target)
{
    options.push_back(Option{
        std::move(name), "string", std::move(help),
        [&target](std::string const& text, std::string&) {
            target = text;
            return true;
        },
        [&target]() { return target; }});
}

void AddBool(std::vector<Option>& options, std::string name,
             std::string help, bool& target)
{
    options.push_back(Option{
        std::move(name), "bool", std::move(help),
        [&target](std::string const& text, std::string& error) {
            if (!ParseBool(text, target)) {
                error = "expected true or false";
                return false;
            }
            return true;
        },
        [&target]() { return target ? "true" : "false"; }});
}

void AddDouble(std::vector<Option>& options, std::string name,
               std::string help, double& target)
{
    options.push_back(Option{
        std::move(name), "number", std::move(help),
        [&target](std::string const& text, std::string& error) {
            if (!ParseDouble(text, target)) {
                error = "expected a finite number";
                return false;
            }
            return true;
        },
        [&target]() { return FormatDouble(target); }});
}

// A number >= 0, or "inf" (std::strtod spellings) for no limit.
void AddLimit(std::vector<Option>& options, std::string name,
              std::string help, double& target)
{
    options.push_back(Option{
        std::move(name), "number|inf", std::move(help),
        [&target](std::string const& text, std::string& error) {
            double parsed = 0.0;
            if (!ParseDouble(text, parsed, true) || !(parsed >= 0.0)) {
                error = "expected a number >= 0 or inf";
                return false;
            }
            target = parsed;
            return true;
        },
        [&target]() { return FormatDouble(target); }});
}

void AddSize(std::vector<Option>& options, std::string name,
             std::string help, size_t& target)
{
    options.push_back(Option{
        std::move(name), "integer", std::move(help),
        [&target](std::string const& text, std::string& error) {
            if (!ParseSize(text, target)) {
                error = "expected a non-negative integer";
                return false;
            }
            return true;
        },
        [&target]() { return std::to_string(target); }});
}

void AddInt(std::vector<Option>& options, std::string name,
            std::string help, int& target)
{
    options.push_back(Option{
        std::move(name), "integer", std::move(help),
        [&target](std::string const& text, std::string& error) {
            if (!ParseInt(text, target)) {
                error = "expected an integer";
                return false;
            }
            return true;
        },
        [&target]() { return std::to_string(target); }});
}

void AddCommunicationMode(std::vector<Option>& options,
                          MonteCarloCommunication& target)
{
    options.push_back(Option{
        "transport.communication", "auto|rdma|p2p",
        "Monte Carlo particle-exchange engine; p2p is two-sided MPI.",
        [&target](std::string const& text, std::string& error) {
            if (text == "auto")
                target = MonteCarloCommunication::Auto;
            else if (text == "rdma")
                target = MonteCarloCommunication::Rdma;
            else if (text == "p2p" || text == "two-sided")
                target = MonteCarloCommunication::TwoSided;
            else {
                error = "expected auto, rdma, or p2p";
                return false;
            }
            return true;
        },
        [&target]() {
            if (target == MonteCarloCommunication::Rdma)
                return std::string("rdma");
            if (target == MonteCarloCommunication::TwoSided)
                return std::string("p2p");
            return std::string("auto");
        }});
}

void AddFluxSourceSurfaceMode(std::vector<Option>& options,
                              PostProcessIMC::FluxSourceSurfaceMode& target)
{
    using Mode = PostProcessIMC::FluxSourceSurfaceMode;
    options.push_back(Option{
        "flux-source.surface-mode", "grey|mg-innermost",
        "CER surface: grey effective depth, or the innermost per-group depth.",
        [&target](std::string const& text, std::string& error) {
            if (text == "grey" || text == "gray")
                target = Mode::Grey;
            else if (text == "mg-innermost" || text == "multigroup-innermost")
                target = Mode::MultigroupInnermost;
            else {
                error = "expected grey or mg-innermost";
                return false;
            }
            return true;
        },
        [&target]() {
            return std::string(target == Mode::MultigroupInnermost ? "mg-innermost" : "grey");
        }});
}

void AddFluxSourceSpectrumTemperature(std::vector<Option>& options,
                                      PostProcessIMC::FluxSourceSpectrumTemperature& target)
{
    using Mode = PostProcessIMC::FluxSourceSpectrumTemperature;
    options.push_back(Option{
        "flux-source.spectrum-temperature", "radiation|gas",
        "Planck temperature of CER face packets (multigroup): the outer cell's radiation temperature (E_rad/a)^(1/4), or its gas temperature.",
        [&target](std::string const& text, std::string& error) {
            if (text == "radiation")
                target = Mode::Radiation;
            else if (text == "gas")
                target = Mode::Gas;
            else {
                error = "expected radiation or gas";
                return false;
            }
            return true;
        },
        [&target]() {
            return std::string(target == Mode::Radiation ? "radiation" : "gas");
        }});
}

void AddFluxSourceFaceFlux(std::vector<Option>& options,
                           PostProcessIMC::FluxSourceFaceFlux& target)
{
    using Mode = PostProcessIMC::FluxSourceFaceFlux;
    options.push_back(Option{
        "flux-source.face-flux", "auto|hydro|cell-average|hydro-multigroup",
        "CER face luminosity: the hydro's grey FLD flux across the face, the mean of the two cells' FLD fluxes, "
        "or the hydro's multigroup FLD flux per group (sets the face luminosity and spectrum). "
        "auto: hydro-multigroup for a multigroup snapshot, hydro otherwise.",
        [&target](std::string const& text, std::string& error) {
            if (text == "auto")
                target = Mode::Auto;
            else if (text == "hydro")
                target = Mode::Hydro;
            else if (text == "cell-average")
                target = Mode::CellAverage;
            else if (text == "hydro-multigroup")
                target = Mode::HydroMultigroup;
            else {
                error = "expected auto, hydro, cell-average or hydro-multigroup";
                return false;
            }
            return true;
        },
        [&target]() { return OptionValueName(target); }});
}

void AddCoolingLimitMode(std::vector<Option>& options,
                         PostProcessIMC::CoolingLimitMode& target)
{
    using Mode = PostProcessIMC::CoolingLimitMode;
    options.push_back(Option{
        "volume-emission.cooling-limit-mode", "temperature|emission",
        "How a hot cell is held to the cooling cap: cooled to the temperature that gives it, "
        "or kept at its snapshot temperature with its emission scaled (default; hard spectrum kept).",
        [&target](std::string const& text, std::string& error) {
            if (text == "temperature")
                target = Mode::Temperature;
            else if (text == "emission")
                target = Mode::Emission;
            else {
                error = "expected temperature or emission";
                return false;
            }
            return true;
        },
        [&target]() {
            return std::string(target == Mode::Temperature ? "temperature" : "emission");
        }});
}

void AddMissingRadiation(std::vector<Option>& options,
                         PostProcessIMC::MissingRadiation& target)
{
    using Mode = PostProcessIMC::MissingRadiation;
    options.push_back(Option{
        "input.missing-radiation", "auto|conserve-energy|gas-temperature",
        "LTE radiation for a snapshot without any (E_rad and E_g zero everywhere): conserve-energy "
        "(auto) shares each cell's internal energy between gas and radiation at one temperature, "
        "gas-temperature sets T_rad = T_gas. Refused for a snapshot with radiation.",
        [&target](std::string const& text, std::string& error) {
            if (text == "auto")
                target = Mode::Auto;
            else if (text == "conserve-energy")
                target = Mode::ConserveEnergy;
            else if (text == "gas-temperature")
                target = Mode::GasTemperature;
            else {
                error = "expected auto, conserve-energy or gas-temperature";
                return false;
            }
            return true;
        },
        [&target]() { return OptionValueName(target); }});
}

void AddOpacityMode(std::vector<Option>& options, OpacityScaleMode& target)
{
    options.push_back(Option{
        "opacity-scaling.mode", "auto|none|rosseland|planck",
        "Multigroup absorption normalization. auto: none for all snapshots (raw multigroup opacities, paired with "
        "automatic temperature relaxation on non-multigroup snapshots); explicit planck or rosseland is allowed on non-multigroup snapshots.",
        [&target](std::string const& text, std::string& error) {
            if (text == "auto")
                target = OpacityScaleMode::Auto;
            else if (text == "none")
                target = OpacityScaleMode::None;
            else if (text == "rosseland")
                target = OpacityScaleMode::Rosseland;
            else if (text == "planck")
                target = OpacityScaleMode::Planck;
            else {
                error = "expected auto, none, rosseland, or planck";
                return false;
            }
            return true;
        },
        [&target]() { return OptionValueName(target); }});
}

void AddTemperatureRelaxationIterations(std::vector<Option>& options, size_t& target)
{
    options.push_back(Option{
        "temperature-relaxation.iterations", "auto|integer",
        "Fleck=0 Lucy radiative-equilibrium iterations before the multigroup Fleck=1 pass. "
        "auto: " + std::to_string(kDefaultAutoTemperatureRelaxationIterations) +
        " on grey, group-mismatch, and no-radiation snapshots when flux-source is enabled and opacity-scaling resolves to none; "
        "0 on multigroup snapshots or with planck/rosseland scaling. Explicit 0 disables it.",
        [&target](std::string const& text, std::string& error) {
            if (text == "auto") {
                target = kAutoTemperatureRelaxationIterations;
                return true;
            }
            size_t parsed = 0;
            if (!ParseSize(text, parsed)) {
                error = "expected auto or a non-negative integer";
                return false;
            }
            if (parsed == kAutoTemperatureRelaxationIterations) {
                error = "integer value out of range";
                return false;
            }
            target = parsed;
            return true;
        },
        [&target]() {
            if (target == kAutoTemperatureRelaxationIterations)
                return std::string("auto");
            return std::to_string(target);
        }});
}

void AddTemperatureRelaxationCerFlux(
    std::vector<Option>& options, TemperatureRelaxationCerFlux& target)
{
    options.push_back(Option{
        "temperature-relaxation.cer-flux", "auto|fld|hydro",
        "CER boundary luminosity during temperature relaxation (and the subsequent multigroup Fleck=1 pass): "
        "auto selects hydro for net-reflective/marshak and fld for legacy-clipped; "
        "fld rescales CER faces uniformly (keeping their 3D angular pattern) so Phase-B escaping luminosity matches outer L_FLD; "
        "hydro keeps the raw hydro FLD face flux.",
        [&target](std::string const& text, std::string& error) {
            if (text == "auto")
                target = TemperatureRelaxationCerFlux::Auto;
            else if (text == "fld")
                target = TemperatureRelaxationCerFlux::Fld;
            else if (text == "hydro")
                target = TemperatureRelaxationCerFlux::Hydro;
            else {
                error = "expected auto, fld, or hydro";
                return false;
            }
            return true;
        },
        [&target]() { return OptionValueName(target); }});
}

void AddFluxSourceBoundaryMode(
    std::vector<Option>& options, FluxSourceBoundaryMode& target)
{
    options.push_back(Option{
        "flux-source.boundary-mode", "net-reflective|marshak|legacy-clipped",
        "CER surface and boundary condition: net-reflective (smooth C1 surface, per-patch net/pos flux scaling, reflective re-emission), "
        "marshak (half-range diffusive emission with inward core sink), or legacy-clipped (legacy nearest-ray mapping and raw positive clip).",
        [&target](std::string const& text, std::string& error) {
            if (text == "net-reflective")
                target = FluxSourceBoundaryMode::NetReflective;
            else if (text == "marshak")
                target = FluxSourceBoundaryMode::Marshak;
            else if (text == "legacy-clipped")
                target = FluxSourceBoundaryMode::LegacyClipped;
            else {
                error = "expected net-reflective, marshak, or legacy-clipped";
                return false;
            }
            return true;
        },
        [&target]() { return OptionValueName(target); }});
}

void AddCoolingLimitTimeMode(
    std::vector<Option>& options, CoolingLimitTimeMode& target)
{
    options.push_back(Option{
        "volume-emission.cooling-limit-time-mode", "auto|snapshot|its-rung|local-courant|global-courant",
        "Source of the per-cell hydro time step for the cooling limit: auto (snapshot /CellDt if present else its-rung), "
        "snapshot, its-rung, local-courant, or global-courant.",
        [&target](std::string const& text, std::string& error) {
            if (text == "auto")
                target = CoolingLimitTimeMode::Auto;
            else if (text == "snapshot")
                target = CoolingLimitTimeMode::Snapshot;
            else if (text == "its-rung")
                target = CoolingLimitTimeMode::ItsRung;
            else if (text == "local-courant")
                target = CoolingLimitTimeMode::LocalCourant;
            else if (text == "global-courant")
                target = CoolingLimitTimeMode::GlobalCourant;
            else {
                error = "expected auto, snapshot, its-rung, local-courant, or global-courant";
                return false;
            }
            return true;
        },
        [&target]() { return OptionValueName(target); }});
}

std::vector<Option> MakeRegistry(PostProcessConfig& c)
{
    std::vector<Option> options;
    options.reserve(72);

    AddString(options, "input.snapshot", "Snapshot3D HDF5 input.", c.input.snapshot);
    AddString(options, "input.multigroup-opacity-directory", "STA multigroup opacity tables.", c.input.multigroupOpacityDirectory);
    AddString(options, "input.grey-opacity-directory", "STA grey opacity tables.", c.input.greyOpacityDirectory);
    AddString(options, "input.eos-directory", "Equation-of-state tables.", c.input.eosDirectory);
    AddMissingRadiation(options, c.input.missingRadiation);
    AddString(options, "output.stem", "Output path without .h5 or .vtk.", c.output.stem);
    AddBool(options, "output.write-vtk", "Write the observer VTK map.", c.output.writeVtk);
    AddString(options, "restart.from", "Result HDF5 to continue; transport.generations are then added to it (burn-in skipped).", c.restart.from);
    AddBool(options, "restart.in-place", "Allow the output to replace the restart file.", c.restart.inPlace);

    AddDouble(options, "observer.center-x", "Observer sphere center x [cm].", c.observer.center.x);
    AddDouble(options, "observer.center-y", "Observer sphere center y [cm].", c.observer.center.y);
    AddDouble(options, "observer.center-z", "Observer sphere center z [cm].", c.observer.center.z);
    AddDouble(options, "observer.radius", "Observer sphere radius [cm].", c.observer.radius);
    AddSize(options, "observer.count", "Number of observer directions.", c.observer.count);

    AddDouble(options, "transport.source-dt", "Source emission interval [s].", c.transport.sourceDt);
    AddDouble(options, "transport.duration", "Transport duration [s], or zero for the snapshot default.", c.transport.duration);
    AddSize(options, "transport.photons-per-cell", "Base packet count per source cell.", c.transport.photonsPerCell);
    AddSize(options, "transport.generations", "Number of final generations; with restart.from, the number added (0 rewrites the result unchanged).", c.transport.generations);
    AddBool(options, "transport.ddmc", "Enable DDMC acceleration.", c.transport.ddmc);
    AddBool(options, "transport.random-walk", "Enable random-walk acceleration.", c.transport.randomWalk);
    AddDouble(options, "transport.ddmc-min-cell-optical-depth", "Per-group cell optical depth above which DDMC is used.", c.transport.ddmcMinCellOpticalDepth);
    AddDouble(options, "transport.weight-cutoff-fraction", "Kill a packet once its weight falls below this fraction of its emission weight, in (0, 1).", c.transport.weightCutoffFraction);
    AddBool(options, "transport.ddmc-moving-interface-correction", "Apply the moving-interface weight correction when packets enter DDMC.", c.transport.ddmcMovingInterfaceCorrection);
    AddBool(options, "transport.ddmc-advection", "Advect DDMC radiation with the gas (cell velocities).", c.transport.ddmcAdvection);
    AddDouble(options, "transport.split-observer-fraction", "Weight window: split packets in cells that escape, so none exceeds this fraction of the average observer energy per generation (0 = off).", c.transport.splitObserverFraction);
    AddDouble(options, "transport.split-escape-reference", "Weight window: escape probability at which a cell's window reaches the full split-observer-fraction target, in (0, 1].", c.transport.splitEscapeReference);
    AddSize(options, "transport.split-max-copies", "Weight window: maximum copies per split and cumulative lineage split factor (>= 2).", c.transport.splitMaxCopies);
    AddBool(options, "transport.split-per-group", "Weight window per group (multigroup pass): the window of a packet in group g is split-observer-fraction x split-group-scale x max(split-group-floor, share of g in the previous generation's escaping energy).", c.transport.splitPerGroup);
    AddDouble(options, "transport.split-group-scale", "Per-group weight window: scale beta of every group window, in (0, 1].", c.transport.splitGroupScale);
    AddDouble(options, "transport.split-group-floor", "Per-group weight window: smallest escaping-energy share a group window uses, in (0, 1].", c.transport.splitGroupFloor);
    AddDouble(options, "transport.split-importance-floor", "Per-group weight window: smallest cell importance, in [0, 1] (0 = cells without escapes never split).", c.transport.splitImportanceFloor);
    AddSize(options, "transport.seed-offset", "Replicate identifier: 0 keeps the default random streams, any other value gives an independent set.", c.transport.seedOffset);
    AddSize(options, "transport.generation-batch-packets", "Generate and transport each generation in batches of about this many packets per rank (whole cells); the busiest rank sets the batch count. 0 = all at once.", c.transport.generationBatchPackets);
    AddSize(options, "transport.split-copy-budget", "Weight window: maximum copies per rank per generation; splits beyond it are reduced or refused.", c.transport.splitCopyBudget);
    AddDouble(options, "transport.ddmc-max-cell-advection-peclet", "Cells whose advection Peclet number |v|(L/2)/D exceeds this stay in IMC (default: no limit).", c.transport.ddmcMaxCellAdvectionPeclet);
    AddLimit(options, "transport.ddmc-compression-max-dynamical-times", "Frozen-flow limit on moving-gas compression and IMC/face Doppler shifts: a packet's frequency and weight follow the gas motion only until it has spent this many local dynamical times min(1/|div v|, r/|v|) in the flow (0 = no shift, inf = unlimited).", c.transport.ddmcCompressionMaxDynamicalTimes);
    AddBool(options, "transport.use-cell-velocities", "Include snapshot cell velocities.", c.transport.useCellVelocities);
    AddCommunicationMode(options, c.transport.communication);
    AddBool(options, "transport.compton.enabled", "Enable Compton transport.", c.transport.compton.enabled);
    AddSize(options, "transport.compton.matrix-samples", "Compton redistribution samples.", c.transport.compton.matrixSamples);
    AddBool(options, "transport.compton.angle-dependent", "Use angle-dependent Compton scattering.", c.transport.compton.angleDependent);

    AddBool(options, "polarization.enabled", "Track Stokes polarization.", c.polarization.enabled);
    AddInt(options, "polarization.manual-scatterings-after-acceleration", "Explicit scatterings after acceleration.", c.polarization.manualScatteringsAfterAcceleration);
    AddDouble(options, "polarization.depolarization-scatterings", "Depolarization scattering scale.", c.polarization.depolarizationScatterings);
    AddString(options, "polarization.accelerated-closure", "Accelerated-polarization closure name.", c.polarization.acceleratedClosure);
    AddBool(options, "photosphere.enabled", "Calculate observer photospheres.", c.photosphere.enabled);
    AddBool(options, "grey.enabled", "Run the grey control pass after the multigroup pass.", c.grey.enabled);

    AddBool(options, "flux-source.enabled", "Compare against an FLD boundary source.", c.fluxSource.enabled);
    AddDouble(options, "flux-source.thermalization-tau", "Flux-source thermalization optical depth.", c.fluxSource.thermalizationTau);
    AddSize(options, "flux-source.construction-rays", "Rays used to construct the source surface.", c.fluxSource.constructionRays);
    AddDouble(options, "flux-source.smoothing-floor", "Raise a direction's surface to at least this fraction of its 8 nearest directions' median radius (0 disables; warns when it changes the surface).", c.fluxSource.smoothingFloor);
    AddBool(options, "flux-source.smoothing-photosphere-cap", "Never let smoothing raise a direction above its own photosphere (the deepest total-depth-2/3 radius along the same ray).", c.fluxSource.smoothingPhotosphereCap);
    AddSize(options, "flux-source.mapping-neighbours", "A cell is inside only if below the surface of its nearest construction ray and of this many nearest neighbouring rays (0 = nearest ray only).", c.fluxSource.mappingNeighbours);
    AddDouble(options, "flux-source.mapping-max-depth-factor", "The neighbour mapping never lowers a ray below its own tau_eff = this x thermalization-tau (0 = no floor).", c.fluxSource.mappingMaxDepthFactor);
    AddDouble(options, "flux-source.mg-min-group-planck-fraction", "Minimum local Planck fraction b_g(T_rad) for a group to pull the mg-innermost CER inward (0 = all groups, or 1e-4 when temperature-relaxation is enabled).", c.fluxSource.mgMinGroupPlanckFraction);
    AddBool(options, "flux-source.remove-enclosed-outside", "Make outside regions enclosed by the source surface (packet traps) inside.", c.fluxSource.removeEnclosedOutside);
    AddDouble(options, "flux-source.ddmc-face-optical-depth", "DDMC face optical-depth threshold.", c.fluxSource.ddmcFaceOpticalDepth);
    AddFluxSourceSurfaceMode(options, c.fluxSource.surfaceMode);
    AddFluxSourceSpectrumTemperature(options, c.fluxSource.spectrumTemperature);
    AddFluxSourceFaceFlux(options, c.fluxSource.faceFlux);
    AddFluxSourceBoundaryMode(options, c.fluxSource.boundaryMode);
    AddBool(options, "flux-source.prune-interior", "Prune redundant deep interior cells inside the CER after Photosphere #2 while preserving exact exterior Voronoi geometry.", c.fluxSource.pruneInterior);
    AddSize(options, "flux-source.prune-interior-coarse-target", "Target number of coarse interior sites retained inside the CER boundary shell during interior pruning (0 keeps only the shell).", c.fluxSource.pruneInteriorCoarseTarget);
    AddBool(options, "volume-emission.enabled", "Thermal emission from cells outside the flux-source surface.", c.volumeEmission.enabled);
    AddDouble(options, "volume-emission.cutoff-fraction", "Minimum cell luminosity as a fraction of the total emission.", c.volumeEmission.cutoffFraction);
    AddSize(options, "volume-emission.burnin-packets-target", "Volume packets per burn-in generation (cell subsampling).", c.volumeEmission.burninPacketsTarget);
    AddBool(options, "volume-emission.gate-groups", "Emit each group only outside its own thermalization surface (false: full spectrum everywhere outside the deep surface).", c.volumeEmission.gateGroups);
    AddDouble(options, "volume-emission.exploration-weight-fraction", "Split exploration packets so none exceeds this fraction of the last generation's escaping energy (0 = one packet per cell).", c.volumeEmission.explorationWeightFraction);
    AddDouble(options, "volume-emission.exploration-weight-fraction-grey", "Grey-pass exploration weight fraction (negative = same as MG).", c.volumeEmission.explorationWeightFractionGrey);
    AddBool(options, "volume-emission.cap-learned-weight", "In probe and final generations, give learned cells at least ceil(E / exploration weight bound) packets too.", c.volumeEmission.capLearnedWeight);
    AddBool(options, "volume-emission.burnin-exact", "Burn-in gives every emitting cell exactly the per-cell packet count (false: energy-proportional).", c.volumeEmission.burninExact);
    AddSize(options, "volume-emission.learned-photons-per-cell-budget", "Average packets per learned volume cell per final generation.", c.volumeEmission.learnedPhotonsPerCellBudget);
    AddSize(options, "volume-emission.learned-photons-per-cell-budget-grey", "Grey-pass average packets per learned volume cell per final generation (0 = same as MG).", c.volumeEmission.learnedPhotonsPerCellBudgetGrey);
    AddSize(options, "volume-emission.learned-min-photons", "Minimum packets per learned volume cell.", c.volumeEmission.learnedMinPhotons);
    AddSize(options, "volume-emission.learned-max-photons", "Maximum packets per learned volume cell.", c.volumeEmission.learnedMaxPhotons);
    AddSize(options, "volume-emission.target-packets-per-gen", "Target total packets per final generation for learned volume cells (0 = off; caps learned-photons-per-cell-budget * learned volume cells).", c.volumeEmission.targetPacketsPerGen);
    AddBool(options, "volume-emission.cooling-limit", "Limit each outside cell's net emission to the hydro's Fleck-limited cooling rate (aT^4 - E) V / (beta t_hydro).", c.volumeEmission.coolingLimit);
    AddDouble(options, "volume-emission.cooling-limit-cfl", "Courant number for the hydro time step of the cooling limit, in (0, 1).", c.volumeEmission.coolingLimitCfl);
    AddDouble(options, "volume-emission.cooling-limit-dt", "Hydro time step [s] for the cooling limit; 0 uses the Courant step.", c.volumeEmission.coolingLimitDt);
    AddCoolingLimitMode(options, c.volumeEmission.coolingLimitMode);
    AddCoolingLimitTimeMode(options, c.volumeEmission.coolingLimitTimeMode);
    AddDouble(options, "volume-emission.cooling-limit-bh-mass", "Central BH mass [g] for ItsRung/LocalCourant acceleration time step (0 = none).", c.volumeEmission.coolingLimitBhMass);
    AddDouble(options, "volume-emission.cooling-limit-source-cfl", "Acceleration/source CFL factor for ItsRung/LocalCourant time-step reconstruction.", c.volumeEmission.coolingLimitSourceCfl);
    AddBool(options, "volume-emission.cooling-limit-per-pass", "Limit each pass with the Planck mean it emits with: the grey pass redoes the limit from the snapshot temperatures with the grey table when the multigroup limit used group opacities (false: the grey pass inherits the multigroup limit).", c.volumeEmission.coolingLimitPerPass);
    AddOpacityMode(options, c.opacityScaling.mode);
    AddDouble(options, "opacity-scaling.alpha-min", "Lower bound on the per-cell multigroup scale factor (0 = none).", c.opacityScaling.alphaMin);
    AddDouble(options, "opacity-scaling.alpha-max", "Upper bound on the per-cell multigroup scale factor (0 = none).", c.opacityScaling.alphaMax);
    AddTemperatureRelaxationIterations(options, c.temperatureRelaxation.iterations);
    AddSize(options, "temperature-relaxation.packets-per-iteration", "Approximate total CER packets launched per temperature-relaxation iteration (0 = auto: max(25 * CER_cells, ceil(300 * outside_cells^(2/3)))).", c.temperatureRelaxation.packetsPerIteration);
    AddDouble(options, "temperature-relaxation.damping", "Base log-space temperature damping factor in (0, 1].", c.temperatureRelaxation.damping);
    AddDouble(options, "temperature-relaxation.min-crossings", "Confidence-damping step-count scale n0 >= 0 (lambda_i = damping * n_i / (n_i + n0)).", c.temperatureRelaxation.minCrossings);
    AddDouble(options, "temperature-relaxation.max-step-factor", "Maximum multiplicative temperature change per relaxation iteration (>= 1).", c.temperatureRelaxation.maxStepFactor);
    AddLimit(options, "temperature-relaxation.max-lte-ratio", "Relax outside cells with max(T_gas/T_rad, T_rad/T_gas) <= this (inf relaxes all outside cells).", c.temperatureRelaxation.maxLteRatio);
    AddDouble(options, "temperature-relaxation.transport-time", "Transport duration [s] during relaxation iterations (0 = max(20 * transport.duration, 2e7)).", c.temperatureRelaxation.transportTime);
    AddTemperatureRelaxationCerFlux(options, c.temperatureRelaxation.cerFlux);
    AddDouble(options, "temperature-relaxation.min-cumulative-confidence", "Minimum cumulative Lucy confidence Lambda_i to skip Stage-2 cooling-limit fallback.", c.temperatureRelaxation.minCumulativeConfidence);
    AddDouble(options, "temperature-relaxation.shock-packet-fraction", "Fraction of Phase-B packets allocated to non-LTE shock volume emission.", c.temperatureRelaxation.shockPacketFraction);

    AddBool(options, "adaptive.source.enabled", "Learn source-cell allocation.", c.adaptive.source.enabled);
    AddSize(options, "adaptive.source.burnin-generations", "Compatibility burn-in generation count.", c.adaptive.source.burninGenerations);
    AddDouble(options, "adaptive.source.strength", "Learned-score allocation fraction.", c.adaptive.source.strength);
    AddDouble(options, "adaptive.source.ema", "Source-score exponential averaging factor.", c.adaptive.source.ema);
    AddDouble(options, "adaptive.source.min-escaped-fraction", "Minimum learned escaped-energy fraction.", c.adaptive.source.minEscapedFraction);
    AddDouble(options, "adaptive.source.max-factor", "Maximum per-cell packet boost.", c.adaptive.source.maxFactor);
    AddSize(options, "adaptive.source.burnin-photon-multiplier", "Compatibility burn-in packet multiplier.", c.adaptive.source.burninPhotonMultiplier);
    AddDouble(options, "adaptive.source.learned-reserve-fraction", "Packet fraction reserved for learned cells.", c.adaptive.source.learnedReserveFraction);
    AddDouble(options, "adaptive.source.learned-min-factor", "Minimum learned-cell boost.", c.adaptive.source.learnedMinFactor);
    AddSize(options, "adaptive.source.learned-min-photons", "Minimum packets per learned cell.", c.adaptive.source.learnedMinPhotons);
    AddSize(options, "adaptive.source.learned-max-photons", "Maximum packets per learned cell.", c.adaptive.source.learnedMaxPhotons);
    AddSize(options, "adaptive.source.learned-photons-per-cell-budget", "Average packets per learned cell per final generation.", c.adaptive.source.learnedPhotonsPerCellBudget);
    AddDouble(options, "adaptive.source.score-power", "Learned source score exponent.", c.adaptive.source.scorePower);
    AddDouble(options, "adaptive.source.weight-score-fraction", "Escaped-weight contribution to source score.", c.adaptive.source.weightScoreFraction);
    AddDouble(options, "adaptive.source.ramp-start-photons", "Packets per learned cell in the first final-budget ramp generation (0 disables the ramp).", c.adaptive.source.rampStartPhotons);
    AddDouble(options, "adaptive.source.ramp-factor", "Packet-budget multiplier from one ramp generation to the next (> 1).", c.adaptive.source.rampFactor);

    AddBool(options, "adaptive.observer.equity", "Allocate for observer-direction deficits.", c.adaptive.observer.equity);
    AddDouble(options, "adaptive.observer.extra-budget-fraction", "Extra packet budget for observer equity.", c.adaptive.observer.extraBudgetFraction);
    AddDouble(options, "adaptive.observer.target-effective-packets", "Target effective packets per observer.", c.adaptive.observer.targetEffectivePackets);
    AddDouble(options, "adaptive.observer.target-polarization-snr", "Target observer polarization SNR.", c.adaptive.observer.targetPolarizationSnr);
    AddDouble(options, "adaptive.observer.target-polarization-sigma", "Target absolute polarization-degree uncertainty (0 uses the SNR target).", c.adaptive.observer.targetPolarizationSigma);
    AddBool(options, "adaptive.observer.normalize-deficits", "Divide observer deficits by their median before clamping.", c.adaptive.observer.normalizeDeficits);
    AddDouble(options, "adaptive.observer.max-deficit", "Maximum observer allocation deficit.", c.adaptive.observer.maxDeficit);
    AddDouble(options, "adaptive.observer.deficit-ema", "Observer-deficit exponential averaging factor.", c.adaptive.observer.deficitEma);

    AddBool(options, "adaptive.group.quality", "Enable observer/group quality targeting.", c.adaptive.group.quality);
    AddBool(options, "adaptive.group.source-cells", "Enable source-cell/group allocation.", c.adaptive.group.sourceCells);
    AddBool(options, "adaptive.group.frequency-sampling", "Bias emitted group sampling.", c.adaptive.group.frequencySampling);
    AddBool(options, "adaptive.group.history", "Accumulate group diagnostics across generations.", c.adaptive.group.history);
    AddDouble(options, "adaptive.group.target-effective-packets", "Target effective packets per observer/group.", c.adaptive.group.targetEffectivePackets);
    AddDouble(options, "adaptive.group.target-polarization-snr", "Target polarization SNR per observer/group.", c.adaptive.group.targetPolarizationSnr);
    AddDouble(options, "adaptive.group.max-deficit", "Maximum observer/group deficit.", c.adaptive.group.maxDeficit);
    AddSize(options, "adaptive.group.min-crossings", "Minimum crossings for an eligible group bin.", c.adaptive.group.minCrossings);
    AddDouble(options, "adaptive.group.min-luminosity", "Absolute group luminosity eligibility floor.", c.adaptive.group.minLuminosity);
    AddDouble(options, "adaptive.group.min-luminosity-fraction-of-group-max", "Relative group luminosity eligibility floor.", c.adaptive.group.minLuminosityFractionOfGroupMax);
    AddDouble(options, "adaptive.group.ineligible-priority-cap", "Priority cap for ineligible group bins.", c.adaptive.group.ineligiblePriorityCap);
    AddDouble(options, "adaptive.group.retain-priority-floor", "Priority floor retained during pruning.", c.adaptive.group.retainPriorityFloor);
    AddString(options, "adaptive.group.luminosity-normalization", "Group luminosity normalization mode.", c.adaptive.group.luminosityNormalization);
    AddDouble(options, "adaptive.group.luminosity-global-weight", "Global contribution to mixed luminosity normalization.", c.adaptive.group.luminosityGlobalWeight);
    AddDouble(options, "adaptive.group.luminosity-power", "Luminosity score exponent.", c.adaptive.group.luminosityPower);
    AddDouble(options, "adaptive.group.polarization-power", "Polarization score exponent.", c.adaptive.group.polarizationPower);
    AddDouble(options, "adaptive.group.luminosity-weight", "Luminosity contribution to group score.", c.adaptive.group.luminosityWeight);
    AddDouble(options, "adaptive.group.polarization-weight", "Polarization contribution to group score.", c.adaptive.group.polarizationWeight);
    AddDouble(options, "adaptive.group.polarization-floor", "Polarization fraction floor.", c.adaptive.group.polarizationFloor);
    AddDouble(options, "adaptive.group.history-ema", "Historical diagnostic averaging factor.", c.adaptive.group.historyEma);
    AddDouble(options, "adaptive.group.score-ema", "Group allocation score averaging factor.", c.adaptive.group.scoreEma);
    AddDouble(options, "adaptive.group.strength", "Adaptive frequency PDF mixture strength.", c.adaptive.group.strength);
    AddDouble(options, "adaptive.group.pdf-floor", "Minimum adaptive frequency PDF component.", c.adaptive.group.pdfFloor);
    AddDouble(options, "adaptive.group.max-bias", "Maximum frequency-sampling bias.", c.adaptive.group.maxBias);
    AddDouble(options, "adaptive.group.max-weight-correction", "Maximum inverse-PDF weight correction.", c.adaptive.group.maxWeightCorrection);
    AddSize(options, "adaptive.group.max-local-stats", "Maximum local source-cell/group statistics.", c.adaptive.group.maxLocalStats);
    AddSize(options, "adaptive.group.stat-min-count", "Minimum local statistic count retained.", c.adaptive.group.statMinCount);
    AddDouble(options, "adaptive.group.stat-priority-keep", "Priority threshold retaining sparse statistics.", c.adaptive.group.statPriorityKeep);
    AddBool(options, "adaptive.group.fallback-to-integrated-on-overflow", "On statistics overflow, drop the group scores for that generation instead of keeping each rank's top-priority statistics.", c.adaptive.group.fallbackToIntegratedOnOverflow);

    AddBool(options, "load-balance.measured", "Use measured first-generation load balancing.", c.loadBalance.measured);
    AddDouble(options, "load-balance.weight-compression", "Measured load-weight compression, or -1 for automatic.", c.loadBalance.weightCompression);
    AddDouble(options, "load-balance.imbalance-threshold", "Minimum rank step imbalance (max/mean) required to trigger a periodic final measured rebalance (0 = always rebalance on schedule).", c.loadBalance.imbalanceThreshold);
    AddSize(options, "load-balance.cooldown-generations", "Generations between adaptive rebalances.", c.loadBalance.cooldownGenerations);
    AddBool(options, "load-balance.clamp-to-active-mean", "Cap measured cell costs relative to the mean of the cells that did work, not of all cells.", c.loadBalance.clampToActiveMean);
    AddDouble(options, "load-balance.clamp-factor", "Measured cell-cost cap factor; 0 keeps the built-in 30.", c.loadBalance.clampFactor);
    AddSize(options, "load-balance.max-rebalances", "Maximum adaptive rebalances.", c.loadBalance.maxRebalances);
    AddSize(options, "load-balance.final-period", "Rebalance on measured costs after every N-th final generation; 0 keeps the built-in period (10).", c.loadBalance.finalPeriod);
    AddBool(options, "diagnostics.verbose-adaptive", "Print detailed adaptive diagnostics.", c.diagnostics.verboseAdaptive);
    AddBool(options, "diagnostics.packet-provenance", "Classify the heavy escaping packets of every band by birth and split history (multigroup pass; results unchanged).", c.diagnostics.packetProvenance);
    AddBool(options, "diagnostics.generation-stokes", "Store the raw per-generation I, Q, U of every observer bin of the final generations in the result file.", c.diagnostics.generationStokes);
    AddBool(options, "diagnostics.band-reports", "Print the per-generation band reports of the multigroup pass (BAND_BIRTH, BAND_ESCAPE, BAND_SCORE; results unchanged).", c.diagnostics.bandReports);

    return options;
}

} // namespace

CommandLineAction ParseCommandLine(
    int argc, char* argv[], PostProcessConfig& config, int rank)
{
    std::vector<Option> options = MakeRegistry(config);
    std::unordered_map<std::string, size_t> byName;
    for (size_t i = 0; i < options.size(); ++i)
        byName.emplace(options[i].name, i);

    CommandLineAction action = CommandLineAction::Run;
    for (int i = 1; i < argc; ++i) {
        std::string argument(argv[i]);
        if (argument == "--help") {
            action = CommandLineAction::Help;
            continue;
        }
        if (argument == "--print-effective-config") {
            action = CommandLineAction::PrintEffectiveConfig;
            continue;
        }
        if (argument.compare(0, 2, "--") != 0) {
            if (rank == 0)
                std::cerr << "Unexpected positional argument: " << argument << "\n";
            return CommandLineAction::Error;
        }
        std::string const name = argument.substr(2);
        auto const found = byName.find(name);
        if (found == byName.end()) {
            if (rank == 0)
                std::cerr << "Unknown option: " << argument << "\n";
            return CommandLineAction::Error;
        }
        if (i + 1 >= argc) {
            if (rank == 0)
                std::cerr << "Missing value for " << argument << "\n";
            return CommandLineAction::Error;
        }
        std::string error;
        if (!options[found->second].set(argv[++i], error)) {
            if (rank == 0)
                std::cerr << "Invalid value for " << argument << ": " << error << "\n";
            return CommandLineAction::Error;
        }
    }
    return action;
}

void PrintCommandLineHelp(PostProcessConfig const& defaults, int rank)
{
    if (rank != 0)
        return;
    PostProcessConfig mutableDefaults = defaults;
    std::vector<Option> const options = MakeRegistry(mutableDefaults);
    std::cout << "Usage: rich [options]\n\n"
              << "Options use --<section>.<field> <value>. Booleans require true or false.\n"
              << "  --help\n"
              << "  --print-effective-config\n";
    for (Option const& option : options)
        std::cout << "  --" << option.name << " <" << option.type << ">\n"
                  << "      " << option.help << " Default: " << option.value() << "\n";
}

void PrintEffectiveConfig(PostProcessConfig const& config, int rank)
{
    if (rank != 0)
        return;
    PostProcessConfig mutableConfig = config;
    std::vector<Option> const options = MakeRegistry(mutableConfig);
    for (Option const& option : options)
        std::cout << option.name << " = " << option.value() << "\n";
}

std::vector<std::pair<std::string, std::string>> EffectiveConfigEntries(
    PostProcessConfig const& config)
{
    PostProcessConfig mutableConfig = config;
    std::vector<Option> const options = MakeRegistry(mutableConfig);
    std::vector<std::pair<std::string, std::string>> entries;
    entries.reserve(options.size());
    for (Option const& option : options)
        entries.emplace_back(option.name, option.value());
    return entries;
}

} // namespace PostProcessIMC
