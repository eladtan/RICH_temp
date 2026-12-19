#ifndef RUNTIME_LOG_HPP
#define RUNTIME_LOG_HPP

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <unistd.h>
#include "newtonian/three_dimensional/simulation/StepDiagnostics.hpp"

enum class RuntimeLogLevel
{
    Summary = 0,
    Detailed = 1
};

enum class RuntimeColorMode
{
    Auto = 0,
    Always = 1,
    Never = 2
};

struct RuntimeLogConfiguration
{
    RuntimeLogConfiguration(
        RuntimeLogLevel const configured_level = RuntimeLogLevel::Summary,
        bool const configured_valid = true) :
        level(configured_level), valid(configured_valid)
    {}

    RuntimeLogLevel level;
    bool valid;
};

struct RuntimeColorConfiguration
{
    RuntimeColorConfiguration(
        RuntimeColorMode const configured_mode = RuntimeColorMode::Auto,
        bool const configured_valid = true) :
        mode(configured_mode), valid(configured_valid)
    {}

    RuntimeColorMode mode;
    bool valid;
};

inline RuntimeLogConfiguration GetRuntimeLogConfiguration(void)
{
    char const* const value = std::getenv("RICH_RUNTIME_LOG");
    if(value == nullptr || value[0] == '\0' || std::strcmp(value, "summary") == 0)
        return RuntimeLogConfiguration();
    if(std::strcmp(value, "detailed") == 0)
        return RuntimeLogConfiguration{RuntimeLogLevel::Detailed, true};
    return RuntimeLogConfiguration{RuntimeLogLevel::Summary, false};
}

inline bool RuntimeLogDetailed(void)
{
    RuntimeLogConfiguration const configuration = GetRuntimeLogConfiguration();
    return configuration.valid && configuration.level == RuntimeLogLevel::Detailed;
}

inline RuntimeColorConfiguration GetRuntimeColorConfiguration(void)
{
    char const* const value = std::getenv("RICH_RUNTIME_COLOR");
    if(value == nullptr || value[0] == '\0' || std::strcmp(value, "auto") == 0)
        return RuntimeColorConfiguration();
    if(std::strcmp(value, "always") == 0)
        return RuntimeColorConfiguration{RuntimeColorMode::Always, true};
    if(std::strcmp(value, "never") == 0)
        return RuntimeColorConfiguration{RuntimeColorMode::Never, true};
    return RuntimeColorConfiguration{RuntimeColorMode::Auto, false};
}

inline bool RuntimeColorEnabled(void)
{
    RuntimeColorConfiguration const configuration =
        GetRuntimeColorConfiguration();
    if(!configuration.valid || configuration.mode == RuntimeColorMode::Never)
        return false;
    if(configuration.mode == RuntimeColorMode::Always)
        return true;
    if(std::getenv("NO_COLOR") != nullptr)
        return false;
    return isatty(STDOUT_FILENO) != 0;
}

inline std::ostream& RuntimeTraceStream(void)
{
    return RuntimeLogDetailed() ? std::cout : std::clog;
}

//! \brief One RICH_STEP record: a global step or an individual event
struct RuntimeStepOutput
{
    std::string mode;
    std::size_t cycle = 0;
    double start_time = 0;
    double end_time = 0;
    double event_dt = 0;
    double applied_dt_min = 0;
    double applied_dt_max = 0;
    double next_event_dt = 0;
    std::uint64_t active_cells = 0;
    std::uint64_t total_cells = 0;
    std::string active_bins;
    std::uint64_t source_calls = 0;
    std::uint64_t mesh_builds = 0;
    double hydro_seconds = 0;
    double gravity_seconds = 0;
    double radiation_seconds = 0;
    double amr_seconds = 0;
    double source_seconds = 0;
    double source_first_seconds = 0;
    double source_second_seconds = 0;
    double mesh_seconds = 0;
    double step_seconds = 0;
    // Individual mode only: exclusive scheduler-side sections outside the
    // physics steps (rank maxima), and the per-rank residual, rank max.
    double sync_seconds = 0;
    double prepare_seconds = 0;
    double closure_seconds = 0;
    double suggest_seconds = 0;
    double wake_seconds = 0;
    double sweep_seconds = 0;
    double commit_seconds = 0;
    double other_seconds = 0;
    std::uint64_t full_builds = 0;
};

//! \brief One RICH_AMR record: an actual topology change
struct RuntimeAMROutput
{
    std::string mode;
    std::size_t cycle = 0;
    double time = 0;
    std::uint64_t cells_before = 0;
    std::uint64_t added_cells = 0;
    std::uint64_t removed_cells = 0;
    std::uint64_t cells_after = 0;
};

inline constexpr int runtime_simulation_digits = 12;

void ValidateRuntimeLogConfiguration(void);

// Collective reductions over MPI_COMM_WORLD (identity in serial)
double RuntimeMaximum(double value);
double RuntimeMinimum(double value);
std::uint64_t RuntimeSum(std::uint64_t value);
std::uint64_t RuntimeMaximum(std::uint64_t value);
std::uint64_t RuntimeMinimum(std::uint64_t value);

std::string RuntimeToken(std::string value);

//! \brief Seconds of the phases whose name contains phase_name (case-insensitive), or of the exact entry
double LocalRuntimePhase(std::map<std::string, double> const& phases, std::string const& phase_name);

std::string RuntimeLabel(char const* const label, char const* const ansi_style, bool const color_enabled);

void WriteRuntimeStep(int const rank, bool const detailed, bool const color_enabled, RuntimeStepOutput const& step);

void WriteRuntimeAMR(int const rank, bool const color_enabled, RuntimeAMROutput const& amr);

//! \brief Collective: prints one failed attempt of a physics step
void ReportRuntimeRetry(int const rank, bool const color_enabled, RuntimeStepOutput const& step, std::string const& physics,
                        std::size_t const attempt, StepRetryRecord retry);

//! \brief Collective: prints one actual AMR topology change, totalled over the ranks (nothing when no cell changed)
void ReportRuntimeAMREvent(std::string const& mode, std::size_t const cycle, double const time,
                           std::uint64_t const local_cells_before, std::uint64_t const local_added_cells,
                           std::uint64_t const local_removed_cells, std::uint64_t const local_cells_after);

#endif // RUNTIME_LOG_HPP
