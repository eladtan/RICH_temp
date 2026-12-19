#include "newtonian/three_dimensional/simulation/RuntimeLog.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#ifdef RICH_MPI
#include <mpi.h>
#endif

void ValidateRuntimeLogConfiguration(void)
{
    RuntimeLogConfiguration const log_configuration =
        GetRuntimeLogConfiguration();
    RuntimeColorConfiguration const color_configuration =
        GetRuntimeColorConfiguration();
    int valid = log_configuration.valid && color_configuration.valid ? 1 : 0;
    int minimum_configuration[2] = {
        static_cast<int>(log_configuration.level),
        static_cast<int>(color_configuration.mode)};
    int maximum_configuration[2] = {
        minimum_configuration[0], minimum_configuration[1]};
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, minimum_configuration, 2, MPI_INT, MPI_MIN,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, maximum_configuration, 2, MPI_INT, MPI_MAX,
                  MPI_COMM_WORLD);
#endif
    if(valid == 0 || minimum_configuration[0] != maximum_configuration[0] ||
       minimum_configuration[1] != maximum_configuration[1])
        throw std::invalid_argument(
            "Invalid or MPI-inconsistent runtime logging environment; "
            "RICH_RUNTIME_LOG expects summary|detailed and "
            "RICH_RUNTIME_COLOR expects auto|always|never");
}

double RuntimeMaximum(double value)
{
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);
#endif
    return value;
}

double RuntimeMinimum(double value)
{
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MIN,
                  MPI_COMM_WORLD);
#endif
    return value;
}

std::uint64_t RuntimeSum(std::uint64_t value)
{
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_UINT64_T, MPI_SUM,
                  MPI_COMM_WORLD);
#endif
    return value;
}

std::uint64_t RuntimeMaximum(std::uint64_t value)
{
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_UINT64_T, MPI_MAX,
                  MPI_COMM_WORLD);
#endif
    return value;
}

std::uint64_t RuntimeMinimum(std::uint64_t value)
{
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_UINT64_T, MPI_MIN,
                  MPI_COMM_WORLD);
#endif
    return value;
}

std::string RuntimeToken(std::string value)
{
    if(value.empty())
        return "unknown";
    for(char& character : value)
        if(std::isspace(static_cast<unsigned char>(character)) ||
           character == '=' || character == ',')
            character = '_';
    return value;
}

double LocalRuntimePhase(
    std::map<std::string, double> const& phases,
    std::string const& phase_name)
{
    auto const exact = phases.find(phase_name);
    if(exact != phases.end())
        return exact->second;
    double seconds = 0;
    for(auto const& phase : phases)
    {
        std::string lowercase = phase.first;
        std::transform(lowercase.begin(), lowercase.end(), lowercase.begin(),
            [](unsigned char character) {
                return static_cast<char>(std::tolower(character));
            });
        if(lowercase.find(phase_name) != std::string::npos)
            seconds += phase.second;
    }
    return seconds;
}



std::string RuntimeLabel(
    char const* const label, char const* const ansi_style,
    bool const color_enabled)
{
    if(!color_enabled)
        return label;
    return std::string(ansi_style) + label + "\033[0m";
}

void WriteRuntimeStep(
    int const rank, bool const detailed, bool const color_enabled,
    RuntimeStepOutput const& step)
{
    if(rank != 0)
        return;

    std::ostringstream header_line;
    header_line << RuntimeLabel("RICH_STEP", "\033[1;36m", color_enabled)
                << " mode=" << step.mode
                << " cycle=" << step.cycle;

    std::ostringstream time_line;
    time_line << "  " << RuntimeLabel("time  ", "\033[36m", color_enabled)
              << " | " << std::setprecision(runtime_simulation_digits)
              << "t_start=" << step.start_time
              << " | t_end=" << step.end_time
              << " | event_dt=" << step.event_dt
              << " | applied_dt_min=" << step.applied_dt_min
              << " | applied_dt_max=" << step.applied_dt_max
              << " | next_event_dt=" << step.next_event_dt;

    std::ostringstream work_line;
    work_line << "  " << RuntimeLabel("work  ", "\033[34m", color_enabled)
              << " | active_cells=" << step.active_cells
              << " | total_cells=" << step.total_cells
              << " | active_bins=" << step.active_bins;

    std::ostringstream phases_line;
    phases_line << "  " << RuntimeLabel("phases", "\033[35m", color_enabled)
                << std::fixed << std::setprecision(6)
                << " | step_s=" << step.step_seconds
                << " | hydro_s=" << step.hydro_seconds
                << " | gravity_s=" << step.gravity_seconds
                << " | radiation_s=" << step.radiation_seconds
                << " | amr_s=" << step.amr_seconds;
    if(step.mode == "individual")
        phases_line << " | sync_s=" << step.sync_seconds
                    << " | prepare_s=" << step.prepare_seconds
                    << " | closure_s=" << step.closure_seconds
                    << " | suggest_s=" << step.suggest_seconds
                    << " | wake_s=" << step.wake_seconds
                    << " | sweep_s=" << step.sweep_seconds
                    << " | commit_s=" << step.commit_seconds
                    << " | other_s=" << step.other_seconds;

    std::ostringstream mesh_line;
    mesh_line << "  " << RuntimeLabel("mesh  ", "\033[33m", color_enabled)
              << std::fixed << std::setprecision(6)
              << " | mesh_s=" << step.mesh_seconds
              << " | mesh_builds=" << step.mesh_builds;
    if(step.mode == "individual")
        mesh_line << " | full_builds=" << step.full_builds;

    std::ostringstream source_line;
    source_line << "  " << RuntimeLabel("source", "\033[32m", color_enabled)
                << std::fixed << std::setprecision(6)
                << " | source_s=" << step.source_seconds;
    if(detailed)
        source_line << " | source_first_s=" << step.source_first_seconds
                    << " | source_second_s=" << step.source_second_seconds;
    source_line << " | source_pct="
                << (step.step_seconds > 0 ?
                    100 * step.source_seconds / step.step_seconds : 0)
                << " | source_calls=" << step.source_calls;

    std::cout << header_line.str() << std::endl;
    std::cout << time_line.str() << std::endl;
    std::cout << work_line.str() << std::endl;
    std::cout << phases_line.str() << std::endl;
    std::cout << mesh_line.str() << std::endl;
    std::cout << source_line.str() << std::endl;
    std::cout << std::endl;
}

void WriteRuntimeAMR(
    int const rank, bool const color_enabled, RuntimeAMROutput const& amr)
{
    if(rank != 0)
        return;
    std::cout << RuntimeLabel("RICH_AMR", "\033[1;33m", color_enabled)
              << " mode=" << amr.mode
              << " cycle=" << amr.cycle
              << " time=" << std::setprecision(runtime_simulation_digits)
              << amr.time
              << " cells_before=" << amr.cells_before
              << " added_cells=" << amr.added_cells
              << " removed_cells=" << amr.removed_cells
              << " cells_after=" << amr.cells_after
              << std::endl << std::endl;
}

void ReportRuntimeRetry(
    int const rank, bool const color_enabled,
    RuntimeStepOutput const& step, std::string const& physics,
    std::size_t const attempt, StepRetryRecord retry)
{
    retry.attempted_dt_min = RuntimeMinimum(retry.attempted_dt_min);
    retry.attempted_dt_max = RuntimeMaximum(retry.attempted_dt_max);
    retry.elapsed_seconds = RuntimeMaximum(retry.elapsed_seconds);
    std::uint64_t const local_cell =
        retry.representative_cell ==
            std::numeric_limits<std::size_t>::max() ?
        std::numeric_limits<std::uint64_t>::max() :
        static_cast<std::uint64_t>(retry.representative_cell);
    std::uint64_t const global_cell = RuntimeMinimum(local_cell);
    retry.representative_cell = global_cell ==
        std::numeric_limits<std::uint64_t>::max() ?
        std::numeric_limits<std::size_t>::max() :
        static_cast<std::size_t>(global_cell);

    if(rank != 0)
        return;

    std::ostringstream header_line;
    header_line << RuntimeLabel("RICH_RETRY", "\033[1;33m", color_enabled)
                << " mode=" << step.mode
                << " cycle=" << step.cycle
                << " physics=" << RuntimeToken(physics)
                << " attempt=" << attempt;

    std::ostringstream attempt_line;
    attempt_line << "  "
                 << RuntimeLabel("attempt", "\033[33m", color_enabled)
                 << " | active_cells=" << step.active_cells
                 << " | active_bins=" << step.active_bins
                 << std::setprecision(runtime_simulation_digits)
                 << " | attempted_dt_min=" << retry.attempted_dt_min
                 << " | attempted_dt_max=" << retry.attempted_dt_max;

    std::ostringstream failure_line;
    failure_line << "  "
                 << RuntimeLabel("failure", "\033[31m", color_enabled)
                 << std::fixed << std::setprecision(6)
                 << " | retry_s=" << retry.elapsed_seconds
                 << " | reason=" << RuntimeToken(retry.reason)
                 << " | cell=";
    if(retry.representative_cell ==
       std::numeric_limits<std::size_t>::max())
        failure_line << "none";
    else
        failure_line << retry.representative_cell;

    std::cout << header_line.str() << std::endl;
    std::cout << attempt_line.str() << std::endl;
    std::cout << failure_line.str() << std::endl;
    if(!retry.diagnostics.empty())
        std::cout << "  "
                  << RuntimeLabel("diagnostic", "\033[35m", color_enabled)
                  << " | " << retry.diagnostics << std::endl;
    std::cout << std::endl;
}

void ReportRuntimeAMREvent(
    std::string const& mode, std::size_t const cycle, double const time,
    std::uint64_t const local_cells_before,
    std::uint64_t const local_added_cells,
    std::uint64_t const local_removed_cells,
    std::uint64_t const local_cells_after)
{
    ValidateRuntimeLogConfiguration();
    std::array<std::uint64_t, 4> counts{{
        local_cells_before, local_added_cells, local_removed_cells,
        local_cells_after}};
#ifdef RICH_MPI
    MPI_Allreduce(MPI_IN_PLACE, counts.data(),
                  static_cast<int>(counts.size()), MPI_UINT64_T, MPI_SUM,
                  MPI_COMM_WORLD);
#endif
    if(counts[0] + counts[1] < counts[2] ||
       counts[3] != counts[0] + counts[1] - counts[2])
        throw std::logic_error("AMR runtime cell accounting is inconsistent");
    if(counts[1] == 0 && counts[2] == 0)
        return;

    RuntimeAMROutput output;
    output.mode = mode;
    output.cycle = cycle;
    output.time = time;
    output.cells_before = counts[0];
    output.added_cells = counts[1];
    output.removed_cells = counts[2];
    output.cells_after = counts[3];
    int rank = 0;
#ifdef RICH_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif
    WriteRuntimeAMR(rank, RuntimeColorEnabled(), output);
}
