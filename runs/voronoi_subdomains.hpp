#ifndef VORONOI_SUBDOMAINS_HPP
#define VORONOI_SUBDOMAINS_HPP

#include <cstddef>
#include <stdexcept>
#include <string>
#include "VOLT/Host.hpp"
#include "3D/tessellation/voronoi/geometry/Geometry.hpp"

// The number of thread subdomains asked for with --voronoi-subdomains: a number (0 builds
// each rank as one domain), or "auto" for one per thread MadVoro's build runs on (VOLT's
// feature madvoro.build.subdomains).
inline std::size_t ParseVoronoiSubdomains(const std::string &value)
{
    if(value == "auto")
        return static_cast<std::size_t>(VOLT::Threads("madvoro.build.subdomains"));
    std::size_t parsed = 0;
    const unsigned long count = std::stoul(value, &parsed);
    if(parsed != value.size())
        throw std::invalid_argument("--voronoi-subdomains expects a number or 'auto', not '" + value + "'");
    return static_cast<std::size_t>(count);
}

#endif // VORONOI_SUBDOMAINS_HPP
