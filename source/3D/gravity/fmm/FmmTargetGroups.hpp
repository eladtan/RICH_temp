/*! \file FmmTargetGroups.hpp
  \brief Runs interactions on the host's threads (the "rich.gravity.fmm" loops), grouped by the target they write: all
  the interactions of one target run on one thread, in their order, so each target's sum is the serial one whatever
  the thread count.
*/
#ifndef FMM_TARGET_GROUPS_HPP
#define FMM_TARGET_GROUPS_HPP

#include <algorithm>
#include <cstddef>
#include <vector>
#include "VOLT/Host.hpp"

namespace FmmTargetGroups
{
/*! \brief Calls body(first, last) on the host's threads for each run of `items` that has one target (targetOf(item)),
  with [first, last) the run's items. Items not already sorted by target are first sorted by it, stably (keeping the
  order of the items of each target).
*/
template<typename Index, typename TargetOf, typename Body>
void ForEach(std::vector<Index>& items, const TargetOf& targetOf, const Body& body)
{
    const auto byTarget = [&targetOf](Index first, Index second) { return targetOf(first) < targetOf(second); };
    if(not std::is_sorted(items.begin(), items.end(), byTarget))
        std::stable_sort(items.begin(), items.end(), byTarget);
    std::vector<std::size_t> starts;
    for(std::size_t k = 0; k < items.size(); ++k)
    {
        if(k == 0 or targetOf(items[k]) != targetOf(items[k - 1]))
            starts.push_back(k);
    }
    starts.push_back(items.size());
    VOLT::HostParallelFor("rich.gravity.fmm", starts.size() - 1, [&](std::size_t group)
    {
        body(items.data() + starts[group], items.data() + starts[group + 1]);
    }, true, VOLT::Sched::Dynamic);
}
} // namespace FmmTargetGroups

#endif // FMM_TARGET_GROUPS_HPP
