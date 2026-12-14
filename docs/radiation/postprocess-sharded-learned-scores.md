# Sharded learned-cell scores (post-process IMC)

The adaptive source allocation of the post-process learns a score for every
source cell whose packets reach the observers (`AdaptiveSourceState::scoreByCellID`)
and, with the group layer on, per-group scores (`AdaptiveGroupSourceState`).
These maps are **sharded**: the score of a cell lives only on the rank
`AdaptiveCellOwner(cellID, ranks)` names (a hash of the cell ID, independent of
the domain decomposition). They used to be replicated on every rank, which cost
memory proportional to *learned cells x ranks per node*: with 2.3M learned cells
(snapshot 69 of the 1e4 run) the replicated maps and the copies made while
building each Neyman plan took about 0.85 GB per rank and ran a 192-rank genoa
node out of memory.

## How each step works now

| Step | Where the data is |
|---|---|
| Score update (`UpdateAdaptiveSourceScoresDistributed`, `UpdateAdaptiveSourceGroupScores`) | Escape statistics were already sent to the cell's owner; the owner now applies the deltas to its own shard instead of all-gathering them. |
| Learned-cell counts | `globalLearnedCells` / `globalCellsWithGroupScores`, refreshed (Allreduce) after every update and restart load. Control flow and rank-0 prints read these, never `.size()` of a shard. |
| Neyman plan (`BuildNeymanSourceAllocation`) | Each rank allocates its own shard; the budget, free weight, pinned packets and the "changed" flag are reduced every iteration, so all ranks solve the same global problem. Plan totals are global; min/median/max are taken over all cells on rank 0. |
| Hand-off to STORM (`LocalizeAdaptiveCellsControl`) | Each rank fetches the scores of its own cells from their owners (`LocalizeShardedCellValues`, two Alltoallv) and passes STORM the global sum of `score^power` (`globalScoreSum`), which STORM would otherwise take over its local map only. |
| Group sampling scores (`BuildGroupScoresForIMC`) | Fetched for the local cells from their owners. |
| Load-balance packet predictions | The predicted-probe and planned-packet predictors fetch the local cells' scores / plan counts. |
| Restart write | `GatherAdaptiveSourceStateToRoot` / `GatherGroupSourceStateToRoot` collect the shards on rank 0 before it writes; the file layout is unchanged. |
| Restart read | Rank 0 reads the file and sends every rank only its shard (for the current number of ranks), so a restart may change the rank count. |

On one rank every path keeps its old order of operations, so serial results
are bit-identical to the replicated version. Under MPI the global sums are
reduced in a different order, which can change a planned count by one packet
in rare rounding ties.

## Diagnostics that changed meaning

- `score_p05/p50/p95` and `score_log_span_low` in the "source allocation
  used" line: STORM computes them over the scores it receives, now the local
  cells' only, and the reduction takes the maximum over ranks, so they are
  the largest per-rank percentile (and the largest per-rank minimum) rather
  than global values. `max`, `score_log_span_high`, the sum and the counts
  are unchanged. Diagnostics only; no allocation reads them.

## Checks

- Localizing a sharded map (`LocalizeShardedCellValues`) stops the run if
  any learned cell is not a local cell of some rank: STORM's learned
  allocation would otherwise no longer add up to the plan.
- Restart: rank 0 builds every rank's buffer inside the guarded read, so a
  read or serialization error reaches all ranks before any point-to-point
  send.
- `max_packed_bytes` of the adaptive tally memory lines no longer counts the
  all-gathered delta buffer (there is none).
