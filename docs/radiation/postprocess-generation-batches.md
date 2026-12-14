# Post-process generation batches (`transport.generation-batch-packets`)

## Why

A post-process generation creates every packet before transporting any of
them. With a large learned set the busiest rank can hold tens of millions of
packets (232 B each) at the start of a generation. On Leonardo (1536 ranks,
about 110 per node) two runs with 1.5e9 and 2.9e9 packets per generation
died this way: a rank held 12M or 20M packets, 11 times the average, and the
UCX shared-memory transport failed to attach memory (`mm_xpmem ... Cannot
allocate memory`). One run then received a zeroed packet and aborted with
"no face intersection found"; the other segfaulted inside UCX.

## What it does

`transport.generation-batch-packets` (default 4,000,000; 0 turns it off) is
the batch size per rank:

- In each generation the source loop emits whole cells, in order, until a
  batch holds about that many packets.
- Each batch is transported to completion before the next batch is generated.
- The busiest rank sets the batch count (`SOURCE_GENERATION_BATCHES` in the
  log), and every rank runs that many batches. The transport's completion
  detection is collective, so some of a quiet rank's batches are empty.
- The census, post step, observer tallies, adaptive statistics, load-balance
  step counters and the weight-split budget still cover the whole generation.
  For everything downstream a generation is still one step.
- A generation that fits in one batch runs exactly as before.

The emitted packets are the same as without batching: same cells, energies
and order. Their random streams come from the per-rank source counter, and
weight-window copies made during a batch's transport draw from that same
counter. Later batches therefore get different streams, though each is still
unique, so a batched run is statistically equivalent to an unbatched one but
not bitwise identical.

Implemented as `MonteCarloConfig::maxGeneratedParticlesPerRank` and
`MonteCarloPhysics::setGenerationBatchSink` (STORM), used by the per-packet
source loop in `IMCSourceProcess::generateParticles`. It works on both host
transport and `WaveTransport` whenever source generation runs on the host
(including all post-process runs). There is no batching with Compton sources,
the shared thermal emitter, or direct wave source emission
(`SupportsWaveSourceGeneration()`): those return all of a generation's packets
at once.

## Tests

`imc_postprocess_weight_split` run `Bb` is run `B` with batches of 300
packets per rank, which gives several batches per generation. Its emitted
energy must equal B's, its luminosity must agree with the unsplit run A
within 4 sigma in both passes, and the log must show more than one batch.
`imc_postprocess_weight_split_mpi` runs the same case on 4 MPI ranks, where
the batches are collective.
