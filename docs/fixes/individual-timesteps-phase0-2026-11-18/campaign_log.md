# Speed-up campaign log (started 2026-11-18)

Goal (user, 2026-11-18, AFK): implement the merged plan (`docs/fixes/individual-timesteps-merged-plan-2026-11-18.md`),
build, run and measure; report the final speed-up and the gain in radiation robustness. Authorization: build, submit
and measure without asking; second opinions from gpt-6.2-astra at effort high (codex exec, read-only).
Excluded: production `rich` symlink, production data dirs (TDE_individual_dt, TDE_global_dt), other users' jobs.

RUN = runs/M05R05MBH1e4MGComptonIndividual. Submit with `submit_l50t.sh` (unchanged) and sbatch overrides:
`-p socket|core --constraint='ib&d26g' --exclude=<prescan list>` and
`--export=ALL,ARM=ADAPT|GLOBAL,LONG_TAG=<TAG>,LONG_COUNTER=70,LONG_BIN=<binary in RUN>,LONG_FINAL_TIME=50,LONG_ENV="<P1 env>"`.
socket and core each allow one 16-node job (cpu=256 each); both serve d26g. Seed dirs with `seed_tag.sh TAG ARM 70`.
P1 env (LONG_ENV): STAY_INDIVIDUAL=1 BIN_ANCHOR_MARGIN=0.95 CLOSURE_REEXPAND=1 MAX_BIN_SPREAD=4 ANCHOR_BAND=0.125
ANCHOR_SUBCYCLE=1 ENTRY_PROBE=1 RETRY_LIMITS_BINS=0 STATE_HASH=1 CADENCE_TRACE=1 MOMENTUM_POSITIVITY=1
RESTART_FROM_SNAPSHOT=1 (all with their RICH_/RICH_INDIVIDUAL_/RICH_RADIATION_/RICH_TDE_ prefixes; see job J1's header).

## Phase 0 (done)
- D1 budget: `d1_budget_results.md`. Partial mesh = 23.9% of P1 window wall (go). Mapping+closure is 72 s, not 93.
  Wake routing exact: 2,849 reused / 1,286 rebuilt / 407 none. Krylov reductions: 17.7% of G50 radiation_s.
  Bin overruns in 3,919 of 4,542 P1 events (max ratio 16).
- Checks: `phase0_checks_results.md`. B1 saving 44-55 s (window must be >= 49 events; use domain epoch).
  Probe reset at t=42.049 caused by box growth at cycle 19751 (+13,834 cells); second dwell 444.9 s, cost ~216 s.
  Mass increases: 98.7% from box growth (3.4-5.3e-12 each).
- B3 snapshot stability (`b3_hot_region_results.md`): gate FAILS, 53% of hot pieces move snap70->75 (36% within the
  individual phase); central region r<50 stable (5-13%), the sparse outer group (~10% of hot cells) is not. B3 dropped.
- Doc corrections applied (pause doc status note, goals-log attempt correction, digest note, memory note).

## Jobs
| Job | Tag | Binary | Arm | Partition/nodes | Purpose | Status |
|---|---|---|---|---|---|---|
| 10522402 | TDE_M18G | rich_s41_20261001 | GLOBAL, positivity on | socket d26g | fair global denominator, snap70->50 | submitted 2026-11-18 |
| 10522403 | TDE_M18R | rich_s41_20261001 | ADAPT, P1 env | core d26g | P1 rerun on d26g, same-hardware individual baseline | submitted 2026-11-18 |
| 10522406 | TDE_Q41 | rich_s41_20261001 | ADAPT, frozen decisions (`eq_env.txt`) | seker d26g (2 h max) | equivalence reference, F2 snap75 -> t=49.2 | submitted |

Hardware note: d26g steps are ~1.2-1.35x slower than d25g (first 24 global steps: M18G 8.2 s/step vs G50 6.1;
M18R 7.65 vs P1 6.47). Compare only within d26g. `seker` (d26g, MaxTime 2 h) takes 16-node equivalence jobs.

| 10522413 | TDE_QW0 | rich_s41_20261001 | ADAPT, frozen + `RICH_INDIVIDUAL_WAKE_ROUTING_REUSE=0` | seker d26g | wake reuse-off A/B vs Q41 (astra Q3) | submitted |

| 10522538 | TDE_Q41A | rich_s41_20261001 | ADAPT, frozen + `RICH_INDIVIDUAL_REBALANCE_AMORTIZATION=1e9` (aging frozen) | seker | equivalence reference v2 | submitted |
| 10522539 | TDE_QW0A | rich_s41_20261001 | as Q41A + WAKE_ROUTING_REUSE=0 | seker | wake A/B with aging frozen | submitted |

Results so far:
- Q41 (10522406, 18.6 min, 66 global + 124 individual): its first 27 hashes equal the d25g s41 EQ run, so hashes are
  hardware-independent (d25g vs d26g). Individual step_s 535.9 s.
- QW0 (10522413): individual step_s 517.1 s, wake_s 21.1 vs 30.6 s (-9.5 s over 124 events). Hashes diverge at event
  40, but there the ownership hash differs: a segmented-aging re-plan (reads measured mesh seconds) fired at cycle
  23911 vs 23914. The old frozen env did not freeze aging; `eq_env.txt` now adds
  `RICH_INDIVIDUAL_REBALANCE_AMORTIZATION=1e9` (works in s41 and later binaries). Q41A/QW0A rerun with it.
- d26g13 and d26g16 now fail ssh with a changed host key (node reinstall?); the prescan excludes them.

| 10522643 | TDE_Q42S | rich_s42_20261118 | eq_env + C1=0, STALE=0, WAKE_REUSE=1 | seker | s42 bitwise gate | PASS: 124/124 hashes = Q41A |
| 10522644 | TDE_Q42W | rich_s42_20261118 | eq_env + C1=0, STALE=0, adaptive wake | seker | s42 gate, adaptive wake | PASS: 124/124 hashes = Q41A |
| 10522653 | unit | unit_rich_s42 (individual_time_steps) | 4-rank suite; C1 case on/off; 1-rank suite | seker | unit tests | suite4 PASS; C1 on PASS (max_rel_diff 3.0e-12); C1 off FAIL (0.177: radiation force beside rank face); suite1 fails in a pre-existing 2+-rank-only case ("MPI floor ... global radiation comparison scales", test.cpp ~6875 hard-codes rank 1 data) |

Wake A/B with aging frozen (Q41A vs QW0A): hashes identical over 124 events; wake_s 36.2 -> 23.2 s with rebuild every
call. s42 adaptive mode (2) did not find the saving (EMA reuse 0.37 vs rebuild 0.35 s, biased by which events
rebuild naturally), so s43 defaults to rebuild (0). s42 vs s41 (same window, aging frozen): individual step_s
540.0 vs 569.7 s (-5.2%), mesh/radiation/wake unchanged -> gain from F1/F2/F4.
astra round 2 (`astra_q3_rereview.out`): earlier fixes verified; 3 new MAJOR fixed in s43 (wake escape early-break
forces rebuild; Diffusion/MG journal opt-in exact type; F2 target copy before canonical write).

## Implemented in the worktree (uncommitted; patch `impl_sched_b1_q2.patch`)
- B1 (astra-revised rule, `astra_q1_sched.out` Q1): a measuring revert keeps each class's latest genuine positional
  sample if <= `RICH_INDIVIDUAL_ACTIVE_HILBERT_REFERENCE_AGE` (default 64; 0 off; off when SEGMENT_REVERT=0) events
  old; it completes a reference with exactly one fresh sample and counts as no sample. Log
  `INDIVIDUAL_SEGMENT_REFERENCE_RETAINED`.
- Q2 (astra rule): a stale-baseline individual probe that covered the coarsest interval is saved; after the global
  ramp two blocks of max(8, minimum_samples) global steps are measured; adopt individual if saved tau >= margin x
  max(block tau). Toggle `RICH_ADAPTIVE_STALE_RECHECK` (default on). Logs `RICH_MODE_STALE_PROBE`,
  `RICH_MODE_STALE_RECHECK`.
- Agents (s42 bundle, behavior-preserving): impl_rad (F2 + C1 analysis), impl_hyd (F1), impl_vor (M1 DONE: impl_vor.md; skips globally empty batches, merged teardown, ~5-10 s; opt-in MADVORO_FLUSH_QUERY_TAIL=1 test separately; mpi_utils also used by Monte Carlo managers), impl_fmm (DONE: impl_fmm.md; target values bitwise, non-target slots now +0 and discarded; check redistribution_returned_results_sum == target_particles_sum)
  (F4 split timer + sparse return; astra: adopt sparse return only if the split shows recoverable cost).

- Overruns (`overrun_results.md`): bookkeeping from late closure/AMR-merge lowering, not CFL; catch-up already
  exists. Candidates: (O3) overrunning activations should count as nominal for signal-wake sources
  (`Simulation.cpp:672`) and pending neighbour-bin propagation (`IndividualTimeStep.cpp:690-716`), ~600 wake
  sources/event; (O4) guard-floored cells take the anchor bin when the floor is <~2% below it (bin-29 episodes at
  t=43.5-44.8 drive the ratio-16 tail and double the event rate there) - policy, needs astra.

- s44 (rich_s44_20261118 = s43 + O3, `RICH_INDIVIDUAL_OVERDUE_ACTIVATION_NOMINAL` default on): gate Q44S
  (10522752, O3 off + pins) PASS 124/124 hashes; unit job 10522756: suite4 PASS (incl. new tests), C1 on PASS / off
  FAIL (0.177), O3 on PASS (request forwarded to 3 one-hop neighbours) / off FAIL (not forwarded), O3 serial PASS,
  suite1 fails only in the pre-existing 2+-rank case.

## Timing pair W41 (10522700, s41) vs W43 (10522701, s43), P1 env, snap70 -> 43.2, seker d26g
- Cumulative wall at t=43.2: s41 3741 s, s43 3538 s (1.057x). All of it from Q2: s43 adopted individual at
  t=42.088 after an 18-step global recheck (RICH_MODE_STALE_RECHECK action=adopt_individual); s41 at 42.175.
- Steady t=42.2-43.19: s41 2310 s / 546 events, s43 2330 s / 592 events. Partial events 3.15 -> 2.57 s/event (-18%;
  mesh 1.13->1.02, FMM 0.42->0.34, radiation 0.36->0.28, wake 0.26->0.19). All-active events 19.9 -> 24.4 s/event
  (+22%; radiation 8.6 -> 12.3 s). Retries 7 vs 11.
- +8% events: the anchor is set from the global step at entry (initial_dt 1.910e-3 for s41 at 42.175, 1.763e-3 for
  s43 at 42.088) and fixed for the epoch, so earlier adoption gave an 8.3% finer cadence for the rest of the run.
  Q2's ~230 s gain is luck-dependent and can be outweighed (~8% of the remaining window). FINAL RUN: STALE_RECHECK=0
  so entry matches s41; report Q2 + anchor-at-entry separately (follow-up: anchor reference not from one global dt).
- All-active radiation +44%: being isolated by QC1ON/QC1OFF (10522784/5, s44, frozen late window).

## C1 cost resolved (same-node A/B, job 10522873, s44, frozen late window to t=49.1, distributed profile on)
All-active radiation C1 on 52.7 s vs off 51.3 s (8 events, +2.7%); partial 32.0 vs 34.4 s; distributed BiCGSTAB
iterations 4,082 vs 3,950 over 87 solves (+3%). The +58% from QC1ON/QC1OFF (10522784/5) was a node-set artifact:
radiation (collective-heavy) varies strongly between d26g node sets. Lesson: compare timing only on the same nodes.

## Final run
| 10523035 | TDE_F44 | rich_s44_20261118 | ADAPT, P1 env + RICH_ADAPTIVE_STALE_RECHECK=0 (C1, B1, O3, wake rebuild on) | core, --nodelist=d26g[121,123-137] (= J2's nodes), afterany:10522403 | final speed-up vs J2 (s41, same nodes) and J1 (global, socket nodes) | submitted |

## Partial-mesh convergence loops (started 2026-11-18 17:43, codex-converge 1.6.1, all effort high)
Task `converge_task_partial_mesh.md`. Runs in ~/.codex-converge/runs/: 20261118-174301-2017798 (Fable author;
astra + Carbon review), 20261118-174302-2017960 (astra author; Fable + Carbon), 20261118-174302-2018144 (Carbon
author; Fable + astra). When done: compare the three plans and the reviewers' reservations (as for the first plan).

## Phase 0 flush A/B (job 10523298, s44, same 16 nodes, frozen late window, OFF/ON/OFF2)
Hashes identical to s41 in all three arms (124 events). Individual step_s 543.5 / 545.4 / 544.4 s; mesh_s 199.2 / 196.4
/ 196.2 s; ghost stage (slowest rank, 107 partial builds) 112.3 / 108.4 / 110.7 s. Flush effect <= ~2-3% of the ghost
stage, inside the OFF/OFF2 spread: not worth adopting alone (plan estimate 58-195 s was an upper bound).
s41 baseline 10522403 finished; final run F44 10523035 started ~20:41 on d26g[121,123-137].

## Partial-mesh plan, next steps (user, 2026-11-18 20:2x)
Merged plan: docs/fixes/individual-timesteps-partial-mesh-plan-2026-11-18.md. User: after the diagnostic runs
(Phase 0 flush A/B job 10523298 + Phase 1 diagnostics build and runs), ask each of the 3 models (Fable, astra,
Carbon; effort high) to revise ITS OWN plan from the diagnostics, have the other two review, then merge into one
final plan. Phase 1 instrumentation is being written by two agents (MadVoro/mpi_utils per-round timers; RICH
attempt-indexed record, cause tags, shadow drain), default off, bitwise-neutral.

## Phase 1 diagnostics (rich_s45d_20261118 = s44 + mesh trace; patch s45d.patch)
Jobs (seker, `submit_arms.sh`, arms sequential on the same nodes): DLATE 10523309 (`arms_late.txt`: S44, D0, D1,
D1P wait profile, D1F flush; late window to 49.2, EQENV), DMIDA 10523310 (`arms_midA.txt`: D0, D0b noise pair, snap70
-> 42.7), DMIDB 10523311 (`arms_midB.txt`: D1 EQENV, D1 PRODENV). Unit suite for s45d: 10523312 (bigrun, pending).
Gates: D0 hashes = S44 = Q44S; D1 hashes = D0 (trace must not change results; digests flag any order change).

Results (23:00): S44 and D0 (trace off) completed, D0 = S44 on all 124 `INDIVIDUAL_STATE_HASH` records; step_s 1178.1
(S44) vs 1157.9 s (D0), same nodes, so the disabled hooks cost nothing measurable and the repeat spread is ~1.7%.
Every trace-on arm (D1, D1P, D1F, D1E, D1PROD) died with SIGFPE in the first event's report
(`ReportIndividualMeshDiagnostics`, hdsim_3d.cpp:1492): the TDE driver enables FE_DIVBYZERO|FE_INVALID|FE_OVERFLOW
(`runs/BaseTDEComptonIndividual/test.cpp:1680`) and the Intel compiler evaluated `KindSampled / batches` before its
`> 0` guard (0/0). Fixed in rich_s45e_20261118 (`MeshDiagRatio`: divisor never zero; five sites). DMIDA timed out
(one snap70 -> 42.7 arm exceeds seker's 2 h on d26g[1-16]); the mid-window arms are dropped and the S44/D0 pair is
the noise reference. The unit job 10523312 never ran (QOS); the suite was run locally for s45d (as s44).

Reruns with s45e (seker, prescan excluded 17 nodes): DLATE2 10523341 (`arms_late2.txt`: D0, D1, D1P, D1F, EQENV) and
DLATE2B 10523342 (`arms_late2b.txt`: D1PROD = PRODENV + trace, D1L2 = EQENV + trace level 2). Late window only.
F44 progress at 23:25: t=45.83 with step_s 8,867 s vs J2 9,722 s at the same t (same nodes): 8.8% faster so far.
s45e still trapped (inline helper under the old caller guards: the compiler dropped the substitute divisor and
hoisted the division again, same address). rich_s45f_20261118: non-inlined `MeshDiagRatio`, no caller guards; its
disassembly divides only on the `> 0` branch. The arms files were switched to s45f in place (same length) before D1;
D0 of DLATE2 ran on s45e (trace-off path identical). D1PROD of DLATE2B crashed on s45e; rerun as DLATE3 10523345.
Seed note: the DL2/DL3 tags were seeded from TDE_P1_ADAPT snap_full_75 (cycle 23767, 12,767,128 cells), not the F2
seed of DLATE (TDE_F2_ADAPT, cycle 23871). Same window (t 48.84 -> 49.20, 194 vs 190 events, 110 vs 107 partial
builds); all s45e/s45f arms share the P1 seed, so D1 = D0 and the overhead are measured within it. The S44 = D0 gate
was passed on the F2 seed by s45d.

## Next
1. s42 = behavior-preserving bundle (F1 hydro bookkeeping, F2 radiation rollback copies, M1 ghost batch fixed cost,
   F4 FMM sparse return). Gate: identical INDIVIDUAL_STATE_HASH vs s41 on snap75->49.0 with frozen decisions
   (env as EQ runs 10235273/4), unit suite, astra review.
2. s43 = s42 + C1 (remote active scatter before PostCG, after NP=1 vs NP=4 test) + B1 + probe/box fix; positivity on.
3. Final: s43 ADAPT snap70->50 on d26g vs J1 (global) and J2 (s41 individual).

## Phase 1 diagnostics: results (2026-11-19 00:35) -> `mesh_diagnostics_results.md`
Gates: D1, D1L2 (other nodes), D1P, D1F hashes = D0 (128/128, P1 seed); trace overhead below noise (D1 - D0 = -5 s).
Main finding: round 2 of the ghost loop (big queries for the ~417 k points that overflow the 15-hit cap in round 1) is
62% of the summed round wall (77.2 of 123.8 s, EQENV); its cost is `BigRangeTalkAgent::getTalkList` on a cache miss
calling `DistributedOctTree::getClosestFurthestPointsByRanks`, which scans every leaf of the whole tree for all 256
ranks (~2.1-2.3 ms per miss) although only the 1-4 intersecting ranks are read; round 3 sends the same queries without
requesting it (only a point's first large round does) 17x faster. Production env: same item 22.2 s (48% of round
wall). Retries: AMR (EQENV) and migration cache releases (production: bursts over 5-7 builds after each of 2
migrations, 11.7 s); veto drain 1.4-4.2 s; flush no effect; ghost-order digests differ between repeat runs with
identical state (C0 not needed). Third-shell utility 0.004.
Revision loops (each model revises its own v1 from `mesh_diagnostics_results.md`, the other two review):
Fable 20261119-003815-2504731, astra 20261119-003818-2504988, Carbon 20261119-003820-2505243.

## Final run: result (2026-11-19 01:52, `compare_final.py`)
F44 (10523035, rich_s44, core, d26g[121,123-137]) completed, t_end = 50.0015, 5:04:45 wall.
J2 (10522403, rich_s41, same nodes) 5:26:46 wall; J1 (10522402, global, d26g[186-187,193-...], other nodes) 10:00:53.

| run | events | step_s total | global | individual | partial events | all-active individual | retries (s) |
|---|---|---|---|---|---|---|---|
| J2 s41 | 4,732 | 18,919.2 | 132 / 1,045.7 | 4,600 / 17,873.4 | 4,311 / 12,452.1 | 5,421.3 | 63 (33.2) |
| F44 s44 | 4,748 | 17,595.4 | 132 / 1,036.5 | 4,616 / 16,558.9 | 4,318 / 10,931.8 | 5,627.1 | 66 (36.9) |
| J1 global | 4,042 | 35,360.4 | 4,042 / 35,360.4 | - | - | - | 0 |

F44 vs J2 (same nodes): step_s -7.0% (1.075x); partial events -12.2% (1,520 s); all-active individual events +3.8%
(+206 s); wall 18,285 vs 19,606 s (1.072x). F44 vs J1 (different nodes, caveat): step_s 2.01x, wall 1.97x.
Retries: all `momentum_positivity: non-positive diagonal or row sum`, 66 vs 63, 0.2% of step time; no change in count.
Correction (2026-11-19): round 3 is cheap because `askOnlyClose` is false after a point's first large round
(`Voronoi3D.hpp:3173`, `BigRangeAgent.hpp:185-188`), not because of a warm cache; fixed in the results file.

## Revision loops: result (2026-11-19 02:02) -> `../individual-timesteps-partial-mesh-plan-final-2026-11-19.md`
astra 20261119-003818-2504988 converged (round 2); Fable 20261119-003815-2504731 and Carbon 20261119-003820-2505243
reached the 4-round cap, last revisions answer the open reviews unreviewed; dissent files empty or minor. Agreed:
F1 restricted closest/furthest lookup (bitwise, rank 1), F2 post-AMR adjacency capture (rank 2); F3 migration capture
must-have (2 of 3). Optional and gated: selective third shell (shadow first, no blanket shells=2 arm), preparation
(measure first), segment count, promotion lookup, entry records, cap split. Seker fits four LATE arms (DLATE2 1:16:54).

## F1 + F2 implementation and first jobs (2026-11-19)

Binary `rich_s46_20261119` = s45f + F1 + F2 (plan `individual-timesteps-partial-mesh-plan-final-2026-11-19.md`), both
off by default; complete patch `s46.patch`, provenance next to the binary. F1: `MADVORO_CLOSEST_RANKS_RESTRICTED`
0/1/2 (per-owner leaf index in `DistributedOctTree`, shared non-inlined `leafDistances`, sparse per-point cache in
`BigRangeTalkAgent`; mode 2 checks bit for bit and throws `ClosestRanksVerifyError` on every rank, rethrown by the four
partial-build catch blocks). F2: `RICH_INDIVIDUAL_AMR_ADJACENCY_CAPTURE` 0/1/2 (capture in `AMR3D::Apply` after the
ghost exchange of the individual branch, collective checks, installed after `afterIndividualAMR`; 2 = capture only).
F3 not implemented. Unit test `unit_f1/test_restricted_lookup.cpp` (job 10523707, 4 ranks): 19,200 (point, owner) pairs,
0 bit differences, PASS.

| Job | Name | Arms (`arms_*.txt`) | Nodes | Purpose |
|---|---|---|---|---|
| 10523711 | F1LATE (J1) | M0, M1, M2, M1R: EQENV + trace, F1 mode 0/1/2/1 | seker d26g | F1 identity, K and rho, repeat noise |
| 10523709 | F1PROD (J2) | M0P, M1P, M1PR, F2P: PRODENV + trace; F2P = F1 1 + F2 1 | seker d26g[145-174] | F1 live gain; F2 live gain |
| 10523710 | F2LATE (J3) | C, CAP, R, RR: EQENV + trace, F1 1, F2 0/2/1/1 | seker d26g[180-201] | F2 net saving, capture cost |
| 10523712 | UNIT46 | suite4; suite4 with F1 2 + F2 1; with F1 1 + F2 1; suite1 | seker d26g | regressions |

Prescan (seker d26g, 198 idle): 20 flagged (10 busy root processes near 28%, 10 unreachable), excluded with d26g13,
d26g16. Job 10523708 (first J1) landed on unscanned l20g nodes (seker also holds 67 l20g) and was cancelled after 20 s;
resubmitted with `--constraint=d26g` as 10523711. Its 20-s `exp_ARM_M0_10523708.*` files are kept; its Slurm stdout was
removed by mistake. Run dirs TDE_F1*/TDE_F2* seeded from TDE_P1_ADAPT snap_full_75.
F2 verifier job F2VER 10523713 (`arms_f2_verify.txt`: RV = EQENV, RVP = PRODENV; F1 1 + F2 1 +
RICH_VERIFY_PARTIAL_BUILD=1, trace off), seker d26g[89-104].
UNIT46 10523712: suite4 PASS in all three configurations (default; F1 2 + F2 1; F1 1 + F2 1), REMOTE_ACTIVE_FACE
max_rel_diff 2.973e-12 and OVERDUE_NOMINAL PASS in each; suite1 fails with the known pre-existing 2+-rank case ("MPI
floor did not use global radiation comparison scales", as unit_local45). The suite printed no
INDIVIDUAL_AMR_ADJACENCY_CAPTURE line, so it did not exercise the F2 capture; F1 mode 2 raised no mismatch.
Mid-window jobs on bigrun (prescan: 42 idle d25g, d25g116 busy; excluded with d25g2, d25g10, d25g58, d25g73):
F1MIDF 10523714 (`arms_f1_midf.txt`: N0, N1, N2, N1R = MIDF snap_full_70 -> 42.2, EQENV + trace, F1 0/1/2/1; 5 h) and
F1MIDL 10523715 (`arms_f1_midl.txt`: L0P, L1P, L2P = MIDL snap_full_70 -> 42.6, PRODENV + trace, F1 0/1 and F1 1 +
F2 1; 7 h). Both pend on QOSGrpCpuLimit: QOS `elads` caps the user at cpu=1024 over all partitions, and the four seker
jobs hold 1024; they start when those end. Seker arms started cleanly (mode lines printed, first AMR and ghost rounds).

## F1 + F2 LATE results (2026-11-19 09:30, `compare_f1.py`, `compare_final.py`)

All four seker jobs completed, every arm rc=0, window end t = 49.2016 in each. Step seconds (s) by phase;
"partial" = partial-event step seconds; "p-wall" = partial-attempt wall (slowest rank, summed over attempts);
"r2 submit" = round-2 big submit, slowest rank summed. Arms within one job share nodes.

| Job / nodes | Arm | F1 | F2 | step_s | individual | partial | all-active ind. | p-wall | r2 submit | attempts 1/2/3 |
|---|---|---|---|---|---|---|---|---|---|---|
| F1LATE d26g[73-88] | M0 | 0 | 0 | 1142.2 | 601.7 | 378.7 | 223.0 | 158.8 | 60.6 | 110/30/15 |
| | M1 | 1 | 0 | 1070.2 | 521.7 | 312.5 | 209.1 | 99.0 | 4.3 | 110/30/15 |
| | M2 | 2 | 0 | 1142.2 | 599.3 | 381.1 | 218.2 | 159.4 | 62.5 | 110/30/15 |
| | M1R | 1 | 0 | 1052.1 | 520.1 | 311.1 | 208.9 | 97.4 | 4.3 | 110/30/15 |
| F2LATE d26g[180-201] | C | 1 | 0 | 1064.9 | 523.1 | 312.8 | 210.3 | 99.3 | 4.2 | 110/30/15 |
| | CAP | 1 | 2 | 1066.7 | 522.3 | 309.7 | 212.6 | 97.9 | 4.2 | 110/30/15 |
| | R | 1 | 1 | 1048.8 | 508.9 | 297.7 | 211.2 | 79.6 | 3.4 | 110/9/6 |
| | RR | 1 | 1 | 1044.1 | 502.0 | 288.0 | 214.0 | 77.7 | 3.4 | 110/9/6 |
| F1PROD d26g[145-174] | M0P | 0 | 0 | 1117.6 | 584.0 | 316.6 | 267.4 | 118.8 | 23.4 | 110/46/27 |
| | M1P | 1 | 0 | 1051.6 | 543.1 | 288.9 | 254.3 | 95.9 | 2.8 | 110/46/27 |
| | M1PR | 1 | 0 | 1047.4 | 540.0 | 293.1 | 246.9 | 96.5 | 2.8 | 110/46/26/1 |
| | F2P | 1 | 1 | 1024.0 | 507.7 | 274.5 | 233.2 | 77.8 | 2.3 | 110/21/13 |

**F1 identity (bitwise class): pass.** M0, M1, M2 and M1R each reproduce the D0 `INDIVIDUAL_STATE_HASH` stream (128/128
lines) and the D1 per-attempt ghost rounds (155/155 attempts). The order-independent `ghost_set_digest` is identical in
M1, M2 and M1R against M0 in all 155 attempts. The arrival-order digests (peer list/order, ghost id/send/recv) differ
in 44-52 attempts even between M1 and M1R (same configuration), and between M2 and M0 (M2 selects with dense values), so
they record message arrival order, not ghost sets. M2: no `MADVORO_CLOSEST_RANKS_VERIFY_MISMATCH`, 2.16e6 restricted
owner evaluations bit for bit equal to the dense ones. Only `PMIX ERROR: NO-PERMISSIONS` (benign) in the err files.
**F1 stop/go 1: go.** Round-2 big submit -93% (60.6 -> 4.3 s; PROD 23.4 -> 2.8 s, -88%), threshold 75%. Paired saving in
individual-phase step seconds 80.0-81.6 s (13.3-13.6%) against an M1/M1R spread of 1.6 s; partial events -66.9 s
(-17.7%); all-active individual events also -14 s (cause not traced). Restricted lookup: 5.1 owners and 1,625 leaves per
miss, 1.0 s distance time in total (rank max). PROD (live decisions): individual -40.9 to -44.0 s (7.0-7.5%), step_s
-66 to -70 s (6.0-6.3%). M1PR left the M0P hash stream at line 40 (cycle 23807) through a live wall-time decision; M1P
stayed identical over all 128 lines. MIDF identity (stop/go 2) still running.

**F2 (target-changing class): pass on LATE.** Capture: 9 AMR passes per arm, all captured and installed (R, RR, F2P),
skipped_edges=0, failed_ranks=0; capture cost 1.11 s summed rank max (0.12-0.13 s per pass, 12.77e6 owned cells, 1.82e8
edges). CAP (capture only) equals C in hashes, rounds and attempts. Saving against C: attempt-2 builds 30 -> 9, attempt-3
15 -> 6; partial-attempt wall -19.7 to -21.6 s; partial events -15.1 to -24.8 s; individual phase -14.2 to -21.1 s
(2.7-4.0%), mean 17.7 s against twice the R/RR spread 13.8 s (pass, low end marginal). Predicted pool 17.2-27.5 s EQENV.
PROD, one arm: F2P against mean(M1P, M1PR): partial events -16.5 s, partial-attempt wall -18.4 s, individual -33.9 s
(its all-active individual events are also 17 s lower, which F2 cannot cause: live-decision noise).
Gates: R and RR hash streams identical (128/128). First cross-arm difference R vs C at cycle 23771, the first partial
event after the first capture (AMR at the end of cycle 23770): identical input state (23770 hashes equal), identical
active set and ownership hashes, and mass, three momentum components, energy, internal energy and erad all bitwise equal
at 17 digits in that event, so the difference is round-off from a different ghost set. Window end (124 events later):
same cell count, mass equal, energy 1.7e-13 relative, internal energy 1.1e-10, erad 2.2e-6. Verifier F2VER: RV and RVP
each 110 partial builds `closed_after_parity_check`, 0 `Individual partial parity mismatch`. Radiation retries 2 in C,
CAP, R, RR (all momentum_positivity); PROD 5/5/4/3 (M0P/M1P/M1PR/F2P). Max row coefficient closure 9.14e-15 and reservoir
closure 5.3e-16 in every arm. Run-minimum applied dt 1e-4 in every arm (ratio 1.0). Not done: the forced one-rank
rejection rollback test. Note: the verifier arms leave the C hash stream at cycle 23769, the first partial event, before
any capture, so `RICH_VERIFY_PARTIAL_BUILD=1` itself changes round-off; verifier arms are not hash-comparable.

**F1 + F2 together (LATE, C and M1 on different nodes agree to 1.4 s in individual seconds):** individual phase 601.7 ->
502.0-508.9 s (-15.4 to -16.6%), whole-window step_s 1142.2 -> 1044.1-1048.8 s (-8.2 to -8.6%). PROD: individual
584.0 -> 507.7 s (-13.1%), step_s 1117.6 -> 1024.0 s (-8.4%). The global phase (538-549 s) is unchanged, as expected.
Mid-window jobs: F1MIDF 10523714 N0 rc=0 (32.6 min), N1-N1R running; F1MIDL 10523715 L0P running.

## F3 implementation and jobs (2026-11-19 09:50)

Binary `rich_s47_20261119` = s46 + F3, all off by default; patch `s47.patch` (new generator `make_patch.sh`; per-file
content equals s46.patch except the six F3 files; s46.patch also carried `Submodule ... contains modified content` lines),
provenance next to the binary, build log `build_s47.log`.
- Evidence read before coding: `HydroStep::beforeIndividualRebalance` -> `ReleaseIndividualRebalanceScratch` drops every
  adjacency record on an applied migration. `Rebalance` and `SetLoadBalancer` end in `MockMesh`, which builds Delaunay and
  Voronoi on the new ownership with each point's previous face neighbours as ghosts (plus mirrors). With unmoved
  generators the Voronoi cell of every owned point is then exact, because a point set containing x and all its face
  neighbours gives x the same cell. `buildDataTransfer` reorders cells to the tessellation's new point order.
- F3: `RICH_INDIVIDUAL_LB_ADJACENCY_CAPTURE` 0 off, 1 capture and install, 2 capture only, 3 capture + full rebuild on the
  new ownership + record comparison (diagnostic). Runs in `Simulation::afterAppliedIndividualMigration`, called in
  `rebalanceCommittedIndividualState` after `afterLB()` only when the migration was applied and the owned count preserved,
  before the migration timer stops (so `lb_capture_s` is inside the migration wall). Records by the event recorder's rules;
  ghost IDs from one `MPI_exchange_data_indexed` of owned IDs over the mesh's ghost maps (every rank enters); collective
  checks. Rank 0 prints `INDIVIDUAL_LB_ADJACENCY_CAPTURE` (and in mode 3 `verify_*` counts plus one example line).
- Simplest alternative FF: `RICH_INDIVIDUAL_FULL_MESH_AFTER_MIGRATION=1` makes the next individual event mesh full
  (reason `requested after migration`), via `PhysicsStep::requestIndividualFullEventMesh`.
- Step 0 (`unit_f3/test_mock_mesh_adjacency.cpp`, MadVoro `Voronoi3D` directly, ghost IDs by the same exchange, job
  10523969, 4 ranks, d26g169): uniform and clustered points, four rounds of skewed-weight `Rebalance` each, from a full
  mesh and from a mock mesh: 96,000 owned cells, 1,391,664 neighbour pairs, 46,072 migrated cells, 0 differences,
  0 ghost-ID errors, 0 skipped edges, PASS. So variant (a) (capture on the migrated mesh) is used, not the migration buffer.
- The live LATE arms of F1PROD each had 3-4 `INDIVIDUAL_ACTIVE_HILBERT_DECISION ... migrated=1` (stderr), so J4 can
  measure F3.

| Job | Name | Arms | Nodes | Purpose |
|---|---|---|---|---|
| 10523970 | F3PROD (J4) | C, R, RR, FF: PRODENV + trace, F1 1, F2 1; F3 0/1/1/0; FF = full mesh after migration | seker d26g[73-88] | F3 net saving against C and against FF |
| 10523971 | F3VER (J4v) | RV3: PRODENV, F1 1, F2 1, F3 3, `RICH_VERIFY_PARTIAL_BUILD=1`; E3: EQENV + trace, F1 1, F2 1, F3 1 | seker d26g[89-106] | step 0 on production meshes, partial parity; E3 must equal s46 R (10523710) hashes |

Prescan 09:48 (156 idle d26g): d26g67, d26g127 (kworker 75-80%), d26g7, d26g97 (node_exporter 12-13%) and four
unreachable nodes excluded, with the morning list. Run dirs TDE_F3{C,R,RR,FF,V,E}_ADAPT seeded from TDE_P1_ADAPT
snap_full_75 (md5 b71dba20...).

## F3 results (2026-11-19 11:00, `compare_f3.py`, `compare_final.py`)

All arms rc=0, t_end = 49.2016. F3PROD (live LATE, F1 1 + F2 1, d26g[73-88]); "window" = the first 8 partial builds
after each migration; "window cost" = retry wall + full event builds + migration wall in those windows.

| Arm | F3 | migrations | migration wall | window builds multi-attempt | window retry wall | window full builds | window cost | whole retry wall | individual | partial events |
|---|---|---|---|---|---|---|---|---|---|---|
| C | 0 | 3 | 7.31 | 17 of 24 | 12.04 | 4.44 | 23.78 | 16.19 | 500.5 | 282.5 |
| R | 1 | 4 | 10.40 | 1 of 31 | 0.44 | 4.59 | 15.42 | 3.67 | 490.5 | 272.8 |
| RR | 1 | 4 | 11.71 | 0 of 31 | 0.00 | 4.57 | 16.28 | 3.86 | 498.0 | 279.2 |
| FF | full after migration | 4 | 12.97 | 1 of 30 | 0.44 | 10.81 | 24.23 | 4.41 | 521.4 | 290.8 |

- F3 capture: every migration captured and installed on all 256 ranks, skipped_edges=0, lb_capture_s_max 0.086-0.099 s
  per migration (0.38 s per arm). Attempt-1 `migration` additions after migrations: 673,904 (C) -> 0 (R, RR, FF).
- Net saving (plan metric): window cost 23.8 s (3 migrations, 7.9 s each) -> 15.4-16.3 s (4 migrations, 3.9-4.1 s each);
  7.5-8.4 s per arm despite one more migration (a live decision; +2-3 s migration wall), against an R/RR spread of 0.9 s.
  Individual-phase step seconds 500.5 -> 490.5/498.0 (R/RR spread 7.5 s): not resolved at this window length.
- FF (simplest alternative): also removes the retries, but its four requested full event meshes cost 1.5-1.7 s each;
  window cost 24.2 s, individual 521.4 s. F3 is the cheaper of the two and is kept (stop/go 2).
- F3VER RV3 (PRODENV, mode 3, partial verifier): 3 migrations, each `verified=1`, 1.82e8 reference edges, 0 cells
  differing, 0 missing, 0 extra, 0 owner differences (step 0 on production meshes); full rebuild 1.5-1.7 s; 110 partial
  builds `closed_after_parity_check`, 0 parity mismatches.
- F3VER E3 (EQENV, F3 1): EQENV has one migration (cycle 23775, active-Hilbert segmented, 12,718,864 cells), so F3 is not
  a no-op there (correction: an earlier note said EQENV has no migrations). E3 equals s46 R (10523710) in the first 8 hash
  lines (through cycle 23774) and leaves it at cycle 23775, the event of the capture, with identical active and ownership
  hashes and mass, momentum and energy equal to the printed 17 digits: round-off from a different seed set. Window after the
  migration: 5 of 8 builds retried, 3.24 s -> 0 of 8, 0 s; whole retry wall 6.95 -> 3.69 s (different nodes and jobs; step
  seconds not compared).
- Radiation retries 3/4/3/4 (C/R/RR/FF), all momentum_positivity, within the live spread (M0P/M1P/M1PR/F2P 5/5/4/3).
- Not done for F3: hash repeatability within the arm under EQENV (R/RR are live); forced one-rank rejection rollback.
F3EQ 10524103 (`arms_f3_eq.txt`: EC, EA, EB, EC2 = EQENV + trace, F1 1, F2 1, F3 0/1/1/0, rich_s47, seker
d26g[111-119,121-126,128]): F3 hash repeatability (EA = EB) and same-node paired timing with a control repeat (EC/EC2).
Prescan 11:02 (106 idle): d26g120 (kworker 33%), d26g62, d26g21 (node_exporter 13%), d26g110 unreachable, excluded.

## F1 mid-window identity (MIDF, 2026-11-19 11:10)

F1MIDF 10523714 (bigrun d25g, snap_full_70 -> t = 42.2, EQENV + trace, s46), all arms rc=0, 2:08:04.

| Arm | F1 | step_s | global | individual | partial events | p-wall | r2 submit | attempts 1/2/3 |
|---|---|---|---|---|---|---|---|---|
| N0 | 0 | 1926.3 | 555.7 | 1370.6 | 1118.2 | 178.9 | 61.8 | 112/37/26 |
| N1 | 1 | 1867.0 | 559.4 | 1307.6 | 1060.7 | 117.4 | 4.8 | 112/37/26 |
| N2 | 2 | 1925.3 | 548.7 | 1376.6 | 1127.6 | 185.3 | 63.3 | 112/37/26 |
| N1R | 1 | 1854.0 | 552.5 | 1301.5 | 1052.8 | 112.7 | 5.0 | 112/37/26 |

**Stop/go 2 for F1: pass.** N1, N2, N1R equal N0 in all 135 state-hash lines and in the ghost rounds and the order-independent
`ghost_set_digest` of all 175 attempts; N2 printed no mismatch (2.28e6 owner evaluations). Round-2 big submit -92%
(61.8 -> 4.8/5.0 s). Individual phase -63.0 to -69.1 s (4.6-5.0%) against an N1/N1R spread of 6.1 s; partial-attempt
wall -61.5 to -66.2 s. Radiation retries 5 in every arm. In this window partial events take 1,118 s of the 1,371 s
individual phase, but partial-attempt mesh wall only 179 s of it.

## F1/F2 live mid window (MIDL, 2026-11-19 11:20)

F1MIDL 10523715 (bigrun d25g, snap_full_70 -> t = 42.6, PRODENV + trace, s46), all arms rc=0. One sample per arm;
live decisions: the global phase before the first switch already differs at ~1e-10 relative (switch time
41.9613214388 vs ...387, global_dt 0.00209559077039 vs 0.00209559075346), so the arms diverge before any individual
event and differ in event counts. Four mode switches per arm (global -> individual probes; one back for a domain change).

| Arm | F1 | F2 | step_s | global | individual (events) | s/event | partial events | p-wall | r2 submit | retry wall | migrations | post-migration retry wall | radiation retries |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L0P | 0 | 0 | 2308.0 | 1098.7 | 1209.4 (290) | 4.17 | 788.3 | 250.4 | 35.4 | 88.7 | 11 | 44.2 | 6 |
| L1P | 1 | 0 | 2287.6 | 1101.8 | 1185.9 (285) | 4.16 | 798.2 | 206.6 | 4.8 | 72.2 | 12 | 36.3 | 8 |
| L2P | 1 | 1 | 2220.7 | 1099.6 | 1121.0 (306) | 3.66 | 712.4 | 200.6 | 5.1 | 48.9 | 11 | 38.2 | 5 |

- F1: round-2 big submit -86% (35.4 -> 4.8 s), partial-attempt wall -43.8 s; individual -23.5 s (1.9%), single sample.
- F1 + F2: individual -88.4 s (-7.3%) with 16 more individual events; step_s -87.3 s (-3.8%); 19 AMR captures, all
  installed, 2.10 s. Retry wall 88.7 -> 48.9 s.
- F3 pool in this window (s46, F3 absent): 11-12 migrations; the 8 builds after each carry 36-44 s of retry wall and
  2.6-3.4 M `migration` additions. On LATE, F3 removed this pool almost entirely (12.0 -> 0-0.4 s), so about 35-40 s
  (~3% of the individual phase) is the expected F3 gain here (projection, not measured).

## Whole-run confirmation J8 (submitted 2026-11-19 11:35)

F47 10524192: `submit_l50t.sh`, exactly as F44 10523035 (partition core, `--constraint=ib&d26g`,
`--nodelist=d26g[121,123-137]`, 10 h, ARM=ADAPT, LONG_COUNTER=70, LONG_FINAL_TIME=50, F44's LONG_ENV) except
LONG_BIN=rich_s47_20261119 and LONG_ENV adds MADVORO_CLOSEST_RANKS_RESTRICTED=1 RICH_INDIVIDUAL_AMR_ADJACENCY_CAPTURE=1
RICH_INDIVIDUAL_LB_ADJACENCY_CAPTURE=1 (trace off). Run dir TDE_F47_ADAPT seeded from TDE_P1_ADAPT snap_full_70
(md5 3de0dc37..., the same file F44 used; gravity.txt identical). `--dependency=afterany:10524103`: six of the 16 nodes
held F3EQ at submission; the other ten were idle with no process above 0% (prescan 11:31, `prescan_j8_*.txt`); the job's
own NODE_BUSY scan refuses foreign processes above 20%. Adoption rule (plan section 6): whole-window step-second gain
>= 3.5% against F44 and partial-event mesh reduction >= 25%, with the radiation and dt gates; compare with
`compare_final.py F44=exp_L50TADAPT_10523035.txt F47=exp_L50TADAPT_10524192.txt`.
Correction (user, 2026-11-19): d25g (bigrun) and d26g are the same node type; checked d25g89 and d26g130: 2x Xeon Gold
6534, 16 cores, 64 GB, HDR100 MT4123, governor `performance`. Timing comparisons may span both families.
bigrun confirmation pair (submitted 11:55, both started at once, `submit_l50t.sh`, snap_full_70 -> 50, F44's LONG_ENV,
rich_s47, trace off): F47B 10524195 (F1 1 + F2 1 + F3 1, d25g[89,91-96,98,100-106,108]; rank 0 `mode=1`) and F47O
10524196 (all switches 0, d25g[109-113,115-117,119-124,126-127]; `mode=0`). Different node sets, run in parallel; a second
on/off comparison beside F47 against F44. Prescan 11:54: 47 idle bigrun nodes, all clean; d25g2, d25g5, d25g10, d25g58,
d25g73 excluded as always.

## F3 frozen-decision repeat (F3EQ 10524103, 2026-11-19 12:05)

EQENV + trace, F1 1 + F2 1, rich_s47, same 16 nodes d26g[111-119,121-126,128], all arms rc=0.

| Arm | F3 | individual | partial events | all-active individual (radiation, AMR) | post-migration retry wall | whole retry wall |
|---|---|---|---|---|---|---|
| EC | 0 | 469.4 | 272.6 | 196.8 (75.0, 54.6) | 2.99 | 6.82 |
| EA | 1 | 459.5 | 270.6 | 188.9 (69.5, 52.1) | 0.00 | 3.84 |
| EB | 1 | 458.8 | 271.5 | 187.3 (68.8, 52.0) | 0.00 | 3.70 |
| EC2 | 0 | 471.5 | 273.2 | 198.3 (79.1, 54.0) | 3.12 | 6.80 |

- **Repeatability: pass.** EA = EB in all 128 hash lines, all 117 attempts' rounds and ghost-set digests; EA also equals
  E3 (F3VER, other nodes). EC = EC2, and EC = s46 R 10523710 (128/128): s47 with F3 off reproduces s46.
- First difference EA vs EC at cycle 23775, the capture event (as E3).
- Timing: individual -10.0 to -12.7 s against spreads of 2.1 s (EC/EC2) and 0.7 s (EA/EB). Of this, partial events
  -1.1 to -2.6 s and the post-migration retry wall -3.0 s are F3's mechanism; the remaining ~8-10 s sit in all-active
  events (radiation 75-79 -> 69 s, AMR 54 -> 52 s), a property of the round-off-perturbed trajectory (each pair of
  repeats follows one trajectory exactly), not attributed to F3.
- Gate status for F3: repeatable, first difference located and round-off, verifier 0 mismatches, step 0 and production
  verify 0 differences, radiation retries unchanged (2 in every arm). Still open: forced one-rank rejection rollback.

## Partial-event time breakdown on the F1-F3 stack (2026-11-19 13:30, `breakdown_partial.py`)

Sources: RICH_STEP phases, INDIVIDUAL_HYDRO_PHASE_TIMING (rank median) and RICH_STEP_DETAIL (rank median) per event.
These phases are wall time synchronized across ranks (median ~ maximum): they say where the wall goes, not how much
is load imbalance (that needs RICH_MPI_WAIT_PROFILE=1, not enabled in these runs).

**Correction.** The MIDF statement above ("partial events 1,118 s, mesh attempts 179 s") mostly reflects EQENV, not
production: EQENV sets RICH_FMM_GRAVITY_RESPLIT=0, and after the mid-window box growth the FMM solve costs 3.18 s per
call (N1, 277 calls, 881 s) against 0.49 s with re-splitting (L2P, live). N1's partial events spend 689 of 1,027 s in
the hydro `source` sub-phase (gravity); L2P's spend 91 of 703 s. Mid-window cost conclusions must come from live runs.

Per event, live runs (R: LATE, F1+F2+F3, 113 partial events, active fraction 0.78%; L2P: MID, F1+F2, 276 partial
events, 0.97%); "ratio" = partial-event cost over the cost of an all-active individual event:

| Item | R s/event | ratio | R share | L2P s/event | ratio | L2P share |
|---|---|---|---|---|---|---|
| Partial event total | 2.369 | 16% | 100% | 2.546 | 18% | 100% |
| Mesh (`event_mesh`) | 0.682 | 49% | 29% | 0.854 | 59% | 34% |
| Gravity/source (`source`) | 0.326 | 63% | 14% | 0.331 | 47% | 13% |
| Radiation (driver) | 0.289 (0.207) | 5% | 12% | 0.298 (0.218) | 6% | 12% |
| Wake | 0.202 | (partial only) | 9% | 0.195 | (partial only) | 8% |
| Hydro O(N) bookkeeping: extensive + flux + point motion + gather/sync | 0.415 | 14-39% | 18% | 0.413 | 16-32% | 16% |
| AMR | 0.133 | 4% | 6% | 0.138 | 4% | 5% |
| Commit + suggest | 0.110 | 28-35% | 5% | 0.122 | 20-39% | 5% |

- Partial events touch under 1% of the cells but cost 16-18% of an all-active event: per-event fixed or O(N) costs
  dominate. Partial events were 62% of F44's whole-run step time (10,932 of 17,595 s).
- Ranking of what is left, live: mesh 29-34% (F3 removes the post-migration part, ~38 s of L2P's 236 s); gravity
  13-14% (FMM over all particles every event, ~2 solves per event, 0.47 s per solve); hydro O(N) bookkeeping 16-18%
  (the merged plan's hydro-bookkeeping item); radiation 12% (scales well: 5-6% of an all-active event); wake 8-9%, of
  which the wake-tree build is 59% (R 12.7 of 21.6 s; L2P 29.1 of 50.0 s) and the exchange 21-26%.
- All-active individual events (live): radiation driver 41% (R) / 36% (L2P), AMR 25-27%, hydro 31-32%.

## Bottleneck plan: three converge loops (started 2026-11-19 13:48, codex-converge 1.6.1, all effort high)
User: after all that was learned, have all three models (high) look at the new evidence, logs and this agent's work,
each write a plan to treat the current performance bottlenecks, reviewed by the other two. Evidence file
`evidence_bottlenecks_2026-11-19.md` (with `breakdown_wholerun_F44_J2.txt`, `breakdown_windows_s46_s47.txt`); task
`converge_task_bottlenecks_common.md` plus one author line per model. Runs in ~/.codex-converge/runs/:
20261119-134758-3719148 (Fable author; astra + Carbon review), 20261119-134801-3719414 (astra author; Fable + Carbon),
20261119-134803-3719700 (Carbon author; Fable + astra); 4 rounds each. When done: compare and merge into one plan.
New in the evidence: F44 whole-run AMR in all-active events is 1,645 s (9% of the run, 4.6 s per event), not yet
attacked; all-active radiation driver 2,228 s; gravity per partial event 1,450 s.

## Rollback test (ROLLBK 10524209, s48, 2026-11-19 14:00): pass
EQENV LATE, `RICH_TEST_FORCED_RADIATION_REJECTION=1` (every individual radiation candidate runs in full, one rank,
rotating, rejects it at the last collective acceptance check of `RadiationDriver::stepIndividual` (general path, or
before the all-active fast path's collective acceptance), every rank rolls back, and the candidate is replayed at the
same interval without touching the retry controller, limiter or reports). seker d26g[145-152,159,161-162,164,166,168,
170,172], both arms rc=0.
- FR123 (F1 1, F2 1, F3 1) = EA (F3EQ 10524103): 128/128 state-hash lines, 117/117 attempts' ghost rounds and
  order-independent ghost-set digests identical.
- FR0 (F1 0, F2 0, F3 0) = M0 (F1LATE 10523711): 128/128 hash lines, 155/155 attempts identical.
- Each arm: 136 forced rejections over 128 events (every candidate, including the 8 sub-step candidates after the 2
  genuine `momentum_positivity` rejections, which match the references), all-active and partial events.
- Cost of the seam: individual step_s +90 s (FR123 vs EA) and +59 s (FR0 vs M0), different nodes; radiation runs twice.
- So rollback after a one-rank rejection is bitwise, with and without F2/F3: the last open F2/F3 gate is closed.

## Whole-run confirmations, interim at t = 47.068 (2026-11-19 15:15, jobs at about 3 h 10 min)

Matched-time step seconds (`compare_final.py`; per-class split from a scratch parser over the same RICH_STEP blocks, retry
rows excluded; see the parser correction below):

| Run | switches | total | global | partial (mesh) | all-active (radiation, AMR) |
|---|---|---|---|---|---|
| F44 10523035 | off (s44) | 11398.6 | 1036 | 6813 (2743) | 3549 (1502, 1002) |
| F47 10524192 | F1+F2+F3 | 10644.8 | 1032 | 6068 (1846) | 3545 (1519, 1005) |
| F47B 10524195 | F1+F2+F3 | 11531.9 | 1132 | 6851 (2078) | 3549 (1303, 1130) |
| F47O 10524196 | off (s47) | 11565.2 | 1101 | 7427 (2967) | 3035 (848, 1080) |

F47 against F44: -6.6% total, partial events -10.9%, partial mesh -32.7%; on track for the adoption rule. The bigrun pair
gives only -0.3% total although its partial events gain -7.8% (mesh -30.0%): F47O's all-active radiation is 848 s against
1303-1519 s in the other three runs, a trajectory effect of the off run (F44, also off, has 1509 s). Without all-active
radiation the pair differs by -4.5%. Final evaluation at t = 50.

Parser correction (2026-11-19, found by the astra-authored plan loop): `breakdown_partial.py` read every indented `|` row,
including the `attempt | active_cells=...` row of a following RICH_RETRY block, which belongs to the next event. A partial
event followed by a retried all-active event took the all-active count and was classed all-active. Retry rows are now
skipped. F44 becomes 4,318 partial events (10,931.8 s) and 298 all-active (5,627.1 s), equal to `compare_final.py`; the
earlier 4,261 / 355 split (`breakdown_wholerun_F44_J2.txt`, evidence file section 2) moved 57 events and 120.9 s.

## Bottleneck plan (2026-11-19 15:40)

Three converge loops (Fable, astra and Carbon as authors, each reviewed by the other two) finished: astra's converged,
Fable's and Carbon's hit the round cap with their final revisions unreviewed. Merged into
`docs/fixes/individual-timesteps-bottleneck-plan-2026-11-19.md`. Checked while merging: the parser misclassification
(above); `hdsim_3d.cpp:5206` misses the write-log path because `ConditionExtensiveUpdater3D` wraps a fresh
`DefaultExtensiveUpdater`; F44 and F47 fix `anchor_dt` = 0.00174737 at t = 42.175 (re-entry after box growth, reference
0.00183934) and keep it to t = 50, while a restart at t = 48.946 selects 0.00199746 (14.3% coarser). First step: no-build
diagnostics D1 (MPI latency), D-A (anchor margin 0.95 vs 0.831 on LATE), D-B (busy profile), D-O (ownership screen).

## Whole-run confirmations: final at t = 50 (2026-11-19 17:10)

All three jobs COMPLETED and printed `Done sim` (F47 4:42:05, F47B 5:06:32, F47O 5:10:44; F44 took 5:04:45 on F47's
nodes). Step seconds to t = 50.001 from `compare_final.py`; per-class split from the corrected parser (retry rows skipped).
Partial mesh is the plan's metric: partial-event `mesh` plus `amr_capture_s_max` and `lb_capture_s_max` summed over
captures (F47 36.6 + 12.2 s, F47B 40.3 + 18.2 s).

| Run | switches | events | total | global | partial (n, mesh incl. captures) | all-active (n, radiation, AMR) | retries |
|---|---|---|---|---|---|---|---|
| F44 10523035 | off (s44) | 4748 | 17593.5 | 1036.5 | 10931.8 (4318, 4363) | 5627.1 (298, 2298, 1641) | 66 |
| F47 10524192 | F1+F2+F3 | 4798 | 16220.6 | 1032.2 | 9676.9 (4369, 2961) | 5513.1 (297, 2235, 1633) | 51 |
| F47B 10524195 | F1+F2+F3 | 4782 | 17655.1 | 1132.1 | 10897.6 (4351, 3305) | 5625.4 (299, 1983, 1840) | 52 |
| F47O 10524196 | off (s47) | 4741 | 17914.3 | 1101.1 | 11795.3 (4307, 4705) | 5033.5 (302, 1488, 1762) | 59 |

- **F47 against F44 (J8, same 16 nodes): pass.** Total -7.8% (-1,373 s; wall -7.4%), above the 3.5% threshold; partial
  mesh -32.1% (>= 25%); partial events -11.5%, -12.5% per event (2.532 -> 2.215 s); all-active -2.0%. Radiation retries
  51 against 66, all `momentum_positivity`. Run-minimum applied dt after t = 42.2: 8.73684e-4 in both (ratio 1.00); both
  restart at 1e-4.
- **Bigrun pair F47B against F47O (different node sets, run in parallel): total -1.4% (-259 s), below 3.5% on its own.**
  Partial events -7.6% (-898 s), -8.5% per event; partial mesh -29.8%. All-active events +11.8% (+592 s), of which
  radiation +495 s: F47O's all-active radiation (1,488 s) is the lowest of the four runs (others 1,983-2,298 s), the
  trajectory effect already seen at t = 47. Without all-active radiation the pair differs by -4.6%. Retries 52 against 59
  (F47O also had 2 `negative_or_invalid_energy_after_radiation_update`). Run-minimum dt after t = 42.2: 8.6441e-4 against
  8.6422e-4 (ratio 1.00).
- The bigrun runs are slower than the d26g runs in the code path F1-F3 do not touch: global steps 1,101-1,132 s against
  1,032-1,037 s (global hydro 676-689 against 599-603 s). Same hardware; the node sets differ.
- Both bigrun runs lock `anchor_dt` at 1.72882e-3 / 1.72845e-3 (median applied minimum), F44 and F47 at 1.74737e-3.
- Verdict under plan section 6: the J8 confirmation passes the adoption rule (step gain, partial mesh, radiation and dt
  gates). J7 (three LATE pairs) was not run; the second whole pair confirms the partial-event gain but not the whole-run
  threshold. F1-F3 remain off by default in s47; switching the defaults is not done.

## Bottleneck plan, step 1: no-build diagnostics submitted (2026-11-19 19:15)

User: "Go ahead with the merged plan". Baseline from here: s47 with F1+F2+F3 on (live LATE env `PL` = R's env without
mesh trace). Twelve run dirs seeded from TDE_P1_ADAPT snap_full_75 (md5 b71dba20...). Prescan 19:12: seker 171/186
clean (`prescan_step1_seker.txt`), bigrun 53/56 clean (`prescan_step1_bigrun.txt`); flagged nodes excluded.

| Job | Arms file | Arms (all rich_s47, LATE 75 -> 49.2) | Decides |
|---|---|---|---|
| DDA 10525026 (seker) | `arms_da.txt` | A95, A83, A95R, A83R: anchor margin 0.95 vs 0.831 (F44's grid on this state), alternating | D-A, coarser grid |
| DDB 10525027 (seker) | `arms_db.txt` | B0, BW (`RICH_MPI_WAIT_PROFILE=1`), B0R; BEP = EA (EQENV) + `RICH_MG_DISTRIBUTED_ACTIVE_PROFILE=1` | D-B, busy/MPI split, solver split |
| DDO 10525028 (seker) | `arms_do.txt` | O0; O1, O4 (`ACTIVE_HILBERT_SEGMENT_WORK` 1, 4); O48 (work 4, `SEGMENTS=8`) | D-O, ownership screen |
| D1LAT 10525029 (bigrun) | `submit_d1.sh` | `d1_mpi_latency` (Intel + OpenMPI 4.1.6, production launch line), two repeats | D1, latency per reduction, bit identity |

A95, B0, B0R and O0 are the same configuration on three node sets.

## D0 (offline) and D1 (MPI latency) results (2026-11-19 19:40)

**D0, FMM splitters.** Summed `straggler_excess` on solves with `target_prune_ranks=256` and
`downward_target_pruned_leaves_sum > 0`: F44 381.7 s (4,230 solves; reproduces the plan's number), F47 378.3 s (4,279
solves, mean 0.0884 s). Below the 400 s release gate: target-weighted splitters stay held. Forward redistribution is
21.3% of those solves' `total_max` on F47 (280.4 of 1,314.8 s).

**D0, threshold full builds** (`INDIVIDUAL_MESH_BUILD mesh=event`, `seconds_max` by reason): F47 `closure_threshold`
344 builds 494.3 s + `expanded_closure_threshold` 1 build 2.3 s = 496.6 s, 5.1% of F47's partial-event step seconds
(9,676.9 s); F44 295 + 43 builds, 569.5 s. The cost-model item (O4c, gate 5%) is released, narrowly. Successful partial
builds: F44 3,980 / 3,571.4 s, F47 4,024 / 2,173.8 s.

**D0, AMR cadence price** (`amr_cadence_replay.py`, fixed trajectory, F47): the gate's replay at the logged interval
gives 280 full + 3 active-only passes (logged 283 + 1). At 1.5x the interval 281 passes: passes wait for all-active
events (297 in the run; `since_last` at passes 0.026-0.048 against an interval of 0.0199), so a cadence change bites
only from 2x. At 2x: 144 passes, 139 fewer, about 800 s at 5.78 s per pass (4.9% of F47) before any feedback; an earlier
cadence change raised the cell count by 8% through catch-up bursts, so this is an upper bound. User decision (U1).

**D1, MPI** (`d1_mpi_latency.cpp`, D1LAT 10525029, d25g[89-91,93-105], 256 ranks, two repeats):
- `MPI_Allreduce` of 1, 2, 3 or 6 doubles: 15.4-17.1 us mean, 14.7-14.9 us median (one repeat had a 71.6 us mean for
  2 doubles from jitter; median unchanged). Six separate 1-double reductions: 91-113 us; fused: 15.4-15.8 us.
- `MPI_Iallreduce` + wait 22-25 us; two overlapped 21-22 us; barrier 18 us; `MPI_Alltoall` of one int 44-48 us.
- Sparse 12-peer exchange: 1 KiB median 17 us, mean 66-364 us, p99 0.3-0.6 ms; 64 KiB median 0.71 ms.
- Bit identity (2,000 trials of random mixed-magnitude values): `MPI_Iallreduce` = `MPI_Allreduce`, repeat = repeat,
  and element k of a fused 2-, 3- or 7-element SUM = the separate 1-element SUM: 0 mismatches in every test. B5 is in the
  bitwise class on this library and layout.
- Consequence for B5: 17 blocking reductions per iteration have a latency floor of about 0.26 ms; the measured
  3.87 ms/iteration of reduction time is mostly arrival skew. Cutting 8-10 rounds saves about 0.15 ms/iteration, about
  20 s on F44's ~135,000 dense iterations (astra's 6-24 s, not 140-365 s), unless the skew itself shrinks. The D2 shadow
  decides; the plan's kill rule (under 3% of all-active driver time, ~67 s) will likely apply.

## s49 wave 1 built; frozen identity job (2026-11-19 19:50)

Six agents coded disjoint streams (reports `impl_{scha,schb,hyd,rad,drv,vorfmm}_s49.md`; common rules
`s49_common_brief.md`); `vorfmm_fma3d_trace_s49.patch` applied by hand (FMM trace printer). Binary `rich_s49_20261119`
(build 1 min 26 s, `build_s49.log`; patch `s49.patch`; provenance next to the binary). Every switch defaults to 0.
Known gaps: `RICH_INDIVIDUAL_REANCHOR=2` aborts (no side-effect-free limit probe: `SynchronizedTimeStepLimits` runs an
FMM solve and writes the guard-floor cache); mesh coverage-vote and routing timers are missing (MeshDecomposer3D);
`flux_slopes` is not split (LinearGauss3D); the scheduler-count mode 1 breaks the unit test at test.cpp:1927, which edits
states directly.

S49Z 10525031 (seker, `arms_s49_z.txt`, EQENV = EA's env, LATE): Z0 all switches 0 (must equal EA's hash stream);
Z1 all fixes at 1 (`s49_fixes_env.txt`; must equal EA if every fix is bitwise, which D1 supports for B5); ZT timers +
capture of 3 dense and 3 sparse systems (`/data/users/elads/capture_s49_ZT`); ZV every verify/shadow mode
(`s49_verify_env.txt`), last because it is the slowest.
Queued behind the 1,024-CPU QOS cap (2026-11-19 19:55): S49L 10525033 (seker, `arms_s49_l.txt`: L0, L1, L0R, L1R = live
LATE env `PL`, s49, fixes off/on alternating, timers off; the bitwise bundle's wall gain), S49M 10525034 (bigrun,
`arms_s49_m.txt`: M48 s48 vs M49 s49 all off, EQENV MIDF snap70 -> 42.2; mid-window identity), octree benchmark
10525032 (bigrun, one node, `run_octtree_bench.sh`).

## Step-1 results: D-A, D-B, D-O, OctTree benchmark (2026-11-19 20:40)

All 12 arms rc=0 (DDA 1:05:40, DDB 1:12:31, DDO 1:07:38). Individual-phase step seconds (`compare_final.py`), LATE
75 -> 49.2, s47 F1+F2+F3, live:

| Arm | config | individual events / s | partial events / s | all-active / s | retries |
|---|---|---|---|---|---|
| A95 | margin 0.95 (grid 0.0019975) | 128 / 465.4 | 116 / 257.9 | 12 / 207.6 | 5 |
| A83 | margin 0.831 (F44's grid) | 146 / 470.4 | 133 / 272.2 | 13 / 198.2 | 2 |
| A95R | margin 0.95 | 128 / 458.3 | 116 / 256.9 | 12 / 201.4 | 5 |
| A83R | margin 0.831 | 146 / 467.2 | 133 / 264.1 | 13 / 203.1 | 2 |
| O0 | control | 128 / 497.6 | 116 / 269.9 | 12 / 227.7 | 5 |
| O1 | segment work 1 | 128 / 454.2 | 116 / 238.4 | 12 / 215.8 | 5 |
| O4 | segment work 4 | 128 / 462.2 | 116 / 232.7 | 12 / 229.5 | 5 |
| O48 | work 4, 8 segments | 144 / 469.7 | 132 / 220.4 | 12 / 249.3 | 4 |
| B0 | control | 128 / 520.7 | 116 / 286.7 | 12 / 233.9 | 5 |
| BW | + wait profile | 128 / 507.7 | 116 / 282.4 | 12 / 225.3 | 3 |
| B0R | control | 128 / 498.7 | 116 / 279.4 | 12 / 219.3 | 4 |

**D-A (coarser grid): A1 not released.** The coarser grid has 12.3% fewer individual events (128 against 146, as the
plan predicted), but each event costs more: partial events 2.22 against 2.02 s, all-active 17.0 against 15.4 s
(larger intervals activate more cells per event and need more solver iterations). Net individual phase -6.9 s
(-1.5%; means 461.9 against 468.8 s); same-node repeat spreads 7.1 s (A95) and 3.2 s (A83), so the gain is under twice
the spread. A1, its limit probe and the `RICH_INDIVIDUAL_REANCHOR` shadow are dropped; the stale-grid lever is small.

**Spread.** The same configuration (A95, A95R, O0, B0, B0R) gives 458-521 s across three node sets, and the first arm of
each job is the slower of its pair on the same nodes (A95 465.4 against A95R 458.3; B0 520.7 against B0R 498.7, 4.4%).
Comparisons must be same-node and alternated.

**D-O (ownership): O1 is a candidate, repeat queued.** O1 -43.4 s (-8.7%) against O0 on the same nodes, mostly in
partial events (-31.5 s) and all-active (-11.9 s); O4 -35.4 s; O48 changes the trajectory (144 events). Single samples,
and O0 ran first (the slow position), so the gain is overstated by up to the first-arm effect. Repeat DDO2 10525047:
P1, P0, P0R, P1R (candidate first, so the first-arm effect works against it).

**D-B (busy profile, BW, `busy_profile.py`).** Per individual phase, summed over events (phase rows; `step` is the parent):

| class | phase | wall | busy max | busy mean | busy mean / wall | (max - mean) / wall |
|---|---|---|---|---|---|---|
| partial (116) | step | 282.4 | 189.6 | 93.2 | 0.33 | 0.34 |
| partial | hydro | 179.7 | 122.5 | 53.8 | 0.30 | 0.38 |
| partial | radiation | 34.3 | 23.3 | 7.4 | 0.21 | 0.47 |
| partial | AMR | 16.0 | 13.0 | 3.1 | 0.19 | 0.62 |
| partial | active-Hilbert balance | 15.8 | 11.0 | 8.8 | 0.56 | 0.14 |
| all-active (12) | step | 225.3 | 162.9 | 149.1 | 0.66 | 0.06 |
| all-active | radiation | 93.0 | 70.0 | 66.1 | 0.71 | 0.04 |
| all-active | hydro | 65.4 | 49.8 | 46.2 | 0.71 | 0.06 |
| all-active | AMR | 50.1 | 37.5 | 29.6 | 0.59 | 0.16 |

Partial events: the mean rank is busy a third of the wall and the busiest rank two thirds; up to a third of partial
wall is busy imbalance between ranks (an upper bound, maxima from different ranks per phase), the rest waiting while the
busiest rank also waits. All-active events are balanced (6%) but a third of their wall is MPI time on every rank.

**D-B (solver profile, BEP, frozen EA + `RICH_MG_DISTRIBUTED_ACTIVE_PROFILE=1`, `MG_BICGSTAB_TIMING`):**

| solves | n | iterations (mean) | ms/iteration: matvec / exchange / reductions / preconditioner / total | total s |
|---|---|---|---|---|
| global | 68 | 84.7 | 8.98 / 1.86 / 4.60 / 0.65 / 16.63 | 95.8 |
| distributed dense (all-active) | 12 | 256.3 | 9.83 / 1.35 / 4.51 / 0.70 / 17.18 | 52.9 |
| distributed sparse (partial) | 122 | 24.4 | 0.29 / 1.12 / 2.52 / 0.06 / 2.76 | 8.2 |

Dense solves need 3.0 times the iterations of global solves at the same cost per iteration: the iteration count, not
the reductions, is the lever (P1). Reductions are 26% of a dense iteration, about 17 times D1's latency floor. Sparse
solves spend 91% of an iteration in reductions (2.52 ms against 0.29 ms of matvec), which arrival skew from the matvec
cannot explain; the D2 timers and the B5 shadow will tell whether local work sits inside the reduction timer. Partial
radiation wall (34.3 s) is mostly outside the solver (8.2 s).

**OctTree benchmark** (10525032, d25g107, 3.19 M snap75 generators in 64 rank groups; `octtree_bench_10525032.out`):
early exit identical to the full walk in every node field (owned, wake, merged trees). Speed-up: owned 1.20, wake 1.23
(per-rank trees, the production case), merged single tree 1.50. Below the plan's 1.3 kill threshold for the per-rank
trees; the pool is ~1 s per LATE window. Kept only inside the bitwise bundle.

## s49 frozen identity: pass (S49Z, Z0 and Z1, 2026-11-19 20:50)

`hash_compare.py EA=exp_ARM_EA_10524103.txt ...`: Z0 (all switches 0) and Z1 (every fix at 1: B1, B2, B4 items, B5,
B6, B7, B8, closure scan, scheduler counts, wake summary vector) both equal EA in 128/128 `INDIVIDUAL_STATE_HASH` lines,
the end point, and 117/117 per-attempt order-independent ghost-set digests. Every wave-1 fix is bitwise on frozen
LATE, B5 included (consistent with D1).

Timing (same nodes, single samples; frozen repeat spread EA/EB 0.7 s): individual phase Z1 462.7 s against Z0 470.8 s
(-8.1 s, -1.7%); partial events -5.6 s (hydro -4, wake -6, mesh -4, but partial AMR +6 s: 13 -> 19 s, probably the
closure scan costing more than the clean closure it skips; ZT's `RICH_D2_*` lines will tell), all-active -2.5 s.
ZT (timers + capture) and ZV (verify/shadow modes) still running.

## ZT (frozen LATE, `RICH_D2_TIMERS=1` + capture): identity pass and first D2 split (2026-11-19 20:55)

ZT equals EA (128/128 hashes, 117/117 digests): timers and capture leave results unchanged. Capture: 3 dense + 3 sparse
systems, 16 GB in `/data/users/elads/capture_s49_ZT`. Sums of rank maxima over the window (frozen EQENV, so
`WAKE_ROUTING_REUSE=1`, unlike production):
- Partial events (116): closure 17.7 s (exchange 16.0), wake 36.5 s (reuse check 15.0 + reuse reduce 13.2: an EQENV
  artefact, production rebuilds), hydro flux+slopes 18.9, extensive update 15.0, point motion 6.8, cell update 4.3,
  snapshot 0.4 s (B1's pool here is small). Radiation 32.4 s: setup 12.3, post 6.1, solver 3.3 (reductions 3.2).
- All-active events (12): radiation 82.4 s (solver 51.8: matvec 30.2, reductions 13.0; setup 10.4; acceptance 8.5;
  capture 9.3, ZT only); AMR callback 43.2, closure 7.9; hydro extensive 12.2, flux+slopes 12.1.
- Full AMR passes (15): 71.3 s, of which remove selection 29.4, rebuild 25.4, post 7.7, cache refresh 6.0, slopes 5.2.
  Removal selection, not volumes (B6), is the largest AMR stage.

## ZV (frozen LATE, every verify and shadow mode): pass (2026-11-19 21:00)

ZV rc=0 and equals EA (128/128 hashes, 117/117 digests); no verify mode aborted (B1, B2, B4 items, B6, B7, B8, scheduler
counts, wake summary vector, passive-skip, minimal remap all compared bit for bit on every event of the window).
- **Closure scan (B3 option a): rejected.** 120 event scans, 4 clean, 116 dirty; every dirty scan was followed by a bin
  change (`shadow_dirty_unchanged=0`) and no clean scan by one (`shadow_clean_changed=0`). The scan is exact and 5 times
  cheaper than the closure (2.3 against 11.9 s), but the closure changes bins in 97% of partial events, so mode 1 can
  skip almost nothing and adds the scan; this explains part of Z1's +6 s partial AMR. Closure split (ZT): 430
  iterations in 120 events, 188 (44%) with no outgoing request on any rank; exchange 16.9 s and local 14.4 s summed
  maxima, 39 ms of exchange per iteration against D1's 45 us all-to-all, so the exchange time is waiting on the slowest
  rank's local work. Option (b) should target the local work (direct indexing instead of hash probes, touched lists)
  more than the empty exchange. Pool: ~0.15 s per partial event, ~650 s on F47's 4,369 partial events (4%).
- **B5 two-stage shadow: bitwise, small.** 122 sparse and 12 dense solves; identical iterations, decisions and solution
  values (`max_relative_difference=0`) in all. Reductions per dense iteration 255 calls -> 199 calls in 112 rounds.
  Sparse solves 3.46 -> 2.31 s (-33%), dense 49.99 -> 48.23 s (-3.5%; reductions 11.38 -> 9.18 s). Dense saving 2.5% of
  all-active driver time, under the plan's 3% kill line; whole-run estimate about 45 s dense + 45 s sparse (0.5% of
  F47). Kept in the bitwise bundle because it is exact and already verified.

## s49 live bundle, ownership repeat, MIDF identity (2026-11-19 21:45)

- **S49M (MIDF identity): pass.** M49 (s49, all switches 0) equals M48 (s48) in 135/135 hashes, the end point and
  126/126 ghost-set digests, EQENV snap70 -> 42.2 (bigrun, 1:02:00).
- **S49L (live LATE, same nodes, alternating), individual phase:** L0 468.9, L0R 472.5 (mean 470.7, spread 3.6); L1 455.8,
  L1R 460.6 (mean 458.2, spread 4.8). Fixes -12.5 s (-2.7%), above twice the larger spread (9.6 s): **the bitwise bundle
  passes its adoption gate on LATE.** Partial events 263.8 -> 250.1 s (-5.2%); all-active 206.9 -> 208.2 s (+0.6%).
  L1 still carried the closure scan (mode 1), which costs more than it saves; it leaves the bundle.
- **DDO2 (ownership repeat, candidate first):** P1 456.1, P1R 451.4 (mean 453.8, spread 4.7); P0 482.9, P0R 488.1 (mean
  485.5, spread 5.2). `RICH_INDIVIDUAL_ACTIVE_HILBERT_SEGMENT_WORK=1`: -31.7 s (-6.5%), above twice the spread (10.4 s),
  confirming DDO (-8.7%). Partial events 271.5 -> 236.3 s (-13%), all-active 214.1 -> 217.5 s (+1.6%). Decomposition-
  changing (retries 5 against 3 per arm: different trajectory). Per plan §3.4 it becomes a ledger-selected choice.

## Step 3 checks, whole run F49, wave 2 started (2026-11-19 22:00)

- **Unit suite** (UNIT49 10525388, `run_unit49.sh`, `unit_rich_s49_20261119`): 4-rank suite PASS with defaults, with the
  s47 stack (F1+F2+F3), with the s49 fixes (`s49_fixes_unit_env.txt`: closure scan and scheduler counts left out; the
  test at test.cpp:1927 edits scheduler states directly, which counts=1 does not support) and with every s49 verify
  mode; OVERDUE_NOMINAL and REMOTE_ACTIVE_FACE PASS in all. The 1-rank suite fails in the pre-existing 2+-rank-only case
  (as since s42). THUNDER regressions not run yet.
- **F49 10525389** (whole run snap70 -> 50, `submit_l50t.sh`, core, `d26g[121,123-137]` = F44/F47's nodes, scanned
  clean 21:55, 10 h limit): s49 with F47's LONG_ENV + the s49 fixes (closure scan off) +
  `RICH_INDIVIDUAL_ACTIVE_HILBERT_SEGMENT_WORK=1` (`f49_long_env.txt`). Compare with F47 by `compare_final.py`.
  Measures the combined candidate; the LATE pairs separate the two parts (bundle -2.7%, beta=1 -6.5%).
- **Wave 2 (s50) coding**, same agents per file set, every switch off by default, reports `impl_*_s50.md`:
  SCH-A ledger-selected segment work weight (`..._SEGMENT_WORK_AUTO`) + applyAMRChangeSet timer; SCH-B exact cheap
  closure (`RICH_INDIVIDUAL_CLOSURE_FAST`, pool ~650 s/run); DRV AMR removal selection (`RICH_AMR_REMOVE_SELECT_FAST`,
  ~560 s/run); RAD partial-event radiation setup/post (`RICH_RADIATION_PARTIAL_SETUP_FAST`, ~700 s/run); HYD hydro
  passes over targets (B10) and the all-active identity path (B9); a new agent writes the P1 preconditioner replay
  tool (`p1_replay.cpp`) for the captured systems.

## s50 built; validation jobs (2026-11-19 22:30)

Wave-2 reports `impl_{scha,schb,drv,rad,hyd}_s50.md`. Findings while coding (from ZT):
- Partial-event closure time is proportional to the rank's partial-mesh target count (~2.2 us per target per iteration);
  the slowest rank holds 7.4x the mean targets (rank 147 in 81 of 120 events). Radiation setup and post in partial
  events also track the busiest rank's targets (setup ~27 ms + 1.8 us/target + 11 us/active; post ~15 ms + 2.1
  us/target), as do RoundCells `apply_fix` (correlation 1.00) and `cell_update` (0.99). Target imbalance between ranks
  is the common driver of partial-event cost; this is why weighting ownership by update rate (beta = 1) helps.
- AMR removal selection is uniform across ranks (max/mean 1.01-1.02): RemoveBig flags ~31k cells per rank, ~18 survive;
  the two-hop target map is built for every proposal. Rebuild has no exact saving inside AMR3D.
- Radiation partial setup/post: exact owned-scaled savings only ~60-120 s per run of the ~700 s pool; the rest scales
  with targets.
Binary `rich_s50_20261119` (`build_s50.log`, `s50.patch`, provenance). Fix envs `s50_fixes_env.txt` (wave 2 at 1),
`s50_verify_env.txt` (wave 2 at 2 + timers).
- S50X 10525584 (seker, frozen LATE, `arms_s50_x.txt`): X0 all 0; X1 s49 + s50 fixes at 1; XV s49 fixes + s50 verify;
  XT X1 + timers. X0, X1, XV must equal EA.
- S50M 10525586 (bigrun, frozen MIDF, `arms_s50_m.txt`): MF all fixes at 1, MV verify; must equal M48.
- S50K 10525585 (seker, live LATE, beta = 1 in all, `arms_s50_k.txt`): K1, K0, K0R, K1R = s49 fixes with / without
  the s50 fixes (candidate first).
- **P1 replay tool** (`p1_replay.cpp`, `p1_replay.md`, `run_p1_replay.sh`): mirrors the production distributed BiCGSTAB
  (scalar Jacobi, 17 blocking reductions, same stopping rule) and adds rank-local GS, SGS and ILU(0) with off-rank columns
  dropped; 3 timed repeats + 4 dot-order-perturbed solves per variant. Captured production counts: sparse 14, 15, 43;
  dense 135, 210, 169. Serial reference (agent, counts only): dense_0 Jacobi stops at 84-117 iterations depending only on
  the summation order (production 135), so decisions must use the median and band; SGS 63 (below the band), GS 89 (inside
  it); both roughly halve the sparse counts. The stopping decision on these systems comes from the step-size and per-row
  residual checks, not the residual-norm tolerance. Adopting a variant needs the CSR dispatch of the global solver in the
  distributed path (today GS/ILU requests silently fall back to block Jacobi). Job 10525591 queued (seker).

## s50 validation results; F49 failure; P1 replay (2026-11-19 23:40)

- **S50X / S50M: pass.** X0 (all 0), X1 (s49 + s50 fixes at 1), XV (s50 verify modes), XT (timers) equal EA in 128/128
  hashes and 117/117 digests; MF (all fixes at 1) and MV (verify) equal M48 in 135/135 hashes and 126/126 digests. All
  s49 and s50 fixes are bitwise on frozen LATE and MIDF; every verify mode passed.
- **S50K (live LATE, beta = 1 in all arms):** K1/K1R (s49 + s50 fixes incl. `SEGMENT_WORK_AUTO=1`) 426.2/423.7 s against
  K0/K0R (s49 fixes) 429.8/436.2 s: -8.0 s (-1.8%), under twice the spread (12.8 s). Split: AMR -7 s in partial events
  (closure fast) and -14 s in all-active events (removal selection fast); hydro in partial events +11 s. The +11 s is the
  automatic weight choice: it explored beta = 0 for events 41-73 and switched back to beta = 0 at event 123 on a 0.5%
  cost difference (2.817 against 2.833), i.e. its 32-event samples are noisier than the beta difference it chooses on.
  Needs a hysteresis margin; clean timing without AUTO queued (`arms_s50_k2.txt`: K2, K0B, K0BR, K2R).
- **F49 10525389 FAILED** at 1:09:34, t = 43.849, cycle 20828: rank 103 trapped FE_INVALID (the TDE enables FE_INVALID
  traps, test.cpp:1831) in `Diffusion::PostCG` from `RadiationDriver::stepIndividual`, in the first partial event after
  an individual-mode box growth (RICH_UPDATE_BOX at cycle 20828, 11,995 cells added, domain change). F47 passed the same
  box growth (t = 43.845). No validation window contains an individual-mode box growth (MIDF's growth at t = 41.99 is in
  global mode), so the bitwise checks did not cover this path. No F49 snapshot after snap70; F47's snap71 is at t = 44.27.
  Bisection from snap70 to t = 43.95 (s49, four single-arm jobs): BXC 10525757 (F49's config), BXV 10525758 (every s49
  verify mode + beta = 1; a verify abort names the culprit), BXA 10525759 (fixes off + beta = 1), BXB 10525761 (fixes on,
  beta = 0).
- **P1 replay** (10525591, 4 min): the replay reproduces production iteration counts exactly on all six systems
  (sparse 14, 15, 43; dense 135, 210, 169). Dense systems, median over dot-order perturbations, net saving against
  Jacobi: GS -9%, +4%, -32%; SGS -13%, -21%, -38%; ILU(0) +4%, -17%, -18% (overhead per iteration c = 0.22-1.15 eats
  the iteration cut). Sparse: GS +25% on the 43-iteration system, small pool. **P1 not released** for the dense solves.
  Side finding: Jacobi iteration counts on the dense systems change with the summation order alone: 111-135, 124-210,
  169-343. The stopping decision comes from the step-size and per-row residual checks; the production counts sit at
  the high end of these bands. The stopping rule is a possible lever (behaviour-changing, user decision).

## F49 crash diagnosed and fixed (s51); bisection results (2026-11-20 00:50)

- **Bisection: no arm crashed.** BXC (F49's config), BXV (s49 verify modes), BXA (fixes off, beta = 1) and BXB (fixes
  on, beta = 0) all passed the individual-mode box growth at t = 43.846-43.850 (11,995 cells added, seeded by the
  cycle, so each run adds different points) and its first partial event (bin 30 only, ~16.8k active, bin skew ~82, the
  same pattern as F49's), and reached t = 43.95 with rc 0. BXV found no verify mismatch on this path.
- **Cause.** The trapping instruction (PostCG+0x1b43, `vdivsd`) is not line 1764 as addr2line says, but the
  diagnostic `std::abs(closure) / closure_scale` of the coefficient closure (Diffusion.cpp, after the face loop). The
  compiler (`-fp-model precise`, which still allows FP speculation) evaluates the quotient before its
  `closure_scale > 0` guard; a momentum-exchange row with closure_scale exactly 0 (no velocity coupling on any interior
  face) gives 0/0 and the TDE traps FE_INVALID. The code dates from RICH_RADIATION_MOMENTUM_POSITIVITY (s39), not from
  s49; F49's random growth points made a zero-scale row once. Which row: not recoverable (live run, no snapshot); the
  likely candidates are new cells (reference state, v = 0) whose row has no velocity coupling.
- **Fix, `rich_s51_20261120`** (s50 + `s51.patch`, sha b28f973a…): denominator `max(closure_scale, DBL_MIN)` (the
  ratio is printed only; disassembly now branches before the division). New counter `zero_scale_rows` on the
  `RICH_RADIATION_MOMENTUM_POSITIVITY stage=exchange` line and `RICH_RADIATION_MOMENTUM_ZERO_SCALE` (rows; one example:
  cell ID, |v|, Er, flux limiter, dt_cell, interior faces) when any row has zero scale. No switch; no state change.
- Wider hazard: any FP operation guarded only by a branch can be speculated under `-fp-model precise` and trap in the
  TDE. Not audited; `-ffp-exception-behavior=maytrap` would remove the class at some cost (not measured).
- Jobs: **F51 10525917** (whole run snap70 -> 50, core, F47's nodes d26g[121,123-137], s51, `f51_long_env.txt` = F49's
  env + s50 fixes without SEGMENT_WORK_AUTO); **GV51 10525918** (bigrun, snap70 -> 44.95, s49 fixes + s50 verify modes +
  timers, covers the growths at 43.85 and ~44.86); **Y51 10525919** (seker, frozen LATE, X1's config on s51, must equal
  EA). Prescans `prescan_s51_{bigrun,seker}.txt` (F47's nodes clean).

## Step 5 jobs, busy profile, ownership design (2026-11-20 01:00)

- **P51 10525926** (seker, queued): three alternating LATE pairs C1 B1 B2 C2 C3 B3 on one node set (C = s51, F51's env:
  s49 + s50 fixes without AUTO, beta = 1; B = s51 with F47's env only) and the forced-rejection arm FR (Y51's frozen
  config + `RICH_TEST_FORCED_RADIATION_REJECTION=1`, must equal EA). `arms_s51_p.txt`.
- **BW51 10525927** (seker, queued): busy profiles (`RICH_MPI_WAIT_PROFILE=1`) of the candidate (BW1), the baseline
  (BW0) and the candidate at beta = 4 with 8 segments (BW48), for the plan's ownership release screen (busy skew in mesh
  and hydro >= 0.35 s/event after the fixes). `arms_s51_bw.txt`.
- **Target imbalance under beta = 1** (from `INDIVIDUAL_MESH_BUILD target_final_max / target_final_sum`, partial builds,
  live LATE): summed max / summed mean 6.65 (P0, beta 0), 5.08 (P1, beta 1), 5.86 (K1, beta 1, s50 fixes). Active-cell
  max/mean, median over 5-bin partial events (~58k active): 11.6 (beta 0), 8.2-8.9 (beta 1), 6.3 (beta 4), 4.4
  (beta 4, 8 segments); finest-only events 35-52. Beta = 1 removes only a quarter of the target imbalance.
- **Ownership design loop** (codex-converge, astra high author, Fable high reviewer, 3 rounds): task
  `converge_task_target_ownership.md` (balance per-event targets while keeping owned counts for all-active events).
- MIDF-region beta datum from the bisection runs (different node sets, so only indicative): BXB (beta 0, socket)
  partial 2058.8 s vs BXC (beta 1, bigrun) 2224.7 s, with the beta-independent global part 1039.3 vs 1107.0 s; after
  scaling by the global ratio beta 0 is ~1.5% faster on partial events there, inside noise.
- **THUNDER subset** (driver `thunder_s51.log`, socket, intel, 16 compile jobs): amr_random_individual,
  individual_box_growth, segmented_hilbert_ownership, suppressed_exchange_ghosts, fmm_gravity_mpi. Queued behind the
  QOS cap; its builds compile the worktree when they start, which may overlap wave-3 edits (below). A build that
  starts after the HYD2 agent's first edit tests a mixed source and does not count; the subset is rerun on s52.
- **Wave 3, HYD2 agent** (B10 remainder, `impl_hyd2_s52.md`): `RICH_INDIVIDUAL_FLUX_PASSES` (face-state
  reinitialization and second `fluxes.assign` in LinearGauss3D / ConditionActionFlux1), `..._GHOST_SLOPE_REQUEST`
  (slopes only for ghosts a peer reads), `..._CELL_UPDATE_SPARSE` (one recovery sweep in DefaultCellUpdater). Bitwise
  class, 0/1/2.
- **Y51 10525919: pass.** s51 with every s49 + s50 fix at 1 (X1's frozen config) equals EA in 128/128 hashes and
  117/117 ghost-set digests, as does X1. `zero_scale_rows=0` on all 202 exchange lines of the window.
- **THUNDER subset, first pass** (campaign `regression_results/20261120_005135`; builds 01:06, before any wave-3 edit):
  fmm_gravity_mpi, segmented_hilbert_ownership, suppressed_exchange_ghosts **PASS** (MPI). amr_random_individual and
  individual_box_growth **build failure in the serial phase** (so their MPI phase did not run): six errors in
  AMR3D.cpp, where the s50 verify function `VerifyRemoveSelection` (RICH_AMR_REMOVE_SELECT_FAST=2) read
  `RemotePoint::rank` / `indexOnRank`, which exist only with RICH_MPI. Fixed with `RemoteKey()` (MPI: (rank,
  indexOnRank) exactly as before; serial: (0, index)); both configurations syntax-check clean. The fix is in the
  source, not in s51 (the MPI binary is unaffected: the comparison is the same). Rerun of the two tests:
  `thunder_s51b.log`.

## S50K2 timing; s52 built; THUNDER rerun (2026-11-20 01:45)

- **S50K2 10525762 (live LATE, beta = 1 in all, same nodes, no AUTO): s50 fixes pass.** Individual-phase step seconds
  K2/K2R (s49 + s50 fixes) 411.9 / 408.1 against K0B/K0BR (s49 fixes) 436.1 / 434.2: -25.1 s (-5.8%), against twice the
  larger repeat spread 7.6 s. Partial events 208.1 / 211.2 vs 222.0 / 224.5 (-13.6 s); all-active 203.8 / 196.9 vs
  214.0 / 209.7 (-11.5 s). Retries 5 in every arm. SEGMENT_WORK_AUTO stays out (decision noise, see S50K).
- **`rich_s52_20261120`** (s51 + `s52.patch`, sha 23dfc1e1…): wave 3 (HYD2, `impl_hyd2_s52.md`):
  `RICH_INDIVIDUAL_FLUX_PASSES`, `RICH_INDIVIDUAL_GHOST_SLOPE_REQUEST`, `RICH_INDIVIDUAL_CELL_UPDATE_SPARSE` (0/1/2,
  default 0). The agent's request to drop `face_values.clear()` in hdsim_3d.cpp (:5321, :5455) is applied: the pass
  (`ConditionActionFlux1::CalculateIndividualPass`) clears it whenever FLUX_PASSES is off, and the base
  `FluxCalculator3D::CalculateIndividual` now clears it too, so modes 0 and 2 see what they saw before. Mode 1 of
  CELL_UPDATE_SPARSE differs only on a failure path (a passive target whose discarded recovery would throw no longer
  aborts the event; mode 2 keeps the abort). Includes the AMR3D serial fix.
- s52 jobs: **Z52 10525962** (seker, frozen LATE: Z0 all off, Z1 s49 + s50 + wave 3 at 1, ZV wave 3 at 2; all must
  equal EA), **M52 10525963** (bigrun, frozen MIDF: MF all at 1, MV wave 3 verify; must equal M48), **K52 10525964**
  (seker, live LATE: K3 / K2B / K2BR / K3R = with / without wave 3 on top of F51's env).
- **THUNDER rerun** (`regression_results/20261120_010921`, builds after every wave-3 edit, i.e. the s52 source with
  all switches 0): amr_random_individual serial **PASS**; individual_box_growth serial **FAIL** on one coverage
  condition only: `growths_after_request = 0` (`requests = 0`). All four growths happened at naturally synchronized
  states (109 of 129 events synchronized; `BoxGrowthDue` false at all 20 non-synchronized checks); mass drift 3.8e-15,
  energy drift 8.7e-15, growth checks ok, cell count exact. No earlier result file of this case exists in this
  worktree. Discriminating build: the same case built from the s48 source (HEAD + `s48.patch`, reconstructed in the
  scratchpad) to see whether s49-s52 changed the event cadence at default settings. MPI phase of both cases still to run.
- **Ownership design loop converged** (astra author, Fable APPROVE in round 2, no dissent; copy
  `target_ownership_design_astra_2026-11-20.md`). Measure-first: (1) gated observer of per-interval active and final
  target counts with a frozen-ID shadow census for lifetime; (2) release screen on the post-fix beta = 1 binary (BW51);
  (3) the simple candidate first: today's interleave with weight 1 + beta u_p/<u>, u_p the measured target demand per
  Hilbert interval including passive neighbours; (4) a fine r < 50 dealer (move hot subpieces of the beta = 1 map under
  an owned-count cap) only if the simple deal leaves a persistent bottleneck that pays for its ownership cycle.
  Pricing: with the fast closure (0.47 us/target/iteration) the priced phases give only 3.4-3.6 s per LATE window for
  peaks at twice the mean; the optimistic scaling from the beta 0 -> 1 repeat gives 33-69 s; two migrations cost
  4.3-7.4 s. One switch, `RICH_INDIVIDUAL_ACTIVE_HILBERT_TARGET_PLAN` 0/1/2/3. Not started: waits for BW51.
- **individual_box_growth serial failure is pre-existing.** Built from the reconstructed s48 source (HEAD + s48.patch)
  and run beside the s52 build (login node, serial, same case directory copy): identical metrics in every non-timing
  field (4 growths, 109 of 129 events synchronized, `requests = 0`, `growths_after_request = 0`, same masses and
  energies to all printed digits). The s49-s52 defaults leave this case bit-identical; the request-path coverage
  condition already failed at s48 (when it started failing is not known; no earlier result file). MPI phase of
  amr_random_individual and individual_box_growth queued (`thunder_s52_mpi.log`).

## BW51 busy profiles: ownership release screen passes (2026-11-20 02:30)

BW51 10525927 (seker, `RICH_MPI_WAIT_PROFILE=1`, s51, LATE live; order BW1, BW0, BW48; single profiled samples, so
seconds include profiling overhead and BW1 carries the first-arm penalty). `busy_profile.py`, step rows, seconds over
116 partial / 12 all-active events:

| Arm | partial wall | busy max / mean | (max-mean)/wall | partial hydro (max-mean)/event | all-active wall | sum |
|---|---:|---:|---:|---:|---:|---:|
| BW1 candidate (s49+s50 fixes, beta 1, S 4) | 211.1 | 148.9 / 80.9 | 0.32 | 0.46 s | 200.3 | 411.4 |
| BW0 baseline (F47 env) | 267.2 | 193.4 / 96.6 | 0.36 | 0.61 s | 213.3 | 480.5 |
| BW48 candidate at beta 4, S 8 | 172.9 | 126.1 / 75.6 | 0.29 | 0.35 s | 226.0 | 398.9 |

- **Screen (plan 3.4):** residual partial mesh+hydro busy skew 0.46 s/event >= 0.35 and imbalance scale 0.32 >= 0.20 on
  the post-fix candidate. The rank correlation of movable work with busy time needs per-rank data (not in this log;
  earlier phase fits gave 0.99-1.00 for target-proportional phases).
- BW48 repeats the trade-off: partial -38.2 s, all-active +25.7 s (radiation +15.3 s, ownership migrations at
  all-active events +9.4 s), net -12.5 s in this single sample (O48 earlier: partial -18.0, all-active +33.5). More,
  smaller segments help partial events and cost all-active radiation; a design that spreads only the hot pieces and
  keeps the beta = 1 map elsewhere (astra's fine dealer) targets exactly this.
- **Ownership stage 1 started** (agent, `impl_scha_s53.md`): `RICH_INDIVIDUAL_ACTIVE_HILBERT_TARGET_PLAN` 0/1/2.
  1 = observe per-cell final-target participation and print `RICH_TARGET_PLAN_SHADOW` (control vs target-weighted
  candidate: predicted per-rank target and owned max/mean) at the ledger's own builds; 2 = install the
  target-weighted candidate (weight 1 + beta u_i/<u>) at those builds. Fine dealer and shadow census deferred.
  Files: Simulation.*, hdsim_3d.*, HydroStep.*, IndividualTimeStep.*. The queued THUNDER MPI builds may overlap
  these edits; a build that starts after the agent's first edit does not count.

## GV51 passes; s53 build (2026-11-20 02:50)

- **GV51 10525918: pass** (bigrun, s51, snap70 -> 44.95, s49 fixes at 1 + every s50 verify mode + timers + beta 1,
  rc 0, 1:57). Box growths at t = 41.99, 43.84 and 44.87 (the last two in individual mode, the path F49 failed on);
  every verify counter zero: 3,601 `mismatches=` lines, 1,671 `verify_mismatches=`, and 116 AMR removal-selection checks
  in each stage (anchors, proposed, two-hop, retained, targets). `zero_scale_rows=0` on all 1,876 exchange lines; no
  zero-scale row on this trajectory. Individual phase 1,671 events, 18 momentum-positivity retries.
- Stage-1 ownership agent done (`impl_scha_s53.md`): switch agreed in `AgreedSchSwitches()`; values 1/2 require
  interleaved segmented ownership (2 also AUTO=0); serial build rejects nonzero values. Observation records final
  targets through `IndividualStepContext::event_target_record` (hdsim_3d.cpp), counts per owned cell, reset at every
  ownership epoch, carried through AMR by stable ID, no communication per event. Per plan build (modes 1/2): one
  Allreduce of the counted sum, the candidate's `rebalanceInterleaved` + partition measurement (2 Allreduces), one
  Allreduce of 2 x ranks predicted loads, one Gather of planning seconds. Mode 2 falls back to the control map when the
  candidate breaks the owned-cell cap (kept). Mode 1 equals mode 0 only under frozen decisions (counting adds wall).
- THUNDER MPI phase builds started 02:47:03, after the stage-1 agent's last edit (02:44:06): they test the s53 source
  with every switch at 0.
- **`rich_s53_20261120`** (s52 + `s53.patch`, sha 658d55c1…; changed files hdsim_3d.cpp, IndividualTimeStep.hpp,
  Simulation.cpp/.hpp). Jobs: **Z53 10525969** (seker, frozen LATE, X1's config: T0 with TARGET_PLAN=0, T1 with
  TARGET_PLAN=1; both must equal EA, T1 prints the shadow predictions) and **T53 10525970** (seker, live LATE on F51's
  env without wave 3: T2 / T0 / T0R / T2R = target-weighted candidate installed (2) vs control (0), then TS = shadow
  mode for predictions). `arms_s53_{z,t}.txt`.
- **THUNDER MPI phase** (`regression_results/20261120_015045`, s53 source at defaults): amr_random_individual (64
  ranks) **PASS**; individual_box_growth (16 ranks) **FAIL on the same single condition** as serial:
  `growths_after_request = 0` (`requests = 0`, 289 of 332 events synchronized, `BoxGrowthDue` false at all 43
  non-synchronized checks). Every other condition passes (exact cell count 200,000 + 66,820, mass drift 3.1e-15,
  energy drift 1.6e-15, growth checks, next-event cache). With the serial case bit-identical to s48, this is a
  pre-existing coverage problem of the test (the event cadence synchronizes so often that growth never needs a
  request), not a regression of s49-s53. Regression tally for the plan's subset: amr_random_individual (serial, MPI),
  fmm_gravity_mpi, segmented_hilbert_ownership, suppressed_exchange_ghosts pass; individual_box_growth fails its
  request-coverage condition in both modes, as it did at s48.

## P51: step-5 LATE pairs pass; forced rejection partial (2026-11-20 03:05)

P51 10525926 (seker, same 16 nodes, s51; C = F51's env: s49 + s50 fixes without AUTO, beta 1; B = F47's env).
Individual-phase step seconds (`compare_final.py`):

| Pair | C | B | C - B |
|---|---:|---:|---:|
| C1 / B1 | 419.2 | 501.0 | -81.8 |
| B2 / C2 | 411.6 | 488.0 | -76.4 |
| C3 / B3 | 410.3 | 483.7 | -73.4 |

Mean -77.2 s (-15.7%); repeat spreads C 8.9 s, B 17.3 s; twice the larger 34.6 s. Partial events 214.2 vs 275.0 s
(-22%), all-active 199.5 vs 215.9 s (-8%). B3 took 132 individual events (others 128). Retries 5 (C) vs 3-4 (B), all
momentum-positivity row-sum rejections, 2.7-3.2 s vs 1.3-2.0 s.

- **FR (forced rejection, frozen, X1's config + `RICH_TEST_FORCED_RADIATION_REJECTION=1`):** cut by the 1:55 job limit
  after 15.5 min; the 95 hash lines it reached (74% of the window) equal EA 95/95 and its 89 ghost-set digests 89/89.
  Rerun alone: **FR51 10525972** (`arms_s51_fr.txt`).
  The partial FR arm forced 106 rejections over 96 events (`INDIVIDUAL_TEST_FORCED_RADIATION_REJECTIONS forced=1`),
  every one rolled back and replayed with the state still equal to EA.

## M52: wave 3 bitwise on MIDF (2026-11-20 03:25)

- **M52 10525963: pass.** MF (s52, s49 + s50 + wave-3 fixes at 1) and MV (wave 3 at 2) equal M48 in 135/135 hashes, the
  end point and 126/126 ghost-set digests. MV: 135 `RICH_B10_FLUX_VERIFY`, 135 `RICH_B10_SLOPE_VERIFY`, 270
  `RICH_B10_CELL_VERIFY` lines, 1.27e10 checks, 0 mismatches. Ghost slopes sent: 135.1 M (full) vs 51.8 M (requested
  only), -62%.
- **Z52 10525962: pass.** Z0 (s52, all off), Z1 (s49 + s50 + wave 3 at 1) and ZV (wave 3 at 2) equal EA in 128/128
  hashes and 117/117 digests. ZV: 1.25e10 checks, 0 mismatches; ghost slopes sent 121.3 M full vs 56.8 M requested
  (-53%). Wave 3 is bitwise on frozen LATE and MIDF.
- **Z53 10525969: pass.** s53 frozen LATE (X1's config): T0 (TARGET_PLAN=0) and T1 (TARGET_PLAN=1, shadow) equal EA in
  128/128 hashes and 117/117 digests. Under frozen decisions the only plan build is the adoption at event 9 (4 events
  observed, configured beta 0 in EQENV), so the shadow line there compares the control with itself; the live
  predictions come from T53.
- **K52 10525964 (live LATE, s52, F51's env with / without wave 3):** individual-phase step seconds K3/K3R 401.1 /
  392.4 vs K2B/K2BR 407.8 / 413.0: -13.7 s (-3.3%), pairs -6.7 (K3 first, first-arm penalty) and -20.6 s; twice the
  larger repeat spread 17.4 s. Partial events 197.9 / 189.7 vs 205.1 / 214.3 (-15.9 s); all-active unchanged
  (203.3 / 202.7 vs 202.7 / 198.6). Bitwise and positive in both pairs, but **below the plan's 2x-spread gate**: not
  released yet; a further pair with D2 timers would price its phases directly.
- **FR51 10525972: forced-rejection gate passes.** s51 frozen LATE (X1's config + `RICH_TEST_FORCED_RADIATION_REJECTION=1`,
  16:54): 136 forced one-rank rejections over all 128 events, every candidate rolled back and replayed; the run equals
  EA in 128/128 hashes, the end point and 117/117 ghost-set digests.

## T53: target-weighted ownership lowers target peaks but not wall time (2026-11-20 05:00)

T53 10525970 (seker, s53, live LATE on F51's env without wave 3; T2 / T0 / T0R / T2R alternating, TS shadow).
Individual-phase step seconds: T2 / T2R (TARGET_PLAN=2) 418.7 / 413.7 vs T0 / T0R (control) 409.8 / 407.9, +7.4 s
(T2 first). Partial events 206.1 / 213.2 vs 210.0 / 211.8 (no change); all-active 212.6 / 200.4 vs 199.8 / 196.0.

| Measure (partial builds) | control T0 / T0R | candidate T2 / T2R |
|---|---|---|
| median per-event target max/mean | 6.07 / 6.10 | 3.85 / 3.92 |
| summed max targets | 1.10e6 | 0.83e6 / 0.86e6 (-23%) |
| summed mean targets | 2.17e5 | 1.89e5 |
| active max/mean, 5-bin events (median) | 8.2 | 4.7 |
| owned max/mean after aging builds | 1.01 | 1.20-1.30 |

The candidate was installed at all four ledger builds (shadow predictions of block-summed target max/mean: control
1.95-3.94, candidate 1.25-1.57). It halves the per-event target and active peaks, yet partial-event wall is unchanged
and all-active wall rises a little with the owned skew. On the post-fix binary the busiest rank's target count no
longer sets partial-event time (astra's priced estimate was 3.4-3.6 s per window). **Decision: stage 1 not adopted;
the fine dealer is not built** (it rests on the same premise). What limits partial events now needs a phase-level
busy profile of the post-fix candidate (BW1 already exists: partial hydro busy max 101.8 s vs mean 47.9 s over 116
events), split further than `hydro`.

## F51 whole run: -13.5% against F47, adoption rule met (2026-11-20 05:10)

F51 10525917 (core, F47's nodes d26g[121,123-137], s51, `f51_long_env.txt` = F47's env + s49 fixes (closure scan off)
+ s50 fixes without AUTO + beta 1), COMPLETED 4:05:32, `Done sim`, rc 0. `compare_final.py` to t = 50.001:

| Run | events | total step_s | global | individual | partial (n, s, s/event) | all-active (n, s) | retries (s) | wall |
|---|---:|---:|---:|---:|---|---|---|---:|
| F47 10524192 | 4798 | 16220.6 | 1032.2 | 15190.1 | 4369, 9676.9, 2.215 | 297, 5513.1 | 51 (29.3) | 4:42:05 |
| F51 10525917 | 4676 | 14037.4 | 1007.6 | 13029.8 | 4251, 7658.9, 1.802 | 293, 5370.9 | 72 (43.8) | 4:05:32 |
| F51 - F47 | -122 | **-2183.2 (-13.5%)** | -2.4% | -14.2% | -20.9% (-18.6% per event) | -2.6% | +21 (+14.5 s) | -13.0% |

- **Plan section 6: one whole-run pair >= 3.5% over F47 with the gates met -> bundle adopted** (as switch settings; the
  defaults in the code stay off). Supporting evidence: three alternating LATE pairs -15.7% (P51), frozen LATE and MIDF
  identities and every verify mode clean (Y51, Z52, M52, GV51 through two individual-mode box growths), forced one-rank
  rejection bitwise (FR51), regressions as listed (individual_box_growth's coverage failure predates s49).
- Run-minimum applied dt after t = 42.2: 8.83524e-4 (F51) vs 8.73683e-4 (F47), ratio 1.01 (>= 0.70).
- Radiation rejections: 72 vs 51, all `momentum_positivity` row-sum rejections; per unit time 7, 6, 7, 7, 13, 13, 13,
  6 (t = 42..49) against F47's 7, 7, 3, 6, 9, 6, 7, 6. The four earlier whole runs had 51-66 (F44 66, F47B 52, F47O 59),
  so F51 is above that range by 6; the cost is 14.5 s. Flagged against the "no rise in rejections per simulated time"
  gate; whether beta = 1 or the trajectory causes it is not determined (LATE pairs: 5 in every candidate arm vs 3-4 in
  baseline arms on s51, 5 in every arm of DDO including beta 0).
- `zero_scale_rows=0` on every exchange line; no zero-scale row in the whole run.

## Radiation stopping rule, offline study (2026-11-20 07:30) -> `stop_rule_study_2026-11-20.md`

User approved the offline replay ("Ok do it"). `p1_replay.cpp` gained a `--stop-study` mode (binary `p1_replay_stop2`,
sha 84f331d5…; the default replay path is unchanged and reproduces 135/210/169). STOP2 10526028 (seker, 8:55):
tight references (true max1 and max0 < 1e-10; two orders agree to 1e-9) and traced Jacobi solves in 9 summation
orders on the six ZT captures. The production rule replayed on the traces reproduces all six production counts.
- Bands over 9 orders: dense_0 89-135, dense_1 134-210, dense_2 169-298. The step test (max0) binds in 26 of 27 dense
  stops; max0 jumps two to three decades between half steps and the stop is its first dip below 1e-5.
- Accuracy at today's stop, per cell on the max0 scale: worst 4.9e-3 / 5.7e-2 / 9.9e-2, in cells at ~1e-5 of the peak
  energy density; volume-weighted 1e-5 to 5e-4; total energy 1e-7. Error spread between orders 15-50x.
- max0 1e-4 (loose 1e-5), max1 unchanged: dense iterations -27% (medians 561 -> 412), worst error x1.05 / 1.37 / 1.00,
  volume-weighted x1.03 / 1.08 / 1.00, narrower bands, no positivity continuation. Loosening max1 costs accuracy
  roughly in proportion. Whole-run value ~350 s (2.5% of F51), not the 500-700 s guessed before. Global solves not
  captured. Next if pursued: dense captures from two more phases, then live LATE pairs (behaviour-changing).

## Stopping rule: three more capture phases, switch s54 and live LATE pairs (2026-11-20 09:15) -> `stop_rule_study_2026-11-20.md`

User: "Ok do it" (pursue the step-limit change). Captures with s51 and F51's env + `RICH_MG_CAPTURE_SYSTEMS=4` from F51's
snapshots: A 10526029 (snap70, t 41.97, 2 dense; ended at 41.98 before more), B 10526030 and C 10526031 captured
nothing (a snapshot restart runs ~66 global steps before re-entering individual mode), rerun as B2 10526035
(snap71 -> 44.48, 4 dense at 44.37-44.41) and C2 10526036 (snap73 -> 46.77, 4 dense at 46.66-46.71). Studies STOPA
10526037 and STOPBC 10526038.
- max0 1e-4 over all 13 dense systems: -18% dense iterations (ZT -27%, A -8%, B -14%, C -19%); outside ZT the worst
  per-cell error rises 2.3-8.6x in 5 of 10 systems (median error up to 26x, volume-weighted up to 5.9x), beyond
  today's spread between summation orders. max0 3e-5: -10%, worst error up to 2.9x. No max0 test: worse than 1e-4.
  The ZT-only conclusion (near-equal accuracy) does not generalize.
- `rich_s54_20261120` (s53 + `RICH_MG_DISTRIBUTED_STEP_LIMIT` 0/1, sha e21e7cb0…, `s54.patch`, build_s54.log): Y54
  10526033 (frozen LATE, every fix, switch unset) equals EA 128/128, 117/117: value 0 bitwise.
- S54L 10526032 (live LATE, F51's env, same nodes, S1 C1 C2 S2 S3 C3): individual phase S 391.7/395.8/396.7 vs
  C 410.4/408.8/413.2, -16.1 s (-3.9%), above twice the spread; all-active -9.9 s, partial -6.1 s; retries and event
  counts unchanged. Whole-run value about 2.5-3% scaled by the 13-system average.
- Decision: not adopted (accuracy cost outside LATE); switch stays off by default. User's call if faint-cell
  radiation accuracy at that level is acceptable.
- User (09:30): "Keep it off and remove it". The switch edits were reverted in conj_grad_solve.{hpp,cpp} and
  RadiationDriver.{hpp,cpp}; `make_patch.sh` output equals `s53.patch` byte for byte. `rich_s54_20261120` and
  `s54.patch` are kept as the record of Y54 / S54L only. The `--stop-study` mode of `p1_replay.cpp` stays.

## Source published (2026-11-20 09:50)

User: "Commit and push the changes we have in the source code" (target codex/individual-timesteps). Submodules first:
MadVoro 75a0f33 (codex/individual-timesteps), mpi_utils 6d49ebb (codex/baseline-individual-timesteps-20260825),
spatial_ds 5988a13 (codex/individual-timesteps); then RICH 8f53ce7f1 (41 code files: source/, the TDE driver test.cpp,
the unit test) and 4f239cada (the three gitlinks), pushed to origin/codex/individual-timesteps. Local, tracking and
remote SHAs match. Not committed: docs, submit.sh, untracked campaign files, generated STORM example outputs, .codex
dirs. Pre-existing gap: the RICH tree records source/utils/hdf5 at f3c26ed (since c42b5d30f's ancestors), which is not
on the EasyHDF5 remote.

## Wave 1 (`s55`): symmetric-scaled radiation, FMM reuse/masking/compact return, Active-Hilbert aging deferral (2026-12-06)

Built `rich_s55_20261206` (`build_s55.log`, `s55.patch`, provenance next to binary; sha256 `ad766cdfe0a0d02d3d1066711107a1cf8cd3d4a67cf57002fcd4ef378028eae2`, built against `4f239cada`) with 6 new environment switches across 16 source files under `source/`, all defaulting to `0` (bit-identical to `4f239cada`), strictly validated and agreed across all MPI ranks, and serial-compile checked (`#ifndef RICH_MPI`, all 8 modified `.cpp` files compile cleanly with 0 new warnings):

- **Wave 1a (radiation):** `RICH_MG_DISTRIBUTED_SYMMETRIC_SCALING` (`0/1`, `RadiationDriver.{hpp,cpp}`) — symmetric diagonal equilibration $D^{-1/2} A D^{-1/2}$ in distributed BiCGSTAB solves, with FPE-safe scale guards (`FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW`).
- **Wave 1b (FMM structural/plan reuse):** `RICH_FMM_STRUCTURAL_ALL_ACTIVE_ONLY` (`F1`, `0/1`) — restricts structural/LET rebuilds to all-active or domain-change events; `RICH_FMM_LOCAL_PLAN_SLACK` (`F2`, `0/1`) — `0.95*theta` local-plan margin for multi-step reuse.
- **Wave 1c (Active-Hilbert ownership):** `RICH_INDIVIDUAL_ACTIVE_HILBERT_AGING_MODE` (`0/1`, `Simulation.{hpp,cpp}`) — defers segmented aging migrations (`defer-segmented-aging`) when ownership remains balanced.
- **Wave 1d (FMM partial-event masking & compact return):** `RICH_FMM_PARTICLE_TARGET_MASK` (`F3`, `0/1/2`) — prunes local/LET M2L, P2P, and downward work to active target particles (`2` = verify against unmasked path); `RICH_FMM_COMPACT_RETURN` (`F4`, `0/1/2`) — returns only active target accelerations across MPI redistribution (`2` = verify against full return).

### Local 4-rank verification
- `run_unit55.sh` (`unit_rich_s55`, `unit55_local.out`): 4/4 suites PASS (`suite4_default0`, `suite4_s47stack`, `suite4_s55on`, `suite4_s55verify`).
- `test_fmm_wave1_mpi.cpp` (`test_fmm_wave1_mpi.out`, FPE traps armed): PASS (`f1=1 f3=1 f4=1 f2=1 combined=1 pass=1`, 0 FPEs, 0 mismatches).
- Negative 4-rank tests: all 6 switches reject invalid values identically across ranks; rank-disagreement abort verified.

### 256-rank Slurm gates (all 9 jobs `COMPLETED 0:0`, empty `.err`, 0 FPEs/NaNs)

| JobID | Name | Partition | Elapsed | Purpose & Result |
|---|---|---|---:|---|
| `10581755` | `P1SYM` | `seker` | 00:10:34 | Offline `p1_replay_sym.cpp` on 13 dense captures x 9 orders (117 solves, FPE armed): `jacobi_median_sum=2460 -> sym_median_sum=1216` (**-50.6%** iters), 0 failures, 0 positivity opens, 0 floor hits, `worst_true_error=3.98e-13`. |
| `10581756` | `Z55` | `seker` | 00:46:38 | Frozen LATE (`EA`): `Z55_0` (all 0), `Z55_B` (`F3=1,F4=1`), `Z55_V` (`F3=2,F4=2`) all match `EA` 128/128 hashes & 117/117 digests; `mismatches=0`. |
| `10581757` | `FR55` | `seker` | 00:31:29 | Frozen LATE forced rejection (all 6 Wave 1 = 1): forced rejection fired on all 128 individual events; `FR55_REJ == FR55_BASE` 128/128 hashes & 117/117 digests. |
| `10581758` | `M55` | `seker` | 00:57:29 | Frozen MIDF (`M48`): `M55_0` (all 0) & `M55_V` (`F3=2,F4=2`) match `M48` 135/135 hashes & 126/126 digests; `mismatches=0`. |
| `10581778` | `P55` | `socket` | 01:37:19 | Live LATE 6-arm alternating (`W1 C1 C2 W2 W3 C3`, all 6 ON incl. `F2=1`): indiv `432.2 -> 390.5 s` (`-41.7 s / -9.65%`, 7.7x C spread `5.4 s`); retries `5/5/5 -> 4/5/4`; physics PASS. |
| `10581780` | `A55` | `socket` | 01:30:37 | Live LATE 6-arm ablation (`BASE/1A/1B/1C/1D/ALL`): `ALL` indiv `401.0 -> 356.0 s` (`-45.0 s / -11.2%`); uncovered that `F2=1` regressed `local_traversal_max` by `+12..20 s` (+42% M2L, +27% P2P). Decision: **ship 5-switch config with `F2=0`**. |
| `10581779` | `GV55` | `socket` | 03:15:57 | Growth+verify (`t=41.856->44.95`, 3 box growths at `t=41.993, 43.849, 44.861`; `F3=2,F4=2`, `DIRECT_ERROR` 256/25): `step_s 6036.0 -> 5424.3 s` (**-10.1%** even with verify+`F2=1`), `COMPACT_RETURN >=2000/0` & `PARTICLE_TARGET_MASK >=1700/0` mismatches, direct-sum `rms_rel` `-0.86%`, `snap_full_71.h5` physics PASS (0 flags). |
| `10583059` | `P55B` | `socket` | 01:35:04 | Shipping 5-switch (`F2=0`) live LATE 6-arm alternating (`W1 C1 C2 W2 W3 C3`, 194 ev): wall `981.3 -> 919.3 s` (`-62.0 s / -6.32%`, 12.4x C spr); `total_step_s 968.8 -> 906.4 s` (`-62.4 s / -6.44%`, 18.3x C spr `3.4 s`); indiv `425.9 -> 381.2 s` (**-44.8 s / -10.51%**, 9.0x C spr `5.0 s`); `fmm_local_trav_max 36.8 -> 33.6 s` (`-8.6%`, `F2=1` tax eliminated); `fmm_ret_max 27.0 -> 6.0 s` (`-77.9%`); `rad_all_s 92.5 -> 57.9 s` (`-37.4%`); retries `5/5/5 -> 5/5/4`; physics PASS (0 flags, `matrix_min_row_margin` improved `4.7x-5.9x`). |
| `10583058` | `L55` | `socket` | 03:36:37 | Whole run (`snap_full_70 -> t=50.0`, shipping 5-switch `F2=0`, exact `F51` env + Wave 1, `DIRECT_ERROR` 256/50): `L50T_DONE rc=0`, `snap_full_71..76.h5` written, full physics PASS. |

### Whole-run `L55` (`10583058`) vs `F51` (`10525917`) (`snap_full_70 -> t=50.0`, 256 ranks, 16 `d26g` nodes)

| Run | events | total `step_s` | global (132) | individual | partial (`n, s, s/ev`) | all-active (`n, s`) | retries (`s`) | Slurm wall |
|---|---:|---:|---:|---:|---|---|---|---:|
| `F51` (`10525917`) | 4676 | 14037.4 | 1007.6 | 13029.8 | 4251, 7658.9, 1.802 | 293, 5370.9 | 72 (43.8) | 4:05:32 (14732 s) |
| `L55` (`10583058`) | 4692 | **12296.3** | 998.2 | **11298.1** | 4265, 7116.8, 1.669 | 295, 4181.3 | 66 (40.1) | **3:36:37** (12997 s) |
| `L55 - F51` | +16 | **-1741.1 (-12.40%)** | -9.4 (-0.93%) | **-1731.7 (-13.29%)** | -542.1 (-7.08%) | **-1189.7 (-22.15%)** | -6 (-3.7 s) | **-1735 s (-28m55s / -11.78%)** |

Mechanism attribution in `L55` vs `F51`:
- **Wave 1a (`RICH_MG_DISTRIBUTED_SYMMETRIC_SCALING=1`):** `all.radiation_s` `2486.0 -> 1283.1 s` (**-1202.9 s / -48.39%**; `radiation-driver` `2406.0 -> 1199.3 s`, **-50.15%**); retries `72 -> 66` (`-8.3%`); `stderr_rad_max_iters 552 -> 169` (`-69.4%`); `matrix_min_row_margin 5.14e-8 -> 9.45e-8` (`+83.7%`); `unexplained_positive_rows=0`; 2 `distributed_active` positivity continuations both `outcome=cleared` in 3-4 iters.
- **Wave 1b+1d (`F1=1, F3=1, F4=1, F2=0`):** `fmm_total_max` `1841.8 -> 1227.9 s` (**-613.9 s / -33.33%**): `let_plan_max 380.9 -> 125.0 s` (`-67.2%`, `let_rebuilt 103 -> 34`), `redistribution_return_max 203.0 -> 56.2 s` (`-72.3%`), `local_traversal_max 496.8 -> 393.9 s` (`-20.7%`), `let_execute_max 582.3 -> 493.0 s` (`-15.3%`). `part.source_s 1301.6 -> 780.8 s` (`-40.0%`). Direct-sum gravity error (`fmm_tde_sample_error`, `n=102` vs `101`): `rms_rel` mean `0.0986 -> 0.0969` (`-1.64%`), `p99_rel` max `0.5906 -> 0.5304` (`-10.2%`).
- **Wave 1c (`RICH_INDIVIDUAL_ACTIVE_HILBERT_AGING_MODE=1`):** `INDIVIDUAL_ACTIVE_HILBERT_DECISION` `defer-segmented-aging=90` (vs `0`), `segmented 126 -> 88`, `revert-measure 6 -> 5` (`132 -> 93` migrations, `-29.5%`), `individual-active-hilbert-balance` `469.2 -> 295.7 s` (**-173.5 s / -37.0%**).
- **Stability & resources:** 5/5 identical box growths; `min_evt_dt_indiv 8.8352e-4 -> 8.8364e-4` (`1.0001x`); peak RSS max `2175 -> 2283 MiB`.

### Whole-run 6-snapshot 3D HDF5 physics audit (`physics_compare.py`, `snap_full_71..76.h5`) — PASS (0 flags)
Calibrated against identical-binary live-repeat whole run `F47` (`10524192`) vs `F47B` (`10524195`) and global references `TDE_M18G_GLOBAL` and `TDE_G50_GLOBAL`:
- **Conserved log totals (`L55 vs F51` | `F47 vs F47B` repeat):** `mass -1.31e-14` | `-2.26e-14` (`0.58x`), `Erad -3.51e-4` | `+4.96e-3` (`0.07x`), `internal_energy -3.71e-4` | `-6.64e-5`, `TDE_SINK` removed mass `+3.92e-3` | `+6.23e-3` (`0.63x`), `dM/dt +3.79e-3` | `+6.24e-3` (`0.61x`); `|P| -8.99e-6` and `energy -1.47e-5` (95% accounted for by `delta_t=+1.05e-3` at final sync step; residual `<1e-6`).
- **All 6 snapshots (`snap_full_71..76.h5`, 0 NaN/Inf, 0 negative physical fields):** `E_rad` diff stays `0.02x-0.79x` of the `F47/F47B` repeat across all 6 snapshots. At final `snap_full_76.h5` (`t=49.98`, 12.97M cells): `mass -1.47e-14` (`0.64x` repeat), `E_rad -1.015e-4` (`0.02x` repeat), mass-significant radial shells (`M >= 1e-4 M_tot`) max `|rel_diff|` `M 0.01%`, `E_kin 0.02%`, `E_int 0.05%`, `E_rad 0.11%`, `med_T 0.68%`, `med_rho 1.04%`; radial-bin mass-L1 `rho 2.10e-3` (25x below global ref), `P 1.63e-3` (33x below), `Erad 2.53e-3` (`0.49x` repeat, 200x below global ref), `T 6.69e-5` (74x below), `|v| 2.59e-5` (4.7x below); stable-ID mass-L1 (94.32% overlap, 12.23M cells) `0.91x-1.00x` of identical-binary repeat; `CandVsGlob` matches `BaseVsGlob` to 4 digits on both `M18G_GLOBAL` (`-0.5008` vs `-0.5008`) and `G50_GLOBAL` (`-0.5027` vs `-0.5026`).
- **Shipping Wave 1 adoption:** 5 switches adopted on top of `f51_long_env.txt`: `RICH_MG_DISTRIBUTED_SYMMETRIC_SCALING=1`, `RICH_FMM_STRUCTURAL_ALL_ACTIVE_ONLY=1`, `RICH_INDIVIDUAL_ACTIVE_HILBERT_AGING_MODE=1`, `RICH_FMM_PARTICLE_TARGET_MASK=1`, `RICH_FMM_COMPACT_RETURN=1`, with `RICH_FMM_LOCAL_PLAN_SLACK=0`. Cumulative whole-run gain over `F47` (`16220.6 s` / `4:42:05`): **`-3924.3 s` (`-24.19%` step_s) / `-1:05:28` wall (`-23.2%`)**.

## Wave 2A (`s56` / `s56b` / `s56c`): wake/commit/hydro/radiation/FMM fast paths & sweep fallback (2026-12-07)

Built final shipping binary `rich_s56c_20261207` (`build_s56c.log`, `s56.patch` 13,581 lines vs `f5ddfa09c`, provenance next to binary; sha256 `e8938e8b9d1e52937bcaf05dc511cf286ee446c1c427e5d58472f8c34d1b1b6c`; intermediate builds `rich_s56_20261206` and `rich_s56b_20261206` sha256 `4e58d2f1...`) across 29 modified source files under `source/` (0 submodule edits), adding 14 new environment switches (all defaulting to `0` = bit-identical to `f5ddfa09c`, strictly parsed and MPI-agreed, serial `#ifndef RICH_MPI` compile-verified on all 14 modified `.cpp` files) and adopting 4 previously committed `s52`/MG switches (`RICH_INDIVIDUAL_FLUX_PASSES`, `RICH_INDIVIDUAL_GHOST_SLOPE_REQUEST`, `RICH_INDIVIDUAL_CELL_UPDATE_SPARSE`, `RICH_MG_FUSED_REDUCTIONS`):

- **Scheduler (3 new switches):**
  - `RICH_INDIVIDUAL_WAKE_FAST` (`0/1/2`, `Simulation.{hpp,cpp}`) — fused prepare `MPI_Allreduce`, self-verifying sound-speed cache, persistent leaf-32 passive-target BVH with O(N) refit, compact per-rank multi-box routing on regular wakes, and (`s56c`) bitwise delegation to `limitIndividualTreeWakeTimeSteps` (`DistributedOctTree`) on periodic `full_source_sweep == true` events.
  - `RICH_INDIVIDUAL_COMMIT_FAST` (`0/1/2`, `Simulation.{hpp,cpp}`, `IndividualTimeStep.{hpp,cpp}`) — direct-indexed active/affected commit and wake-closure path.
  - `RICH_ADAPTIVE_DWELL_FAST` (`0/1`, `Simulation.{hpp,cpp}`) — opt-in restart dwell policy (`GLOBAL_MIN_STEPS=25`, `INDIV_ENTRY_WINDOW=5` median anchor), paired with `RICH_ADAPTIVE_STALE_RECHECK=1`. Kept `0` in default pure-algorithmic `NODWELL` profile.
- **Mesh / Hydro (3 new switches):**
  - `RICH_INDIVIDUAL_HYDRO_SYNC_FAST` (`0/1/2`, `hdsim_3d.{hpp,cpp}`, `ActiveMeshView.hpp`) — sparse hydro sync / ghost-state exchange & buffer reuse.
  - `RICH_INDIVIDUAL_EXTENSIVE_FAST` (`0/1/2`, `default_extensive_updater.{hpp,cpp}`, `hdsim_3d.cpp`) — active-only extensive updates eliminating full-owned scans.
  - `RICH_ROUND_CELLS_CS_CACHE` (`0/1/2`, `RoundCells3D.{hpp,cpp}`) — self-verifying sound-speed cache in `RoundCells3D`.
- **Radiation (3 new switches):**
  - `RICH_RADIATION_MATRIX_FAST` (`0/1/2`, `Diffusion.{hpp,cpp}`, `STAgreyOpacity.{hpp,cpp}`, `RadiationDriver.cpp`) — fast sparse matrix & opacity assembly.
  - `RICH_RADIATION_POST_WRAPPER_FAST` (`0/1/2`, `RadiationDriver.{hpp,cpp}`, `RadiationStep.cpp`) — fast PostCG wrapper transfer & active boundary scatter.
  - `RICH_MG_SOLVER_FAST` (`0/1/2`, `conj_grad_solve.{hpp,cpp}`, `RadiationDriver.{hpp,cpp}`) — branchless FPE-safe `measure_update` (4 hoisted cases, `objdump` `vmask/vblend=0`) + template-specialized `MeasureHistoricalMGFastPhaseA/B` with exact 2-FMA parity to `MeasureHistoricalMGImpl`.
- **FMM Gravity (5 new switches):**
  - `RICH_FMM_PARTIAL_DIRECT_TRAVERSAL` (`F5`, `0/1/2`, `FmmDualTreeTraversal.{hpp,cpp}`, `DistributedFmmGravityCalculator.{hpp,cpp}`) — direct active-target dual-tree traversal skipping stale partial-solve plan caching.
  - `RICH_FMM_LET_M2L_FAST` (`F6a`, `0/1/2`, `FmmLetPlan.{hpp,cpp}`) — compact active-target LET M2L pass.
  - `RICH_FMM_ORDER2_DIRECT_M2L` (`F6b`, `0/1/2`, `FmmKernels.{hpp,cpp}`, `FmmM2LOperatorCache.hpp`, `FmmDualTreeTraversal.cpp`, `FmmLetPlan.cpp`) — direct un-snapped order-2 M2L translation (mode `2` verifies against un-snapped `computeM2LOperator` `<1e-12`, removing fine-leaf lattice-snap rounding).
  - `RICH_FMM_FORWARD_FAST` (`F7a`, `0/1/2`, `DistributedFmmGravityCalculator.{hpp,cpp}`) — fast active-subset forward redistribution.
  - `RICH_FMM_SIMD_P2P` (`F8`, `0/1/2`, `FmmKernels.{hpp,cpp}`, `FmmDualTreeTraversal.cpp`, `FmmLetPlan.cpp`) — vectorized SIMD P2P kernel with FPE-safe self-interaction masking.

### Bugs caught and fixed during Wave 2A verification (`s56 -> s56b -> s56c`)
1. `s56 -> s56b`: `SIGFPE` (`FE_INVALID`) at `RadiationDriver.cpp:5047` from `icpx` masked-FMA speculation on `if(Index < SecondSize)` — fixed by hoisting 4 branchless cases (`objdump` verified `vmask/vblend=0`).
2. `s56 -> s56b`: `F6b=2` verify abort (`maxRelDiff=2.34e-11`) caused by `FmmM2LOperatorCache::canonicalGeometry` snapping fine-leaf displacements (`~2.84e-14` abs -> `~2e-11` in `1/r^3`) while direct M2L used exact displacements — fixed Mode-2 reference to un-snapped `computeM2LOperator`, passing 2,000+ solves at `maxRelDiff <= 3.69e-13`.
3. `s56 -> s56b`: `RICH_MG_SOLVER_FAST=2` 1-ULP verify mismatch from hoisted `Max0Shift`/`Max1Shift` emitting 0 vs 2 `vfmadd`s — fixed by inlining products to match exact 2 `vfmadd`s per specialization (`objdump` verified; 714k+ checks, 0 mismatches).
4. `s56b -> s56c`: Whole-run `L56` uncovered a `+172.7 s` (`L56_NODWELL`, 32 sweeps) / `+106.6 s` (`L56_DWELL`, 21 sweeps) `sweep_s` regression hidden in short LATE/MIDF gates (which had `0` full-source sweeps): on `full_source_sweep == true` (all ~50k owned cells/rank active as wake sources), `LimitIndividualTreeWakeTimeStepsFast`'s coarse multi-box routing sent 12–17x false-positive records (`542k -> 6.59M/rank`). Fixed bitwise in `Simulation.cpp:2458-2466` by delegating `full_source_sweep == true` to `limitIndividualTreeWakeTimeSteps` (`DistributedOctTree`), cutting `sweep_s` by `-83.8%` (`6.8x` faster/sweep) in `SWEEP56C`.

### Local 4-rank verification (`rich_s56c_20261207`)
- Serial compile (`#ifndef RICH_MPI`, Intel `icpx 2024.2.1`): all 14 modified `.cpp` files (`s56b`) and `Simulation.cpp` (`s56c`) compile cleanly (`rc=0`, 0 new warnings).
- `run_unit56.sh` (`unit_rich_s56`, `unit56c_local.log`): 4/4 suites PASS (`suite4_default0`, `suite4_s47stack`, `suite4_s56on`, `suite4_s56verify`, `passed=1 failed=0`, 0 verify mismatches).
- `test_fmm_wave1_mpi` + `test_fmm_wave2_mpi.cpp` (FPE traps armed, `test_fmm_wave2_mpi_s56c.log`): PASS (`fpe_armed=1 f5=1 f6a=1 f6b=1 f7a=1 f8=1 combined=1 pass=1`, `o3_all5 rel=1.574e-15`).

### 256-rank Slurm gates (all 10 jobs `COMPLETED 0:0`, empty `.err`, 0 FPEs/NaNs/mismatches)

| JobID | Name | Partition (Nodes) | Elapsed | Purpose & Result |
|---|---|---|---:|---|
| `10583177` | `S55_S52` | `seker` (`d26g[26-30,32-42]`) | 00:56:29 | Live LATE `s55` + `s52` hydro confirmation (`C1 S1 S2 C2`, 194 ev): indiv `352.2 -> 347.4 s` (`-4.9 s / -1.4%`, partial `192.6 -> 188.2 s`, retries `4/5 -> 3/5`); adopted `s52` bitwise hydro switches into Wave 2A env. |
| `10583261` | `FR56b` | `bigrun` (`d25g[73,124-138]`) | 00:28:10 | Frozen LATE forced rejection (`rich_s56b`): 128/128 forced rejections matched `FR56B_BASE` 128/128 hashes & 117/117 digests; 271/271 FMM solves `F6b=2` `mismatches=0` (`maxRelDiff=2.85e-13`), `F8=2` `mismatches=0` (`maxRelDiff=1.53e-13`); physics PASS. |
| `10583262` | `Z56b` | `socket` (`d26g[17..64]`) | 00:49:54 | Frozen LATE (`EA`): `Z56B_0`, `Z56B_BIT1`, `Z56B_BITV` all match `EA` (`Z55_0`) 128/128 hashes & 117/117 digests; `Z56B_BIT1` `-139.0 s (-14.5%)` total / `-85.3 s (-19.5%)` indiv / `-66.7 s (-26.1%)` partial bit-for-bit; `Z56B_BITV` 13/13 verify switches `mismatches=0`. |
| `10583263` | `M56b` | `bigrun` (`d25g[73,124-138]`) | 01:03:14 | Frozen MIDF (`M48`): `M56B_0 == M48` 135/135 hashes & 126/126 digests; `M56B_BITV` 126/126 digests & 13/13 verify `mismatches=0` (expected `F5` fresher all-active plan at cycle 19821; physics PASS, `Erad -1.01e-7`, 0 flags). |
| `10583264` | `P56b` | `socket` (`d26g[1-16]`) | 01:24:46 | Live LATE 6-arm alternating (`W1 C1 C2 W2 W3 C3`, `D2=0`, 194 ev): total `894.01 -> 776.15 s` (**-117.86 s / -13.18%**, 4.7x C spr); global `-9.65%`; indiv `371.94 -> 304.43 s` (**-67.51 s / -18.15%**, 6.3x C spr); partial `-23.26%` (18.8x spr); all-active `-11.89%`; retries `4/4/5 -> 4/4/3`; physics PASS (`fmm_total_s -44%`, peak RSS `-40..-57 MiB`, `min_row_margin +28.4%`). |
| `10583265` | `A56b` | `socket` (`d26g[123-138]`) | 01:22:00 | Live LATE 6-arm ablation (`BASE/SCH/HYD/RAD/FMM/ALL`, `D2=1`): `BASE 846.8`, `SCH -7.6`, `HYD -28.1`, `RAD -43.0`, `FMM -33.9`, **`ALL 726.6 s` (`-120.2 s / -14.2%` total, `-18.2%` indiv, `-23.3%` partial)** — super-additive vs sum of isolated deltas (`-112.5 s`); all 5 arms physics PASS. |
| `10583288` | `GV56` | `socket` (`d26g[17..34]`) | 02:23:14 | Growth+verify (`t=41.856->44.95`, 3 box growths, `DIRECT_ERROR` 256/25): `GV56_NODWELL` (`F6b=2,F8=2`) `4461.5 s` (`-17.7%` vs `GV55_W1`, `-26.1%` vs `GV55_C`; 2,000+ solves `F6b/F8` `mismatches=0`, `max_rel -31.1%`); `GV56_DWELL` (`DWELL=1`) `3833.2 s` (`-628.3 s / -14.1%` vs `NODWELL`, global `132 -> 26`); both `snap_full_71.h5` physics PASS (0 flags). |
| `10583312` | `L56_NODWL` | `socket` (`d26g[123-138]`) | 03:02:25 | Whole run (`snap_full_70 -> t=50.0`, shipping `NODWELL` profile, `rich_s56b`, `DIRECT_ERROR` 256/50): `step_s=10,250.4 s` (`-16.6%` vs `L55`, `-27.0%` vs `F51`), 5/5 box growths, `snap_full_71..76.h5` written, unconditional physics PASS (`FLAGS: NONE`). |
| `10583313` | `L56_DWELL` | `socket` (`d26g[1-16]`) | 03:04:25 | Whole run (`snap_full_70 -> t=50.0`, opt-in `DWELL_FAST=1 STALE_RECHECK=1`, `rich_s56b`, ~5.5–7.9% slower `d26g[1-16]`): `step_s=10,351.9 s` (`-15.8%` vs `L55`, global `132 -> 26` `-822.9 s`), 5/5 box growths, `snap_full_71..76.h5` written, opt-in physics PASS (`FLAGS: NONE`). |
| `10583960` | `SWEEP56C` | `socket` (`d26g[123-138]`) | 01:03:41 | `rich_s56c_20261207` sweep-fix gate: `Z56C_BITV` matches `EA` 128/128 hashes & 117/117 digests, 13/13 verify `mismatches=0` (`MG_SOLVER_FAST` 714,001 checks); `GV56C_SWEEP` (`snap70->44.08`, 11 full-source sweeps) cut `sweep_s` **`57.3 -> 9.26 s` (`-83.8%`, `0.84 s/sweep`, `max=1.327 s` vs `6.190 s`)** and `max_wake_out` `6.63M -> 1.05M` (`-84.1%`), `step_s=2,617.7 s` (`-41.8%` vs `GV55_C`). |

### Whole-run `L56` vs `L55` / `F51` / `F47` / Global (`J1` & `G50`) (`snap_full_70 -> t=50.0`, 256 ranks)

| Run (Job / Nodes) | events | total `step_s` | global (`n / s`) | individual (`n / s`) | partial (`n, s, s/ev`) | all-active (`n, s`) | retries (`s`) | Slurm wall | vs `J1` global (`step_s` / wall) |
|---|---:|---:|---|---|---|---:|---:|---:|---|
| `J1` (`M18G`, `10522402`, `d26g[186..]` global+pos) | 4042 | 35,360.4 | 4042 / 35,360.4 | - | - | - | 0 | 10:00:53 (36,053 s) | 1.00x / 1.00x |
| `G50` (`10233031`, `d25g[22-37]` pre-pos global) | - | 29,173.0 | 29,173.0 | - | - | - | 701 (1253.7) | 08:17:16 (29,836 s) | - |
| `F47` (`10524192`, `d26g[121,123-137]`) | 4798 | 16,220.6 | 132 / 1,032.2 | 4666 / 15,190.1 | 4369, 9676.9, 2.215 | 297, 5513.1 | 51 (29.3) | 4:42:05 (16,925 s) | 2.18x / 2.13x |
| `F51` (`10525917`, `d26g[121,123-137]`) | 4676 | 14,037.4 | 132 / 1,007.6 | 4544 / 13,029.8 | 4251, 7658.9, 1.802 | 293, 5370.9 | 72 (43.8) | 4:05:32 (14,732 s) | 2.52x / 2.45x |
| `L55` (`10583058`, `d26g[5,20..37]`) | 4692 | 12,296.3 | 132 / 998.2 | 4560 / 11,298.1 | 4265, 7116.8, 1.669 | 295, 4181.3 | 66 (40.1) | 3:36:37 (12,997 s) | 2.88x / 2.77x |
| **`L56_NODWELL`** (`10583312`, `s56b`, `d26g[123-138]`) | 4746 | **10,250.4** | 132 / 889.6 | **4614 / 9,360.8** | 4320, 5739.3, 1.329 | 294, 3621.6 | 70 (36.0) | **3:02:25** (10,945 s) | **3.45x / 3.29x** (`2.85x / 2.73x` vs `G50`) |
| **`L56_DWELL`** (`10583313`, `s56b`, `d26g[1-16]`) | 4702 | **10,351.9** | **26 / 175.3** | 4676 / 10,176.7 | 4393, 6337.9, 1.443 | 283, 3838.7 | 74 (37.8) | **3:04:25** (11,065 s) | **3.42x / 3.26x** (`2.82x / 2.70x` vs `G50`) |
| *Projected `s56c` `NODWELL`* (`-160 s` sweep fix) | ~4746 | **~10,090** | 132 / ~890 | ~9,200 | ~5,580 | ~3,622 | ~70 | **~2:59:45** (~10,785 s) | **~3.50x / ~3.34x** (`~2.89x / ~2.77x` vs `G50`) |

Phase breakdown (`L55 -> L56_NODWELL` `s56b`): `hydro_s 6869.3 -> 5915.7 (-953.6 s / -13.9%)`, `radiation_s 2565.0 -> 1955.4 (-609.6 s / -23.8%; -47.4% vs F51)`, `fmm_total_s 1227.9 -> 675.7 (-45.0%; -63.3% vs F51)`, `amr_s 1383.7 -> 1203.4 (-180.3 s / -13.0%)`, `suggest_s 239.3 -> 79.2 (-160.1 s / -66.9%)`, `wake_s 612.0 -> 427.4 (-184.6 s / -30.2%)`, `commit_s 303.8 -> 184.1 (-119.7 s / -39.4%)`, `sweep_s 15.0 -> 187.7` (recovered to `~27 s` in `s56c` per `SWEEP56C`). Peak RSS `2283 -> 2271 / 2266 MiB`.

### Whole-run 6-snapshot 3D HDF5 physics audit (`physics_compare.py`, `snap_full_71..76.h5`) — BOTH ARMS PASS (`FLAGS: NONE`)
- **`L56_NODWELL` (`10583312`, default shipping profile — UNCONDITIONAL PASS):**
  - Logs (`t=50.001` vs `F51`): `mass +3.57e-14`, `|P| -9.44e-5`, `E_hydro -1.46e-4`, `E_int -1.36e-3`, `E_rad +4.61e-3` (`0.93x` of identical-repeat `F47/F47B` `+4.96e-3`), `TDE_SINK -0.89%`, `exchange_failures=0`, `zero_scale_rows=0`, `positive_floor_failures=0`, `min_row_margin +83.7%`, `stderr_rad_max_iters 158 (-71.4% vs F51)`, `min_dt_indiv 8.916e-4 (+0.91%)`, `FMM_DIRECT_ERROR` (103 samples) `rms_rel_mean=0.0988 (+0.29%)`, `p99_rel_max=0.5346 (-9.5%)`.
  - All 6 3D snapshots (`snap_full_71..76.h5`, 0 NaN/Inf, 0 negative fields): `E_rad` diff `-0.12%..-0.49%, +0.17%` at `s76` (within/better than `F47/F47B` live repeat `+0.16%..+0.50%` at 5/6 snaps); `radML1(Erad) 2.60e-3..5.93e-3` (`~100x` below `M18G_GLOBAL`), `idML1(rho/Er) 0.221..0.522 / 1.651..2.199` matching/beating `F47/F47B`; `s76` vs `L55` `E_rad +1.85e-3` (`-50.18%` vs `L55 -50.27%` wrt `G50_GLOBAL`).
- **`L56_DWELL` (`10583313`, opt-in policy switch — PASS):**
  - Logs (`t=50.001` vs `F51`): `mass -1.29e-13`, `E_int -3.84e-4` (`-1.28e-5` vs `L55`), `E_rad -2.50%` (`20x` smaller than `-50.1%` adaptive-vs-global), individual-time-normalized `dM/dt +2.80%`, `min_row_margin +137%`, `stderr_rad_max_iters 149 (-73.0%)`, `min_dt_indiv 9.355e-4 (+5.89%)`, `FMM_DIRECT_ERROR` (100 samples) `rms_rel_mean=0.0978 (-0.72%)`, `p99_rel_max=0.5041 (-14.7%)`.
  - All 6 3D snapshots (`FLAGS: NONE`): `E_rad` `-1.29%..-2.65%` (`s76` `-51.58%` vs `L56ND -50.18%` wrt `G50_GLOBAL`, clean `-1.3` pp shift from leaving global mode `0.077` sim-time earlier), `radML1(rho/Erad/T)` `8.3x/19x/11x` below `M18G_GLOBAL`.
- **Shipping Wave 2A adoption (`rich_s56c_20261207`):** Default pure-algorithmic `NODWELL` profile enables the 13 algorithmic Wave 2A switches + 4 `s52`/MG switches (`RICH_ADAPTIVE_DWELL_FAST=0`, `RICH_ADAPTIVE_STALE_RECHECK=0`) on top of the Wave 1 (`L55`) shipping env; `RICH_ADAPTIVE_DWELL_FAST=1 RICH_ADAPTIVE_STALE_RECHECK=1` is validated as an opt-in restart-dwell policy saving an additional `~500–600 s` on matched nodes.

## Wave 2B (`s57`): bitwise-exact MadVoro M1/M2a/M3/M4 fast paths (2026-12-07)

Built final shipping binary `runs/M05R05MBH1e4MGComptonIndividual/rich_s57_20261207` (`build_s57.log`, `s57.patch` 162 lines + submodule patches `s57_voronoi.patch`, `s57_meshdecomposer.patch`, `s57_spatial_ds.patch`, `s57_mpi_utils.patch`, provenance next to binary; sha256 `5deeee8d130a876a16ca74ecfe2a053fdda4d370684dce8f6b78b0f0ba926291`) across `source/newtonian/three_dimensional/hdsim_3d.cpp` and 4 MadVoro submodules (14 header files total; nested `voronoi/range/finders` untouched), adding 4 strictly **0-ULP bitwise-exact, zero-approximate-math** environment switches (all defaulting to `0`, strictly validated `0/1/2` and MPI-agreed across all ranks in `AgreeMadVoroWave2BModes`, with mode `2` running inline bitwise verification against the legacy path and rethrowing `MadVoroVerifyError` / `MADVORO_VERIFY_MISMATCH:` out of every partial-build catch block):

- **Pushed submodule commits:**
  - `source/3D/tessellation/voronoi` (`codex/individual-timesteps`): `69833c613b996b0b047114062d395d70bbff1050` (9 files: `Voronoi3D.hpp`, `delaunay/Delaunay3D.hpp`, `elementary/Tetrahedron.hpp`, `range/{BigRangeAgent,ClosestRanksMode,FlatOctTreeFinder,SentPointsContainer,SmallRangeAgent}.hpp`, `utils/Predicates3D.hpp`)
  - `source/3D/tessellation/MeshDecomposer3D` (`codex/baseline-individual-timesteps-20260825`): `f18729500dab98b2dee12571fc85f39e38e349d4` (`environment/hilbert/DistributedOctEnvAgent.hpp`)
  - `source/utils/spatial_ds` (`codex/individual-timesteps`): `c32644e313291636aac51a092328bd13a845ae2f` (`DistributedOctTree/DistributedOctTree.hpp`)
  - `source/utils/mpi_utils` (`codex/baseline-individual-timesteps-20260825`): `2a1a2f7f0dd71cd632dc94edf34d3d37eb53d2ab` (`BuffersManager.hpp`, `queryAgent/{BuffersManagerQueryAgent,QueryAgent}.hpp`)
- **4 new default-off switches (`0/1/2`):**
  - `MADVORO_FLAT_LOCAL_TREE` (`M1`): contiguous 80-byte `FlatOctTreeFinder`, dense `uint64_t` bitsets in `SentPointsContainer` & `selfIgnorePoints`, and lazy `myPointsTree` construction in `GetContainingCell`.
  - `MADVORO_FLAT_ROUTING` (`M2a`): direct-partition `DistributedOctTree` build with exact `(ll+ur)/2` midpoint arithmetic, flat contiguous mirror + bitmask-pruned `getIntersectingRanksFlat`, contiguous per-owner leaf AABBs matching legacy `furthestPoint` bit-for-bit, and O(1) flat rank-indexed `BuffersManager` (0 `MPI_COMM_WORLD` collectives).
  - `MADVORO_DELAUNAY_FAST` (`M3`): packed `Tetrahedron::isEmpty` layout, cached big-tetra plane normals (`InsideBigTetraFast`), `LatticePredicateScope` short-circuit, `WalkFast` entry-facet recheck skip, and direct inline fast-filter Shewchuk `orient3d`/`insphere` predicates.
  - `MADVORO_VORONOI_FAST` (`M4`): valid-guarded cached `tetra_centers_` reuse across `GetRadius` and `BuildVoronoi` (invalidated on every `tetras_`/`empty_tetras_` mutation), no-alloc FPE-safe `CleanSameLineFast`, and generation-stamped neighbor deduplication (`NeighStamp`).

### Local 4-rank & 1-rank verification (`rich_s57_20261207`)
- **Serial compile (`#ifndef RICH_MPI`, Intel `icpx 2024.2.1`):** 5/5 affected TUs (`hdsim_3d.cpp`, `Simulation.cpp`, `UpdateBox.cpp`, `RoundGrid3D.cpp`, `DistributedTimestepCalculator.cpp`) compile cleanly (`rc=0`, 0 new warnings).
- **`run_unit57.sh` (`unit_rich_s57`, `unit57_local.log`):** `UNIT57_DONE FAILS=0` — `suite4_default0`, `suite4_s47stack`, `suite4_s57on`, `suite4_s57verify` (all Wave 1+2A+2B `=2` + `MADVORO_CLOSEST_RANKS_RESTRICTED=2`, `mismatches=0`) all `rc=0 passed=1 failed=0`; 4x `NEG_INVALID` (`=3`) + 1x `NEG_DISAGREE` all rejected cleanly (`rc=1`) with exact diagnostics.
- **`test_madvoro_wave2b_mpi.cpp` (FPE traps `FE_DIVBYZERO|FE_INVALID|FE_OVERFLOW` armed, `test_madvoro_wave2b_mpi.log`):** `-np 4` (`InvalidModeRejection`, `Suite1 MultiScaleMoving6Step` 12 configs x 6 steps `max_ghost_iters=42`, `Suite2 DegenerateExactLatticeAndMicroCluster` 12 configs x 3 steps, `Suite3a LocalVoronoiBuild`, `Suite3bc CommSelfSingleRank` rank 0 only / 0 world collectives) and `-np 1` both 100% 0-ULP bitwise (`memcmp == 0`) PASS (`pass=1 fpe_armed=1`).

### 256-rank Slurm gates (all 7 jobs `COMPLETED 0:0`, 0 verify throws/mismatches, 0 crashes/FPEs, 0 partial-Voronoi fallbacks)

| JobID | Name | Partition (Nodes) | Elapsed | Purpose & Result |
|---|---|---|---:|---|
| `10584628` | `Z57` | `socket` (`d26g[1-12,14-15,17-18]`) | 01:17:08 | Frozen LATE (`EA`, 5 arms): `Z57_0`, `Z57_B1` (Wave 2B `=1`), `Z57_BV` (all 4 `=2` + `CLOSEST_RANKS=2`) all match `EA` **128/128** hashes & **117/117** digests; `Z57_FULLV` (shipping `s56c NODWELL` + all 4 `=2`) matches `Z57_S56C` **128/128** & **117/117**; `0` mismatches/fallbacks; `Z57_B1` `-42.7 s (-4.4%)` `step_s` / `-24.4%` partial-mesh wall vs `Z57_0`. |
| `10584629` | `M57` | `socket` (`d26g[19-24,26-30,32-36]`) | 01:25:27 | Frozen MIDF (`M48`, 3 arms): `M57_0`, `M57_B1` (`=1`), `M57_BV` (`=2`) all match `M48` **135/135** hashes & **126/126** digests; `0` mismatches/fallbacks; `M57_B1` `-39.8 s` `step_s` / `-22.9%` partial-mesh wall vs `M57_0`. |
| `10584630` | `FR57` | `seker` (`d26g[37-52]`) | 00:25:35 | Frozen LATE forced radiation rejection (`s56c NODWELL` + Wave 2B `=1`): `FR57_REJ` (128 forced rejections + full rollback) matches `FR57_NORM` **128/128** hashes & **117/117** digests; `0` crashes/fallbacks. |
| `10584631` | `GV57` | `socket` (`d26g[53-68]`) | 01:23:22 | Live MIDL (`snap_full_70 -> t=44.9507`, 1,810 cycles, 3/3 box growths, `s56c NODWELL` + **all 4 Wave 2B `=2` inline verify**): `0` verify mismatches/FPEs/fallbacks, peak RSS `2,139 MiB`; `snap_full_71.h5` + log 3D HDF5 physics QA UNCONDITIONAL PASS (`FLAGS: NONE`, `E_rad -1.02e-3` vs `L56_NODWELL`). |
| `10584685` | `P57` | `socket` (`d26g[37-52]`) | 01:16:04 | Same-node alternating LATE (`W1 C1 C2 W2 W3 C3`, `D2=0`, `s57+W2B` vs committed `s56c NODWELL`): **6/6 arms `128/128` BITWISE IDENTICAL**; median `step_s` `776.26` (spread `4.41`) -> **`720.47 s`** (spread `2.49`) = **`-55.79 s (-7.19%, 12.6x C / 22.4x W spread)`**; `hydro_s -46.23 s (-9.56%)`, `mesh_s -37.33 s (-16.77%)`, `amr_s -3.25 s (-8.15%)`, peak RSS `+0.02 MiB`. |
| `10584688` | `A57` | `socket` (`d26g[1-12,14-15,17-18]`) | 01:15:56 | 6-arm component ablation (`BASE/M1/M2A/M3/M4/ALL`, `D2=1`, `MESH_TRACE=1`): **6/6 arms `128/128` & `116/116` BITWISE IDENTICAL**, every switch independently positive across global full, individual full, partial mesh, and AMR with `0` regressions: `M1 -19.28 s (-2.52%, tree -82.6%, ghosts -11.5%)`, `M2A -15.31 s (-2.00%, prepare -25.4%)`, `M3 -15.52 s (-2.03%, delaunay -7.5%, ghosts -5.0%)`, `M4 -17.70 s (-2.31%, voronoi -15.3%)`, **`ALL -46.52 s (-6.07%, mesh_s -37.82 s / -17.05%, ind_pm -26.9%)`**. |
| `10584788` | `L57_NODWL` | `socket` (`d26g[123-134,136-139]`) | **02:37:39** | Whole run (`snap_full_70 -> t=50.0012`, `s56c NODWELL` + Wave 2B `=1`, matched rack): **`step_s=8,842.3 s`** (`-13.74%` vs `L56_NODWELL`, `-28.09%` vs `L55`, `-37.01%` vs `F51`, `-45.49%` vs `F47`, **`4.00x` vs `J1` global!**), 5/5 box growths, `0` fallbacks, `rad_failures=58` (lowest since `F47`), `snap_full_71..76.h5` written, unconditional physics PASS (`FLAGS: NONE`). |

### Whole-run `L57_NODWELL` vs `L56_NODWELL` / `L55` / `F51` / `F47` / Global (`J1` & `G50`) (`snap_full_70 -> t=50.0`, 256 ranks)

| Run (Job / Nodes) | events | total `step_s` | global (`n / s`) | individual (`n / s`) | partial (`n, s, s/ev`) | all-active (`n, s`) | retries (`s`) | Slurm wall | vs `J1` global (`step_s` / wall) |
|---|---:|---:|---|---|---|---:|---:|---:|---|
| `J1` (`M18G`, `10522402`, `d26g[186..]` global+pos) | 4042 | 35,360.4 | 4042 / 35,360.4 | - | - | - | 0 | 10:00:53 (36,053 s) | 1.00x / 1.00x |
| `G50` (`10233031`, `d25g[22-37]` pre-pos global) | - | 29,173.0 | 29,173.0 | - | - | - | 701 (1253.7) | 08:17:16 (29,836 s) | - |
| `F47` (`10524192`, `d26g[121,123-137]`) | 4798 | 16,220.6 | 132 / 1,032.2 | 4666 / 15,190.1 | 4369, 9676.9, 2.215 | 297, 5513.1 | 51 (29.3) | 4:42:05 (16,925 s) | 2.18x / 2.13x |
| `F51` (`10525917`, `d26g[121,123-137]`) | 4676 | 14,037.4 | 132 / 1,007.6 | 4544 / 13,029.8 | 4251, 7658.9, 1.802 | 293, 5370.9 | 72 (43.8) | 4:05:32 (14,732 s) | 2.52x / 2.45x |
| `L55` (`10583058`, `d26g[5,20..37]`) | 4692 | 12,296.3 | 132 / 998.2 | 4560 / 11,298.1 | 4265, 7116.8, 1.669 | 295, 4181.3 | 66 (40.1) | 3:36:37 (12,997 s) | 2.88x / 2.77x |
| `L56_NODWELL` (`10583312`, `s56b`, `d26g[123-138]`) | 4746 | 10,250.4 | 132 / 889.6 | 4614 / 9,360.8 | 4320, 5739.3, 1.329 | 294, 3621.6 | 70 (36.0) | 3:02:25 (10,945 s) | 3.45x / 3.29x (`2.85x / 2.73x` vs `G50`) |
| **`L57_NODWELL`** (`10584788`, `s57`, `d26g[123-134,136-139]`) | **4672** | **8,842.3** | **132 / 850.3** | **4540 / 7,992.0** | **4247, 4656.5, 1.096** | **293, 3335.5** | **58 (29.8)** | **2:37:39 (9,459 s)** | **`4.00x / 3.81x` (`3.30x / 3.15x` vs `G50`)** |

Exact decomposition of `L57_NODWELL - L56_NODWELL` (`-1,486.0 s` / `-24m46s` wall; `-1,408.1 s` / `-13.74%` `step_s`):
- **Wave 2B MadVoro (`M1+M2a+M3+M4`) direct savings (`-984.5 s` / `-9.60%` of `L56_NODWELL` `step_s`):** `mesh_s 3,715.5 -> 2,809.2 s (-906.3 s / -24.39%)` (`glob_m 191.4 -> 161.3 s -15.7%`, `ind_fm 1,466.6 -> 1,171.5 s -20.1%`, `ind_pm 2,057.5 -> 1,476.5 s -28.2%` / `-27.0%` per event matching `A57_ALL` `-26.9%`) + `amr_s 1,203.4 -> 1,125.2 s (-78.2 s / -6.50%)`.
- **`s56c` `full_source_sweep` recovery (`-174.0 s` / `-1.70%`):** `sweep_s 187.7 s` (35 sweeps) -> `13.8 s` (36 sweeps, `-92.67%` / `14.0x` faster/sweep).
- **Live cycle/step trajectory (`-74` cycles / `-1.56%`, `-2.1%` partial active cells, `12` fewer rad retries) + non-mesh variance (`-249.6 s` / `-2.44%`):** `hydro_s - mesh_s` (`FMM` + flux/slope/source) `2,200.2 -> 2,086.7 s` (`-113.5 s`, incl. `fmm_total_s 675.7 -> 656.7 s`), `radiation_s 1,955.4 -> 1,854.1 s` (`-101.3 s`, `retry_s 36.0 -> 29.8 s`), `commit_s 184.1 -> 140.1 s` (`-44.0 s`), `wake_s 427.4 -> 434.2 s` (`+6.8 s`), `suggest/prepare/sync/other -2.1 s`. Per-cycle normalized: `2.123 s/cyc` (`s56c`-adjusted `L56`) -> **`1.893 s/cyc` (`-10.8%` pure per-cycle gain)**.
- **Non-step wall (`wall - step_s`): `694.6 -> 616.7 s` (`-77.9 s`):** `snapshot_s 443.3 -> 440.6 s`, `checkpoint_s 17.9 -> 20.5 s`, `box_s 35.0 -> 35.4 s`, startup/initial Voronoi build & teardown `-78.2 s`. Peak RSS `2,382.2 MiB` (`+110.8 MiB` / `+4.9%`, median `1,787 MiB`, p95 `2,144 MiB`).

### Whole-run 6-snapshot 3D HDF5 physics audit (`physics_compare.py`, `snap_full_71..76.h5`) — UNCONDITIONAL PASS (`FLAGS: NONE`)
- **Logs (`t=50.001` vs `F51` / `L56_NODWELL`):** vs `F51`: `mass -3.55e-15`, `|P| -9.43e-5`, `E_hydro -1.45e-4`, `E_int -1.21e-3`, `E_rad +5.80e-4` (`+0.058%`!), `TDE_SINK +1.32e-3` (`dM/dt +1.24e-3`, `0.97x` repeat); vs `L56_NODWELL` (exact `t_sample_offset=0`): `mass -3.93e-14`, `|P| +1.63e-7`, `E_hydro +2.54e-7`, `E_int +1.52e-4`, `E_rad -4.02e-3` (`0.81x` repeat). Radiation positivity & solver stability (best of all runs): `exchange_failures=0`, `zero_scale_rows=0`, `positive_floor_failures=0`, `unexplained_pos_rows=0`, `matrix_certificate_violations 70 (-19.5% vs F51)`, `min_row_margin +83.7%`, `rad_failures 58 (-19.4% vs F51)`, `retry_s 29.8 s (-32.0%)`, `stderr_rad_max_iters 153 (-72.3% vs F51)`, `min_dt_indiv 8.9158e-4 (+0.91% vs F51)`. `FMM_DIRECT_ERROR` (101 samples): `rms_rel_mean 0.0979 (-0.70%)`, `p99_rel_max 0.4603 (-22.1%)`, `max_rel_max 0.7822 (-13.2% vs F51 / -51.1% vs F47/F47B)`.
- **All 6 full 3D snapshots (`snap_full_71..76.h5`, 0 NaN/Inf, 0 negative fields, all 8 comparisons `SNAPSHOT FLAGS: NONE`):** vs `F51`: `mass -2.89e-15..+1.33e-14` (`s76 -1.55e-15`), `E_rad -0.20%, -0.12%, -0.22%, -0.43%, -0.31%, -0.26%` (`0.52x` of `F47/F47B` `+0.50%` at `s76`), `radML1(rho/Erad/T)` `4.64e-4..7.71e-3 / 2.23e-3..5.71e-3 / 2.38e-5..1.75e-4`, `idML1(rho/Erad)` `0.222..0.523 / 1.737..2.199` matching/beating `F47/F47B`. Final `s76` direct vs `L56_NODWELL` (`dt=0.000000`): `volume 0.0`, `mass -3.66e-14`, `E_tot +2.51e-7`, `|P| +1.63e-7`, `com_r -7.26e-8`, `E_rad -4.34e-3` (`0.87x` repeat; vs `G50_GLOBAL` `-50.39%` vs `L56ND -50.18%` / `L55 -50.27%`); vs `L55`: `E_rad -2.50e-3` (`0.50x` repeat).
- **Shipping Wave 2B adoption (`rich_s57_20261207`):** Add `MADVORO_FLAT_LOCAL_TREE=1 MADVORO_FLAT_ROUTING=1 MADVORO_DELAUNAY_FAST=1 MADVORO_VORONOI_FAST=1` on top of the shipping Wave 2A (`s56c NODWELL`) env. Cumulative whole-run gain over `F47` (`16,220.6 s` / `4:42:05`): **`-7,378.3 s (-45.49%` `step_s`) / `-2h04m26s (-44.11%` wall)**; **`4.00x` `step_s` / `3.81x` wall vs `J1` (`M18G_GLOBAL`)**!
