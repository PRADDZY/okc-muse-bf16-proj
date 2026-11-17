# S018 descendant campaign — November 17, 2026

Target: a measured gain over exact S018, with the broader goal of a 2x serving
score and top positions. S007 remains the protected scored result at1.0477x.
S018's previously observed users16 check passed at an indicative1.067x; this is
not a full-ladder score. The user authorizes a check after correctness and a
repeatable complete-stage H200 gain. Scored runs remain separate. The user owns
official monitoring; this campaign does not poll official jobs.

## Completed attempts

| Attempt | Result against S018 | Decision |
| --- | --- | --- |
| S029-run1 | No allocation: cached SDK OAuth expired. CLI refresh succeeded. No timing. | Infrastructure failure; source unchanged. |
| S029-run2 | H200/source attested; CUDA compilation stopped at missing post-pin `ptx/async.cuh`. No arithmetic or timing result. GPU deleted. | S029b imports only the required host TMA helper. |
| S030-run1 | One completed process passed route/oracle/replay gates,35 timing rows. Controller connection failed before a second process was recorded. GPU deleted. | Reject this form's mixed-routing regressions; one bounded S030b repair. |

S030 complete local MoE results from process1, seed1301:

| Tokens | Mixed speedup | Concentrated speedup | All-local speedup | Router/pooler/complete MoE |
| --- | ---: | ---: | ---: | ---: |
|32| -6.08% | +96.80% | +26.25% | -5.61% |
|64| -5.77% | +120.51% | +77.25% | -5.61% |
|128| -3.97% | +138.51% | +96.81% | -5.06% |
|256| -0.32% | +37.62% | +27.41% | -0.36% |
|1024| -14.00% | -11.91% | -13.68% | -10.50% |

These are paired component speedups, not leaderboard deltas or two-process
qualification. Exact intervals and timing members remain in
`S030-run1/session-1.json`; do not discard losses or promote concentrated-only
results. Official score and leaderboard delta are unmeasured; quota consumed0.

## Current candidates and gates

- S029b replaces both quantized MoE GEMMs with a grouped Hopper core. It retains
  processed Marlin BF16 operands, both accumulator/global-scale rounding
  boundaries, one-round FP32 SiLU, and existing Muse norm/combine. Source is
  readable; the WGMMA compiler hazard guard is retained. Source lineage and
  hashes are in its manifest. Its H200 run is in progress at09:57UTC: sparse and
  dense subnormal probes are exact, independent stage oracles pass, actual
  constructor/full load/reload checks pass. Full-layer codes/scales remain
  905,969,664bytes; measured conversion overhead is1,149,338,624bytes. No timing
  gain is claimed yet. Full-model correctness is untested.
- S030b corrects the diagnosed tile mismatch: S018 chooses8/8/8/16/48 for the
  above five token counts, whereas S030 forced16/32. The new small tile preserves
  the parent's small choice; the large tile never drops below the parent's.
  Actual per-expert counts still choose buckets. Histogram/packing is fused to
  one launch. All35 timing cells remain, with additional BM48 numerical and
  padding tests. Source/CPU gates pass; H200 result pending.
- S031 removes only Muse's forced-False default for out-of-window SWA freeing.
  Real cache/allocator/HiCache lifecycle tests are implemented, including both
  trees, exact KV bytes, abort/reuse, transfers and recomputation counts. Eight
  CPU tests pass; GPU lifecycle/performance is untested.
- S032 composes exact S018 with byte-identical S023 BF16 finalization and S027
  FA3 scheduler reuse. Six CPU composition tests pass. The exact combined
  artifact needs both H200 subsystem comparisons before an official check.

The run controller now has bounded retries for transient read/connection
failures. Retried benchmark launches use a persistent atomic remote lock so a
lost response cannot start a second copy or overwrite the first exit status.
Allocation is never retried this way. Twelve focused CPU tests cover concurrent
launch, response loss, quoting and nontransient authentication failures.

## 10:07 UTC / 15:37 IST checkpoint: S029b first process completed

S029b-run1 seed1301 finished PASS with 47 timing cells. Independent numerical
checks, exact dense/sparse underflow probes, and production constructor/load/
reload checks passed. At full-layer H4096/I4096/E32, packed codes/scales occupy
905,969,664 bytes with no retained checkpoint tensors; initial conversion extra
peak is 1,149,338,624 bytes. This is a measured layer fixture, not a complete
model memory-budget certification.

| Complete router/pooler/local MoE | Paired speedup over S018 | Paired 95% CI |
| --- | ---: | --- |
| M8 | +17.787% | [11.709%, 18.350%] |
| M128 | +47.766% | [46.578%, 48.819%] |
| M256 | +43.947% | [42.230%, 45.351%] |
| M4096 | +111.975% | [110.458%, 114.207%] |
| M16384 | +111.101% | [110.330%, 113.351%] |

Keep the limitations and losses alongside these gains. Local M1 mixed is
inconclusive: median -3.971%, CI [-4.322%, +10.826%]. Empty-rank all-remote
M1 loses -3.213%, about +0.480us, and M256 loses -7.353%, about +1.750us.
These are paired component results, not a 2x serving score or a leaderboard
improvement. No official quota has been consumed.

The controller failed with DaytonaConnectionError while starting the second
process, after preserving completed seed1301. S029b-run1 ended at10:00:12UTC
with zero run-owned sandboxes remaining. S029b-run2, started at10:03:06UTC,
resumes the immutable completed first process and runs ONLY seed1302 on a fresh
H200; its local controller is RUNNING at this checkpoint. The runner now uses
bounded transient read retries, an atomic at-most-once guarded launch, and a
separate remote session per process. No completed second-process claim is made.

Sources: `S029b-run1/session-1.json`, `S029b-run1.json`, `S029b-run2.json`.
Source commits 50ba31c, 43a224f and 6e23719 were pushed. S030's mixed regressions
remain rejected; S030b has 8 CPU tests, S031 has 8 and S032 has 6, with their
GPU qualification still pending. Conditional official-CHECK authorization is
unchanged: require correctness and repeatable complete-stage gain over exact
S018. Scored submissions remain separate; the user owns official monitoring.

## 10:30 UTC / 16:00 IST milestone: recovered replication and accepted CHECK

The second S029b process completed PASS, 47 cases, exit0. Its controller again
lost the Daytona proxy connection, but a fresh SDK client recovered the complete
seed1302 artifacts, verified their remote SHA-256 hashes and deleted the run
GPU. Zero run-owned sandboxes remain. No benchmark was rerun. Original FAIL
reports stay unmodified; `S029b-run2-recovered.json` binds those reports, remote
hashes and immutable completed seed1301 to the recovered two-process evidence.

| Complete router/pooler/local MoE | Seed1301 speedup | Seed1302 speedup |
| --- | ---: | ---: |
| M8 | +17.787% | +18.143% |
| M128 | +47.766% | +49.247% |
| M256 | +43.947% | +44.699% |
| M4096 | +111.975% | +110.804% |
| M16384 | +111.101% | +111.220% |

These remain paired complete-component gains over S018, not a serving score.
The one-token mixed tradeoff did not disappear: seed1301's CI crosses zero,
while seed1302 is -4.235%, CI [-6.820%, -3.994%], approximately +2.136us latency.
Empty-rank overhead also remains documented. The original strict review REJECT
is preserved in `../candidates/S029b-hopper-grouped-deps/strict-review-rejected.json`.

A separate explicit CHECK-only review accepted the bounded <3us one-token and
empty-rank costs, with unchanged correctness, positive confidence bounds for
all active M>=8 cases and all router cases. This is an evidence-review exception
for one full-model check, not a strict non-regression pass, scored-run approval
or official promotion. Review: `../candidates/S029b-hopper-grouped-deps/check-review-20261117.json`.

The live pre-check contract review found only `rules.summary` changed; base,
image, launch, flags, rungs and minimum CLI were unchanged. The old snapshot was
archived and the updated summary reviewed. Full-model numerical, TTFT and memory
gates remain the official check's responsibility. Evidence:
`S029b-contract-review-20261117.json`.

Exactly one users16 CHECK was accepted at2026-11-17T10:30:40.157734Z as job
`68250caff407446b`, patch SHA
`cb10cc4d8792708319f4c398b5640e55f320b6d02780a7c248473e63272a5193`.
Receipt: `official/S029b-check16-20261117/request.json`. One check consumed;
scored=false, official_score=null. No status poll or watcher was started: the
user owns monitoring. Acceptance is not a passing check result.

Protected scored S007 stays1.0477x; S018 remains preserved. No official score or
leaderboard gain is established. S030b/S031/S032 remain CPU/source fallbacks,
without GPU speed claims. Latest pushed milestone is a76466d; the receipt and
this final capture await the coordinator's final commit.
