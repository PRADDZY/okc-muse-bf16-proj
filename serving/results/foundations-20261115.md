# Serving foundations round — 2026-11-15

Objective: improve the protected S007 serving score toward a top-five finish.
Research is restricted to local source and machine evidence: no web search,
web fetching, memory lookup, or Obsidian reference. Implementation and GPU
screens are authorized. Each official check/submission still needs approval.

## Protected official result

S007 job `dbdc45f15a7f4581` passed at **1.0477x**. Ratios at 1/4/16/32 users
are 1.0704/1.0410/1.0427/1.0372. Correctness and later-turn gates passed;
no loads were excluded. The board is hidden, so no rank is asserted.
Exact evidence: `official/S007-scored-20261114/terminal.json` and
`official/protected-best.json`. The earlier check remains a separate job.

Every new candidate includes the exact protected S007 patch, SHA256
`8c365412a0dc25821509619924f4a1f97e2288acb21de53e0b8708b9ddeb82b2`.
Its local comparator is reconstructed S007, not pristine upstream. Reference
and installed candidate bytes are independently verified before importing them.

## Candidate lanes

| Candidate | Isolated mechanism | State |
|---|---|---|
| S012-fa4-strided-q | Preserve supported draft Q row stride instead of copying | Retained on configured path; included in S017 |
| S013-marlin-workspace | Reuse zero-restoring locks under explicit stream ownership | Held: correctness passes, performance unvalidated; excluded |
| S014-dflash-prefilled | Consume one-use provenance for an immediate preloaded verification | Rejected: repeated enclosing-stage slowdown |
| S015-fa4-no-final-lse | Honor an unused final LSE output while retaining split intermediates | Rejected: production batch1/32 regressions |
| S016-indexed-silu | Traverse local sorted routes and write original activation rows | Held: mixed results and incomplete replication; excluded |

Shared router streams were rejected statically: the model constructor already
assigns one shared stream to every MoE layer. The live router already emits
int32 IDs, so removing its apparent int32 conversion removes no work. Neither
idea receives a GPU run. No previously rejected alignment family is repeated.

## Gates

Sequential H200 allocations, two fresh processes, 30 alternating pairs, and
at least 20 ms per accepted timed block. Prove exact outputs and path execution
before timing. Helper-only timing rows are excluded from promotion. Preserve
all failures; one diagnosed repair is permitted, without a parameter sweep.
Official score and leaderboard delta stay unmeasured until another scored run.

The controlled test surface is synthetic single-rank work. It cannot certify
TP8 collectives, full-model tokens/TTFT, HiCache interaction, or serving score.
Combine only measured survivors; review each changed subsystem in the combined
artifact before proposing a 16-user check. S008 is an existing measured
addition, not a new experiment in this round.

## Infrastructure verification

- Parent reconstruction and tamper rejection integration tests pass.
- Candidate application explicitly disables Windows CRLF conversion.
- Existing observer/supervisor tests pass (11 tests with the new reference tests).
- FA4 reference dependencies are explicitly hashed and copied even when unchanged.
- Local reporting retains the comparator identity and separates helper timings.

GPU results and final decisions will be appended after each completed attempt.

## S013-run1 — correctness stop

H200 run `f812ed69b34f` compiled and passed 20 exact lock-reset cases, then
failed alternating graph output equality at iteration 10 before any timing.
No performance delta is available. Candidate and fixture diagnosis is pending;
this is not a measured regression or a promotion. Sandbox cleanup verified zero
remaining allocations. Official score remains 1.0477x; no quota consumed.
Evidence: `S013-run1.json` and `S013-run1/session-1.{json,log}`.

## S012-run1 — harness import stop

H200 run `60e1f8aca04b` reconstructed S007 successfully, then failed while
extracting the parent attention method: its TYPE_CHECKING-only `RadixAttention`
annotation was eagerly evaluated. No attention correctness or timing ran. One
scoped extraction repair is pending. Sandbox cleanup verified zero allocations.
No measured local or leaderboard gain; official score remains 1.0477x.

## Scoped harness repairs

S013's captured graphs referenced a scores tensor that the fixture did not retain.
A CPU lifetime reproducer proved that all three saved shapes lost that input;
the repaired fixture retains every captured input and adds a second parent graph,
unchanged-score checks, finite-output checks and workspace-lock diagnostics. The
original iteration-10 mismatch cause remains unconfirmed until the GPU rerun.
S013 and S016 candidate patch bytes are unchanged. S016 also receives this
changing-routing exact replay gate. Nine focused CPU tests pass.

## S014-run1 — REJECT

Both fresh H200 processes passed 56 correctness cases and traced exactly two
parent replay-input copies versus zero candidate copies. All 28 timed rows
regressed, with paired-median speedups from -49.559% to -42.124% versus S007;
every confidence interval stayed negative. Typical stage latency increased
from 87–116 us to 168–202 us. Host-wall measurements reproduce the regression.
The implementation adds eight tensor stamps per successful pair, including
caught version-counter exceptions for inference tensors; these are concrete
added costs, not individually timed attribution. No tuning retry is justified.
Raw evidence and reviewed summary are saved. Cleanup: zero remaining sandboxes.
Official score remains 1.0477x, leaderboard delta unmeasured, OKC quota used 0.

The FA4 harness repair preserves each extracted source module's future imports,
so TYPE_CHECKING-only annotations remain postponed. It also warms projections
and FA4 on the capture stream, matching the MoE harness. CPU reproduction of
the original annotation error, repaired extraction checks and 24 mocked path
checks passed; these establish wiring only. Candidate patch bytes and exact-byte
GPU correctness gates remain unchanged. GPU validation is still required.

## Composition infrastructure

Added deterministic parent-relative source composition with constituent hashes,
conflict rejection and unchanged launch flags. A composite declares all required
subsystem screens; the runner requires an explicit declared screen and cannot
silently use the old norm-only combined benchmark. Twenty-three focused tests
pass. No combined candidate has been selected or exported yet.

Independent S013 ownership review found that capture-stream identity alone is
not a replay mutex: replay uses the ambient stream. The serving scheduler sends
model forwards through one forward stream, and its graph-pool contract explicitly
forbids simultaneous prefill/decode replay. DFlash verification follows that
serial caller context. Candidate guards disable reuse for TBO, SBO and PDMux.
This supports the scoped serial-runner assumption; it is not a guarantee for
arbitrary external concurrent graph replay.

## S013-run2 — HOLD_UNVALIDATED

The same candidate passed 20 lock-reset cases and all 12 alternating routing/shape
replays after retaining scores. Independent parent graphs and candidate outputs
were exactly equal and finite; locks were zero before and after every replay.
The harness then rejected an inconsistent synthetic topology (`tp_size=8` with
attention/MoE factors still one) before timing. The allocated retry is consumed;
S013 is held without a performance claim or composition inclusion. This is a
fixture failure, not evidence of a kernel regression. Shared topology setup will
be corrected for S016. Cleanup verified zero allocations. Official score remains
1.0477x and no OKC quota was used.

## S012-run2 — LOCAL SURVIVOR

Both fresh H200 processes pass, with 24 exact output/LSE/cache correctness cases,
mutated graph input checks, compile-order checks and Q-copy removal traces.
All four enclosing QKV/norm/RoPE/cache/FA4/output-projection cases improve:

| Batch / context / split | Process 1 speedup | Process 2 speedup |
|---|---:|---:|
| 1 / 128 / auto | +9.987% | +10.491% |
| 16 / 2048 / auto | +7.457% | +7.474% |
| 32 / 4096 / auto | +4.367% | +5.002% |
| 2 / 4096 / 2 | +4.144% | +5.691% |

Every enclosing confidence interval is positive. Helper gains are excluded from
the promotion decision. Traces prove one Q clone/GPU copy removed per enclosing
call and five across five sequential fixture calls. No full-model, TP8 collective,
TTFT or serving-score gain is inferred. Raw evidence and summary are preserved.
Cleanup verified zero allocations. Official score remains 1.0477x; OKC quota 0.

Shared MoE fixture topology is now validated before any JIT work. Its metadata
consistently describes attention TP8 and EP8 rank 2 owning experts [64,96).
No distributed process group is constructed; measurements remain single-rank
synthetic stages. CPU tests execute the pinned runtime topology validator,
reproduce the old invalid override and verify corrected nesting/restoration.
Eleven tests pass. This repair is staged for S016; S013 remains held.

## S015-run1 — REJECT

Both fresh processes passed exact correctness, including explicit final-LSE
omission with required-LSE/split intermediates preserved. Attention-only helper
speedups were positive, but enclosing stages regressed reproducibly at batches
1,16,32: process 1 -2.068/-0.634/-0.896%; process 2 -1.310/-1.200/-0.939%.
All those intervals were strictly negative. The split-2 enclosing case was mixed
(+0.571%, then -1.259%). Reject: helper gains do not qualify as serving evidence.
No scoped retry is justified by a valid performance regression. Cleanup zero;
official score remains 1.0477x, leaderboard delta unmeasured, OKC quota used 0.

## Production-path audit — FA4 verdicts held for revalidation

Independent review recomputed S012's paired medians, AB/BA directions and raw
trace attribution: only the Q-copy kernel disappears. The draft caller reaches
the guard. However, the harness timed causal attention. Existing local/Daytona
cache lacked the draft config (the CPU-only inspection sandbox was deleted).
The user explicitly authorized one pinned config fetch; no other web fetch or
search was used. Its exact bytes and provenance are saved under snapshots.

Pinned DFlash2 config SHA256:
`2f88d111418b4018678b8a80ed0bdf83c14b0e395cd6cc163153bce4dd8ba0ae`.
It confirms hidden8192, head128, global Q64/KV8, five layers, noncausal attention
and sliding_window2048. The source converts this to backend window(2047,2047).
S012's positive causal result and S015's negative causal result remain valid
only for that tested workload. Both final decisions are held until the actual
configured path is revalidated. Neither is selected into a combined artifact.
This is a workload correction based on new model evidence, not a parameter sweep.

Official preparation now requires one qualifying exact-artifact report for every
composite subsystem. Cached-contract mode honors the no-web-fetch constraint and
explicitly records that live contract/open state was not verified. Thirteen tests
pass; no official check or submission has been requested by this tooling work.

## S016-run1 — HOLD_MIXED_INCOMPLETE

First process passed 81 bitwise activation cases, 12 changing-route/shape graph
checks, 16 fixed-route stage cases and all29 timing rows. Enclosing results are
mixed: local m1 -2.16%, router m4 -1.96%, router m16 -0.34%, local m32 -0.45%,
while router m32 +4.85% and m1024–16384 stages roughly +0.8% to +2.4%.
Each cited interval excludes zero. Natural routing can reorder BF16 reductions;
exact comparisons use identical routing tables, with finite live-route timing
checks separately reported. A DaytonaConnectionError occurred after process1,
with no second-process result collected; this is incomplete replication, not two-process validation.
Candidate excluded from composition. No unchanged rerun is justified by these
mixed first-process results. Cleanup verified zero sandboxes. Official score
remains1.0477x; leaderboard delta unmeasured and OKC quota consumed0.

The corrected FA4 harness now pins exact draft config bytes and invokes the real
model attention resolver for all five layers. Timed production cases use
noncausal SWA window(2047,2047), page1/NHD, automatic splits, and no supplied
output buffer. Actual CuTe arguments and parent/candidate Q strides are asserted.
Forced split2, causal/page128 and supplied-output cases remain stress validation;
forced split2 timing is excluded from promotion. Candidate patch bytes unchanged.

## S012-run3-production — first process PASS, replication interrupted

Actual noncausal SWA2048/page1 process1 passed 30 exact geometry cases, graph
mutation, compile-order and trace gates. Production enclosing speedups were
+12.065% (batch1), +7.378% (batch16), +4.687% (batch32), each interval positive.
The Windows controller hit WinError5 replacing its JSON report, including its
cleanup-phase write. The independent supervisor deleted the H200 successfully.
Process2 has no collected result. Preserve process1 byte-for-byte, repair atomic
report publication, and run only the missing seed1302 with the identical benchmark
and candidate; no performance parameter is changed. Official score remains1.0477x.

Controller recovery adds bounded atomic JSON publication (unique sibling files,
up to1.9 seconds shared retry budget) and strict incomplete-run resumption.
Resumption requires the same candidate hash, image/base/parent, model fixture and
benchmark/setup hashes, verified cleanup, seed1301 PASS and complete trace/log
files. It copies original evidence bytes with provenance and launches only
seed1302. The controller hash may differ; benchmark code may not. Thirty-five
reporting/resumption/supervision/preparation/reference tests pass.

## S012-run4-production — LOCAL SURVIVOR on configured path

The missing seed1302 process passed; seed1301 evidence was preserved unchanged
from run3, with source-report and per-file hashes recorded. Both independent H200
processes pass exact checks and trace Q-copy removal on noncausal SWA2048/page1.

| Production batch / context | Seed1301 | Seed1302 |
|---|---:|---:|
| 1 / 128 | +12.065% | +12.720% |
| 16 / 2048 | +7.378% | +7.358% |
| 32 / 4096 | +4.687% | +4.520% |

All production enclosing intervals are positive. Helper/forced-split stress
rows are excluded from promotion. Candidate S012 is now retained for composition;
its patch has not changed since the original build. Cleanup zero, official score
still1.0477x, no inferred leaderboard gain and no official quota consumed.

## S015-run2-production — REJECT on configured path

Both actual noncausal SWA2048/page1 processes pass exact correctness. Production
enclosing speedups at batch1/16/32 are -1.798/+0.513/-0.274% and
-1.324/+0.473/-0.495%, respectively. All intervals exclude zero. The batch16
benefit does not justify repeated regressions at1/32. No shape-specialized tuning
or parameter sweep is introduced. Cleanup zero; official score remains1.0477x.

## S017 combined artifact

Composed exact S007 plus retained S008 selector-output and S012 strided-Q changes.
Required validation families are selector and fa4_q. S013,S014,S015,S016 are
excluded. The same full patch will receive both subsystem screens against S007;
no norm-only combined screen is used and no official run is authorized yet.

## S017-selector-run1 — combined sampler PASS

The exact S017 full patch passed both fresh H200 selector processes against S007.
Complete TP1 sampler speedups at batch16 are +0.702% and +0.734%; batch1 is
+0.177% and +0.200%. No enclosing interval is strictly negative. All existing
exact output, tail, invalid-output and graph/RNG checks pass. This validates one
required subsystem of S017; attention validation is still required before staging.
Cleanup zero. Official score remains1.0477x; leaderboard delta unmeasured, quota0.


## S017-fa4-run1 ? combined attention PASS

The exact S017 full patch passed both configured noncausal SWA2048/page1 attention
processes. Enclosing speedups at batch1/16/32 were +10.743/+7.455/+4.866% and
+10.804/+7.027/+4.538%. Every production interval is positive. Exact complete-cache,
output, LSE, mutated replay and Q-copy attribution gates pass. Both required S017
subsystems now qualify on the same patch hash. Cleanup zero. Official score
remains1.0477x; there is no measured leaderboard delta and no quota was consumed.


## Final local milestone and official preparation

S017 patch `f5e96c103724624aa7824e96ad3f62233a5005c2a6def7557cf4a6b7f800d7d9`
is staged at Instabox with matching patch/flags hashes and a clean pinned-base
`git apply --check`. Both declared subsystem evidence reports are bound into
`candidates/S017-s007-selector-fa4q/preparations/20261115-S017-users16.json`.
Preparation uses the cached contract (no new rules fetch); live contract/open
verification is explicitly false. CLI account status confirms3 checks and1 score
remaining. Status: awaiting separate user permission for one16-user check.
No official quota consumed; protected S007 score1.0477x unchanged. Top-five rank
is not established. All allocated experiment/config-inspection sandboxes were
confirmed deleted. Reports, traces and uploaded scripts preserve raw-byte hashes
across Windows Git checkouts; numerical evidence was not rewritten.


## S017 official check accepted

The user approved one 16-user check. On November 15 at 06:57 UTC, OKC accepted
S017 as job `e6e60e95e0424080`. Only one submission attempt was made. Read-only
reconciliation confirms mode `check`, board `serving`, status `queued`, and
server content hash `50b1f0a3c5c73fbe17f0db2942f9395285476a22f0f8bcd89d1cc8a7e8aa25b0`.
The exact approved patch/flags hashes are preserved in
`official/S017-check16-20261115/request.json`, alongside submission output and
before/after account status. One check consumed; two checks and one scored run
remain before the November 16 00:00 UTC reset. Read-only monitoring polls every
60 seconds and preserves the terminal response. No retry or scored run is
approved. Official S007 score remains 1.0477x; S017 full-serving performance and
leaderboard delta are not yet measured.
