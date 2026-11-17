# Serving campaign

Accepted objective: maximize the verified full-track serving score, targeting top five
and then first. Before S037, the protected serving baseline was S007 at **1.0477x**,
scored job `dbdc45f15a7f4581`; see `results/official/protected-best.json`. S037 is
now the own best at 1.4286x. No current rank is asserted. Existing Daytona credits only. The usage API reports a two-GPU quota,
but observed allocation admission enforces one total GPU. The user reported the
slot free on November 16 and resumed implementation. Use explicit H200 requests
and verify the returned GPU; never stop unrelated workloads.
On November 18, the user authorized one scored submission after S037's users16
check demonstrated a 1.434x indicative throughput ratio with TTFT, correctness,
and later-turn gates passing. The exact S037 patch completed full scoring as job
`77189fe684d04206` at **1.4286x**, improving on S007's 1.0477x by 0.3809x
(+36.36%). The CLI's serving leaderboard query returned hidden=true and zero
visible rows; the peer rank is not available until the serving track ends.
Earlier per-check permission statements below are historical.

## Current round (2026-11-17 through 2026-11-18)

**S037 passed its L16 check and entered the full scored ladder.** The check
`0edf98cc5d754bff` reports 1.434x indicative throughput at 16 users, first/later
TTFT ratios 0.72x/0.78x, passing correctness/later-turn gates and GPU memory
0.3 GiB below stock. It is not a full score. The same hash-pinned patch
(`e3c19dcffdee69c332ade96ef520555620f261cb44c7ab3583ee4709a3462860`) was
accepted once for full scoring as `77189fe684d04206`, then completed PASS with
score 1.4286x, above S007's 1.0477x. Correctness and later-turn gates passed;
all four score rungs are retained. The official leaderboard query still returns
hidden=true and zero peer rows, so no rank claim is available yet.
Evidence: `results/official/S037-check16-20261118/` and
`results/official/S037-scored-20261118/`.

**D036 strengthens S034's local evidence against S018 without changing code.**
Two H200 processes each passed16 coherent eight-ownership-map cases. Taking each
arm's maximum rank latency within each pair gives uniformM8 gains47.17/51.84%
and uniformM128 gains67.95/66.51%;13/14 scenarios clear the A/A envelope in both
processes. BalancedM1 loses2.54/2.63%. Shared/skewed gains are larger but their
synthetic frequencies cannot predict serving performance. One GPU ran ranks
sequentially; collectives, actual weights, interlayer cache pressure, router and
attention are excluded. Sandbox deleted, no new official request or polling.
This local diagnostic checkpoint was later superseded by the S037 official check
and full score summarized above.
Evidence: [D036 report](results/d036-critical-path-20261117.md).

**S035 small-call 128-row tasks are rejected.** Both fresh H200 processes pass
88 exact core cases and 26 timing cases, but M8 enclosing router loses2.7-2.8%
and all-local M8 loses22%, despite12.3-12.9% M1 router gains. The frozen <=64-route
form is closed without a threshold sweep or official request. Sandbox deleted.
S034 remains the best measured composite. Evidence: [S035 report](results/s035-followup-20261117.md).

Follow-up: **S034-grouped-fa3-reuse** preserves all 14 S029b source files and
adds only the separately tested FA3 scheduler reuse. Two fresh H200 processes
now reproduce 5.47-11.80% improvement in the measured 62-call attention sequence,
with 22 exact output/LSE lifecycle checks per process and scheduler preparations
reduced from 62 to two. This is an incremental component result versus S029b;
its inherited one-token MoE tradeoff remains. The production-source audit finds
the cached launch/defaults eligible; actual full-model runtime remains unverified.
**S034 users16 CHECK edcad6403c9a4bb5 was accepted once**, using one additional
check (two this round including S029b). No scored run or official result exists
for these candidates. Monitoring stays with the user; no polling or watcher.
Evidence: [S034 report](results/s034-followup-20261117.md).

**S033 small-call planner/gather fusion is rejected.** Two processes passed
96 exact-output cases and 19 timing cases each, but fixed route counts showed
repeated losses and the enclosing M1 router gain was only 0.057-0.149%.
No S033 official quota was used. Both follow-up run GPUs were deleted.
Evidence: [S033 report](results/s033-followup-20261117.md).

The active target is **gain better than S018**, with 2x/full-track top placements
the broader objective. S018's previously read users16 check `827ee8fe22654896`
passed with an indicative ratio of1.067x,13129.6tokens/GPU and18.4e2e-user rate.
That single-load check is not a scored-ladder replacement for protected S007.
A single user-requested verification on November17 at13:18:29UTC retrieved its
DONE/PASS terminal result and confirmed1.067x. Raw evidence now exists at
`results/official/S018-check16-20261116/terminal.json`; this resolves the earlier
provenance gap. Preserve its earlier local exact-output failure too. The1.665-
1.680x D036 figure is S034's local M128 gain over S018, not S018's serving score.

**S029b was submitted once for an official users16 CHECK**, job
`68250caff407446b`, accepted November 17 at 10:30:40 UTC. The result is unknown;
the user owns monitoring. One check was consumed, no scored submission was made.
Receipt: [S029b check](results/official/S029b-check16-20261117/request.json).

The exact artifact beat S018 in two H200 processes, each passing 47 cases.
The enclosing router/pooler/local-MoE sequence improved about 18% at M8,
44-49% at M128/M256, and 111-112% at M4096/M16384. These are component speedups
on one EP8 rank, excluding the EP collective, not a full-serving multiplier.
S029b replaces both local MoE GEMMs with a persistent grouped Hopper FP4 core,
preserves Marlin rounding boundaries and retains a single packed weight copy.
Numerical, real loading/reload, changed-input graph replay and memory gates passed.

The one-token mixed case regressed by about 4.2% in the second process
(+2.136us difference of arm medians; +1.115us median paired penalty);
empty-rank overhead also remains. The strict review rejected
the artifact. A separately recorded CHECK-only review accepted these bounded
under-3us costs because every active M>=8 and actual-router confidence interval
was positive in both processes. This exception does not authorize scoring or
claim a full-model pass. Both raw controller FAIL reports remain: a fresh SDK
client recovered the completed second process and verified remote hashes without
rerunning it. All run-owned GPUs were deleted.

Evidence: [recovered two-process report](results/S029b-run2-recovered.json),
[check-only review](candidates/S029b-hopper-grouped-deps/check-review-20261117.json),
[round report](results/s018-descendants-20261117.md). Live contract review found
only a changed rules summary; the prior snapshot is archived. Full-model
numerical, TTFT, memory and serving-performance gates remain pending.

S030's mixed regressions reject its current form. S030b repairs tile selection;
S031 enables out-of-window SWA slot freeing; S032 composes earlier finalize and
FA3 reuse changes onto exact S018. Those three remain source/CPU fallbacks without
GPU qualification, deferred while the measured S029b artifact awaits its check.

Rules: preserve readable source and one packed-weight copy; validate complete
stages, independent numerical oracles, changed-input graph replay and memory;
use two processes and30 paired blocks of at least20ms. Never infer a leaderboard
multiplier from these component timings. No official job watcher or polling.

## Previous round (2026-11-16)

The later four-lane validation and conditional FA3 integration are complete.
S027 is the current locally qualified next-check recommendation: two H200
processes, 44 exact backend lifecycle cases and 12 positive timing intervals
(5.35-11.83% over the measured attention sequence). S023 also reproduces BF16
finalize gains. S025 is rejected for complete-stage regression; S026 remains a
routing-dependent numerical diagnostic. S028 combines S023/S027 source but has
no exact-artifact GPU or full-model qualification. The final full CPU suite
passed 208 tests; all run-owned GPU sandboxes were deleted.
Details: [completed round](results/validation-round-s023-s026.md).

No new official quota was consumed. S027 is ready locally; remote staging did
not complete because the live-contract fetch timed out. The user owns OKC job
monitoring and explicitly requested no further polling. Do not start a watcher
or query the queued job unless asked. The last S018 observation was queued at
17:49 UTC; S007's protected official score remains 1.0477x.

### Earlier checkpoint

S017 passed its official check but did not demonstrate an improvement: the
single-load indicative ratio was 1.038x versus S007's earlier 1.0427x at 16 users.
These separate runs do not establish a paired regression or a new score.
The user explicitly requested one S018 users16 check before local GPU validation;
job `827ee8fe22654896` was accepted once and queued. Its receipt documents that
exception. S018-run1 failed its local exact-output gate before timing. S019-run2
passed numerical probes in one completed process but every complete-FC1 case
regressed by 2.3-6.7x latency; a connection error prevented the second process.
Both local sandboxes were cleaned. The tested S019 form is rejected, with no
FC2 integration or official submission. S020/S021 are deferred. No further
official request is authorized.
Current evidence and outcomes: [November 16 report](results/optimization-round-20261116.md).

## Historical implementation checkpoint (2026-11-15)

S018 corrects EP tile selection; S019 adds a transient-decoding grouped FC1 screen;
S020 adds opt-in target projection sharding; S021 implements experimental packed
DFlash verification trees. Source and CPU validation do not establish GPU correctness
or speed. The S019 allocation attempt failed before a GPU was created; there is no
timing or leaderboard delta. The complete FC1 screen must win before FC2 integration.
Details and remaining gates: [implementation report](results/optimization-implementation-20261115.md).

## Protected state

- Parent: serving preflight commit `4c87038`, official SGLang base `297e54fd105e974cdf401e5b4d20253a22c16f90`.
- Current own full-ladder best: S037, 1.4286x, job `77189fe684d04206`; see
  `results/official/protected-best.json`. Previous S007 result: 1.0477x.
  Component results cannot promote an official best.
- Source patch plus flags are the submission interface. No precision changes or omitted work.
- Full-model cache and external GPU rentals remain deferred. Sessions have a four-hour cap.

## Historical candidate decisions (2026-11-14 IST)

TIMING AUDIT RESOLVED: S001-run4, S003b-run2, S004-run3 and S007-run2 all pass
the enforced 20 ms protocol in two fresh processes. The bounded revalidation round
is complete. The approved 16-user S007 check `c8d9794b97264d9f` remains intact.
After explicit approval to "submit for score", the unchanged S007 patch was accepted
as scored job `dbdc45f15a7f4581` on November 14 at 17:15:33 UTC (22:45 IST).
It is queued as of 17:18:50 UTC; no official result or serving score exists yet.
The scored run covers concurrency 1/4/16/32. Today's quota is now scored 0 left,
checks 2 left. Its receipt-bound observer polls every 60 seconds. The broader goal
remains user-paused; no automatic further submissions or retries are authorized.
Submission evidence: `results/official/S007-scored-20261114/`.

| Candidate | Local evidence | Decision |
|---|---|---|
| S001 mapping fusion | S001-run4: corrected-duration two-process validation; exact mapping/arithmetic; six launches become one | Local survivor; S007 remains official recommendation |
| S002 local expert-count alignment | Two processes; small-batch regressions | Reject |
| S003 original sorted EP prefix | Identical-route arithmetic mismatch | Hold; repaired separately as S003b |
| S003b stable-grid sorted EP prefix | S003b-run2: corrected-duration two-process validation; exact checks; every measured interval positive | Local survivor; S007 remains official recommendation |
| S004 norm/router overlap | S004-run3: corrected-duration validation; exact checks and stream overlap observed | Local survivor; S007 remains official recommendation |
| S005b paired DFlash gather | Source checks only; two-GPU admission blocked | Unvalidated, defer |
| S006 mapping + norm | Built before prefix repair completed | Untested fallback |
| S007 mapping + norm + repaired prefix | Two processes; all 22 timing intervals positive; exact checks and all three paths verified | Strongest combined local candidate; official gate pending |
| S008 selector direct outputs | S008-run2: two-process exact/RNG pass; complete TP1 sampler +0.20–0.22% at batch1 and +0.61–0.62% at batch16; three copy launches removed | Local survivor; official gate pending |
| S009 target FA3 cache-store fusion | Repaired cast passes all65536 encodings, but S009-run2 still fails exact attention-stage comparison before timing | Reject this round; one repair exhausted |
| S010 draft cache-store fusion | S010-run2 passes exactness, but large ordinary prefill regresses; prefix append gains +3.05–3.64% | Reject; narrowed variant also failed promotion |
| S010b prefix-only draft cache-store | Exactness passes; prefix append +3.32–3.64%, but ordinary fallback still regresses | Reject this round; do not stage |

All gains are local component measurements. There is no official serving score or
known leaderboard position. The plan remains incomplete while official gates and
multi-GPU validation are pending.

## Implementation and evidence checklist

- [x] Pin source, image, rules, credentials and H200 runtime readiness.
- [x] Build paired whole-stage comparison, route proof and exact correctness checks.
- [x] Implement S001 mapping fusion; helper correctness and launch reduction observed.
- [x] Implement isolated S002 local-count alignment ablation.
- [x] Implement S003 certified sorted-prefix EP specialization and both C++ guards.
- [x] Implement S004 same-norm overlap on the existing router stream.
- [x] Implement S005 paired DFlash candidate gather with exact-ID bounds and fallback.
- [ ] Complete two-process H200 whole-stage validation for all five families.
- [ ] Complete two-H200 DFlash collective validation.
- [x] Validate the combination under the fully enforced timing protocol (S007-run2).
- [ ] Official candidate checks, each after individual user approval.
- [x] Submit unchanged S007 for scoring after explicit individual approval.
- [ ] Obtain a scored result and establish the protected official best.
- [ ] Final-day freeze and queued submission with deadline buffer.

## Approved extension: 2026-11-14 resource audit

Pratik approved implementation of the resource-audit plan while S007's existing
official check waits. This supersedes the earlier pause on new local component
experiments for these three new mechanisms only; it does not approve another
official check or scored run.

- S008-selector-output: write selector tokens, candidate IDs and probabilities
  directly into persistent outputs, preserving RNG and mixed sampling behavior.
- S009-fa3-kv-store: admit narrow FA3 decode/verify norm/RoPE-to-FP8 cache fusion,
  retaining both BF16 rounding points, exact cast semantics, HiCache waits and
  resolved full/SWA locations. Exhaust all 65536 BF16 input encodings for the cast.
- S010-draft-kv-store: direct BF16 materialization into the plain draft MHA pool,
  preserving physical addressing, per-request prefix commits and fallback paths.
- Implementation is isolated in separate worktrees; GPU allocations are sequential
  single-H200 runs. Two fresh processes and the existing 30-pair/20ms timing gate
  remain mandatory. Permit one evidence-backed correctness repair per family;
  reject unresolved arithmetic or valid nonpositive stage results without a sweep.
- Keep S007 and historical candidates intact. Combine only measured survivors;
  official validation remains separate and cannot be inferred from local gains.
- `python -m serving.watch_official results-directory` observes an accepted request
  every 60s without a total observation cutoff. It has an exclusive writer lock,
  validates job identity, parses nonzero-exit JSON, backs off transport errors,
  and preserves immutable terminal evidence. It cannot submit/cancel/withdraw.
- `prepare_official --users 1|4|16|32 --attempt unique-id` now writes a distinct
  preparation record and remote folder. It preserves previously submitted receipts
  and includes the exact flags and required working directory.
- Block verification is a no-op for greedy requests; suggested HiCache flags are
  already defaults; flag-only TBO/EPLB are incompatible. KPERM3 is not a direct port.
  No quota is budgeted to those suggestions in this round.

### Extension completion gates

- [x] Independent source candidates and paired whole-stage harnesses for S008/S009/S010.
- [x] Durable receipt-bound observer and separate future preparation records; tests pass.
- [x] S008 two-process exact/RNG/timing validation and profiler proof; exact artifact staged.
- [x] S009 bounded correctness repair and fresh GPU evidence: reject unresolved exactness.
- [x] S010 reviewed writer semantics and two-process evidence; broad and narrowed versions fail no-regression gate.
- [x] Record final local decisions and update repository reports; Obsidian capture follows the saved evidence.
- [ ] Observe S007 check and scored jobs to terminal results and extract official metrics/failure reasons.
- [x] Submit unchanged S007 for scoring after separate approval on November 14.
- [ ] Any subsequent official check or scored submission, only after separate approval.

Source implementation is not completion of the validation gates. An unresolved
official queue has no score; a rejected local candidate can complete its bounded
experiment without being a usable improvement.

## Measurement contract (all component rounds)

Use the pinned stock implementations and the complete changed local stage. Mapping and
Marlin tests use valid synthetic NVFP4 weights and one EP rank with 32 local experts;
these are component evidence, not a full-model score. Use 30 alternating paired timing
blocks of at least 20 ms, two fresh processes, graph replay with changed inputs,
strided/ragged cases and local/remote routing. Record profiler path evidence separately.
Stop a family after three valid comparable misses; bugs and platform failures are recorded
separately. No unchanged retry after a platform failure without evidence of recovery.

S001-run2 disproved the usefulness of an elementwise BF16 envelope under cancellation.
The harness now uses identical valid route tables for correctness-only arithmetic checks,
plus independent exact mapping/route-topology checks. Timings restore live routing and
retain all output differences and stock A/A controls; finite live outputs alone are not a
correctness certificate. Synthetic top-k routes must be unique. No candidate changes
arithmetic precision. Official token agreement remains pending after component screening.

## Experiments

- S001-run1: correctness failure at M=32 concentrated routing; no whole-stage timing.
  Mapping passed 50 exact checks; profiler six launches -> one; helper roughly 10.4 ->
  3.5 us. This is NOT a serving gain. Stock repeatability has not yet been diagnosed.
  GPU deleted, remaining=0. Official quota=0, leaderboard delta=unmeasured.
- S002-run1: Daytona HTTP 400 before allocation while S001 held an H200. No measurement,
  no candidate conclusion. Resource admission diagnosis required before retry.
  Remaining run-labelled sandboxes=0; official quota=0; leaderboard delta=unmeasured.
- S002-run2: same HTTP 400 before allocation after shortening the sandbox name.
  That disproves the name-length hypothesis. Stop concurrent allocations; retry only
  after the first sandbox is deleted, with sanitized API rejection detail recorded.
  No GPU allocated and no timing; official quota=0; leaderboard delta=unmeasured.
- S001-diagnostic: stock itself is not bit-repeatable on the concentrated synthetic case.
  Candidate/stock max error=0.001953125, mean=2.154e-7; stock/stock max=0.00390625,
  means=1.836e-7 and 2.709e-7. Mapped IDs are exactly equal. Generator included duplicate
  expert IDs, unlike actual top-k routing; fix this before performance conclusions.
  No whole-stage timing, no official result; cleanup remaining=0. Preserve the evidence,
  require exact mapping/route-table checks and separately characterize stock variability.
- S001-run2: with unique concentrated routes, mapping remained exact but the local floating
  envelope also failed. Candidate/stock max=0.00390625, mean=4.196e-7; stock/stock
  max=0.00390625, mean=6.618e-7. No whole-stage timing or official gain. The duplicate
  fixture was not the source of stock variability. Next: compare against identical route
  tables to isolate arithmetic; do not keep loosening a scalar relative tolerance.
  One H200 deleted; remaining=0, official quota=0, leaderboard delta=unmeasured.
- S002-run3: completed two fresh processes and 26 timing cells. 144 exact producer checks
  plus 16 exact identical-route stage checks per process. REJECT local-count alignment:
  M1 speedup=-4.83%/-4.54%, M4=-3.77%/-3.98%, M32=-0.80%/-0.94%, M64=-1.11%/-1.14%.
  M128+ mostly within noise or <0.1% gains. Sequential allocation worked. No official
  check warranted; leaderboard delta=unmeasured, OKC quota=0, remaining sandboxes=0.
- S003-run1: C++ specialization compiled and 144 producer tests passed, but exact
  arithmetic failed at M1 all-local routes even with identical route tables. Four
  live output elements differed, max=0.001953125; stock repeats were exact. HOLD/FAIL
  local correctness gate, no performance conclusion, not submission-ready. Do not
  conflate this with the earlier stock sorting variability. Schedule/compiled-kernel
  changes require diagnosis before reopening. Cleanup remaining=0; OKC quota=0;
  leaderboard delta=unmeasured.
- S003b is prepared, UNTESTED: use the generic EP kernel's register count for launch
  selection while executing the sorted-prefix kernel. Source evidence: `determine_exec_config`
  uses `cudaFuncGetAttributes().numRegs` to choose blocks/SM, which changes the FP32
  reduction partition. This is a specific unproven explanation for S003's mismatch,
  not a measured gain. Preserve S003's failed artifact; test S003b separately.
- S001-run3: LOCAL SURVIVOR. Both fresh processes completed, 50 exact mapping checks
  and 16 exact identical-route stage checks each; profiler confirms six mapping launches
  become one. Whole-stage speedup per process: M1 +11.50/+11.51%, M8 +5.84/+5.57%,
  M32 +3.24/+3.11%, M128 +1.53/+1.51%, M256 +1.12/+1.14%, M1024 +1.17/+1.12%.
  M4096/16384 small or inconclusive; no established regression. The M1 upper confidence
  tails are wide, so retain both raw paired traces; medians and lower bounds are positive.
  Local warm graph replay does not predict a serving score. Official token agreement and
  throughput remain unmeasured. Patch SHA256: 1101ee53a62c0cb74aba3e9d4f03871e05f6e9e37aff5097f18a473c48a7f81e.
  Stage this exact candidate for a separately approved users16 check. GPU deleted;
  remaining=0; official quota=0; leaderboard delta=unmeasured.
- S004-run1: incomplete due to a harness bug, not a candidate failure. M1/M4/M8
  whole router+local-MoE stage measured +5.77/+4.18/+2.99% with exact live outputs.
  At M16 stock's router accesses weight._version; synthetic weights had been created
  under inference_mode and lacked that counter. Construct router weights normally,
  as model loading does, then repeat the complete matrix. Partial gains are not a
  validated survivor. Cleanup remaining=0, official quota=0, leaderboard delta=unmeasured.
- S005-run1: BLOCKED before allocation. Although usage reports GPU quota2, the creation
  API explicitly says `Total GPU limit exceeded. Maximum allowed: 1.` This also explains
  the earlier concurrent single-GPU rejections. Two-H200 collective validation cannot
  run under the existing tier. User already declined a quota increase: do not ask again,
  rent external GPUs, or retry this unchanged. Zero GPUs allocated, remaining=0,
  official quota=0, leaderboard delta=unmeasured. The patch remains unvalidated.
- S005b replaces the untested DFlash draft for future validation: quantized heads use
  the global padded vocabulary bound for exact FP32 ID transport; if that bound is
  unavailable, keep the original two gathers. Dense heads retain the original bound.
  This prevents padded -inf columns at the 2^24 boundary from violating exact ID
  transport or causing ranks to choose different collective layouts. Static patch
  checks only; real two-GPU correctness/performance remain blocked by the same tier.
- S004-run2: LOCAL SURVIVOR, two complete processes after normal router Parameter
  construction. Eleven identical-route exact cases each; no input mutation; CUDA
  traces retained. Router+projection+local-MoE stage speedups: M1 +5.69/+5.80%,
  M8 +2.96/+2.86%, M32 +1.97/+1.88%, M128 +0.83/+0.85%, M256 +0.53/+0.57%.
  Large batches small/no established regression. Official correctness/score unmeasured.
  Combine with S001 only through a new stock-versus-combination test. Cleanup=0;
  official quota=0; leaderboard delta=unmeasured.
- S004-run2 trace audit: both saved eager CUDA traces show the same BF16 norm on
  main stream 7 overlapping router GEMMs on side stream 13 (82.94/84.32 us overlap
  at M16384). This proves the intended path executed. Profiler durations are not
  speedup estimates; paired graph measurements above remain the timing evidence.
- S006-map-norm combines only the two local survivors, preserving their exact patches.
  Its comparison toggles both the mapping helper and model method against stock.
  SHA256: d929b0e13af0987d8c94253ece90b2f19d34a3b7b52bbf7be63989120e39dfa9.
  UNTESTED until its own two-process run completes; separate gains do not prove additivity.

- S003b-run1: LOCAL SURVIVOR. Generic-EP register counts for launch selection
  resolved the observed exact-arithmetic failure in this test matrix. Both processes
  passed 144 producer checks and 16 identical-route arithmetic checks; profiler names
  confirm sorted-prefix EP kernels executed. Whole local MoE-stage gains: M1 +3.01/+3.16%,
  M8 +3.92/+4.00%, M128 +5.00/+4.87%, M256 +8.86/+8.85%, M1024 +10.44/+10.36%,
  M4096 +12.64/+12.54%, M16384 +14.30/+13.96%. Every paired 95% interval is positive.
  These are component gains, not a serving score. Cleanup remaining=0; OKC quota=0;
  leaderboard delta=unmeasured. Preserve both failed original S003 and this repair.
- With three isolated survivors now established, prioritize a single S007 combination
  over testing the intermediate S006 first. S006 remains an untested fallback artifact;
  do not infer its performance. S007 must compare all three changes against stock.

- S007-run1: LOCAL SURVIVOR. The combined patch passed two fresh processes with
  50 exact mapping checks and 11 identical-route stage checks each. All 22 paired
  95% intervals are positive. Full router/projection/local-MoE stage gains:
  M1 +14.86/+14.69%, M8 +9.49/+9.67%, M16 +10.06/+10.29%, M32 +6.91/+6.83%,
  M64 +6.42/+6.29%, M128 +7.01/+6.96%, M256 +10.30/+10.32%, M1024 +11.61/+11.50%,
  M4096 +11.60/+11.73%, M16384 +12.07/+11.38%. Traces show one fused mapping kernel,
  one norm overlapping the router, and both sorted-prefix EP GEMMs. Exact patch SHA256:
  8c365412a0dc25821509619924f4a1f97e2288acb21de53e0b8708b9ddeb82b2.
  Promote only to strongest local candidate, not official best. Stage for a users16 check,
  replacing the earlier mapping-only recommendation; individual permission still required.
  Run took 754s including build, tests and cleanup. Remaining sandboxes=0; OKC quota=0;
  leaderboard delta=unmeasured. S006 need not run unless this combined candidate fails
  official validation and an ablation is justified.

- Completion audit found shorter-than20ms blocks after random route mutation.
  S007-run1 minimum was9.617ms; S001-run3 reached4.793ms. This is a timing-protocol
  defect, not a candidate-code change or numerical failure. One initial calibration
  cannot guarantee later block length as the number of locally routed experts changes.
  The corrected harness retries both sides of the same paired input/order based only
  on elapsed duration, with a bounded retry count, and records every accepted duration.
  Staging now independently checks all30pairs per shape satisfy20ms. Four CPU regression
  tests cover route-cost changes, cross-rank minimum synchronization, invalid timers,
  bounded nonconvergence, and rejection of old short blocks. Revalidate exact S007 first.

- S007-run2: corrected-duration validation PASS. Same source patch as run1; two
  fresh processes, 50 exact mapping and 11 exact stage cases each. All 22 paired
  confidence intervals positive; all 1320 accepted stock/candidate blocks meet
  20 ms (minimum 20.006559 ms). Gains: M1 +14.80%/+14.77%, M8 +9.52%/+9.56%, M128 +7.02%/+7.12%, M1024 +11.69%/+11.12%, M16384 +12.51%/+12.30%.
  Source identity unchanged; cleanup remaining=0; OKC quota=0; leaderboard delta
  unmeasured. This resolves S007's timing hold and restores local-survivor status.
- Complete the same correction for retained isolated candidates with one run each:
  S001-run4, S003b-run2, S004-run3. This bounded validation round changes the timing
  protocol, not candidate parameters. Keep rejected S002 and failed original S003 closed.

- S001-run4: corrected-duration mapping validation PASS. Both fresh processes passed
  50 exact mapping and 16 exact stage checks; all 1560 accepted timing blocks meet
  20 ms (minimum 20.003712 ms). Whole local MoE gains: M1 +11.52/+12.10%,
  M8 +5.88/+5.79%, M128 +1.54/+1.47%, M1024 +1.11/+1.09%. Larger batches small or
  inconclusive; no established regression. M1 intervals retain wide upper tails;
  these are local-rank measurements, not serving gains. Timing hold cleared.
  Cleanup remaining=0; OKC quota=0; leaderboard delta=unmeasured.

- S003b-run2: corrected-duration prefix validation PASS. Both fresh processes passed
  144 producer and 16 exact stage checks; all 1560 accepted timing blocks meet
  20 ms (minimum 20.004128 ms). All 26 paired confidence intervals are positive.
  Whole local MoE gains: M1 +3.27/+3.18%, M8 +3.90/+3.92%, M128 +5.02/+4.85%,
  M1024 +10.93/+10.41%, M16384 +13.73/+14.05%. Timing hold cleared.
  Cleanup remaining=0; OKC quota=0; leaderboard delta=unmeasured.

- S004-run3: corrected-duration norm validation PASS. Both fresh processes passed
  11 exact stage checks; all 1320 accepted timing blocks meet 20 ms (minimum
  20.000608 ms). All 22 paired confidence intervals are positive. Router/projection/
  local-MoE gains: M1 +5.76/+5.70%, M8 +3.24/+3.27%, M128 +0.84/+0.82%,
  M1024 +0.46/+0.45%. Both traces prove one norm overlapping router kernels.
  Last retained isolated timing hold cleared. Cleanup remaining=0; OKC quota=0;
  leaderboard delta=unmeasured. Bounded revalidation round complete.

- 2026-11-14 13:46 UTC: Pratik approved ONE 16-user S007 check. Source hash,
  no-overrides flags, pinned base and current contract were revalidated. OKC accepted
  job `c8d9794b97264d9f`; initial status queued, result null. Exactly one submission
  attempt was made and one check consumed; 2 checks and 1 scored run remain today.
  Local patch SHA256 remains 8c365412a0dc25821509619924f4a1f97e2288acb21de53e0b8708b9ddeb82b2;
  record the separate server content hash from the API without treating it as the
  local file digest. Evidence: `results/official/S007-check16-20261114/`.
  Monitor this job; do not resubmit on a polling timeout. Further checks and any
  scored submission require separate approval. Leaderboard delta remains unmeasured.

## Official gates and deadline procedure

- 2026-11-14 15:33 UTC: prepared a separate users1 S007 record at
  `candidates/S007-map-norm-prefix/preparations/pending-opposite-load-20261114.json`.
  Exact patch/flags hashes and clean-base application verified on Instabox; live
  contract unchanged, account still2 checks/1 scored left. This is conditional
  preparation for the opposite-load gate, not a new official request. First await
  the already queued users16 result; then decide whether to request individual
  permission. Original users16 request/source and receipt remain unchanged.

- S010b-run1 (2026-11-14 15:17 UTC GPU completion; cleanup recovered later): both
  processes pass exactness and all1680 timing blocks reach20ms. Prefix enclosing
  append gains +3.348/+3.317% at8 tokens, +3.631/+3.637% at32, +3.461/+3.616% at128,
  and +1.662/+1.724% at512. Five prefix-cache kernels are removed in both traces.
  Ordinary1 materialize regresses -1.451/-1.226%, ordinary1024 -0.107/-0.365%;
  ordinary1 append has a tiny negative interval in process1. Reject the narrowed
  artifact too; close this local family without another iteration. Its ordinary
  callback path still invokes the modified generic kernel with DIRECT_STORE=False;
  it is not an entirely unmodified compiled stock path. No measured cause is claimed.
  Both GPU processes exited0 and JSON/log/trace files were downloaded before a
  Windows transient report-read PermissionError terminated the controller during
  cleanup. Preserved the interrupted snapshot, recovered run-label deletion and
  verified remaining=0. Controller now retries transient sharing errors and always
  reconciles allocations after observation failure; three regression tests pass.
  No benchmark rerun or new official quota; leaderboard delta=unmeasured.

- S010-run2 (2026-11-14 15:12 UTC): both processes PASS exactness:26 ordinary/prefix
  cache cases,4 fragmented high-address cases, forced-JIT and scale fallbacks,
  invalid masked suffixes and9 graph mutations each. All1680 timing blocks meet
  20ms. Prefix materialize +33–60%; enclosing append +3.050/+3.057% at8 tokens,
  +3.512/+3.487% at32, +3.306/+3.643% at128, +1.723/+1.739% at512.
  Both traces show five prefix-cache kernels removed (materialize8->3, append11->6).
  Ordinary4096 materialize regresses -0.315/-0.286%; enclosing append also has a
  tiny negative interval in process2. Broad S010 fails promotion. Narrow one variant
  to the measured prefix-commit mode; ordinary prefill keeps stock. This adjusts
  eligibility by runtime semantics, not a shape cutoff or parameter sweep. Require
  a fresh two-process validation of the narrowed artifact before promoting it.
  Cleanup remaining=0; OKC quota=0; leaderboard delta=unmeasured.

- S010-run1 (2026-11-14 15:07 UTC): import failure before numerical checks or
  timings. `maybe_detect_oob` is exported by `sglang.srt.utils.async_probe`, not
  the `sglang.srt.utils` package. The pinned memory-pool source verifies the proper
  import path. Correct only that import; kernel arithmetic/writer policy unchanged.
  Failed patch and manifest retained with run evidence. Cleanup remaining=0;
  OKC quota=0; performance/leaderboard delta unmeasured.

- S009-run2 (2026-11-14 15:04 UTC): repaired conversion passes all65536 BF16
  encodings, including both NaN signs mapping to0x7f; eight unchanged default
  policy cases pass. The following stock/candidate exact attention-stage check
  still fails before timing. The report does not identify which tensor/geometry
  differed, so do not invent a narrower diagnosis. The one correctness repair is
  exhausted: reject S009 this round, with no further GPU iteration. Cleanup
  remaining=0; OKC quota=0; performance and leaderboard delta unmeasured.

- S009-run1 (2026-11-14 14:57 UTC): exact CUDA BF16-to-FP8 encoding gate FAIL
  before timing. Mismatches start at input indices65409..65424 (negative BF16 NaNs,
  0xff81 onward). The implementation preserved NaN sign based on the Torch header;
  the actual Torch2.14.1+cu130 conversion differs. Use the one allowed correctness
  repair to match the measured device policy and rerun all65536 encodings. Keep
  this failed artifact's hash in the immutable run record. No performance or
  leaderboard result; cleanup remaining=0, OKC quota=0.

- 2026-11-14 14:55 UTC: S008's exact local-survivor artifact was staged and its
  patch/flags hashes and clean-base application verified on Instabox. Preparation
  `candidates/S008-selector-output/preparations/local-survivor-20261114.json`
  specifies users1 and a separate remote folder. It does not submit an official
  check. S007's users16 receipt remains intact. Account still has2 checks/1 scored
  run left; no additional permission has been requested or granted.

- S008-run2 (2026-11-14 14:52 UTC): both fresh H200 processes PASS. Each passes
  61 exact walk cases, 5 invalid-output checks, 3 CPU checks and 5 graph RNG checks.
  All 1920 accepted stock/candidate timing blocks across walk and full TP1 sampler
  meet 20 ms (minimum 20.062592 ms). Walk speedup is 45.2–59.7%; complete TP1
  sampler gains are batch1 +0.217/+0.198%, batch4 +0.076/+0.077%, batch8
  +0.223/+0.288%, batch16 +0.608/+0.618%, batch31 +0.485/+0.308%.
  Batch32 and47 confidence intervals cross zero; no established regression.
  Scope includes the real LM head, lattice and sampler with synthetic BF16 weights;
  it excludes the transformer and TP8 collectives. Both traces confirm three DtoD
  copy-engine launches removed: walk 1 compute kernel +3 copies becomes 1 kernel,
  complete sampler 17 kernels +3 copies +2 memsets becomes 17 kernels +2 memsets.
  At the profiled batch47 this removes 65,800 bytes of copies per call. Keep as a
  local survivor pending official gates. Candidate source hash unchanged from
  run1. Cleanup remaining=0; OKC quota=0; leaderboard delta=unmeasured.

- S008-run1 (2026-11-14 14:48 UTC): stopped before any timings because the new
  benchmark compared an empty view's null `data_ptr()` with its nonempty backing
  buffer. Correct the harness to compare the requested live views. Candidate
  source is unchanged; this is not a numerical or performance result. Evidence
  retained in `results/S008-run1*`; allocation deleted, remaining=0, OKC quota=0,
  leaderboard delta=unmeasured. Continue the same candidate with a new result ID.

- Current official state, 2026-11-14 14:02 UTC: the approved 16-user S007 check is
  queued as `c8d9794b97264d9f`. The CLI reports that it is waiting for an eight-H200
  node and scored runs have priority. No startup log or result is available yet.
  Exactly one check was submitted; 2 checks and 1 scored run remain for this UTC day.
  Monitor the existing job without resubmitting it. Other official runs still require
  individual approval. No further local repeats are planned; DFlash requires
  unavailable two-GPU capacity. The earlier approval requests below are historical.
- As of 2026-11-13 18:14 UTC, read-only OKC status reports 3/3 checks and 1/1 scored
  run left, reset 00:00 UTC. No serving priority. The track remains open.
- Refreshed 19:19:57 UTC: contract unchanged; still 3/3 checks and 1/1 scored left.
  Exact S007 hash and clean-base application verified on Instabox. A new permission
  question requests ONE users16 S007 check and replaces the earlier S001-only proposal.
  No reply or official run yet. Do not submit either candidate without the required approval.
- `python -m serving.report_experiment serving/results/<run>.json` reports per-shape
  paired deltas and labels official delta unmeasured. A stock-relative component ratio
  is never copied into the leaderboard score field.
- Only a candidate with two completed process reports, resolved correctness, repeatable
  gains and no established regression is eligible for official staging. Use
  `python -m serving.prepare_official <candidate> --evidence <run.json>` to upload the
  exact hash to Instabox and verify clean-base application. It does not call OKC.
- Ask Pratik for the specific prepared check: users16 for Marlin/norm, users1 for DFlash.
  Then the opposite load, after separate permission; reserve the third check for a
  justified repeat/high-risk combined winner. Each scored submission also needs permission.
- Preserve official response, artifact hash, selected flags and per-load ratios before
  promoting a best. If there is no scored result, protected serving best remains none.
- Combine only observed survivors, re-run local pair comparisons, then official-check
  the combination. Never infer additivity from separate component results.
- Deadline from live API: 2026-11-20 08:00 UTC /13:30 IST. Freeze by 2026-11-20
  02:00 UTC /07:30 IST (six hours early). At freeze, stop unvalidated changes and
  stage the strongest already validated artifact for the final individually approved run.
- No background submission has been scheduled. These future actions depend on measurements
  and explicit user permission; they are not completed by writing this procedure.
