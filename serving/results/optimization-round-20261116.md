# Serving optimization round - 2026-11-16

## Protected result and comparison

The protected full-track score remains **S007: 1.0477x**, scored job
`dbdc45f15a7f4581`. No current leaderboard rank was refreshed, and no new score
gain is established. Source of truth: [protected-best.json](official/protected-best.json).

S017's saved users16 check is terminal and passes correctness and later-turn
checks. Its **1.038x indicative same-load ratio is not a scored result**. S007's
users16 scored point was 1.0427x: the cross-run comparison is approximately
**-0.45%**, without a paired candidate-versus-S007 confidence interval. This
does not justify promoting S017. Evidence:
[S017 terminal](official/S017-check16-20261115/terminal.json).

## Authorization and official receipt

The user resumed the S018-then-S019 local plan, then explicitly authorized one
S018 users16 OKC check before its planned Daytona qualification. This is a
documented exception to the local-evidence staging gate, not a claim that the
candidate already passed local tests. It authorizes neither a scored run nor
additional official checks.

- Candidate: `S018-ep-tile-correction`.
- Patch SHA-256: `7207378a7d17ad1e5e6344cb00f9b5082d0f8e903172b5b5da8a5407368dcf60`.
- Flags SHA-256: `83a26048e0200bafd32f4c575fb175caa64cd7a52f86f8a9ba577cbccf9953e2`; no overrides.
- Exactly one submission attempt; job `827ee8fe22654896`, mode `check`, users16.
- Saved observation **2026-11-16 15:01:23 UTC / 20:31:23 IST**: **queued**, result null.
- Saved account observation at 15:01:26 UTC: two checks and one scored run remain;
  daily reset 2026-11-17 00:00 UTC. Quota availability is not authorization.
- Receipt milestone `2d4c109` was pushed. The user monitors the official job;
  no new watcher, retry, cancellation, or second submission is part of this report.

Evidence: [request](official/S018-check16-20261116/request.json),
[saved status](official/S018-check16-20261116/status-latest.json),
[account snapshot](official/S018-check16-20261116/account-after.json).

## Rules review

The saved 15:00 UTC contract review records a change to `rules.summary`.
The current summary explicitly requires lossless work relative to stock SGLang,
permitted launch-flag changes only, at most 2 GB additional GPU memory per GPU,
TTFT at most 2x stock at every load, and a reviewable SGLang-style patch that
does not special-case challenge workloads/load levels or break other models/GPUs.
Readable source remains mandatory. The pinned base, allowed source directory,
model-loader exclusion, 400 KB patch cap and 400-character added-line cap remain
in force. Reworded summaries are not permission to change model computation.

Evidence: [reviewed contract](official/S018-check16-20261116/contract-reviewed.json),
[saved original contract](../snapshots/contract.json). Public rule reference:
https://openkernelchallenge.dev/api/v1/serving. This report performs no new web/API fetch.

## Local execution and remaining gates

**S018-run1 failed its predeclared local numerical gate before timing.** It ran
on one verified NVIDIA H200 with 143771 MiB. All 80 alignment/topology checks
passed; 43 canonical checks were recorded, including the failure:

| Failing case | Result |
|---|---|
| Routing / tokens / iteration | All-local / M=32 / 0 |
| Parent / candidate M tile | 16 / 8 |
| Parent A/A control | Exact |
| Parent versus candidate | 230 unequal BF16 elements |
| Maximum absolute difference | 0.00390625 |
| Mean absolute difference | 1.2613081707968377e-06 |
| Finite outputs | Both parent and candidate |

Decision: **LOCAL_NUMERICAL_GATE_FAILED**. Source is unchanged. No timing cases
ran, so there is **no measured speed or leaderboard delta**. This local exactness
failure does **not** establish an official correctness failure. The already
submitted official job remains last-confirmed queued and has not been cancelled.
Cleanup completed at **15:09:13 UTC / 20:39:13 IST**, with zero run-owned sandboxes
remaining. Evidence: [session report](S018-run1/session-1.json),
[controller](S018-run1.json), and [decision](../candidates/S018-ep-tile-correction/decision.json).

**S019-run2 is rejected for complete-FC1 regression in its completed first
process.** The exact patch is
`297b0b82510c11e9181481f54485383c7f992fcb6e4bd40563da19adac12b039`.
Eight exact decoder cases, two exact underflow probes (dense **8.0**, sparse
**0.001953125**), and 20 bounded numerical checks (four small plus 16 captured
real-K/window checks) pass. Six additional timed full-N checks establish finite
outputs only; they do not prove full-model correctness.

All eight timing rows completed, including two parent A/A controls. All **480
arm timing blocks meet 20 ms**. Every one of the six complete-FC1 candidate
configurations loses to S007:

| Tokens | Output width | S007 FC1 (us) | S019 FC1 (us) | Paired speedup |
|---:|---:|---:|---:|---:|
| 4096 | 128 | 1220.124 | 7926.121 | -84.637% |
| 4096 | 64 | 1201.208 | 8068.583 | -85.164% |
| 8192 | 128 | 2197.918 | 8444.027 | -73.894% |
| 8192 | 64 | 2219.435 | 8845.680 | -75.141% |
| 16384 | 128 | 4177.101 | 9505.811 | -56.085% |
| 16384 | 64 | 4161.469 | 10348.784 | -59.975% |

The six configurations take about **2.3x to 6.7x** the parent's latency. Paired bootstrap
intervals for all six configurations are negative. Parent A/A speedups are
-0.142% at M4096 and +0.002% at M16384; those controls do not turn the candidate
regressions into a promotion result.

The controller subsequently ended **FAIL / DaytonaConnectionError**, before a
second-process result. Replication is incomplete; preserve the valid completed
first-process measurements **for rejection only**, not two-process qualification.
Decision: **REJECT_COMPLETED_PROCESS_FC1_REGRESSION**. No FC2 integration, official
S019 run, allocation retry, or repeat of this losing form follows. Cleanup
completed **15:21:20 UTC / 20:51:20 IST**, zero run-owned sandboxes remaining.
The earlier `S019-run1` was only an allocation failure.
Evidence: [session](S019-run2/session-1.json), [controller](S019-run2.json),
[summary](S019-run2-summary.json),
[decision](../candidates/S019-prefill-grouped/decision.json).

1. Keep S018's failed numerical evidence and unchanged artifact; do not relax the
   declared gate or promote it based on unmeasured speed. No repeat is recorded.
2. Record S018's official terminal result when supplied; do not compare a
   single-load indicative check directly with the full-track geometric score.
3. Close this S019 form on its complete-FC1 losses. Do not integrate FC2, submit
   it officially, or retry allocation to complete a losing two-process run.
4. Preserve S007 until an individually authorized scored run establishes a better
   full-track result. Top-five placement remains unverified and incomplete.

S020 and S021 are outside this resumed S018/S019 execution scope. This reporting
task does not resume tree development, allocate GPUs, or spend official quota.

## Result updates

- Root's completed CPU test discovery: **153 tests PASS in 13.422 seconds**.
  This validates source/test contracts only, not GPU numerics, performance,
  full-service correctness, or a leaderboard gain.
- The earlier S018 `cicc`/`ptxas` dependency work preceded the numerical failure
  above. Infrastructure progress is not a performance result.
- Earlier source/evidence milestones `2c4aac2` and `f81f232` were pushed by the
  root. The final report/result commit is pending at this capture.
- This local S018/S019 round closes without an improvement to protected S007
  **1.0477x**. Only the already-submitted S018 official check remains unresolved,
  last-confirmed queued; no official status refresh occurred after that initial
  observation, and the user monitors it. No background monitoring was
  started by this reporting task, and no new official run is authorized.
