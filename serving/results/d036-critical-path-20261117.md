# D036: coherent eight-partition local-compute diagnostic

Source milestone781cb96. This diagnostic uses the unchanged S034 patch
8e56ac729ac956684110f95bd9f97a6c55d02c993cd914018f329f6d5d8f9684 against exact
S018 patch7207378a7d17ad1e5e6344cb00f9b5082d0f8e903172b5b5da8a5407368dcf60.
S007 remains the protected scored artifact; S035 stays rejected.

The previous rank2-only measurements did not establish the eight-rank local
completion time on the same global routes. D036 retains eight distinct local
32-expert weight fixtures, assigns each its true ownership map, and freezes
shared inputs/scores/distinct top-eight IDs across all rank pairs in a trial.
For each trial, take the maximum separately within each arm, then bootstrap
paired speedups. Never take the maximum of medians, treat ranks as independent
samples, or force both arms to use the same winning rank.

Coverage: M1 maximum ownership counts1..8; M8/M128 uniform, six-of-eight-routes
skewed to one rank, and shared-eight-experts scenarios; two S018 A/A controls.
Thirty pairs per scenario, >=20ms per rank/arm, two fresh H200 processes.
Rank timing order rotates independently of randomized heavy-rank assignment.
Each block records routes, counts, all rank timings and independent maxima.

Five CPU ownership/aggregation contracts and twelve existing timeout/runner
checks pass. Independent code review finds no blocking map/pairing issue.
The actual GPU map is checked against the global-ID ownership formula; empty
ranks must output exact zero. Local and FP32-summed cross-arm results use the
existing1% relative-L2 diagnostic budget, not an official model tolerance.
New independent probes cover FC1K256/4096 withI128 and FC2K128. Full geometry
FC2K4096 uses cross-arm validation here; independent full-geometry FP64 evidence
comes from the unchanged S029b source's previous validation.

Limits: one H200 runs ranks sequentially with synthetic weights/routes and warm
repeated graph replay. The result excludes collective communication, concurrent
GPU effects, interlayer cache pressure, attention, router/projection and full
serving. Scenario frequencies are unknown. A positive diagnostic cannot promote
an official score or reverse a full-model numerical failure.

Budget: one diagnostic plus one identified harness repair. No kernel changes,
S035 dispatch-threshold sweep, new official request, job polling or scored run.
D036-run1 finished successfully on an explicitly requested and verified H200.
Both processes exited0 and the sandbox was deleted (remaining=0).

## Completed result: S034 gain survives the maximum-rank comparison

Both fresh processes passed all16 cases (14 candidate scenarios and2 controls).
Across the run:960 global paired blocks,7680 rank pairs and15360 timing members.
Every member reached20ms. Every recorded maximum, critical-rank selection,
median and bootstrap interval was independently recomputed from raw rank data.
All ownership, frozen-input, exact-zero empty-rank and declared numerical gates
passed. Worst local relativeL2 was0.2104%; this does not establish full-model
numerical agreement. The largest absolute A/A confidence endpoint was0.720%.

| Scenario versus exact S018 | Process1 speedup | Process2 speedup |
| --- | ---: | ---: |
| m1-max1 | -2.539% | -2.631% |
| m1-max2 | +11.838% | +11.586% |
| m1-max3 | +19.106% | +19.076% |
| m1-max4 | +35.169% | +35.152% |
| m1-max5 | +20.599% | +20.106% |
| m1-max6 | +28.797% | +29.884% |
| m1-max7 | +40.947% | +41.544% |
| m1-max8 | +49.123% | +49.951% |
| m8-uniform | +47.167% | +51.836% |
| m8-skew | +45.944% | +47.149% |
| m8-shared | +17.891% | +14.796% |
| m128-uniform | +67.951% | +66.513% |
| m128-skew | +281.229% | +280.457% |
| m128-shared | +342.237% | +215.110% |
| parent-AA-m1-max1 | +0.548% | +0.109% |
| parent-AA-m8-uniform | +0.277% | +0.072% |

Thirteen of fourteen candidate scenarios have positive confidence intervals
beyond the A/A envelope in both processes. BalancedM1 regresses in both,
about1.3us median paired penalty; this is retained as a measured cost. Candidate
rank1 is the slowest isolated fixture in all30 balancedM1 blocks in both runs.
That stable fixture/capture asymmetry is recorded, not used to dismiss the loss
or claim it applies identically to every production rank.

Do not treat sharedM128's342% first-process headline as a repeated single value.
The first process has12/13/5 trials with2/3/4 experts on the critical rank; the
second has16/11/3. That changes the mixture median from4.42x to3.15x. Within the
2-expert stratum, speedups are214.13/214.02%; within3 experts,343.37/342.82%.
The4-expert stratum has only5/3 observations. These synthetic mixture frequencies
are not workload frequencies and must not be used to forecast a serving score.

## Source mechanism and decision

The reconstructed exact S018 method selects BM8 for these M128 calls using its
global average-route heuristic. Shared routing instead sends128 distinct token
rows to each selected expert: the baseline uses sixteen8-row M tiles per expert,
while the grouped planner can use one128-row M tile. For skewedM128, the busiest
rank receives768 routes across32 experts, averaging24 rows per expert. S034's
wider grouped tiles reduce repeated weight/decode work. This source observation
supports the reuse mechanism; precise cost attribution would require profiling.

Decision: KEEP_S034_PENDING_OFFICIAL_RESULT. This adds evidence for the unchanged
S034 artifact already submitted as check edcad6403c9a4bb5. No new optimization,
duplicate submission, check quota, scored run, job poll or watcher was introduced.
S029b check68250caff407446b and S034 remain user-monitored with results unconfirmed
here. S007's1.0477x official score and S018's reported1.067x users16 check are not
replaced. Official/leaderboard delta remains unmeasured; the goal stays active.

Source milestone:781cb96. Exact evidence and numerical/ownership audits:
`D036-run1.json`, `D036-run1/session-1.json`, `D036-run1/session-2.json`, and
`../candidates/D036-s034-ep8-critical/diagnostic-decision-20261117.json`.
