# Locked plan: top five on muse_bf16_proj

Research snapshot: 2026-10-30. Refresh volatile leaderboard, screening, and
quota values before the next official run.

## Goal and constraints

Reach a verified provisional top-five position on muse_bf16_proj, then continue
toward at least 1.70x and the best measured speedup. Use official OKC H200
quota for all scored submissions. Daytona may be used only for bounded,
non-scoring development and preflight if the user's existing credits are GPU
eligible and H200 capacity is available. Do not buy compute or request more
credits. The next quota reset was listed as 2026-10-31 00:00 UTC / 05:30 IST;
query okc problems before running.

## Daytona preflight (one approved development run; 2026-10-30)

The wallet screenshot shows $0.00 free credits and $974.29 paid credits; the
user confirmed the paid balance is GPU-eligible and explicitly authorized one
run. Daytona browser login is complete. The authenticated `Personal` org has
no existing sandboxes and reports per-sandbox limits of 4 vCPUs, 8 GiB memory,
and 10 GB disk. H200 capacity was 18 on-demand / 13 spot at 2026-10-30
15:00:59.949 UTC. One on-demand H200 was used with four vCPUs, 8 GiB RAM,
10 GB disk, and a 30-minute TTL; it was deleted after the run. Current
published rates imply a maximum around $2.44 for a full 30-minute reservation,
excluding billing changes. The actual estimated charge is recorded below.
No more than one sandbox or one candidate execution was authorized.

Use the CUDA 13.0 PyTorch development image, because the candidate builds CUDA
extensions and links `libcublasLt.so.13`. The run executes the route-grid
candidate's correctness-gated comparisons and the nine TASK.md-style cases.
Candidate source SHA-256: `2f86d7179d8354dc99709a7362fc21a6ba95ec2baae04f993841123c47a7303d`.
These are off-board development results, not an OKC score. The two earlier
create attempts were rejected before provisioning (missing org context, then
snapshot plus explicit resources); they created no sandbox and spent no credit.
This preflight adds no official check or scored run.

### Result (2026-10-30)

One sandbox was created after removing `queue_timeout`, which the org does not
support. It used image `pytorch/pytorch:2.11.0-cuda13.0-cudnn9-devel`, an
NVIDIA H200 (143,771 MiB), CUDA 13.0.88, and PyTorch 2.11.0+cu130. The route
candidate completed preparation in 80.95 s including weight generation, then
passed all nine TASK.md-style correctness cases. This is not an official OKC
check or score.

The new GQX grid candidates did not meet the 1.5% two-batch gate on any of the
eight large projection shapes; every portfolio choice remained the incumbent.
The per-shape timings and correctness errors are archived in
`profiles/daytona_preflight.2026-10-30.json`. The optional CUTLASS route was
unavailable because `flashinfer` (which supplies CUTLASS headers) was absent.
The inherited single-batch large-cuBLASLt tuner printed several faster plans,
but those are development-only observations and need an official check before
promotion.

The controller's create-to-cleanup wall time was about 200 s. At the published
on-demand H200, CPU, RAM, and disk rates, that corresponds to an estimated
$0.27; Daytona's wallet/usage API returned 401 for wallet reads, so the settled
charge could not be verified. `daytona list` confirmed no sandboxes remained.
One failed create request with the unsupported queue-timeout field was rejected
before provisioning; no sandbox or charge resulted from that request. That first
authorization covered one preflight candidate. The user later authorized the
separate full comparison below, also limited to one sandbox.

## Full Daytona H200 comparison (2026-10-30 16:00-16:02 UTC)

After the preflight, the user explicitly requested one proper full run. This
authorization covered one comparative benchmark in one H200 sandbox; it does
not authorize another Daytona run. The sandbox used the same CUDA 13.0 PyTorch
image, 4 vCPUs, 8 GiB RAM, 10 GiB disk, and a 30-minute TTL. Capacity just
before create was 25 on-demand / 21 spot H200 units. `nvidia-smi` verified an
NVIDIA H200 with 143,771 MiB. The sandbox was deleted after the benchmark;
`daytona list` returned no active sandboxes and lookup of its ID returned not
found. The exact settled wallet charge was not queried.

The runner compared the SGLang H200 cuBLAS contract from `baseline.py` against
the official incumbent and `submission.route_grid.py` on all 30 scored shapes.
Both candidates passed all 9 extended TASK.md cases plus all 30 scored-shape
correctness cases (39/39 each). Timing used CUDA graphs, two separately seeded
inputs per shape, ten paired measurements per input with order swapped, a
128 MiB read reduction before each replay, and a 4 us graph fixed-cost
subtraction. Score intervals below are a local bootstrap over paired ratios,
not OKC confidence intervals.

- Incumbent: 1.5700208x estimated six-load geometric mean; local bootstrap 95%
  interval [1.56413, 1.57854].
- `route_grid`: 1.5734730x; local bootstrap 95% interval [1.56618, 1.58032].
- The 0.22% relative difference is inconclusive because the intervals overlap.
  Do not promote the route-grid candidate or change the official submission.
  Its weakest measured case remained unpooler M=256 at about 1.036x; qkv_gate
  M=256 was about 1.118x and pooler M=256 about 1.254x.
- The official best remains job `eeffc67036b44877`, 1.577445x, 9/9, with no
  new OKC check or scored run from this development benchmark.

The complete per-shape timings, paired samples, correctness, source hashes,
and environment are in `profiles/daytona_full_20261030T155804Z.json`; console
output is in the adjacent `.log`. Incumbent SHA-256:
`ea983fdb0467bd3c06574065c3e90ba1c23944446fcc91229b7c02e2c28deae8`;
route-grid SHA-256: `2f86d7179d8354dc99709a7362fc21a6ba95ec2baae04f993841123c47a7303d`.
The repeatable benchmark and lifecycle scripts are in `tools/` and were pushed
to the private repository before the run. The baseline is an explicit
`F.linear`/cuBLAS adapter following `baseline.py`'s documented H200 path; this
is an off-board estimate, not an official SGLang timing or leaderboard score.

Sources (checked 2026-10-30):
- https://www.daytona.io/docs/en/gpu-sandboxes/
- https://www.daytona.io/docs/en/billing/
- https://www.daytona.io/pricing

Our best scored job eeffc67036b44877 passed 9/9 tests at 1.577445x
(3062.42 microseconds; 95% interval 1.55378–1.60111x). The leaderboard
snapshot placed PRADDZY 25th, fifth at about 1.607x and first at about 1.650x.
The user reported the latest rank had fallen to 27th around 2026-10-30 14:57 UTC;
refresh the official board before the next scored run.
The gap to the fifth-place snapshot is approximately 1.84% less aggregate
time. Aim for a margin around 1.64–1.65x; this is a target, not a prediction.

Moving from 1.57745x to 1.70x requires a 1.567 product of load-level
improvement factors. If gains came only from verify16 and verify32, each load
would need about 20.1% less time (66.26 to 52.94 us and 81.36 to 65.00 us).
The six high-M qkv_gate/pooler/unpooler shapes reaching their published floors
would leave those loads near 50.44/60.47 us and imply an idealized 1.7345x
score with other loads unchanged. This is a ceiling scenario, not a forecast;
budget work across the measured whole-load totals.

## Archive and provenance

The private repository PRADDZY/okc-muse-bf16-proj is created at
https://github.com/PRADDZY/okc-muse-bf16-proj. Its initial archive commit is
f62fefa on main. MuxKernel is an unrelated project. Use the local
muse_bf16_proj folder as the checkout and the Instabox directory as a working
mirror. Commit and push every logical source change, including regressions,
then associate each frozen source hash with its OKC job and results. The
current code contains notices for upstream contributions; preserve them and
record source revisions and licenses.

There are 29 remote JSON profile records, plus per-shape text profiles and
logs. Preserve these with every local snapshot. Reconstruct the experiment
timeline from available job data without fabricating missing source versions
or explanations. Never store credentials in the repository or Obsidian.

## Fix the experiment machinery before spending checks

1. Keep the proven scored submission as the fallback. Repair the portfolio
   incumbent so it calls the actual final dispatch. QKV M=128 and O M=128/256
   use specialized routes that a generic-route comparison currently misses.
2. GQ's output epilogue writes results only when CL<=2, so CL=1 and CL=2
   configurations are valid; reject staged CL=3/4 variants. The GQ O configs
   `(1,2,5)` and `(1,2,3)` are ordered `(NWG, CL, stages)` and therefore use
   supported CL=2. Keep those as valid candidates. Audit GQX separately because
   its reduction path is different.
3. Validate candidate output shape, dtype, finiteness, global error, per-row
   error, outliers, and power-of-two probes before timing. Preserve exact BF16
   weight values and activations and the router's FP32 contract.
4. Compare CUDA-graph replays with a read-based cache flush, multiple rotating
   candidate orders, and a second set of synthetic inputs. Promote only a
   correctness-passing candidate at least 1.5% faster in both timing batches.
   Keep incumbents if measurements are inconclusive. Abort on launch or memory
   faults.
5. Instrument prepare time and compilation. Leave margin under the 300-second
   prepare allowance and 600-second total job limit; skip optional builds when
   the incumbent already consumes the budget.

## Optimization order

1. Target qkv_gate M=256 first, then pooler M=256/128, qkv_gate M=128, and
   unpooler M=256/128. In the best profile, qkv_gate M=256 took 17.76 us
   against a 9.77 us floor. Reaching that floor for this one shape would
   yield about 1.74% more aggregate score under the six-load geometric mean;
   this is an optimistic bound, not a prediction. Pooler M=256 and M=128 have
   similarly large theoretical headroom (about 1.58% and 1.54%). Use the
   aggregate score and per-shape evidence to select work, not speedup ratio
   alone.
2. Improve cuBLASLt plan discovery. Keep algorithm 66 and every proven plan.
   Enumerate only configurations accepted by capability and algorithm checks;
   validate result state, alignment, and workspace before capture. Test both
   weight orientations on active shapes. The earlier default top-eight
   heuristic candidate already lost and is not a new experiment.
3. Refine supported GQ/GQX cluster and stage settings against the repaired
   incumbent. Check shared-memory and occupancy limits before compilation.
4. Revisit pooler/unpooler M=1/8/16/32 using the existing kernel families.
   Change one supported tile, split-K, or load-stage setting at a time.
5. Run one isolated lossless ANS weight-decoding pilot for unpooler M=256,
   using independently addressable compressed tiles and decoding into shared
   memory as GEMM consumes them. Only expand to a second shape if the first
   pilot is bit-exact, fits prepare time, and beats its actual parent route.
6. Combine winners, then use fresh checks for boundary shapes and repairs.

### Recent research that changes the search

- The September 2026 Hopper study reports that BF16 GMMA uses 64-row M
  fragments, so small decode batches can waste much of a fragment. First map
  each active decode route to its generated instruction family. Test smaller
  M tiles only where that route actually uses 64-row GMMA; our custom kernels
  may use smaller MMA fragments already. The paper diagnoses utilization; it
  does not offer a drop-in OKC kernel:
  https://arxiv.org/abs/2609.12923
- The June 2026 ANS paper shows independently addressable, tile-level lossless
  weight streams, warp-cooperative decoding into shared memory, and
  double-buffered overlap with GEMM. It reports BF16 redundancy and H200
  results close to CUTLASS, up to roughly 1.2x for larger batches. Its batch,
  layer, and serving workload differs from OKC's cold-graph projection cases;
  treat it as an experiment, not an expected speedup:
  https://arxiv.org/abs/2606.15789
- DFloat11 is a related lossless decoder baseline, revised January 2026:
  https://arxiv.org/abs/2504.11651
- NVIDIA's H200 Matmul Heuristics API can produce CUTLASS candidate
  configurations without a local GPU. Use it only to shortlist measured
  official candidates; it does not predict cuBLASLt algorithm IDs:
  https://docs.nvidia.com/cuda/nvidia-matmul-heuristics/
- The public OKC experiment report found its own compressed WGMMA attempts
  correct but slower, a useful warning about decode overhead at this scale:
  https://thethings.ai/p/okc/muse-bf16-proj-report

## Check and score budget

Use at most 20 checks in the first quota window:

| Checks | Use |
| ---: | --- |
| 2 | Repaired incumbent comparison and the first valid, small route grid |
| 4 | Supported cuBLASLt searches |
| 4 | GQ/GQX refinements |
| 2 | Small-M experiments |
| 2 | ANS pilot and confirmation, only if the pilot passes |
| 4 | Combined winners and independent holdouts |
| 2 | Repairs or exceptional candidates; otherwise leave unused |

Stop an experiment family after two valid candidates fail to improve. Spend
the first scored submissions only on materially improved, passing candidates;
reserve at least seven of the ten scored runs until there is evidence worth
submitting. Combine milestones when one candidate satisfies several goals.
Never resubmit identical code as a purported new measurement.

## Offline preparation snapshot (2026-10-30)

`submission.route_grid.py` was updated without invoking OKC or running local
tests. Its candidate incumbent calls the preserved parent `kernel_fn` on the
exact tuning shape, so portfolio comparisons include the route the current
dispatch uses. It avoids timing a duplicate of that parent route, keeps only
supported GQ CL=2 low-stage variants, and requires output shape, dtype,
finiteness, global/row error, and an exact-column power-of-two probe to pass
before route selection. GQX CL=4 remains a separate unmeasured experiment.

A static route audit found the built-in uncompressed TMA + WGMMA `gemm90`
backend was absent from the large-M portfolio sweep. The current candidate
adds it for each scored M=128/256 projection shape; its output must pass the
same prepare-time gate, and it replaces the incumbent only with a 1.5% median
win. This expands the route search but does not assert a speedup. The current
candidate SHA-256 is
`94744093b06201f848c912667fa5922e9761b96669107d5fdf3881fa154226bc`. No GPU validation has run: the latest
quota read at 2026-10-30 13:44 UTC showed Muse at 20/20 checks and 10/10
scored runs. Recheck quota before any official evaluation.

The best-profile headroom estimate uses the official SGLang floors and the
recorded 30-shape results in `profiles/submission.combo_autotune_v2.eeffc67036b44877.txt`.
It assumes a single shape reaches its floor and does not include variance or
implementation feasibility; it is only a prioritization aid.

As another optimistic reference, the per-shape minimum latency across 29
passing archived profiles, combined against the current SGLang shape times,
gives a synthetic score proxy of about 1.6234x. These minima came from
different candidates and runs, so this is not a valid measured score. It
indicates that recovering historical route wins alone will not establish
1.70x; new measured gains are required.

## Acceptance and publication record

A promotion must pass all nine official checks and improve the six-load
aggregate score. Read all 30 scored-shape profiles, plus nearby M boundaries
and outlier checks. Refresh the official leaderboard and screening status.
Record source hash, parent hash, job ID, correctness, prep and compile time,
per-shape timings, aggregate score and interval, and the reason for promotion
or rejection.

The paper record will separate inherited code and ideas from our changes,
report negative and inconclusive results, and avoid claiming rank or speedup
from an unmeasured candidate. Kernel leaderboard positions remain subject to
official screening and final review. Challenge rules and run limits:
https://openkernelchallenge.dev/llms.txt

## Offline experiment update (2026-10-30 14:00 UTC)

The current untested `submission.route_grid.py` SHA-256 is
`0502518f5ce28717e599bb5e738b39bf569ad4d4b066fe69ed0c625831877aad`; this
supersedes the prior candidate hash above. In addition to the default uncompressed
TMA+WGMMA `gemm90` route, the candidate now compiles NWG=1 variants for BN=128
(8 stages) and BN=256 (5 stages). For each large projection shape, it compares
the split count nearest 128 row CTAs and the existing default split count; the
variant split count never exceeds the existing workspace-sized default.

The portfolio validates every route against two separate BF16 synthetic inputs,
each with outliers and the exact-column probe. It captures CUDA graphs once, then
times both inputs in ten-repetition cold-L2 batches with a different rotated
candidate order. A non-parent route is selected only if its median is at least
1.5% faster than the incumbent in both batches. The previous selector used one
input and one timing batch, so its promotion decision did not meet the locked
confidence rule.

Each NWG/split GEMM candidate receives a dedicated monotonic semaphore counter;
the counter in the parent state remains reserved for its fixed default config.
This is required because the GEMM semaphore protocol assumes a constant split
count for each counter.

This is an offline code change only: no compile, test, or OKC run has been made
on it. The best scored `submission.py` remains untouched. A live read at
2026-10-30 14:00 UTC still showed Muse at 20/20 checks and 10/10 scored runs,
with zero remaining. Recheck quota before an official H200 evaluation.

## Offline liveness audit (2026-10-30 14:27 UTC)

Static inspection of the `gemm90_kernel` split-K epilogue found that NWG=1
portfolio candidates were reusing split counts selected for NWG=2. The kernel
waits on a monotonic counter until every split for an output block has arrived;
an oversubscribed grid can leave resident CTAs waiting for unscheduled CTAs.
The route-grid candidate now derives its NWG=1 split ceiling from the actual
device SM count (`state["nsm"]`), also caps it at the parent's allocated
workspace limit, and enumerates only split counts from 1 through that ceiling.
On H200 (132 SMs), the safe ceilings are 3 for qkv_gate, 2 for pooler, and 1
for o/unpooler. The proven `submission.py` is unchanged. This is a static
liveness fix, not a measured speedup; no compilation, tests, or OKC runs were
performed, and Muse quota remains exhausted until the next reset.

## Full Daytona H200 comparison (2026-10-30 17:23-17:25 UTC)

The user authorized one additional full comparison after the earlier preflight;
that run is complete. The sandbox used the same CUDA 13.0 PyTorch image and an
NVIDIA H200 (SM90, 143,771 MiB). Both the official-source incumbent and the
route-grid candidate passed 39/39 correctness cases (9 extended plus 30 scored
shapes). This was an off-board development comparison, not an OKC check or
score.

- Incumbent local score estimate: 1.5495587x, paired bootstrap 95% interval
  [1.5432498, 1.5571869].
- `submission.route_grid.py` estimate: 1.5628535x, interval
  [1.5548003, 1.5683209]. The intervals overlap, so the apparent 0.86%
  relative difference is inconclusive; do not promote this candidate on these
  results.
- The two-batch portfolio kept the incumbent on all eight large-M shapes.
  The candidate passed correctness, but none of its tested routes beat the
  incumbent by the required 1.5% in both batches.
- Official best remains job `eeffc67036b44877` at 1.577445x. The Daytona run
  did not change quota, score, or leaderboard position.

Artifacts: `profiles/daytona_full_20261030T172326Z.json` and the adjacent
`.log`. Incumbent and route-grid source hashes match the recorded values above.
The sandbox was deleted after the run. On 2026-10-30 the user explicitly
instructed us not to run any more Daytona tests; all future measurements must
use the official OKC runner after quota is available.

## Current OKC snapshot and research update (2026-10-30 17:41 UTC)

`okc problems --json` still showed `muse_bf16_proj` at 20/20 checks and 10/10
scored runs, with none left. The limit resets at 00:00 UTC on 2026-10-31. The
live `okc leaderboard muse_bf16_proj` read placed PRADDZY 33rd at 1.577445x;
fifth place was 1.607x and first place was 1.650x. Refresh both before the next
official evaluation.

New evidence reviewed after the route-grid comparison:

- Bose et al., “When and Why to Use TMA” (submitted 2026-10-26,
  https://arxiv.org/abs/2610.34907), found TMA won 319/324 CUTLASS GEMM cells
  on H100, with a 1.24x median; its five losses were only at M=16/64, while
  HBM-bound decode tied. This favors keeping TMA in the large-M search, but it
  does not predict a win for our custom kernel or H200 shapes. Do not spend a
  check on a cp.async replacement without a real implementation and a specific
  reason to expect it to improve these large-M cases.
- The Cloudflare Unweight technical report
  (https://research.cloudflare.com/papers/unweight-2026.pdf) uses exact BF16
  exponent reconstruction in shared memory before WGMMA, but warns that
  decompression work can become additive. Its end-to-end serving results use a
  different model and workload; treat it as design evidence, not an OKC
  performance prediction.
- The June ANS paper (https://arxiv.org/abs/2606.15789) describes independently
  addressable weight tiles, warp-cooperative rANS decoding, and a fused
  producer/consumer path that reconstructs directly into shared memory. Its
  H200 results use larger serving GEMMs, and the reported throughput benefit
  partly comes from fitting larger batches; the OKC M=256 projection result is
  unknown. Keep the already planned single-shape unpooler M=256 ANS pilot as
  the next distinct high-potential experiment, and require exact-weight
  reconstruction plus measured cold-L2 improvement before expanding it.

Static experiment-machinery audit: `GEMM_DIAG` currently claims to compare
TMA A loads with a pre-swizzled A path, but the `AS` template parameter is not
used inside `gemm90_kernel`; `_run_gemm_cfg` also passes `state["dummy"]` for
`Wst`. Toggling the flag would compile a duplicate kernel, not a different
load path. Do not count or run this as an experiment until a real alternate
load implementation exists.

## Daytona screening update (2026-10-31 14:11 UTC)

The top-five incumbent remains `submission.py`; no official check was used. Three full H200 artifacts and paired intervals are recorded in `research/20261031-restart/RESTART_FINDINGS.md`.

- Reject all-small-M FlashInfer TinyGEMM: paired six-load ratio `0.84442` versus the incumbent (95% CI `[0.84186, 0.84648]`). It is not viable.
- Do not promote `submission.route_portfolio.py`: with FlashInfer installed and CUTLASS available, the paired estimate is only `+0.12%`, with a CI spanning a regression. Retain the first no-FlashInfer run as an incomplete environment result.
- Public leaderboard at 2026-10-31 14:10 UTC: PRADDZY rank 43, `1.577445x`; fifth place `1.636266x`, about `+3.73%` required. Before an official check, require 39/39 correctness, at least `+1.5%` paired aggregate gain, and a paired 95% interval wholly above 1.0. The check gate alone does not imply top-five readiness.
- Alygg77 and Lee101 have measured same-task H200 results that disfavor repeating low-M c12 and M>=128 RS-WGMMA decoding. Lee101's M=128 RS-WGMMA variants were 1.6-1.7x slower than cuBLAS; its M=32 qkv gain was marginal and v26-v30 aggregate results remained in noise. Defer M=256 ANS until a materially different fused decode/compute design has a defensible path to the Daytona gate.
- Continue screening isolated candidates on Daytona against the official per-shape timing and A/A band. Keep candidate code separate from `submission.py`. Notify the user before any `okc check` or `okc submit`; no candidate in this batch qualifies.

Artifacts:

- TinyGEMM: `profiles/daytona_full_20261031T135425Z.json` and `.log`.
- Portfolio without FlashInfer: `profiles/daytona_full_20261031T140006Z.json` and `.log`.
- Portfolio with FlashInfer: `profiles/daytona_full_20261031T140311Z.json` and `.log`.

## Candidate correction after research review (2026-10-31)

Do not benchmark the archived `submission.rs128.py` candidate. Its fixed M=128
register-A c12 WGMMA split-K path matches the approach that same-task H200
findings explicitly reject; no material architectural difference was found.
It was not executed on Daytona and has no measured performance result. Details
and provenance are in `research/20261031-rs128/README.md`.

The next eligible candidate is `submission.pilot_cutlass64_forced.py` from
commit `cdc844a`. It is a conventional BF16 CUTLASS tile64 route forced only
for pooler M=256, with direct dispatch around the cuBLASLt plan interceptor;
earlier tests labeled CUTLASS did not prove this route was invoked. Before
timing, require FlashInfer-backed build success, trace-confirmed
`_run(choice=['cutlass'])` for scored pooler M=256. The frozen test source has
SHA-256 `1a2b8dc48605a2d06d8faa48048a75b6cd970d49b9231ebdc2a71bb3bebe5244`.
Require all 39 correctness cases,
candidate/incumbent plus same-source A/A arms, frozen incumbent plans for all
other routes, and the A/A 95% interval wholly inside `[0.995, 1.005]`. Compare
the paired raw aggregate and its confidence interval; only consider an OKC
check if the result clears the existing 1.5% paired-gain gate, and ask the user
before any official check. Keep `submission.py` unchanged.

## CUTLASS pre-timing run (2026-10-31 15:54 UTC)

The first Daytona attempt used the H200, PyTorch 2.14.1+cu130, the frozen
candidate SHA above, and FlashInfer. Incumbent, candidate, and A/A arms each
passed all 39 correctness cases. The activation gate confirmed the scored
pooler M=256 path called `_run(choice=['cutlass'])` twice, and the candidate vs
incumbent manifest differed only in the declared CUTLASS treatment. The runner
then correctly skipped all timing because the independently prepared A/A arm
had an extra `iv_router24` route selector. No timing rows or scores were
produced. The H200 sandbox was deleted; a subsequent Daytona CLI list showed
no active sandboxes. No OKC check or scored run was used. Fix commit `fc435cc`
now freezes/removes `iv_router24` to match the A/A reference while sharing its
read-only compressed tensors. Full profile and log:
`profiles/daytona_full_20261031T155413Z.json` and `.log`.

## CUTLASS tile64 H200 result (2026-10-31 16:04 UTC)

The corrected full run completed on H200 / PyTorch 2.14.1+cu130 with
FlashInfer. Incumbent, candidate, and same-source A/A each passed all 39
correctness cases. The route gate observed the scored `pooler:256` CUTLASS
call twice; the frozen-dispatch, manifest, timing, and A/A gates passed. The
A/A candidate/incumbent ratio was `0.999472`, 95% CI `[0.996822, 1.002197]`,
inside the required `[0.995, 1.005]` band.

Reject this CUTLASS tile64 treatment. Its paired raw six-load candidate /
incumbent ratio was `0.987744`, 95% CI `[0.984881, 0.989833]`, a conclusive
regression. The raw local six-load estimates were `1.418118x` candidate and
`1.438008x` incumbent; neither is an OKC score. At the targeted pooler M=256
shape, raw graph-replay median latency was `37.385 us` for CUTLASS versus
`26.869 us` for the incumbent route. No OKC check or submission was run. The
H200 sandbox was deleted; an authenticated Daytona CLI listing showed no
remaining sandboxes. Full result and log:
`profiles/daytona_full_20261031T160401Z.json` and `.log`.

Continue the locked optimization order at QKV M=256, whose incumbent median
was `19.880 us` against the `9.8 us` floor in this profile. Any new treatment
must offer a credible path to at least a 1.5% paired aggregate gain and pass
the same correctness, route, A/A, freeze, and paired-confidence gates. Keep
`submission.py` unchanged and ask before any OKC check.

## QKV M=256 occupancy candidate (2026-11-01)

Prepared `submission.qkv256_nwg2_cl8.py`, now SHA-256 `5de8e51dd24aba6c224f4a1e6d25f7b22b2893f894da31c4ddfa68d1fc48acea`. It changes only `qkv_gate M=256`: bypass the incumbent cuBLASLt call and run the existing direct BF16 GQX kernel with `(NWG=2, CL=8, stages=2)`. Compared with the default GQX configuration `(1,3,3)`, the candidate geometry is 18 output-row tiles × 8 cluster CTAs = 144 CTAs versus 36 × 3 = 108, aiming to fill more H200 SMs and shorten each CTA's K partition. Estimated dynamic shared memory is 230,448 B per CTA, close to the H200 opt-in limit. The candidate keeps all other shapes on the parent dispatch.

The first H200 attempt used the earlier source SHA `ded561ff6d1f08fbfe4424c6e8817a41b092e80657df157ca5fe3a1ecc4be7c7`. Incumbent, candidate, and same-source A/A all passed 39/39 correctness; candidate-vs-A/A manifests matched. Timing was correctly withheld because candidate-vs-incumbent route differences were not declared in the benchmark manifest. No performance score was produced. Artifact: `profiles/daytona_full_20261031T185517Z.json` and `.log`. The runner was updated to allow only the declared `qkv_gate:256` GQX treatment and to require the `(2,8,2)` config plus a trace-confirmed route call before timing.

The corrected full H200 run completed on 2026-10-31 19:02-19:05 UTC. Incumbent, candidate, and same-source A/A passed 39/39 correctness; route, dispatch, timing, and A/A gates passed. The A/A ratio was `0.998507` (95% CI `[0.996270, 1.000308]`). Reject the `(NWG=2, CL=8, stages=2)` GQX candidate: paired raw six-load candidate/incumbent ratio was `0.959883` (95% CI `[0.957979, 0.961699]`), a conclusive 4.01% regression. QKV M=256 latency was `48.23 us` versus `20.25 us` for the incumbent. Local raw aggregate estimates were `1.379473x` candidate and `1.437270x` incumbent; neither is an OKC score. No OKC check was used; keep `submission.py` unchanged. Artifact and log: `profiles/daytona_full_20261031T190204Z.json` and `.log`.

The next measured target is pooler M=128, the next still-open shape in the optimization order after QKV M=256 and the already-rejected pooler M=256 CUTLASS treatment. The current profile selects GQ for pooler M=128, with a local incumbent median of `23.02 us` against SGLang's `27.82 us` (the task floor is `14.6 us`). A narrow candidate will retain GQ and `(NWG=1, CL=2)`, reducing its pipeline from 8 to 3 stages. From the GQ launcher's shared-memory formula, this changes estimated dynamic shared memory from `215,184 B` to `92,224 B` per CTA; the occupancy benefit is a hypothesis, since stage depth and register limits can offset it. Require an exact route/config trace, all 39 correctness cases, frozen non-target routes, same-source A/A inside `[0.995, 1.005]`, and a paired aggregate gain of at least 1.5% with its 95% interval above 1. No official OKC check without notifying the user and waiting.

The first pooler M=128 run used candidate SHA-256 `321c6506ec4e68ed38be5f96af6c54f400e81838640e7cb5bb8a155c3003d6a6`. All incumbent, candidate, and same-source A/A arms passed 39/39 correctness, and the exact GQ `(1,2,3)` treatment/route gate passed. Timing was blocked because the manifest comparator's generic RS128 trace branch returned early before allowing the declared pooler treatment. No performance result exists. Artifacts: `profiles/daytona_full_20261031T191011Z.json` and `.log`. Fixed the comparator to defer when no RS128 routes were declared; an authenticated Daytona listing showed no remaining sandboxes after cleanup. Retest the same candidate with the corrected manifest gate.

The corrected pooler M=128 H200 run completed 2026-10-31 19:15-19:18 UTC. All incumbent, candidate, and same-source A/A arms passed 39/39; the exact GQ `(1,2,3)` route, dispatch, timing, and A/A gates passed. A/A ratio was `0.997571` (95% CI `[0.995907, 0.999276]`). Reject the stage-3 candidate: paired raw six-load candidate/incumbent ratio was `0.971746` (95% CI `[0.970047, 0.973309]`), a conclusive 2.83% regression. Pooler M=128 measured `39.24 us` versus `23.24 us` for incumbent. Local raw aggregate estimates were `1.395240x` candidate and `1.436326x` incumbent; neither is an OKC score. No OKC check was used; `submission.py` remains unchanged. Artifact and log: `profiles/daytona_full_20261031T191502Z.json` and `.log`.

Move to qkv_gate M=128, next in the locked order. In the same profile, its incumbent GQX `(NWG=1, CL=3, stages=8)` used 108 CTAs (36 output tiles x 3 K partitions) and measured `15.90 us` against the `8.4 us` task floor. The next isolated candidate keeps NWG and stage depth unchanged and increases CL from 3 to 4, yielding 144 CTAs for 132 H200 SMs and reducing each K partition from about 43 to 32 64-wide tiles. Its estimated GQX shared-memory use remains approximately `230,544 B` per CTA, close to the device limit; the added cluster reduction may erase the utilization gain, so timing must be gated on exact route/config traces and the full A/A/paired controls. Require at least a 1.5% paired aggregate gain with its 95% interval above 1 before considering any OKC check; ask the user first.

The qkv M=128 GQX `(NWG=1, CL=4, stages=8)` H200 run completed 2026-10-31 19:22-19:25 UTC. All three arms passed 39/39 correctness; the exact route/config, dispatch, timing, and A/A gates passed. A/A ratio was `0.997841` (95% CI `[0.996055, 0.999530]`). Reject this treatment: paired raw six-load candidate/incumbent ratio was `0.988063` (95% CI `[0.986374, 0.989498]`), a conclusive 1.19% regression. QKV M=128 measured `22.81 us` versus `16.04 us` incumbent. Local raw aggregate estimates were `1.421801x` candidate and `1.437664x` incumbent; neither is an OKC score. No OKC check was used; `submission.py` remains unchanged. Artifacts: `profiles/daytona_full_20261031T192204Z.json` and `.log`.

The next locked-order target is unpooler M=256, currently `torchT` at `25.88 us` versus SGLang `27.07 us` and the `17.4 us` task floor in this profile. The planned isolated ANS pilot is still untested: use independently addressable losslessly compressed weight tiles and fuse exact reconstruction into shared memory as the GEMM consumes each tile. Do not test generic compression or a standalone decode pass; first make the decoder path materially distinct, verify bit-exact weights, and establish a credible cold-L2 bandwidth win. Keep the incumbent untouched and preserve the full paired/A/A gates; no OKC check unless an H200 result clears the 1.5% paired aggregate gain gate and the user is asked first.

## Fused ANS unpooler M=256 H200 run (2026-10-31 19:39 UTC)

One off-board H200 run loaded candidate `submission.unpooler256_ans.py` (SHA-256 `0ce5654fc62de521bec190311e4099187fc2e3f17458668c8e25b0826beef35f`) on the pinned `lmsysorg/sglang:dev-muse-spark-open` image with PyTorch 2.14.1+cu130. Candidate preparation reached the scored unpooler M=256 correctness case, but NVCC failed to compile the CUDA extension: `identifier "wgmma_ss" is undefined` at generated `cuda.cu:501`.

The candidate and same-source A/A arms therefore failed the scored unpooler M=256 correctness case, and the route-call activation count was zero. Timing was skipped by the correctness, dispatch-manifest, and activation gates. This run produced no candidate latency, paired aggregate, gain estimate, or official OKC score. The artifact and log are `profiles/daytona_full_20261031T193936Z.json` and `.log`. `submission.py` remains unchanged; no official OKC check or submission was run. The ANS pilot remains unmeasured and needs the missing WGMMA helper resolved before a future benchmark.
