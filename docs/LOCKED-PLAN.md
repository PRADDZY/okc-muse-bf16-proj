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

## Daytona preflight (conditional; as of 2026-10-30)

The user reports $900 in Daytona credits. The credit category and expiration
are unverified. Daytona's billing docs say free credits cannot pay for GPU
sandbox usage; confirm the wallet's paid/GPU-eligible balance and expiration
before launch. Current listed H200 rates are $4.54/GPU-hour on-demand and
$2.61/GPU-hour spot, before separately billed CPU, memory, and disk. A short
preflight can check the build, correctness, and candidate ranking, but its
timings are not official OKC results. Check current H200 capacity immediately
before creating one sandbox and delete it after the run. The official Windows
CLI v0.227.0 is installed locally and browser login has completed. The
authenticated CLI lists one `Personal` organization, with per-sandbox maxima
of 4 vCPUs, 8 GiB memory, and 10 GB disk; it lists no existing sandboxes.
This CLI version has no billing-wallet command and its create help has no
explicit GPU-type selector. The $900 credit class/expiry and live H200
capacity remain unknown. Verify wallet and H200 capacity in the dashboard or
authenticated API, then select H200 explicitly before any launch. No sandbox
has been created and no credits have been used.

Sources (checked 2026-10-30):
- https://www.daytona.io/docs/en/gpu-sandboxes/
- https://www.daytona.io/docs/en/billing/
- https://www.daytona.io/pricing

Our best scored job eeffc67036b44877 passed 9/9 tests at 1.577445x
(3062.42 microseconds; 95% interval 1.55378–1.60111x). The leaderboard
snapshot placed PRADDZY 25th, fifth at about 1.607x and first at about 1.650x.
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
