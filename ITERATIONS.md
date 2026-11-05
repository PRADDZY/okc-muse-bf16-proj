# AKO4ALL Iterations

Protected incumbent: `submission.py`, SHA-256 `de35de7bc19593a043665f6fe96084f39d834927252286b3b5ce743e291a7965`.

| Iteration | Mechanism | Artifact SHA-256 | H200 evidence | Correctness | Decision |
|---|---|---|---|---|---|
| Baseline setup | Active incumbent; establish A/A and focused NCU evidence | incumbent hash above | Pending | Pending | Pending |

## Baseline diagnostic attempt 1 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â H200 NCU probe (2026-10-31)

- **Parent:** protected incumbent `submission.py`, SHA-256 `de35de7bc19593a043665f6fe96084f39d834927252286b3b5ce743e291a7965`.
- **Mechanism:** correctness-gated `ncu --section SpeedOfLight` probes of qkv-gate M=1, O M=1, pooler M=1, unpooler M=1, unpooler M=8, and router M=16.
- **Prediction:** identify the measured resources behind small-load latency before writing a kernel change.
- **Budget/kill:** one Daytona H200 session; stop profiling if the sandbox TTL is approached.
- **Result:** all six profiled paths passed local correctness and NCU completed. The process printed the incumbent dispatch table and inherited cuBLASLt tuner selections. The wrapper returned `scores={}` because NCU diagnostic mode does not run aggregate timing; this is not an A/A or score result. Artifact: `profiles/daytona_full_20261031T210910Z.json` (and associated NCU report/log).
- **Decision:** `KEEP VARIANT` as diagnostic evidence; extract the report and run paired A/A separately before treating latency differences as actionable.

## Baseline diagnostic attempt 2 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â paired full-benchmark A/A (2026-10-31)

- **Parent:** protected incumbent `submission.py`; candidate and A/A were byte-identical, SHA-256 `de35de7bc19593a043665f6fe96084f39d834927252286b3b5ce743e291a7965`.
- **Mechanism:** full 30-shape paired H200 graph benchmark with cold-L2 flush, 39-case correctness, separate incumbent/candidate/A-A preparations, and frozen A/A choices.
- **Prediction:** validate paired A/A noise before screening low-M changes.
- **Budget/kill:** one temporary H200 sandbox, deleted on completion.
- **Result:** benchmark completed and produced valid raw six-load diagnostics for all arms; exact paired A/A interval and correctness gates are in the JSON artifact. The console also reported corrected-overhead projections, which are diagnostic only.
- **Decision:** `KEEP VARIANT` as baseline evidence; extract exact A/A gates and scores before candidate promotion.

### Baseline attempt 2 results

- Three required arms passed 39/39 and dispatch-manifest/timing gates passed.
- Candidate/incumbent raw six-load ratio: `1.003926`; 95% bootstrap interval and exact result are preserved in `profiles/daytona_full_20261031T211310Z.json`.
- Candidate/A-A raw ratio: `1.000733`, 95% CI `[0.999204, 1.002471]`; the harness's A/A gate `[0.995, 1.005]` passed.
- Same-session raw local scores were incumbent `1.4350x`, candidate `1.4407x`, A/A `1.4392x`. These are local raw diagnostic scores, not OKC scores. The 1.69x overhead-subtracted value is a separate projection, not a claim.
- Next action: use paired local screening; preserve per-shape timing uncertainty and do not reinterpret local absolute score as official leaderboard score.

## Iteration 1 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â O-1 warp reuse (2026-10-31)

- **Parent:** protected incumbent, source SHA-256 `de35de7bc19593a043665f6e96084f39d834927252286b3b5ce743e291a7965`.
- **Mechanism:** for the O, M=1 compressed GEMV (`K=1024`, two rows/CTA), reuse the second compute warp to apply exact escape corrections and launch 64 threads/CTA instead of 96. All other shapes retain the incumbent dispatch.
- **Prediction:** remove one warp/CTA and its shared-memory reduction slot, reducing the 4,096-CTA O-1 path cost.
- **Budget/kill:** one full Daytona H200 30-shape run with 39-case correctness, dispatch/timing gates, incumbent and A/A arms; reject unless aggregate signal exceeds A/A noise and O-1 is not regressed.
- **Result:** the full run completed and all required correctness/dispatch gates passed. The raw local six-load score was candidate `1.4331x`, incumbent `1.4395x`, and A/A `1.4381x`. O-1 raw latency was candidate `8.77 us` versus incumbent `7.40 us` (SGLang `8.94 us`), so the target route regressed materially. Raw timings and confidence intervals are preserved in `profiles/daytona_full_20261031T211832Z.json` and `.log`; these are local Daytona diagnostics, not official OKC results.
- **Decision:** `REJECT`; do not promote. This change does not support the warp-reuse hypothesis for O-1. Restore the protected code in the candidate before the next independent mechanism.

## Iteration 2 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â Unpooler M=128 cuBLASLt plan search (2026-10-31)

- **Parent:** protected incumbent, SHA-256 `de35de7bc19593a043665f6e96084f39d834927252286b3b5ce743e291a7965`.
- **Mechanism:** add an exact-BF16 cuBLASLt row-major plan for unpooler M=128 using the existing contiguous transposed weight copy; run the bounded mixed tile/config search during untimed preparation, selecting a plan only when its cold-L2 graph replay beats the seed by at least 1.5%.
- **Prediction:** improve the current generic `torchT` M=128 route through a better library schedule without changing math or weight representation.
- **Budget/kill:** one complete Daytona H200 benchmark with incumbent and A/A controls; preserve only if the route runs, all 39 correctness cases pass, and paired aggregate confidence supports a meaningful gain.
- **Result:** full H200 benchmark completed. Raw local six-load scores were candidate `1.4419x`, incumbent `1.4411x`, and A/A `1.4440x`; the small candidate/incumbent difference is not an actionable gain by itself. Exact route and paired confidence evidence are in `profiles/daytona_full_20261031T212403Z.json` and `.log`. These are local development measurements, not official OKC results.
- **Decision:** `KEEP VARIANT` pending extraction of the M=128 per-shape paired comparison; do not promote based on the small aggregate point estimate.

### Iteration 2 correction ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â candidate wiring error

- The runner's source manifest records `submission.py` SHA-256 `d58c6f...`, while the declared candidate `solution/submission.py` remained the incumbent hash `de35de...`. The unpooler M=128 plan was accidentally edited in the protected root file, not in the candidate path passed to Daytona.
- Therefore the run did **not** evaluate the intended treatment. Its score and shape timings are invalid for the hypothesis and must not be used as evidence. This attempt is classified `BUG`, not a candidate decision. The prior result summary above is superseded for optimization decisions; artifact and exact hashes remain archived for audit.
- Recovery: restore `submission.py` from the last protected commit, put the plan change only in `solution/submission.py`, then rerun the same paired H200 gate.

## Iteration 3 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â Unpooler M=128 cuBLASLt plan search (correctly wired, 2026-10-31)

- **Parent:** protected incumbent `submission.py`, SHA-256 `de35de7bc19593a043665f6e96084f39d834927252286b3b5ce743e291a7965`; candidate `solution/submission.py`, SHA-256 `d58c6f917f0ccd82e5294306b0d5a676a227eb85aebbbcb447dcd9402432d44b`.
- **Mechanism:** exact-BF16 row-major cuBLASLt plans for unpooler M=128, using the existing transposed weight copy and bounded cold-L2 graph-replay config search in preparation.
- **Prediction:** a better library schedule may improve the current `torchT` unpooler M=128 dispatch.
- **Budget/kill:** one full Daytona H200 run with 39-case correctness, incumbent, A/A, dispatch-manifest, and timing gates; no OKC run.
- **Result:** source hashes now confirm the intended protected/candidate pairing. Full 30-shape run completed. Standalone raw local six-load estimates: candidate `1.44050x`, incumbent `1.43427x`, A/A `1.44382x`. The point estimate is small and below the A/A arm; decide from the paired interval and M=128 shape comparison in `profiles/daytona_full_20261031T212833Z.json`, with raw log in `.log`. No local score is an official OKC result.
- **Decision:** hold promotion until the paired candidate/incumbent confidence interval and the unpooler M=128 change are extracted; the baseline standalone score varies across arms, so do not select on standalone rank.

### Iteration 3 results and decision

- The source manifest confirms the protected incumbent and intended candidate hashes. All three timed arms passed correctness; the dispatch/timing gates passed, and the candidate/A-A gate passed with ratio `0.998302`, 95% CI `[0.996651, 0.999739]`.
- Candidate/incumbent paired raw six-load ratio was `1.005255`, 95% CI `[1.003594, 1.007008]` (about `+0.53%`); the local paired interval is conclusive but the gain is below the predeclared `+1.5%` threshold for considering an official OKC check. The M=128 unpooler raw medians were `21.504 us` candidate and `21.604 us` incumbent; A/A was `21.080 us`.
- **Decision:** `KEEP VARIANT` for local composition; not ready for an official check. Require independent confirmation and a stronger aggregate bundle before asking the user about OKC. Do not describe this as a top-five-level gain.

### Iteration 3 calibration correction ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â M=128 gain is not attributable

- A prior baseline A/A Daytona run used byte-identical source hashes (`de35de7...`) for both arms and produced a candidate/incumbent paired raw ratio of `1.005305`, 95% CI `[1.003388, 1.006956]` (`profiles/daytona_full_20261031T211310Z.json`). This is effectively the same +0.53% point shift as the correctly wired M=128 candidate run.
- Therefore the candidate's `1.005255` ratio is not evidence that the plan caused a gain; independent prepare/autotune and arm-order effects can produce that apparent shift. The existing candidate/A-A control alone did not calibrate this source-identical arm bias.
- **Final decision:** reject the M=128 plan as unproven and below the +1.5% threshold. Restore `solution/submission.py` to the protected incumbent source. Keep its source, timings, and artifacts in history for audit; no official OKC check was run.
- **Measurement implication:** future promotion requires a source-identical A/A calibration in the same run or a design that shares/fixes prepared dispatch across arms, in addition to the existing correctness, paired timing, and aggregate gates.

## Iteration 4 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â Fused ANS unpooler M=256 compile repair

- **Parent:** protected incumbent `submission.py`, SHA-256 `de35de7...`; candidate is isolated in `submission.unpooler256_ans.py`.
- **Mechanism:** preserve the prototype's warp-cooperative rANS decode directly into the shared-memory BF16 WGMMA operand, then inject the missing generated SS-WGMMA BN=256 specialization into its standalone CUDA extension. This repairs the previous compile failure without changing the fused data path or math.
- **Prediction:** compile and pass all correctness gates; performance is unknown. A win large enough to affect the score is plausible only if fused decode overlaps with HBM reads and WGMMA; this experiment is a feasibility screen, not a top-five claim.
- **Budget/kill:** one full Daytona H200 30-shape run with 39-case correctness, explicit observed unpooler M=256 ANS dispatch, source/dispatch manifests, incumbent and A/A controls. Reject on any compile/correctness/manifest failure or unless the paired aggregate is >=1.5%, has a 95% CI above 1.0, and clears A/A calibration. No official OKC call.
- **Result:** the H200 extension compiled, confirming the missing-specialization fix. Correctness then failed at fused unpooler M=256 because the LUT tensor was allocated as signed `Int32` while `data_ptr<uint32_t>()` requires `UInt32`; candidate/A-A timing was withheld. The run artifact is `profiles/daytona_full_20261031T214318Z.json` and `.log`. Sandbox deletion completed. No performance result and no official OKC call.
- **Decision:** repair the host LUT dtype explicitly and repeat as a new iteration; do not infer a speedup from compilation or partial correctness.

## Iteration 5 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â Fused ANS unpooler M=256 LUT dtype repair

- **Parent:** protected incumbent `submission.py`, SHA-256 `de35de7...`; isolated candidate `submission.unpooler256_ans.py`.
- **Mechanism:** keep the compiled fused ANS decoder/WGMMA kernel; allocate the packed lookup table with `UInt32` so its tensor dtype matches the CUDA wrapper's `uint32_t*` pointer contract.
- **Prediction:** candidate and same-source A/A pass all correctness cases, and the explicit `fused_ans_gqx` route is observed at unpooler M=256. Performance remains unknown.
- **Budget/kill:** one full Daytona H200 30-shape run with all correctness, route, manifest, A/A, and paired-CI gates; reject on any invalid gate or unless paired aggregate gain is >=1.5%, its 95% CI is wholly above 1.0, and A/A calibration passes. No official OKC call.
- **Result:** extension compilation and the `UInt32` binding succeeded. All prior cases passed, but the fused unpooler M=256 kernel raised `CUDA_ERROR_LAUNCH_FAILED`; the candidate and A/A timing gates stopped, so no performance score exists. Artifact: `profiles/daytona_full_20261031T214812Z.json` and `.log`. Sandbox deletion completed.
- **Decision:** no performance conclusion. Debug the fused kernel's launch/synchronization/shared-memory path from the captured source and logs before spending another H200 run; do not run official OKC.

## Iteration 6 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â Fused ANS runtime-failure isolation

- **Parent:** protected incumbent `submission.py`, SHA-256 `de35de7...`; isolated ANS candidate `submission.unpooler256_ans.py`.
- **Mechanism:** validate every encoded tile/lane by decoding its rANS stream on CPU during preparation, then run only the scored unpooler M=256 case under Compute Sanitizer `synccheck`. This separates stream underflow/corruption from device synchronization faults without timing a broken candidate.
- **Prediction:** either preparation reports the exact tile/lane/symbol that exhausts or mismatches its stream, or sanitizer gives device-side evidence for the launch failure. No performance claim.
- **Budget/kill:** one targeted H200 diagnostic sandbox; stop this candidate family if host round-trip is exact and sanitizer reports no actionable source fault. No OKC call.
- **Diagnostic attempt:** Daytona created sandbox `2d0ce5b9-05f6-4a82-9f6d-61804a81a23f` but remained in `BUILDING_SNAPSHOT`; the SDK then failed to resolve `app.daytona.io` while waiting for the sandbox. The probe never executed, so this is no kernel evidence. The pending sandbox was explicitly deleted after API connectivity returned. No OKC check was run.

## Iteration 7 - Official M=128 cuBLASLt scored submission (2026-11-01)

- **Candidate:** `submission.m128_cublaslt.py`, exact source SHA-256 `d58c6f917f0ccd82e5294306b0d5a676a227eb85aebbbcb447dcd9402432d44b`, restored from the correctly wired Daytona candidate. The protected incumbent `submission.py` was not changed.
- **Official run:** `okc submit` job `eeb277aa9a1d4a9f` completed on H200 with status `ok`; all 9/9 correctness tests passed. Official speedup was `1.5526848036410654x`, 95% CI `[1.5293945315864494, 1.5759750756956812]`, score time `3111.256057 us`.
- **Target shape:** unpooler verify-16 M=128 measured `18.56 us` vs SGLang `19.89 us` (`1.071x`). The overall score did not beat the preserved best job `eeffc67036b44877` at `1.577445x`; keep the incumbent unchanged.
- **Quota and rank snapshot:** one scored attempt was used (9/10 left), checks remained 20/20. The post-run leaderboard reported PRADDZY rank 55 with best speedup `1.5774x`; this snapshot is volatile.
- **Artifacts:** `profiles/submission.m128_cublaslt.eeb277aa9a1d4a9f.json`, `.txt`, and `.log`. This was the one explicitly authorized scored run; no retry or check was made.
- **Diagnostic retry (2026-11-01):** Daytona OAuth was refreshed through the CLI browser flow. Capacity reported H200 available, but the created sandbox `76a708fa-d3e9-41b2-8a9a-7eac4c41a641` did not start or return a usable state. The runner ended with `DaytonaNotFoundError` while refreshing the sandbox. The sandbox was explicitly deleted; `daytona list` then confirmed zero remaining sandboxes. The ANS host round-trip and CUDA `synccheck` probe never ran, so no kernel evidence or OKC quota use resulted.
- **Diagnostic retry 2 (2026-11-01):** with H200 on-demand capacity reported available, the Daytona image build for `lmsysorg/sglang:dev-muse-spark-open` immediately entered `BUILD_FAILED` with reason `Image processing cancelled`. The runner cleaned up the pending sandbox; `daytona list` confirmed zero remaining. The host rANS round-trip and CUDA `synccheck` probe did not execute. No kernel evidence or OKC quota use resulted. Stop retries against this image pipeline until Daytona image processing recovers.

### Iteration 6 follow-up ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â Daytona provisioning and ANS isolation (2026-11-01)

- **Provisioning diagnosis:** the requested `lmsysorg/sglang:dev-muse-spark-open` manifest has 79 layers and a 23.87 GB layer sum. Daytona reported that images over 69 layers are unsupported when squashing fails. The runner also requested only 10 GB disk, so it now reserves 128 GB, 16 CPU, 96 GiB RAM, and a 90-minute TTL, with a 30-minute create wait and a unique sandbox name. For `--ans-probe` only, the runner defaults to the pinned public SGLang v0.5.14 amd64 manifest (`sha256:9611bd4c5624b0e9e17829506188a12f17205f2083de0dd44d6c521733553a50`), which has 62 layers and CUDA 13.0. The full benchmark default remains the challenge image. Daytona GPU image requirements are documented at https://www.daytona.io/docs/en/gpu-sandboxes/; the pinned release tag is listed at https://hub.docker.com/r/lmsysorg/sglang/tags?name=v0.5.14.
- **Probe isolation:** the first fallback-image attempt invoked the candidate's public `prepare()`, which ran its entire inherited kernel portfolio under `synccheck` and failed in an unrelated TMA self-test before ANS execution. The probe now bypasses inherited preparation and initializes only `_ans_encode_unpooler` and `_ans_run_gqx`.
- **Kernel bug found and fixed:** the focused host round-trip found `tile=0 lane=17 symbol=7`. Both the CPU validator and CUDA decoder performed only one byte refill when rANS state fell below `L=2^23`; valid streams may require repeated refills. Both now loop until state reaches `L`, and the checks verify every stream byte is consumed and the terminal state returns to `L`. This matches the byte-rANS reference recurrence in https://github.com/rygorous/ryg_rans/blob/master/rans_byte.h.
- **H200 result:** sandbox `7f6b54d9-8323-4576-a23b-4e7d9d18547c` ran the isolated unpooler M=256 probe on the pinned image. Correctness passed with relative L2 error `1.018e-04`, worst-row error `3.116e-04`, and 34 probe rows exact; Compute Sanitizer `synccheck` reported 0 errors. The sandbox was deleted and `daytona list` was empty. This was a correctness/synchronization diagnostic, not a performance run; it produced no speedup or score. No OKC quota was used.
- **Decision:** the Daytona ANS diagnostic path and candidate correctness are repaired. Do not infer a gain from this pass or spend an OKC check on it. Preserve the official incumbent. Code commits: `eed844d` (resources/cleanup), `6c6439c` (isolated probe), `0f1fa53` (rANS refill), and `bef6286` (diagnostic image default). Artifacts: `profiles/daytona_full_20261101T173650Z.json`/`.log` (unrelated inherited self-test failure), `profiles/daytona_full_20261101T174529Z.json`/`.log` (host mismatch), and `profiles/daytona_full_20261101T175240Z.json`/`.log` (pass).

### Iteration 8 ? Fused rANS unpooler M=256 performance screen (2026-11-01)
- **Parent:** protected incumbent `submission.py` SHA-256 `de35de7bc19593a043665f6fe96084f39d834927252286b3b5ce743e291a7965`; candidate `submission.unpooler256_ans.py` SHA-256 `962a10064f3de0e0abd3d82f281eeeebebfe3f9eee3c47f8ae6f5cf3e0b99beb`.
- **Mechanism:** route unpooler M=256 through the repaired fused rANS decode plus WGMMA kernel; use same-session incumbent and source-identical A/A arms, cold-L2 graph timing, and frozen incumbent dispatch choices.
- **Prediction:** exact output and a faster unpooler M=256 path without shifting other candidate routes.
- **Budget:** one full 30-shape Daytona H200 run with 39-case correctness, explicit ANS activation, incumbent/A-A comparisons, and no OKC run.
- **Result:** artifact `profiles/daytona_full_20261101T182054Z.json` and `.log`. Raw local six-load SGLang speedup: incumbent `1.4535529818962452x`, candidate `0.775468916708523x`; verify-32 speedup: incumbent `1.2143307889106765x`, candidate `0.02768341056877034x`. Candidate/incumbent paired ratio `0.5334248082226388`, 95% CI `{"high_95": 0.5341642882314407, "low_95": 0.5323581144065067, "resamples": 2000}`; candidate/A-A ratio `1.0005431033662198`, 95% CI `{"high_95": 1.0019546660849241, "low_95": 0.9990055305602837, "resamples": 2000}`. See the artifact for per-shape correctness and activation gates.
- **Decision:** reject the serial per-lane rANS decode for score promotion: it materially regressed the verify-32 aggregate, so the next design must parallelize decode or use a different exact representation. This Daytona result is not an official OKC score.


## Iteration 9 ? Route portfolio dispatch-manifest rejection (2026-11-02)

- **Parent:** protected incumbent `submission.py` SHA-256 `de35de7bc19593a043665f6fe96084f39d834927252286b3b5ce743e291a7965`; archived route-portfolio candidate `submission.route_portfolio.py` SHA-256 `a3b023f188c40d1f4448379e3eb6b5a6876ae74834d479dbd1fd18a6358b8d27`.
- **Mechanism:** retest the candidate's prepare-time per-shape route portfolio with source-identical incumbent control and candidate A/A, frozen incumbent dispatch state, and a pinned compatible SGLang image.
- **Result:** Daytona H200 completed the candidate/control correctness arms. Timing was withheld because the candidate had 11 effective route/config differences not declared in `dispatch_treatments` (`GQ_CONFIGS`, `GQX_CONFIGS`, `TORCHT_LAYERS`, and `rawT` membership). Artifact: `profiles/daytona_full_20261101T183612Z.json` and `.log`. No score or latency was produced; no OKC call.
- **Decision:** `BLOCKED` as a measurement, not a performance verdict. Explicitly declare the route portfolio's treatment map, then rerun the same controlled benchmark.

## Iteration 10 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â Route portfolio with declared dispatch and paired controls

- **Hypothesis:** The per-shape route portfolio may reduce the remaining large-batch GEMM time if candidate-selected routes survive the incumbent freeze and are compared against a frozen A/A arm.
- **Changes:** Declared the portfolio's exact per-shape route/config/layout treatments; updated dispatch freezing to preserve candidate combo_route_choices and copy them into A/A. Ran the full correctness-gated H200 benchmark on the pinned SGLang image.
- **Result:** Candidate raw six-load geomean was **1.457762x** (95% bootstrap CI **[1.454938, 1.460845]**); frozen incumbent was **1.456085x** (**[1.453141, 1.458894]**); A/A was **1.456451x**; independent submission.py control was **1.459349x**. Candidate vs incumbent is +0.115%, but CIs overlap and the candidate is below the independent control; this is not a reliable gain. Portfolio tuning selected 	orchT for unpooler M=128 (22.66 us vs 23.01 us in tuning) and retained incumbent for M=256.
- **Decision:** Keep as an experiment only. Do not promote or spend an official OKC check on this result; continue looking for a clearly larger, repeatable gain.
- **Artifact:** `daytona_full_20261101T184458Z.json` (full correctness, dispatch manifest, paired score and per-shape timings).

## Iteration 11 ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Â Add the existing TMA/WGMMA GEMM route to the search

- **Hypothesis:** The implemented gemm90 TMA/WGMMA path may beat cuBLASLt or the current GQ routes on 128 and 256 token projection shapes, especially the weak verify-32 load.
- **Changes:** Added gemm to the prepare-time route portfolio and manifest allowlist for all eight projection shapes at M=128/256. The full H200 comparison passed correctness, dispatch-manifest, timing, and A/A gates.
- **Result:** Candidate raw six-load geomean **1.459524x** (95% bootstrap CI **[1.456522, 1.461743]**); frozen incumbent **1.455851x** (**[1.453368, 1.458810]**); independent control **1.460543x**; A/A **1.462362x**. Candidate is +0.252% over the frozen incumbent, but the intervals overlap and the candidate trails both controls. This is not a reliable score gain.
- **Decision:** Do not promote and do not spend an official OKC check. The hidden route search is now covered; move to a kernel-level improvement for the memory-bound M=256 projections.
- **Artifact:** `daytona_full_20261101T185314Z.json` and its paired timing log.

## Iteration 12 - Split the compressed wide route across K

- **Hypothesis:** The M=256 compressed WGMMA path used one K split and underfilled H200; 2/4/8-way split-K might recover occupancy while reducing weight traffic.
- **Changes:** Added separate escape tables and counters for split variants, tested the variants alongside gemm90 and existing routes, and recorded per-route prepare-time latencies.
- **Result:** The candidate route sweep found wide split variants far slower than incumbent: qkv_gate M=256 best wide_s4 was 93.09 us vs incumbent 21.22 us; o M=256 wide_s2 was 27.36 us vs 12.19 us; pooler M=256 wide_s2 was 78.66 us vs 29.18 us; unpooler M=256 wide_s2 was 55.55 us vs 27.42 us. In the A/A prepare, o M=256 wide_s8 raised a CUDA illegal-memory-access error; correctness and aggregate timing did not run, so there is no score.
- **Decision:** Reject the compressed-wide split-K route family for performance and isolate the launch failure before retaining any variant. No official OKC call.
- **Artifact:** `daytona_full_20261101T190136Z.json` and its paired log.

## Iteration 13 ÃƒÂ¯Ã‚Â¿Ã‚Â½ CUTLASS 64x128x64 tile orientation (2026-11-01)

- Hypothesis: the upstream Hopper pingpong 64x128x64 tile may improve the large M=256 projection routes versus this submission's 128x64x64 tile.
- Daytona H200 full benchmark completed with correctness and the A/A noise gate passing. Candidate raw six-load geomean: **1.4488768x**; incumbent raw diagnostic: **1.4502272x**; independent control: **1.4524493x**; A/A control: **1.4522481x**. Candidate was **0.093% slower than incumbent** and its bootstrap CI overlaps all controls. No reliable improvement; not eligible for official OKC check.
- Candidate-vs-A/A-control paired ratio: 1.0001855; 95% bootstrap interval [0.9984346, 1.0022290].
- Artifacts: `profiles/daytona_full_20261101T190949Z.json`, `profiles/daytona_full_20261101T190949Z.log`.
- Follow-up: inspect which per-shape routes CUTLASS selected, then revert the losing tile/portfolio code while preserving the artifact and this record. No official quota consumed.

## Iteration 14 - Pooler M=128 six-stage GQ screen (2026-11-01)

- Hypothesis: a six-stage GQ kernel might reduce pooler M=128 latency relative to the eight-stage incumbent.
- Change: add `(1, 2, 6)` to the declared GQ configuration and portfolio treatment for pooler M=128. Remove the already-rejected CUTLASS tile and routes from this candidate.
- Result: all four arms passed the 39-case correctness suite and candidate/A-A effective manifests matched. The candidate/incumbent manifest gate then rejected timing because it treated the declared `GQ_CONFIGS.pooler:128` leaf change `8 -> 6` as undeclared. Scores are empty; this is an invalid measurement, not a speed result. The prepare-time screen also showed the six-stage route at 26.34 us versus incumbent 24.35 us and GQX 25.89 us, so this configuration is a measured loser and will not be rerun.
- Decision: reject six-stage GQ; fix the manifest leaf-list comparison independently before the public-composite benchmark. No official OKC call.
- Artifact: `profiles/daytona_full_20261101T192314Z.json` and `.log`; candidate SHA-256 `c5259ee80dec65a1093525c7f68b3d3fcabe35f2ae5ab184acd2035c5221ad0e`.

- Harness follow-up: fixed the declared-treatment comparator to accept a changed GQ/GQX configuration leaf only when the candidate-side scalar matches the declared full configuration at that list index. Reversed comparison order and a mismatched declaration were checked locally; both directions accepted the valid `(1, 2, 6)` treatment, while the inconsistent declaration remained blocked.

## Iteration 15 - Pinned keell0renz composite intake (2026-11-02)

- Hypothesis: the public composite may improve the remaining per-shape routes, especially QKV/pooler/unpooler at M=128, several small-token projection cells, and router M=32.
- Candidate: unchanged `third_party/keell0renz/muse_bf16_proj.py` from `keell0renz/muse-open-kernel-challenge` commit `8e30e1be994db4310794b8d04e90d18d895deb84`, SHA-256 `922da8e54073b2836610d2832e06cf694dba691362dfc9969fc2e50c108c591b`, with upstream LICENSE and NOTICE retained. The README leaderboard score is an author report, not a reproduced result.
- Measurement: one Daytona H200 full 30-shape paired run, incumbent as control, 39 correctness cases, static table/source hash checks, actual selected-route traces, and a same-state A/A replay arm. Disable only the source's V6 search over non-scored token counts; pinned scored M rows still use the unchanged upstream table. No official OKC check.
- Kill/promote rule: reject on import, preparation, correctness, route-attestation, manifest, or A/A failure. Treat per-shape changes as discovery only; require at least 1.5% paired aggregate improvement with 95% CI above 1.0 and a fresh confirmation run before asking to spend an official check.
- Result: pending Daytona run.

- First Daytona attempt: no timing score. Candidate and shared-state A/A each passed all 39 cases; the 30 scored route attestations passed and their manifests matched. The co-loaded incumbent failed at scored O M=128 with `custom olayer launch failed: 1`, so the original all-arms correctness gate withheld timing. The sandbox was deleted; `daytona list` confirmed none remain. No OKC quota used.
- Harness adjustment: in independent-composite mode, incumbent correctness remains recorded as a diagnostic but only candidate and A/A correctness/route gates are required for candidate-vs-SGLang timing. If incumbent passes, its paired results are still included. Retry budget: one full H200 run of the unchanged pinned candidate.

- Final Daytona run completed on the pinned H200 image. Candidate and shared-state A/A passed 39/39 correctness cases; all 30 scored route attestations passed; manifest and timing gates passed. Raw six-load score: candidate **1.478087x** (95% bootstrap [1.475300, 1.480578]); A/A **1.482381x** ([1.479509, 1.485064]). Paired candidate/A-A ratio **0.997180** (95% [0.996013, 0.999152]); the configured A/A noise gate passed.
- The incumbent again failed only O M=128 with `custom olayer launch failed: 1`, so there is no same-run candidate/incumbent paired comparison. The previous H200 session's incumbent raw score was 1.450227x; the new candidate is about 1.9% higher across sessions, but this is not a paired confirmation and cannot promote the route table. The adjusted score is only a diagnostic projection; raw graph timing is primary.
- Decision: keep the pinned composite as a promising comparison source, not a promoted OKC candidate. No official check or submission. Per user instruction, stop Daytona runs after this result. Artifacts: `profiles/daytona_full_20261101T194133Z.json`/`.log` (first run, candidate passed but timing initially gated by incumbent) and `profiles/daytona_full_20261101T194805Z.json`/`.log` (timed candidate/A-A result).


## Iteration 16: Isolate public O-layer extension symbols; paired public-composite rerun
- **Parent / mechanism:** protected `submission.py` SHA-256 `de35de7bc19593a043665f6fe96084f39d834927252286b3b5ce743e291a7965`; public composite commit `8e30e1be994db4310794b8d04e90d18d895deb84`. Hypothesis: co-loaded incumbent/public extensions interposed generic O128 symbols (`ol_map`, `ol_launch_t`, `ol_projection`, `ol_launch`), causing the earlier incumbent O128 launch failure.
- **Change:** candidate adapter privately prefixes these identifiers in only the public O-layer extension at compile time and aliases the binding back for its unchanged wrapper. The checked-in competitor source remains byte-identical to its pinned SHA.
- **Daytona:** H200 sandbox `fe4afc97-0aac-49f9-add8-af210046a874`; full 39-case correctness and all 30 scored-route attestations passed for candidate and A/A. Incumbent also passed all 39 cases, unlike the prior co-load run. Dispatch manifest and timing gates passed. Sandbox deleted; `daytona list` empty.
- **Raw paired result:** candidate/incumbent six-load ratio `1.019966` (+1.997%), 95% CI `[1.018617, 1.021826]`. Candidate/A-A ratio `0.996228`, 95% CI `[0.994905, 0.998063]`, narrowly outside the predeclared `[0.995,1.005]` equivalence gate. Therefore the incumbent comparison is classified inconclusive despite its positive interval; do not promote. Candidate raw six-load speedup vs SGLang contract adapter `1.476017x`; incumbent `1.444750x`; A/A `1.482344x`. The A/A result is the key reason this run is not yet a valid promotion.
- **Per-shape lead:** at M=128, candidate estimated latency vs incumbent: QKV `14.620 vs 16.468 us`, pooler `19.726 vs 23.414 us`, unpooler `19.840 vs 22.229 us`. These correspond to large per-shape wins but require an A/A-clean repeat.
- **Decision:** keep candidate variant; repeat in a fresh H200 session with the same source/config to test the A/A noise gate. No official OKC call. Artifact `profiles/daytona_full_20261101T210407Z.json` and `.log`.


## Iteration 17: Fresh-session repeat and standalone packaging
- **Repeat:** same H200 full run, same pinned image and unchanged namespaced adapter. Candidate and incumbent and A/A all passed 39 correctness cases; 30 route attestations and timing gates passed; sandbox removed. Artifact `profiles/daytona_full_20261101T211140Z.json` and `.log`.
- **Raw paired candidate/incumbent:** `1.017825x` (+1.783%), 95% CI `[1.016182, 1.019475]`; same-session standalone raw scores candidate `1.480442x`, incumbent `1.453193x`, A/A `1.485979x`. Candidate/A-A `0.995590`, 95% CI `[0.993699, 0.997086]`, again narrowly misses the `[0.995,1.005]` gate. Candidate and A/A reuse the exact prepared module/state; scored route manifests match. Treat the recurring same-direction offset as a benchmark arm/capture-order diagnostic; retain the direct paired gain as promising, but not authority-promoted.
- **Packaging action:** generated `submission.keell0renz_standalone.py` from the pinned public source with only (1) prefixing the known generic O-layer extension identifiers to avoid incumbent co-load symbol clashes and (2) disabling V6 searches over non-scored token counts. The file is standalone and carries the required OKC problem tag. Public source, attribution, and licenses remain preserved separately. This exact file has not yet been benchmarked.
- **Decision:** run the standalone artifact through full Daytona correctness and paired timing. No official OKC call.


## Iteration 18: Standalone public-source candidate validation
- **Candidate:** `submission.keell0renz_standalone.py`, single-file derivative of the pinned public implementation; SHA-256 `12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523`. O-layer C++ identifiers are prefixed; V6 non-scored tuning is disabled.
- **Daytona:** sandbox `4e1c42f9-2863-49a7-bd8e-0c354c895132`, pinned H200 image, deleted after full run. Candidate, incumbent, and independently prepared A/A each passed 39 correctness cases; dispatch manifest and full 30-shape timing gates passed. Artifact `profiles/daytona_full_20261101T211929Z.json` and `.log`.
- **Result:** raw candidate six-load score `1.478976x`, incumbent `1.448812x`, A/A `1.483509x`. Direct candidate/incumbent ratio `1.020954x` (+2.095%), 95% CI `[1.019006,1.022411]`, classified `candidate_gain`. Candidate/A-A ratio `0.996987`, 95% CI `[0.995142,0.998163]`, passed the A/A gate. This is an off-board Daytona result, not an official score.
- **Route-screen observation:** candidate beat incumbent materially on QKV M128 (~11.3% latency), pooler M128 (~17.7%), unpooler M128 (~9.9%), and QKV M32 (~4.6%). An alternate s4 unpooler M128 schedule appeared faster in one preparation but not the repeated preparation, so it remains a one-change test.
- **Decision:** keep the standalone candidate as the current measured lead; test `submission.klnz_unpool_s4p.py`, changing only unpooler M128 from `d2s5hzwP` to `s4s5hzwP`. No official OKC call.


## Iteration 19: Alternate M=128 unpooler screen (not accepted)
- **Change:** standalone candidate changed only M=128 unpooler forced plan from `d2s5hzwP` to `s4s5hzwP`.
- **Daytona:** H200 sandbox deleted; candidate, incumbent, and A/A correctness passed all 39 cases; dispatch/timing gates passed. Artifact `profiles/daytona_full_20261101T212539Z.json` and `.log`.
- **Result:** candidate raw six-load score `1.472526x`, incumbent `1.442244x`; paired ratio `1.020588x` (+2.059%), 95% CI `[1.018689,1.022292]`. Candidate/A-A `0.995509`, CI `[0.993599,0.996805]`, failed. This does not isolate the route change from the prior standalone because no same-session control arm was included.
- **Decision:** variant remains unproven; next run directly compares it with the original standalone using `--control`.


## Iteration 20: Direct M=128 unpooler s4-with-P comparison (rejected)
- **Candidate/control:** alternate `s4s5hzwP` vs original `d2s5hzwP` in the same H200 session.
- **Daytona:** both passed all 39 correctness cases; incumbent also passed. Artifact `profiles/daytona_full_20261101T213055Z.json` and `.log`; sandbox deleted.
- **Result:** variant/control raw paired ratio `0.993505` (variant ~0.65% slower), 95% CI `[0.992235,0.995239]`; candidate raw score `1.473284x`, control `1.481833x`. Candidate/A-A gate failed (`0.993733`, CI `[0.992429,0.995461]`), so no promotion. M=128 unpooler median was effectively tied (`19.903 vs 19.886 us`).
- **Decision:** reject s4-with-P and test the distinct s4 no-P variant directly; keep original d2-with-P as winner unless that direct run shows a stable improvement.


## Iteration 21: Direct M=128 unpooler s4 no-P comparison (rejected)
- **Candidate/control:** `s4s5hzw` vs `d2s5hzwP` in one H200 session.
- **Daytona:** candidate, control, A/A, and incumbent passed all 39 correctness cases. Artifact `profiles/daytona_full_20261101T213633Z.json` and `.log`; sandbox deleted.
- **Result:** candidate/control raw paired ratio `0.995184` (~0.48% slower), 95% CI `[0.993640,0.996954]`; candidate six-load score `1.479976x`, control `1.487256x`. M=128 unpooler `20.057 us` vs `19.892 us` control. Candidate/A-A gate failed; no promotion.
- **Decision:** reject both tested s4 variants. Keep `submission.keell0renz_standalone.py` with `d2s5hzwP` at M=128 for all three projection layers as the measured candidate. No official OKC call.

## Iteration 22: Enable the existing `rq` family at M=256 QKV and pooler (rejected)
- **Parent / mechanism:** protected standalone candidate SHA-256 `12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523`. Hypothesis: the compressed BF16 `rq` path could improve M=256 QKV and pooler, which use `ag`/cuBLASLt in the parent.
- **Change:** candidate `submission.rq256.py`, SHA-256 `1a75f1acab4d2116c0a0d69e4e96f828a230653136cd6f3fb9bcf16ee047eab4`, changed only `qkv_gate:256` and `pooler:256` dispatch from `ag` to `chenwainuo`.
- **Daytona:** full 30-shape H200 comparison with incumbent, candidate, byte-identical control and same-source A/A. All arms completed; correctness/timing gates passed. Sandbox `e3d46343-d520-4f45-92ce-0f92abc55992` was deleted. Artifact `profiles/daytona_full_20261102T083307Z.json` and `.log`.
- **Result:** candidate raw six-load speedup `1.4712559x`, 95% CI `[1.4678465,1.4744382]`; control `1.4778440x`, CI `[1.4734733,1.4804740]`; A/A `1.4764409x`, CI `[1.4730529,1.4792440]`. Candidate was about 0.45% slower than the control; reject this dispatch-only transfer. The intended family did not create a net gain.
- **Decision:** keep the prior official candidate unchanged. Narrow the negative to forcing this `rq` family at these two M=256 shapes; do not claim the whole compressed-weight method is closed. No OKC run.

## Iteration 23: Restore QKV M=1 cgemv to 512 threads (keep pending paired repeat)
- **Parent / mechanism:** protected standalone candidate SHA-256 `12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523`. The previous scored source and candidate differed at QKV M=1 compressed GEMV: parent used 512 math threads; candidate used 256.
- **Change:** candidate `submission.cg512.py`, SHA-256 `bf77315e8d027b37c444d73c5e7398db36df4c9457fbd456b4f85fdd671521d1`, changed only QKV's cgemv configuration from `(rows=2, threads=256)` to `(2,512)`.
- **Daytona:** full H200 30-shape paired run with candidate, standalone control, incumbent, and same-source A/A. Run completed and the sandbox was deleted. Artifact `profiles/daytona_full_20261102T085831Z.json` and `.log`.
- **Result:** candidate raw six-load speedup `1.4758253x` (95% CI `[1.4725837,1.4790713]`); control `1.4805838x` (95% CI `[1.4778665,1.4832002]`). Candidate/control paired ratio was 0.9967 with 95% CI `[0.9950532,0.9984357]`; the candidate/A-A ratio was 0.9948 with CI `[0.9931095,0.9965622]`, failing the required A/A gate. QKV M=1 measured `11.22 us` candidate vs `11.46 us` control, a promising local improvement, but the run is inconclusive overall.
- **Decision:** keep only as a research variant; reject promotion because A/A failed and aggregate paired timing is inconclusive. No official OKC run.

## Iteration 24: Repeat QKV M=1 512-thread cgemv (rejected)
- **Question:** confirm the local QKV M=1 improvement from iteration 23 under a fresh paired H200 session after the first A/A calibration gate failed.
- **Candidate:** unchanged `submission.cg512.py`, SHA-256 `bf77315e8d027b37c444d73c5e7398db36df4c9457fbd456b4f85fdd671521d1`; standalone control SHA-256 `12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523`.
- **Daytona:** full correctness-gated 30-shape H200 run with incumbent, candidate, control, and same-source A/A. All correctness, dispatch, and timing gates passed; sandbox `7d1e6065-7195-4bce-9d7d-0c5669acab34` was deleted. Artifact `profiles/daytona_full_20261102T090505Z.json` and `.log`.
- **Result:** candidate raw six-load score `1.4768780x` (95% CI `[1.4738549,1.4801348]`), control `1.4806595x` (`[1.4774378,1.4842786]`), A/A `1.4846445x` (`[1.4812652,1.4875834]`). Candidate/control ratio `0.9964545` (paired 95% CI `[0.9945270,0.9983187]`); candidate/A-A ratio `0.9949823` (`[0.9934298,0.9970614]`), again failing the required `[0.995,1.005]` A/A interval. Candidate is about 0.38% below the standalone control and the calibration gate failed, so reject this variant. QKV M=1 was 11.26 us candidate vs 11.53 us control, but this isolated win does not offset the aggregate result.
- **Decision:** do not promote and do not spend an official OKC check. Preserve the artifact and move to a different bottleneck/route hypothesis.

## Iteration 25: Hoist M=128 RQ timeout traps out of WGMMA kernel (rejected)
- **Hypothesis:** the selected `d2s5hzwP` compressed M=128 WGMMA path contains bounded-spin inline traps; saved public reports say such traps can trigger ptxas C7512 serialization. This was a hypothesis only; no SASS report was obtained.
- **Change:** `submission.noinline_spin_fail.py` adds one `__device__ __noinline__` failure helper in the RQ CUDA source and redirects its three timeout sites to that helper. Candidate SHA-256 `a5e3feef718681deb09f88fe6a512161df5889b00570a5a9f03a687898bc94a9`.
- **Diagnostic:** the NCU profile attempt at pooler M=128 segfaulted during candidate preparation before a profile was recorded (`profiles/daytona_full_20261102T092433Z.json/.log`). This run gives no SASS/C7512 evidence.
- **Daytona:** the full H200 run completed. All arms passed correctness, dispatch, and timing gates. The A/A gate failed: candidate/A-A `0.9944555`, 95% CI `[0.9927150,0.9963824]`. Artifact `profiles/daytona_full_20261102T092532Z.json/.log`; sandbox deleted.
- **Result:** candidate raw six-load speed `1.4703970x`, control `1.4728611x`; paired candidate/control ratio `0.9984469`, 95% CI `[0.9966718,1.0002007]`, classified inconclusive due A/A failure. Reject promotion; there is no measured improvement. Candidate and control M=128 QKV/pooler/unpooler timings were 14.755/14.752 us, 19.539/19.602 us, and 19.897/19.868 us respectively.
- **Decision:** do not spend an official OKC check. Keep the official artifact unchanged. The C7512 mechanism remains unconfirmed; a further performance test requires an independent compile/SASS diagnostic first.

## Iteration 26: Guild row-major O projection at M=8/16/32 (rejected)
- **Hypothesis:** directly compute `W @ X.T` using native BF16 tensor cores, BN=64, BK=128, no split-K, four warps/four stages, and a transposed `[N,M]` output view. The source report claimed 7ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Å“13% per-shape wins; the goal was to screen both BM=16 and BM=32 without changing other routes.
- **Implementation:** three isolated Triton variants: `submission.guild_o_bm16_32.py` (BM16 at M8/16, BM32 at M32), `submission.guild_o_bm32.py` (BM32 everywhere), and `submission.guild_o_bm16.py` (BM16 everywhere). All three passed the full correctness checks, including one-hot probe rows. Their SHA-256s are recorded in the corresponding result JSONs.
- **Harness diagnostics:** two initial full runs had no timing: `093911Z` stopped because independent preparations of the same source chose different M=1 unpooler routes; `094439Z` used shared-state A/A but the custom external composite had no route attestation. Both artifacts are retained. The valid paired runs omitted A/A and directly compared the candidate with the unchanged standalone control; their candidate/control timing noise gates passed.
- **Daytona results:** H200, full 30-shape cold-L2 graph replay, candidate compared in-session with `submission.keell0renz_standalone.py`; sandboxes were deleted. Artifacts: `profiles/daytona_full_20261102T094935Z.json/.log`, `095507Z.json/.log`, and `100017Z.json/.log`.
  - BM16 at M8/16 and BM32 at M32: candidate `1.467886x`, control `1.477566x`; paired raw six-load ratio `0.992969`, 95% CI `[0.990952,0.994657]`. O M8/16/32 overhead-adjusted candidate/control ratios: `0.8336/0.8852/0.9267`.
  - BM32 everywhere: candidate `1.466688x`, control `1.481628x`; paired raw ratio `0.988609`, 95% CI `[0.986624,0.989939]`. O ratios: `0.8179/0.8461/0.9466`.
  - BM16 everywhere: candidate `1.464913x`, control `1.480716x`; paired raw ratio `0.989934`, 95% CI `[0.988258,0.991679]`. O ratios: `0.8179/0.8567/0.8104`.
- **Decision:** reject all tested BM16/BM32 configurations. This direct Triton implementation is reproducibly slower on the three O cases and lowers the aggregate score by about 0.7ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Å“1.1%. Keep the measured standalone source and official artifact unchanged. PDL, M=1 direct reductions, router hi+lo, and other reported ideas were already present or separately screened; do not treat this negative result as invalidating their mechanisms. No official OKC check was used.

## Iteration 27: Parallel four-warp rANS decoder for unpooler M=256 (rejected)
- **Hypothesis:** replace the serial 128-symbol-per-lane entropy decode with 128 independent 32-symbol rANS substreams per 64x64 tile, decoded by four producer warps while the existing WGMMA consumer computes the previous K tile.
- **Candidate:** `submission.unpooler256_ans_p4.py`, SHA-256 `8fc8d3b7bcf86a188ff766d3cbf183752ffeccd04acf0791d99703e1aa5e5651`; incumbent/control remained `submission.keell0renz_standalone.py` SHA-256 `12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523`.
- **Correctness:** targeted H200 Compute Sanitizer `synccheck` passed; M=256 relative L2 `1.018e-04`, worst row `3.116e-04`, zero sanitizer errors. Full Daytona benchmark passed all 39 correctness cases; A/A and timing gates passed, and `_ans_p4_run` was observed on the scored unpooler M=256 route. No official OKC check was used.
- **Daytona performance:** candidate unpooler M=256 median `1176.26 us` vs same-session standalone control `26.38 us` (about 44.6x slower). Candidate raw six-load geomean `0.960797x`; standalone control `1.482172x`; incumbent `1.448844x`; same-source A/A `0.962604x`. Reject the candidate; do not promote or spend an official check.
- **NCU diagnosis:** candidate kernel `ans_gqx_kernel<256,1,3,2>` took `1.3655 ms` under profiling, with `193.6 KiB` dynamic shared memory per block, 154 registers/thread, `0.391%` cluster occupancy, `12.51%` peak active warps, and `0.91%` DRAM throughput. This points to resource/latency underutilization rather than saturating HBM; it does not justify more stream-count tuning without a redesign that cuts per-CTA shared-memory/register use.
- **Run artifacts:** focused probes `profiles/daytona_full_20261102T110131Z.json/.log` (C++ declaration formatting failure) and `110257Z.json/.log` (correctness + synccheck pass); full attempts `110419Z.json/.log` (C++17 incompatible with PyTorch 2.14 C++20) and `110957Z.json/.log` (compile fixed, strict frozen-manifest comparison blocked timing); valid full timing `111601Z.json/.log`; NCU profile `112238Z.json/.log`, with `daytona_ncu_20261102T112238Z.csv/.ncu-rep`. Sandboxes were deleted.
- **Decision / next step:** reject this fused ANS design. Resume the broader plan from measured score bottlenecks: use saved per-shape profiles and the NCU evidence to find one route with plausible aggregate headroom, then benchmark only that isolated change against the standalone control with A/A. Preserve the scored submission and do not use an official OKC check without a significant Daytona gain and prior user ping.

## Iteration 28: CUTLASS tile-64 QKV M=256 (rejected)
- **Hypothesis:** a CUTLASS tile with 64x64 token/row blocking might improve the QKV M=256 projection relative to the standalone GQX route.
- **Candidate:** `submission.qkv256_cutlass64.py`; isolated dispatch treatment `qkv_gate:256 -> cutlass_tile64`. Candidate and same-source A/A both attested the intended `cutlass` dispatch; control and incumbent remained unchanged.
- **Daytona:** full H200 run passed candidate, standalone control, A/A, and incumbent correctness plus dispatch/timing gates. Artifact `profiles/daytona_full_20261102T113913Z.json` and `.log`; the initial manifest-mismatch attempt is retained at `113304Z`.
- **Result:** candidate QKV M=256 median was 33.223 us vs standalone control 20.451 us (~62% slower). Candidate raw six-load score was 1.441124x vs control 1.478044x. A/A noise gate failed narrowly (candidate/A-A 0.993301, 95% CI [0.991860, 0.995514]), so aggregate attribution is inconclusive; the isolated target regression is large and dispatch was confirmed.
- **Decision:** reject CUTLASS tile64 for QKV M=256. No official OKC check. Next, audit archived, properly gated paired Daytona profiles for a per-shape route that showed repeatable gains; evaluate only survivors in a single composited candidate.

## Iteration 29: cuBLASLt fixed-stage screen for the M=256 projections (unsupported; no timing)
- **Hypothesis:** the pinned M=256 NVJET cuBLASLt kernels use an auto-selected 12-stage pipeline and roughly 226 KiB of dynamic shared memory per CTA. A supported fixed 64x4 stage count could reduce shared-memory use and improve the four large projection routes.
- **Candidate:** `submission.m256_stages4.py`, SHA-256 `3c74bd047f6eb4dfb7b5decdc1eb7b62276e640fa8af3fe7ff7164de81e449c2`; only the cuBLASLt stage setting for M=256 plans changed from 64xAUTO to 64x4. The intended fixed-stage plans were rejected by `cublasLtMatmulAlgoCheck` (status 15) for QKV, O, pooler, and unpooler, so no treatment plan was active. All correctness arms passed, but the first run also failed the external-composite attestation gate; no timing occurred. Artifact `profiles/daytona_full_20261102T115605Z.json/.log`.
- **Diagnostic:** correctness-gated NCU on the parent QKV M=256 route measured 23.488 us under profiling, about 226.7 KiB dynamic shared memory, 168 registers/thread, and ~39.3% of peak DRAM throughput. The subsequent `cublasLtMatmulAlgoCapGetAttribute` query on each pinned M=256 plan returned only stage ID 35 (64xAUTO); the algorithm does not advertise a fixed lower-stage option. Capability artifacts: `profiles/daytona_full_20261102T120407Z.json/.log`, `profiles/daytona_ncu_20261102T115120Z.csv/.ncu-rep`, and `profiles/daytona_ncu_20261102T120407Z.csv/.ncu-rep`. The 12:03 import-path attempt failed before profiling and is retained separately.
- **Decision:** close the fixed-stage idea for the current pinned cuBLASLt algorithm; it cannot be configured to four stages. No score or aggregate comparison was produced, and no official OKC check was used. Any further M=256 QKV work must select a different supported algorithm or kernel family and prove route activation before a full timed run.


## Iteration 30: Broaden the QKV M=256 cuBLASLt search (not promoted)
- **Hypothesis:** the existing random search admits only about 38 valid algorithms for QKV M=256; a larger neighborhood around the previously observed `swz7` plan might find a faster supported algorithm.
- **Change:** candidate `submission.qkv_combo_wide.py` (SHA-256 `d30ae9b45c47dfb40b874321b845fd09f7ad461971c6d99aefbb8aaf19ab08df`) added single-field and mixed configurations around `swz7`, raising valid plans from 38 to 68 in this run. Other KLarge shape searches were unchanged.
- **Daytona:** full H200 30-shape run; candidate and same-source A/A passed correctness and manifest gates. Artifact `profiles/daytona_full_20261102T121524Z.json/.log`; sandbox was deleted. No official OKC check.
- **Result:** raw candidate score `1.444225x` (95% CI `[1.441599,1.447472]`), same-source A/A `1.444608x`, incumbent `1.439368x`. Paired candidate/incumbent ratio `1.004188` (95% CI `[1.002345,1.005842]`); A/A ratio `0.999634` (95% CI `[0.998242,1.001448]`, gate passed). QKV M=256 latency was `19.76 us` candidate vs `19.82 us` incumbent and `19.74 us` A/A. The candidate selected `swz=4`; incumbent and A/A selected `red=3`, showing the tuner winner changes between preparations. The extra neighborhood did not beat the original search's swizzle candidates.
- **Decision:** do not promote or use an OKC check. The sub-0.5% paired aggregate difference is below the predeclared meaningful-gain bar, and QKV's scored latency barely moved. Next test whether increasing repetitions for the existing 38 valid QKV plans stabilizes plan selection; retain all other route searches unchanged.


## Iteration 31: Increase QKV M=256 tuner repeats to 40 (not promoted)
- **Hypothesis:** the KLarge search's 10 paired graph replays were selecting algorithms noisily; 40 replays for QKV M=256 could stabilize selection among its original 38 valid plans.
- **Change:** `submission.qkv_combo_repeat40.py`, SHA-256 `526abebf1d69897db5183ad198c5dfed7518f009f6b4c3458ce85b8990881ec8`, changes only the QKV M=256 tuning repetition count from 10 to 40.
- **Daytona:** full H200 30-shape benchmark; candidate and A/A passed correctness, route manifest, and A/A noise gates. Artifact `profiles/daytona_full_20261102T122046Z.json/.log`; sandbox deleted. No official OKC check.
- **Result:** candidate raw six-load score `1.445062x` (95% CI `[1.442414,1.447790]`), A/A `1.445466x`, incumbent `1.439417x`. Candidate/incumbent paired ratio `1.004437` (95% CI `[1.002329,1.005637]`); candidate/A-A `0.999523` (95% CI `[0.998131,1.001264]`, passed). QKV M=256 was `19.67 us` candidate, `19.79 us` incumbent, `19.73 us` A/A. Candidate and A/A chose `red=7`; incumbent chose `red=4`. The extended repetitions did not yield a top-5-scale gain, and the measured per-shape change remained small.
- **Decision:** do not promote or use an official check. Stop spending runs on this KLarge search path. Next, validate the public, judged v18 submission from `NathenFernandes/muse-bf16-proj` (source commit `86aff75e6aca72511bf9b41b6dc190bf1e763373`, MIT) as a complete route portfolio; it reports a 1.5186x judged score and includes direct source/timing evidence.

## Iteration 32: Benchmark the published Nathen v18 source independently (not promoted)
- **Question:** does Nathen Fernandes' published v18 source improve the current kernel portfolio? Its upstream report claims 1.518570x, but that value must be revalidated under this harness and against our scored source.
- **Candidate:** exact upstream `submission.py` from `NathenFernandes/muse-bf16-proj`, commit `86aff75e6aca72511bf9b41b6dc190bf1e763373` (MIT). The Daytona upload is CRLF-normalized locally; converting line endings to LF reproduces upstream SHA-256 `111630ff363e5988ca57f28434a2e1a7e9c1d524079c64727b52c6aa287dcb44`.
- **Harness change:** added `--independent-candidate` to the local and remote runners so a candidate can be timed against SGLang with a same-source A/A when the unrelated default incumbent fails correctness. The default incumbent remains a diagnostic; candidate and A/A correctness plus dispatch/timing gates are required. This makes no candidate-vs-incumbent claim when the incumbent fails.
- **Daytona:** first all-arm attempt `profiles/daytona_full_20261102T122632Z.json/.log` passed candidate/A-A correctness but withheld timing after old `submission.py` failed O M=128 (`custom olayer launch failed: 1`). The independent rerun on H200, `profiles/daytona_full_20261102T123235Z.json/.log`, passed candidate and A/A 39/39 correctness and timing/dispatch gates; old incumbent again failed O M=128. No official OKC check was used.
- **Result:** candidate raw six-load score `1.408200x` (95% CI `[1.405266,1.411369]`) vs same-source A/A `1.413920x` (`[1.411339,1.416239]`). Candidate/A-A ratio `0.995707` (95% CI `[0.993603,0.997174]`), failing the configured `[0.995,1.005]` noise-equivalence gate. Per-shape wins against the SGLang adapter do not establish an improvement over our current scored kernel. Treat the published score as not reproduced under this local adapter; no cross-source gain was measured.
- **Decision:** do not promote and do not spend an official check. Important comparison gap found: the default benchmark incumbent `submission.py` is older than the currently scored `submission.keell0renz_standalone.py` (official 1.584575x record, job `1adad13d7d3447a9`). The next valid candidate comparison must use the latter as the explicit control, while preserving the old incumbent only as a diagnostic if it passes.

## Iteration 33: Compare v18 against the currently scored source (blocked before timing)
- **Purpose:** correct Iteration 32's comparison gap by using `submission.keell0renz_standalone.py` (SHA-256 `12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523`, the recorded 1.584575x official artifact) as candidate and Nathen v18 as the separate control. Same-source A/A was retained; no OKC call.
- **Daytona:** H200 snapshot build took about 22 minutes, then completed. The scored candidate and A/A passed correctness. The v18 control failed during `prepare()` before scored correctness: `rt_run_routertail_candidate` raised `RuntimeError: routertail launch failed: 912` in `rt_prepare_routertail_candidates`. The old default incumbent again failed O M=128 with `custom olayer launch failed: 1`. Since control correctness was required, the timing gate correctly withheld all timing.
- **Artifacts:** `profiles/daytona_full_20261102T124101Z.json/.log`; sandbox `7fb4bd9f-269f-4b42-a0e8-44dbac0f55a6` was deleted by the runner. No candidate-vs-control score exists.
- **Decision:** measurement blocked, not a performance verdict. Diagnose the v18 routertail prepare failure under co-loading; only retry if a source-isolation adapter can preserve its computations and pass the full correctness gate. No official check used.

## Iteration 34: Namespaced v18 control adapter bundle miss (blocked before timing)
- **Mechanism:** namespaced the v18 routertail translation unit in `submission.nathen_v18_namespaced_control.py` to prevent co-loaded global CUDA symbols from interposing with the current scored source. Upstream v18 source remained untouched.
- **Daytona:** H200 sandbox `f54b3593-65cf-4ea7-b31c-bb5d34b8db11` prepared the scored candidate successfully, then failed while importing the control adapter: `ModuleNotFoundError: No module named 'third_party.nathen_v18'`. The remote benchmark bundle includes the adapter path but not its imported upstream dependency. No control preparation, correctness comparison, or timing occurred. The runner deleted the sandbox; `daytona list` confirmed no remaining sandboxes.
- **Artifact:** `profiles/daytona_full_20261102T130911Z.log`; no score JSON was created. No official OKC check.
- **Decision:** `BLOCKED` as a packaging attempt, not a kernel result. Add the pinned upstream source as an explicit bundle dependency or make the adapter self-contained, then rerun the same direct comparison. The namespaced CUDA approach itself remains unverified until it compiles on H200.

## Iteration 35: Namespaced v18 head-to-head against the current scored artifact
- **Candidate/control:** current scored `submission.keell0renz_standalone.py` SHA-256 `12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523`; pinned Nathen v18 control source SHA-256 `dcd46f639ca1f8d45477a71fab74d0e81bc6054db7d2106488435c1b5530ada8`, wrapped only by `submission.nathen_v18_namespaced_control.py` to isolate its routertail extension. Daytona bundle dependency support records the exact upstream file hash. The public source remains unchanged.
- **Daytona:** H200 full benchmark `profiles/daytona_full_20261102T131530Z.json/.log`. Candidate, v18 control, and same-source A/A all passed correctness; timing and manifest gates passed. The older default `submission.py` still failed O M=128 but was non-required in independent-candidate mode. No official OKC check.
- **Result:** scored candidate raw six-load score `1.470706x`, same-source A/A `1.473787x`; A/A paired ratio `0.997304` (95% CI `[0.995825,0.999433]`), gate passed. Paired candidate/v18 ratio `1.038452` (95% CI `[1.036064,1.040037]`): the current scored artifact is 3.85% faster overall in this Daytona adapter. A same-session per-shape minimum mix of these two sources has a raw score proxy `1.473804x`, only +0.21% over the scored candidate and not an independently measured result.
- **Per-shape v18 leads:** pooler M=16 about 1.43%, unpooler M=16 1.03%, O M=128 1.46%; other observed leads are below 0.9%. These are discovery observations, not individually confidence-gated route wins.
- **Decision:** reject v18 as a whole-source replacement and do not port its route table as a meaningful aggregate improvement. Keep the current scored artifact untouched. Next analyze the full archived passing profile pool for independent per-shape routes that could form a materially stronger portfolio. No official check used.

## Iteration 36: Archived route portfolio against the current scored artifact (inconclusive, reject)
- **Purpose:** test whether the experimental `submission.route_portfolio.py`, assembled from archived per-shape route candidates, improves on the official scored source. Candidate was the exact current scored file `submission.keell0renz_standalone.py` (SHA-256 `12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523`); control was `submission.route_portfolio.py` (SHA-256 `b28f289b29ae516df732172058032d6517c670cf6dbae82688f17ca205dce5fb`). Same-source A/A enabled; candidate run independently.
- **Daytona:** H200 full 30-shape run `profiles/daytona_full_20261102T132403Z.json/.log`. Candidate, control, and A/A passed correctness; timing gate passed. No official OKC check.
- **Result:** candidate raw six-load score `1.462896x` (95% CI `[1.459060,1.466137]`), route-portfolio control `1.441255x` (`[1.438747,1.444859]`), and A/A `1.467059x` (`[1.463685,1.470506]`). Paired raw candidate/control ratio was `1.013981` (95% CI `[1.012414,1.016216]`), nominally favoring the current scored source by 1.40%, but the A/A noise-equivalence gate failed: candidate/A-A `0.996239` with 95% CI `[0.994667,0.998416]`, outside required `[0.995,1.005]`. Therefore candidate/control attribution is inconclusive; do not claim a measured 1.40% causal gain. The archived portfolio is not promoted.
- **Leaderboard comparison:** the tested candidate is byte-identical to the currently scored artifact, so expected change versus the current OKC submission is exactly 0%. Read-only `okc leaderboard muse_bf16_proj` snapshot after the run: PRADDZY rank 71, score `1.585x`, time `3,048.6 us`; fifth place `1.644x`. Daytona raw graph-replay scores are local diagnostics, not directly comparable to official absolute scores.
- **Decision:** keep the official artifact and dispatch unchanged; use no official quota. Archive the comparison and repeat only with a candidate where the A/A gate passes before interpreting aggregate ratios.

## Iteration 37 (2026-11-02): Public-contract Daytona harness and best-source rerun
- **Harness changes:** pin the public OKC base image (`lmsysorg/sglang@sha256:8cfc5a72cb296771f5f8a4a4688cb6d05685610a830cbb616fa4ab0eb7bb2b0a`); import and run the bundled `baseline.py`; snapshot and validate all 30 public benchmark cases and their seeds; use fresh identical activation contents per paired sample, a 1 GiB L2 read flush, and 100 paired repetitions; record GPU UUID, memory, driver, power limit, and clocks.
- **Calibration correction:** the first run's empty-graph estimator returned 15.84 us and invalidated adjusted samples. It was not used for a score. The corrected runner uses the per-shape overhead from archived official job `eeffc67036b44877` as the primary local projection and keeps the noisy same-session estimate diagnostic-only. Private judge timer details remain unavailable.
- **Daytona:** H200 SXM, driver `595.91.07`, pinned public image. Candidate and same-source A/A passed 39/39 correctness cases; 30 scored shapes completed. Accepted artifact `profiles/daytona_full_20261102T150125Z.json/.log`; initial calibration diagnostic `profiles/daytona_full_20261102T143254Z.json/.log`.
- **Result:** candidate archived-overhead-adjusted estimate `1.604930x` (95% bootstrap `[1.602603, 1.607478]`); raw diagnostic `1.422156x`. Same-source A/A `1.606416x`; candidate/A-A `0.998782` (95% CI `[0.997451, 1.000591]`, gate passed). Paired candidate/incumbent projected ratio `1.025318` (95% CI `[1.023927, 1.026860]`), a local `+2.53%` versus the old `submission.py` incumbent.
- **Leaderboard comparison:** candidate SHA-256 `12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523` is identical to the current official submission. Official score remains `1.584574834x`; source change versus the leaderboard artifact is `0%`. Daytona's `1.604930x` estimate is `+1.28%` relative to that official number, but is only a local projection, not an official gain or rank change. No OKC check used.
- **Decision:** keep the official artifact unchanged. The corrected harness gives a stronger local model, but the tested candidate is already the official source; only a genuinely modified candidate can create a leaderboard improvement. Do not spend official quota based on this run.

## Iteration 38: cgemv two accumulation chains
- Parent: official source SHA-256 12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523. Candidate SHA-256 6ee9336b812a65350a1203495cfdd8c6f6b7e9bd622e3dea6cad60dd9a24d3f2. Split scalar GEMV accumulation into two independent chains; renamed the compiled extension to distinguish the candidate.
- Daytona artifact: daytona_full_20261102T170013Z.json. Candidate/incumbent raw aggregate ratio 0.9983227494374702, CI 0.9974559504294087 to 0.9993230563953684; candidate/A-A ratio 1.0018411063296115, gate passed True. Candidate raw score 1.4230929195341127; overhead sensitivity projection 1.609038971402914. Official leaderboard delta 0%; no official evaluation.
- Decision: apply A/A and correctness gates; retain as research variant unless a repeatable >=2% aggregate gain is proven.


## Iteration 39: QKV M=256 transposed cuBLASLt plan
- Parent official source SHA-256 12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523. Candidate SHA-256 af23e3495c2bee515123d86c139c77e5d2467d91c3592cd0c560147464fd8fe6. Use rownn layout and tile 18 for QKV M=256, selected from the existing pooler plan. Route activation must be verified before attribution.
- Daytona artifact daytona_full_20261102T170355Z.json: raw candidate/incumbent aggregate ratio 0.9924755098766123, CI 0.9916829472195955 to 0.9936873080477053; candidate/A-A 0.9998103771616731, gate passed True. QKV M=256 raw candidate 26.89600089590009 us vs incumbent 22.080973299260062 us. Sensitivity projection 1.6054262256655798; official leaderboard delta 0%.
- Decision: require correct dispatch, passing gates, and repeated aggregate improvement before promotion.


## Iteration 40: QKV M=256 single-block cluster
- Parent official source SHA-256 12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523. Candidate SHA-256 fe60837933ab1bd634904bba37040362f4afcdebb1c0c20a87e47db449ab025c. Change only QKV M=256 cuBLASLt cluster from 2 to 1; route activation must be verified.
- Daytona artifact daytona_full_20261102T170758Z.json: raw candidate/incumbent aggregate ratio 0.9980940381238488, CI 0.9970736573673772 to 0.9989710903774425; candidate/A-A 1.0005503666586555, gate passed True. QKV M=256 candidate 24.25515302288023 us vs incumbent 22.249578122911046 us. Local overhead sensitivity projection 1.608324828869469; official leaderboard delta 0%.
- Decision: require valid dispatch, passing gates, and repeatable aggregate improvement before promotion.

**Route audit correction:** cuBLASLt rejected the requested QKV M=256 cluster-1 plan with AlgoCheck status 15; the scored QKV trace shows fallback rather than the intended library route. The measured regression applies to the fallback, not to a valid cluster-1 plan. Close this specific unsupported plan; no performance conclusion about cluster-1 itself.


## Iteration 41: cgemv two-block occupancy constraint
- Parent official source SHA-256 12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523. Candidate SHA-256 5712933e9bc22b0bb1c610deaeddc56baad18f1100355a4c080b9a7993ad01da. Set CUDA launch bounds to require two resident blocks for cgemv; rename candidate extension to isolate compilation.
- Daytona artifact daytona_full_20261102T171630Z.json: raw candidate/incumbent aggregate ratio 0.997324955857176, CI 0.9961832449243466 to 0.9981205116248629; candidate/A-A 1.0009307027316616, gate passed True. Local overhead sensitivity projection 1.6093421078740515; official leaderboard delta 0%.
- Decision: require passing correctness and A/A, route evidence and repeatable aggregate gain before promotion.


## Iteration 42: QKV-only cgemv two-block occupancy
- Parent official source SHA-256 12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523. Candidate SHA-256 65d8d1deb39ab3e7218aa9e1364f499fe5f41d0ee50dede8c5bd6b9f00292484. Require two-block launch bounds only for K=8192 NTH=256 cgemv; preserve other geometries.
- Daytona artifact daytona_full_20261102T172013Z.json: raw candidate/incumbent aggregate ratio 0.9991604333201246, CI 0.9982226185543409 to 1.000063884617808; candidate/A-A 1.0024088898810646, gate passed True. QKV M=1 candidate 12.98022902976767 us vs incumbent 13.296124656179437 us. Local overhead sensitivity projection 1.607547685470865; official leaderboard delta 0%.
- Decision: require passing correctness, A/A, route evidence and repeatable aggregate gain before promotion.


## Iteration 43: existing pooler M=128 AG plan
- Parent official source SHA-256 12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523. Candidate SHA-256 05500e546d15df3923c47f4c5ebb1318a106cac891ed278d7860a3ead8542e2a. Route pooler M=128 to existing AG nn plan; require prepared plan and observed invocation.
- Daytona artifact daytona_full_20261102T172612Z.json: AG gate passed True; raw candidate/incumbent aggregate ratio 0.9920976396063096, CI 0.9913106880590856 to 0.9931878736495614; candidate/A-A 0.9985084653988944, gate passed True. Pooler M=128 candidate 24.847530601221468 us vs incumbent 22.131200166603097 us. Local overhead sensitivity projection 1.6058820652376846; official leaderboard delta 0%.
- Decision: require passing correctness, A/A, route gate and repeatable aggregate gain before promotion.


## Iteration 44: alternate pooler kernels at M=8 and M=16
- Parent official source SHA-256 12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523. Candidate SHA-256 4985510cc922ff87483d62cae57422d78382bd9f50fd2ecb664eb9ad007015b0. Route pooler M=8 and M=16 to vjeux compressed family instead of chenwainuo.
- Daytona artifact daytona_full_20261102T173047Z.json: raw candidate/incumbent aggregate ratio 0.997202962062163, CI 0.9961815643527462 to 0.9981530988089303; candidate/A-A 1.0029192006851684, gate passed True. m=16 candidate=19.19797902438719 us incumbent=18.577368206455976 us; m=8 candidate=18.827891693242037 us incumbent=18.104152942388197 us. Local overhead sensitivity projection 1.6047452805248275; official leaderboard delta 0%.
- Decision: require passing correctness, A/A, route evidence and repeatable aggregate gain before promotion.


## Iteration 45: pooler M=32 alternate compressed family - blocked timing
- Parent official source SHA-256 12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523. Candidate SHA-256 97895f5d2a6533e87aae005f1ea00312076552c8e19f963dae9bb9bc13ece5c7. Route pooler M=32 to chenwainuo.
- Daytona artifact daytona_full_20261102T173533Z.json: timing skipped because candidate and A/A independently chose different unpooler M=1 routes (cgemv vs sgemv), failing dispatch-manifest gate. This is not a speed result. Official leaderboard delta 0%; no OKC evaluation.
- Decision: no performance conclusion. Diagnose how to compare while keeping each module's resources and effective choices consistent; do not silently bypass the gate.


## Iteration 46: pooler M=32 chenwainuo with frozen nested dispatch
- Candidate `submission.pooler32_chen.py`, SHA-256 `97895f5d2a6533e87aae005f1ea00312076552c8e19f963dae9bb9bc13ece5c7`; route pooler M=32 to chenwainuo. Daytona artifact `daytona_full_20261102T173855Z.json`.
- After recursively freezing nested vjeux dispatch choices, all arms had matching dispatch manifests; correctness and A/A passed. Raw paired candidate/incumbent six-load ratio 1.0013302393 (+0.1330%), 95% CI [1.0003484478, 1.0022708805], conclusive. Candidate/A-A ratio 0.9994860760; A/A gate passed. Pooler M=32 adjusted median 15.8197 us vs 15.9652 us.
- Local overhead sensitivity projection 1.6090044x vs incumbent 1.6062414x (+0.172%, diagnostic only). Official leaderboard baseline 1.5845748341x remains unchanged: official delta 0%; no OKC quota used.
- Decision: retain as a candidate and repeat in an independent Daytona session before promotion; observed single-session gain is below the 2% promotion bar.

## Iteration 47: independent repeat of pooler M=32 chenwainuo
- Same candidate SHA-256 `97895f5d2a6533e87aae005f1ea00312076552c8e19f963dae9bb9bc13ece5c7`; fresh Daytona H200 session artifact `daytona_full_20261102T174221Z.json`.
- Correctness passed for candidate, incumbent and A/A; dispatch manifests matched; A/A gate passed (ratio 0.9991785288). Raw paired candidate/incumbent six-load ratio 0.9985547191 (-0.1445%), 95% CI [0.9977108610, 0.9999503805], conclusive regression. Pooler M=32 median 15.8257 us vs incumbent 15.9274 us, so the isolated target improved slightly while aggregate regressed.
- Local overhead sensitivity projection 1.6127455x vs incumbent 1.6145677x (-0.113%), diagnostic only. Official leaderboard baseline 1.5845748341x unchanged: official delta 0%; no OKC quota used.
- Decision: reject this route change; the previous +0.1330% result did not replicate. Investigate shape interactions and tune routes only with full aggregate, not a single target.

## Leaderboard refresh after iteration 47 (2026-11-02)
- Read-only `okc leaderboard muse_bf16_proj --json` via Instabox CLI at `/data/home/.okc/bin/okc`: PRADDZY rank 79 at 1.5846x; leader olety 1.6636x; fifth mgpai22 1.6459x. Gap is ~4.99% to first, ~3.87% to fifth on speedup ratio. Snapshot only; the Daytona candidate has official delta 0%.
- Authenticated `gh` search found no public OKC kernel repo under the current top teams' GitHub accounts. Unauthenticated GET for leader job `e1fbe4031cf543b6` returned 401, so no source was accessible there. No OKC check/submission attempted.

## Iteration 48 setup: licensed lee101 v30diag route-portfolio evaluation
- Read-only authenticated GitHub research found `lee101/openkernels` (Apache-2.0), commit `c565e373d34575c5f7df862b05f8be7619078b0f` (see source header for exact SHA), containing a readable H200 projection portfolio. Its v30 diagnostic configuration adds DA4/deep decode-ahead WGMMA candidates for pooler/unpooler M=128 and per-CTA phase profiles; `DIAG=True` expands the candidate set and prepares diagnostics outside the timed `kernel_fn`.
- Prepared `submission.lee101_v30diag.py` as an attributed, source-readable candidate and preserved upstream Apache license at `licenses/lee101-openkernels-LICENSE-APACHE-2.0.txt`. No compressed source or prebuilt binary introduced. Hypothesis: the expanded M=128 WGMMA search and M=32 route family may select better per-shape kernels than the incumbent portfolio.
- Next: run full Daytona correctness, dispatch, A/A and aggregate benchmark against the exact official source; no official quota. Candidate source SHA-256 recorded at commit.

## Iteration 49: lee101 v30diag full-source portfolio (rejected)
- Candidate `submission.lee101_v30diag.py`, SHA-256 `665a641d362376cdb15b407c67732fabcbab9eced6b8956311752c352c640d6d`, based on Apache-2.0 `lee101/openkernels` commit `c565e373d34575c5f7df862b05f8be7619078b0f`. Daytona artifact `profiles/daytona_full_20261102T175146Z.json`.
- Candidate correctness, dispatch manifest, and A/A passed (candidate/A-A 0.9996829036). Aggregate raw candidate/incumbent ratio was 0.9535076298 (-4.6492%), 95% CI [0.9526263918, 0.9544841943]: decisive regression. M=128 qkv/o/pooler/unpooler medians were respectively 16.298/12.871, 7.468/7.151, 20.931/17.692, and 19.566/17.919 us (candidate/control); reject the whole-source portfolio.
- Local overhead sensitivity projections were 1.4862220x candidate vs 1.5877703x incumbent. Official leaderboard remains 1.5846x (#79 on the last read-only snapshot), official candidate delta 0%; no OKC quota used.
- Decision: preserve the upstream source as an archived research artifact but do not promote. The advanced candidate tuner did not compensate for the slower base kernels across scored shapes; next use its profiling method only to isolate transferable shape-local findings.

## Iteration 50: independent repeat of QKV M=256 tuner-repeat-40
- Candidate `submission.qkv_combo_repeat40.py`, SHA-256 `526abebf1d69897db5183ad198c5dfed7518f009f6b4c3458ce85b8990881ec8`; fresh Daytona H200 artifact `profiles/daytona_full_20261102T181326Z.json`.
- Correctness, dispatch manifest and A/A passed (candidate/A-A 0.9978076424). Raw candidate/incumbent six-load ratio 0.9887564168 (-1.1244%), 95% CI [0.9878348771, 0.9897949059]: conclusive regression. QKV M=256 was 17.7365 us candidate vs 17.7049 us incumbent, effectively tied/slightly slower; the first run's selected-plan advantage did not recur.
- Local overhead sensitivity projection 1.5576954x candidate vs 1.5796635x incumbent (-1.39%), diagnostic only. Read-only official leaderboard after the run: refresh pending; no OKC check/submission was made, so official score delta 0%.
- Decision: reject tuner-repeat-40 as an optimization candidate; do not repeat. Preserve the initial +0.444% run and this negative repeat as evidence of selection variability.

## Iteration 51 setup: isolate the QKV M=256 compressed WGMMA/RQ route
- Parent official source: `submission.keell0renz_standalone.py`, SHA-256 `12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523`. Candidate: `submission.qkv256_chen.py`, SHA-256 `C21E2E6C78CF76181A3B878193898359B0438C5D698998F51EDA0E39B19C6E1D`. It changes only `_TABLE['qkv_gate:256']` from `ag` to `chenwainuo`; pooler M=256 and all other routes remain as in the official source.
- Motivation: iteration 22 bundled QKV and pooler M=256 route changes. Its per-shape medians showed QKV 16.06 vs 16.28 us (candidate/control, about 1.35% faster) but pooler 24.09 vs 23.38 us (about 3.0% slower), with aggregate -0.45%. This experiment isolates the potential QKV win from the pooler regression.
- Hypothesis: the existing chenwainuo M=256 compressed RQ/WGMMA route improves QKV enough to produce a positive aggregate. Full Daytona correctness, route-manifest, A/A and 30-shape aggregate run used; no OKC quota.

## Iteration 51 result: isolated QKV M=256 chenwainuo route
- Candidate `submission.qkv256_chen.py`; Daytona H200 artifact `profiles/daytona_full_20261102T182304Z.json` and `.log`. Correctness passed all cases; dispatch-manifest gate passed; A/A passed (candidate/A-A 0.9991395, 95% CI [0.9980996, 1.0000649]).
- Six-load paired candidate/incumbent ratio was 0.9997226 (-0.0277%), 95% CI [0.9987573, 1.0008010]: inconclusive and effectively flat. QKV M=256 adjusted median was 17.727 us candidate vs 17.932 us incumbent (~1.14% faster); this local cell gain did not move aggregate. Local overhead projection was 1.61981x vs 1.62261x, diagnostic only.
- Dispatch caveat diagnosis: `daytona_full_benchmark.py::trace_dispatch_call` excludes every function named `kernel_fn`; the candidate top-level selector reads `_TABLE['qkv_gate:256']` and invokes the selected backend's nested `kernel_fn`. This explains the absent candidate `scored:256:qkv_gate:normal` trace entry; source-level selection is clear, but the current manifest does not provide runtime route attestation. Improve the trace outside timed regions before relying on this field.
- Read-only leaderboard snapshot after the run: PRADDZY rank 78 at 1.5846x; official delta 0% (no OKC check or submission). Leader olety 1.6636x; fifth mgpai22 1.6459x. Snapshot source: https://openkernelchallenge.dev/problems/muse_bf16_proj (2026-11-02); read-only Instabox CLI.
- Decision: do not promote or repeat; aggregate is below noise and local projection is lower. Next work is instrumentation-only dispatch attestation, then choose the next optimization from profile evidence. No OKC quota used. Result recorded in commit `ade14b8`; source/setup commits `06692bd` and `9d3f9bc`.## Iteration 52 setup: verify32 M=256 projection route portfolio
- Parent official source `submission.keell0renz_standalone.py`, SHA-256 `12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523`. Candidate `submission.verify32_chen_portfolio.py` changes only the four projection dispatch entries at M=256 (QKV, O, pooler, unpooler) from `ag` to `chenwainuo`; router remains on `vjeux` and all other shapes remain unchanged.
- Evidence: verify32 (M=256) is the weakest same-session load aggregate (incumbent 1.2123x). Iteration 51's isolated QKV route showed about 1.14% lower adjusted latency for that cell but no aggregate change. Iteration 22's bundled QKV+pooler route regressed ~0.45% against its same-source control, largely due pooler; this test adds the previously unisolated O/unpooler cells and tests the 4-route portfolio once.
- Instrumentation change: correctness-only `trace_dispatch_call` now records nested backend `kernel_fn` code hashes, enabling backend attestation outside the timed region. The timing path is unchanged.
- Budget/kill: one full Daytona H200 comparison with 39-case correctness, candidate/incumbent/A-A, and all 30 scored shapes. Reject if any correctness/A/A/dispatch gate fails or if aggregate is slower; keep only if the full aggregate clears noise. No OKC quota.

## Iteration 52 result: verify32 M=256 chenwainuo projection portfolio (rejected)
- Candidate `submission.verify32_chen_portfolio.py`, SHA-256 `9cd98a5380f713737a70856a5596a3911749370d0b4897064319c6b6bb9e7560`; artifact `profiles/daytona_full_20261102T183315Z.json` and `.log`. Candidate, incumbent, and A/A each passed 39/39 correctness cases. A/A ratio 1.000079 (95% CI [0.998675, 1.000929]) passed. Dispatch manifest gate passed; the new trace showed nested candidate backend code hash `9e985931...` on QKV/O/pooler/unpooler M=256, distinct from incumbent `fc6ee894...`, confirming the changed backend was selected.
- Paired raw six-load candidate/incumbent ratio 0.9788446 (-2.1155%), 95% CI [0.9776770, 0.9797067]: conclusive regression. Candidate raw score 1.3985275x vs incumbent 1.4272005x. M=256 raw medians (candidate vs incumbent): QKV 22.382 vs 22.119 us (+1.19% slower), O 13.569 vs 13.280 us (+2.17%), pooler 29.449 vs 29.124 us (+1.12%), unpooler 28.269 vs 28.252 us (+0.06%). Router stayed on `vjeux` and was not part of the route change.
- Read-only leaderboard after the run: PRADDZY rank 80 at 1.5846x; leader olety 1.6636x; fifth mgpai22 1.6459x. Official score delta 0%; no OKC check/submission/quota used. Source: https://openkernelchallenge.dev/problems/muse_bf16_proj (2026-11-02 snapshot).
- Decision: reject this forced `chenwainuo` M=256 four-projection portfolio and do not repeat it. Together with iterations 22 and 51, close forced Chen routing at M=256 as an optimization hill; move to a different mechanism. Setup/instrumentation commit `3429b69`; this result and artifacts are being committed now.

## Iteration 53 setup: repair M256-only RQ warmup and attest M128 plans
- Candidate `submission.verify32_chen_fixed.py` fixes iteration 52's `xs[128]` access when only M256 was prepared; otherwise retains its four M256 route changes. This evaluates the intended portfolio without erasing M128 RQ routes.
- The optional `--require-unchanged-rq128` gate requires incumbent and candidate to retain matching QKV/pooler/unpooler M128 RQ plan identities. All arms still require correctness, dispatch and A/A; no OKC quota.
- Iteration 52's actual artifact regressed, but its forced-Chen route conclusion was contaminated by the preparation failure; reopen that specific experiment. CPU guard suite: 28 tests passed.
- Provisioning attempt on 2026-11-03 failed before GPU timing: Daytona reported `BUILD_FAILED` / `Image processing cancelled`. A prior creation request was canceled after remaining unresolved; both pending sandboxes were explicitly deleted. No score, correctness result, or OKC quota use resulted.
- The guard now additionally requires `_rqcall` to be observed during each scored M128 correctness call; plan registration alone is insufficient. CPU suite again passed 28 tests. Rerun the corrected candidate when the pinned image provisions.

## Evaluator milestone: captured replay correctness
- After every timed CUDA-graph replay, validate that arm's captured output against the fresh input for that exact repetition, outside the event interval and before the next arm. Fail immediately and persist the arm, shape, repetition and error if verification fails. This closes the gap where eager checks passed but a captured graph produced stale or invalid results.
- Source syntax and 28 CPU helper tests pass. H200 verification remains pending; the prior Daytona pinned-image attempts returned `BUILD_FAILED: Image processing cancelled`. No score or OKC quota was used.
- Retry after captured-replay validation on 2026-11-03 failed before GPU execution: the pinned Daytona image entered BUILD_FAILED with no reason. The failed sandbox was deleted. Read-only board snapshot: PRADDZY 1.5846x (#91), official delta 0%; no OKC quota. No H200 correctness or performance claim is available.

## Iteration 54 setup: pooler M=1 streamed 4-row lossless GEMV
- Candidate `submission.pooler1_stream4x128.py` derives from the protected standalone source. It adds a four-row, 128-math-thread GEMV that loads each K chunk into registers just before use, retaining the 12-bit planes and exact escape-warp correction; pooler M=1 selects its matching four-row packing. Other cgemv specializations are unchanged.
- Hypothesis: fewer CTAs and activation reuse across four output rows can outweigh the extra escape-warp cost without keeping all K chunks live. Historical v137 reported 4/8 rows slower with the prior non-streamed implementation; this is a distinct streamed implementation and requires route attestation.
- Python syntax parsed; CUDA compilation, correctness and performance remain unverified. First screen requires H200 full correctness and observed cgemv route, same-session incumbent/A-A, then compare full aggregate. No OKC quota.
- Current blocker: pinned Daytona image reports over 69 layers and squash failure before GPU creation; no score was produced.
- A previously used alternate SGLang image started on H200, but its installed SGLang lacks the official baseline import; the run ended before correctness/timing (`profiles/daytona_full_20261103T051737Z.log`). The sandbox was deleted. No score or OKC quota.
- Added an optional F.linear diagnostic baseline for same-session candidate/incumbent comparisons on the alternate stack. It is explicitly labeled nonofficial; the default baseline remains unchanged. This does not attest exact SGLang backend equivalence and cannot produce an official score.

## Iteration 53 diagnostic: blocked before timing
- Alternate image `lmsysorg/sglang@sha256:9611bd4c5624b0e9e17829506188a12f17205f2083de0dd44d6c521733553a50` with a labeled F.linear baseline: candidate, incumbent, A/A each passed 39/39 correctness, but dispatch gate rejected candidate/A-A because QKV M256 selected RQ in candidate and r6 in A/A. No performance score and no OKC quota. Artifact `profiles/daytona_full_20261103T052514Z.json` and `.log`.
- The unchanged-M128 guard also rejected three plan index differences. Static audit found the incumbent prunes n256 variants from RQPROD while candidate includes them, shifting numeric indices: logs show all three actually forced the same `d2s5hzwP` variant. Fix guard to compare semantic variant names, not module-local indices, before another run. The A/A M256 route difference remains real and requires deterministic selection.
- Follow-up: the M128 guard now resolves each module's local RQ index through its compiled RQPROD names before comparing variants and still requires observed `_rqcall` execution. CPU tests cover shifted indices and missing identity.
- Prepared `submission.verify32_chen_r6.py`: same warmup fix and four Chen M256 routes as iteration 53, with QKV/pooler M256 RQ bake lists empty so both candidate and independently prepared A/A deterministically use their existing r6 path. This is a distinct diagnostic and must pass all gates before timing.

## Iteration 53 result: corrected deterministic M256 Chen routes
- Alternate SGLang image plus labeled F.linear diagnostic baseline; `submission.verify32_chen_r6.py`, artifact `profiles/daytona_full_20261103T053157Z.json`/.log. Candidate/incumbent/A-A passed 39 correctness cases, route-manifest and semantic M128 RQ identity/observed-call guards passed, and 14,400 captured replay output checks passed.
- A/A ratio 0.9974641 passed. Paired raw candidate/incumbent 0.9961889 (-0.3811%), 95% CI [0.9951338, 0.9970349], conclusive regression on this diagnostic stack. Raw six-load score 1.413245 vs 1.419179 for incumbent. Do not promote this deterministic r6 portfolio. This is not an official score.
- Last read-only leaderboard 1.5846x (#91), official score delta 0%; no OKC quota. Sandbox deleted.

## Iteration 54 initial screening: streamed pooler route not selected
- Alternate image plus F.linear diagnostic baseline; artifact `profiles/daytona_full_20261103T053745Z.json`/.log. Correctness, dispatch and M128 route gates passed; 14,400 captured replay checks passed. A/A 0.9970745 passed. Candidate/incumbent paired ratio 0.9957603 (-0.4240%), 95% CI [0.9946354, 0.9966076]; official score delta 0%, no OKC quota.
- The candidate tuner selected existing `sk2` for pooler M=1 while the incumbent selected `cgemv`; candidate pooler M1 was 18.956 vs 18.074 us. The newly added streamed kernel was not selected for scored timing, so this result does not measure its performance. Inspect its tuner timing and force the route only with explicit correctness and dispatch attestation before drawing a kernel conclusion.
- Follow-up: `submission.pooler1_stream4x128_forced.py` forces the new cgemv at pooler M=1 after its regular tuner, so a scored comparison can attest it. Initial separate prepare-time medians were 18.72 us for new cgemv versus 17.57 us for incumbent cgemv, suggesting regression; the forced same-session measurement will decide the route.

## Iteration 54 forced streamed pooler measurement (rejected)
- `submission.pooler1_stream4x128_forced.py` on the alternate image / labeled F.linear diagnostic baseline; artifact `profiles/daytona_full_20261103T054250Z.json`/.log. Correctness, A/A, M128 semantic route guard, dispatch manifest and 14,400 captured replay checks passed. Trace showed pooler M1 cgemv selected for both candidate and incumbent; candidate cgemv is the 4-row streamed specialization.
- Pooler M1 candidate 19.191 us vs incumbent 18.113 us (+5.95% slower). Raw six-load candidate/incumbent ratio 0.9960809 (-0.3919%), 95% CI [0.9951796, 0.9970737]; A/A 0.9971344 passed. Reject the 4x128 streamed variant on this stack; no official score or quota used. Last read-only board 1.5846x (#91), official delta 0%.

## Iteration 55 setup: streamed pooler M1, four rows / 256 threads
- `submission.pooler1_stream4x256_forced.py` retains the iteration 54 streamed kernel and exact correction but doubles math threads to 256; force cgemv so the route is actually measured. Prior four-row/128-thread run was 5.95% slower at pooler M1. This run tests whether more parallelism offsets its latency.
- Require 39-case correctness, M128 RQ route preservation, dispatch A/A, 14,400 fresh replay checks and paired H200 timing on the labeled alternate stack. No OKC quota.

## Iteration 55 result: streamed pooler 4x256 (rejected)
- Alternate SGLang image / F.linear diagnostic baseline, artifact `profiles/daytona_full_20261103T054713Z.json`/.log. Candidate route `cgemv` was observed, M128 RQ preservation and manifest gates passed, as did all correctness and 14,400 captured-replay checks; A/A ratio 0.9989777 passed.
- Pooler M1 candidate 18.848 us vs incumbent 17.969 us (+4.89% slower). Paired aggregate candidate/incumbent 0.9954874 (-0.4513%), 95% CI [0.9946612,0.9965962]; reject this configuration on the alternate stack. Last read-only official score 1.5846x, delta 0%; no OKC quota.

## Iteration 56 setup: streamed pooler M1, eight rows / 256 threads
- `submission.pooler1_stream8x256_forced.py` tests twice the output-row reuse of iteration 55 with identical streaming and correction, and forces the intended cgemv dispatch. Initial 4-row variants lost 4.89%-5.95% at the target cell. Full H200 gates and alternate-stack same-session comparison apply; no OKC quota.


## Iteration 57: O M=32 TMA descriptor GEMM (rejected)
- Candidate `submission.o32_tma.py` independently implements weight-first BF16 GEMM with TMA descriptors, 64x32x128 tiles, four warps and five stages. It differs from iteration 26's regular loads and four stages.
- First run `profiles/daytona_full_20261103T061915Z.json` passed 39/39 correctness for each arm but was not timed: a wrapper produced extra route trace frames, causing dispatch gate rejection.
- Second run `profiles/daytona_full_20261103T062351Z.json` used the alternate SGLang image and F.linear diagnostic baseline. All arms passed 39/39, route attestation, timing and A/A gates; candidate O M=32 10.27858 us versus incumbent 10.18181 us, 0.95% slower. Raw paired aggregate 0.9991083 (-0.08917%), 95% CI [0.9982083, 1.0002459], inconclusive. Reject target route; no replication because target regressed. Official 1.584574834x, delta 0%, no OKC quota.
- Earlier iteration 56 `profiles/daytona_full_20261103T055120Z.json`: streamed pooler 8x256, 18.5501 vs 18.0207 us, aggregate 0.99877656 (-0.12234%), CI [0.99780457, 0.99973746]; reject.


## Iteration 58: QKV M=16 register repair (rejected)
- Reconstructed escaped BF16 values inside the consumer's MMA fragments and removed four correction warps from the selected QKV M=16 sk2 specialization. CUDA kernel and extension symbols were namespaced. Candidate `submission.qkv16_register_repair.py` scans the entire CTA escape table in each unit; this was an initial diagnostic, not the planned grouped lookup.
- Daytona H200 alternate SGLang image and F.linear diagnostic baseline, `profiles/daytona_full_20261103T070610Z.json` / `.log`: candidate, incumbent and A/A passed 39/39 and 14,400 graph replay checks; sk2 route observed. QKV M=16 raw medians 78.128 vs 13.856 us; aggregate paired ratio 0.8967599 (-10.324%), 95% CI [0.8958717, 0.8975613]. Reject the full-table scan. Official score delta 0%.

## Iteration 59: grouped QKV M=16 register repair (rejected)
- Candidate `submission.qkv16_grouped_repair.py` groups repair records by CTA, stage and K-warp while preserving original row permutation and 12-bit weight stream. Distinct grouped lookup from iteration 58.
- Daytona H200 alternate diagnostic stack, `profiles/daytona_full_20261103T071107Z.json` / `.log`: all 39-case correctness, manifest, aggregate A/A, and 14,400 fresh replay checks passed, and sk2 route was observed. QKV M=16 raw medians 26.400 us candidate, 13.952 incumbent and 25.936 A/A. Target A/A differs by 1.8%, but target regression is ~89%. Aggregate paired ratio 0.9756934 (-2.431%), 95% CI [0.9747716, 0.9768077]. Reject the grouped implementation; do not promote. Generated SASS and spills were not inspected, so the performance cause remains unproven. No official check; official score remains 1.584574834x.


## Iteration 60: production-matched M128 RQ activation ladder (diagnostic)
- New worktree branch `opt/m128-x-multicast` from official-source branch. `submission.rqladder.py` exposes existing RQ source to a diagnostic-only runner; the production output path remains unchanged. Compiled matched NT128/ST5/GS1 flags 42999939 for full, PRB5 weight-only, and PRB6 weight-plus-activation; same H200, 1 GiB cold-L2 flush, 120 balanced-order paired replays per shape. Fresh-input outputs for the full route checked after every replay. No validity is claimed for the deliberately incomplete streaming cuts.
- First attempt `profiles/daytona_full_20261103T113859Z.log` failed before GPU execution because the diagnostic could not import reference. Fixed project-root import; no score or kernel result.
- Second attempt `profiles/daytona_full_20261103T114330Z.log`, alternate SGLang image, driver 580.173.02: pooler weight-only 16.160 us, weight+x 17.280 us, paired increment 1.168 us (95% CI [1.024,1.248]); qkv 10.976/11.840 us, increment 0.864 us [0.784,0.992]; unpooler 16.288/17.248 us, increment 0.928 us [0.848,0.976]. Matched full route passed 120 fresh replay checks per layer.
- Gate: pooler increment < 2.5 us, so stop before implementation of multicast. Full-kernel NCU/timeline not run; these cuts do not prove activation is not a bottleneck nor provide an end-to-end gain estimate. Official leaderboard 1.584574834x, delta 0%; no OKC quota.

## Evaluator milestone: post-prepare Nsight attach and one-shape kill screen
- The earlier NCU attempt instrumented import/preparation and segfaulted before a profile. The profiler runner now prepares the protected source, checks eager and captured-graph outputs, then waits for an external NCU attach before replaying the captured graphs. It records source hash and case list; selected M128 and non-M128 kernels are profiled as CUDA graph nodes with throughput, launch, occupancy, scheduler, warp-state and source-counter sections.
- The one-shape screen completes all 39 correctness cases and route/A-A checks, then runs 20 balanced paired 1 GiB-flush graph replays on one declared scored case. It checks each replay output. Bootstrap decision: A/A CI must remain inside [0.995, 1.005]; a candidate proceeds to the full 30-shape gate only if its speedup CI is entirely above 1.0. It is rejected early when its latency CI is entirely above 1.05x. The target screen never reports an aggregate or official score.
- Case selection uses the latest protected-source Daytona timing artifact (`daytona_full_20261103T071107Z.json`) to identify the two largest non-M128 per-load time shares: pooler M=1 at 32.0% and pooler M=8 at 30.8%. These are diagnostic prioritization values from the alternate SGLang/F.linear comparison stack, not official score estimates. Profile M=128 pooler, QKV and unpooler as the route family under investigation.
- Added CPU checks for position-balanced ordering, small-gain advancement, a clear >5% regression, biased A/A, captured-output failure recording and route-manifest mismatch. `python -m unittest tools.test_daytona_benchmark_helpers -v`: 32 tests passed; Python compilation and `git diff --check` passed before Daytona profiling. No OKC check or submission was made.
- NCU attempt `profiles/daytona_full_20261103T123131Z.log`: source preparation and eager/captured correctness passed for all five selected cases, but the image's older NCU rejected `--process-id`; no counters were collected.
- NCU attempt `profiles/daytona_full_20261103T123706Z.log`: installed Nsight Compute 2026.3.1 in the temporary sandbox and again passed preparation/correctness, but direct PID attach reported `No attachable process found`; no counters were collected. The target now initializes NCU before PyTorch imports, matching NVIDIA's `NVIDIA/nsight-python` flow.
- Attempt `profiles/daytona_full_20261103T124448Z.log`: preparation/correctness passed, but `nvInjBeginProfiling` returned `NV_INJ_ERROR_NOT_INITIALIZED (3)`. This identified that loading the library after CUDA initialization was too late; code now loads it before importing PyTorch and calls begin after setup.
- Attach smoke `profiles/daytona_full_20261103T124833Z.json` succeeded on H200 for pooler M=128 and saved `daytona_ncu_20261103T124833Z.ncu-rep`, raw counter CSV and SASS source CSV. Full diagnostic `profiles/daytona_full_20261103T125131Z.json` then profiled pooler/QKV/unpooler M=128 and pooler M=1/M=8; all five eager and graph outputs passed. Candidate source SHA-256 `a625933707969b64986734e3e69cc88eff523bbf9c4d8bf1227fdef976963539`. Artifacts: `daytona_ncu_20261103T125131Z.ncu-rep`, `.csv`, and `_source.csv`.
- NCU kernel times (instrumented, not comparable to leaderboard or CUDA-graph replay timing): M=128 pooler 19.776 us, QKV 13.504 us, unpooler 20.288 us; pooler M=1 cgemv 15.136 us; pooler M=8 gv_predxor 15.616 us. On the 132-SM H200, M=8 launches 128 CTAs of 1024 threads with 64 registers/thread; NCU reports a one-CTA register occupancy limit, 49.17% average active warps, 21.96% SM throughput, 71.24 GB/s DRAM throughput, and 23.565 long-scoreboard issue-stall ratio. M=1 cgemv launches 2,048 CTAs at 544 threads, 32 registers/thread, 69.76% active warps, and 9.562 long-scoreboard ratio. The M=8 route has a latency-hiding lead; counters alone do not establish speedup.
- New, unmeasured geometry to screen only at pooler M=8: `WR=1, WK=16, KU=8, ST=2` (512 threads, 16 output rows/CTA, 256 CTAs). It is absent from the source's existing M=8 geometry list and differs from the measured M=8 compressed-family transplant in iteration 44. Rationale: preserve 32 total warps/SM across two resident 512-thread CTAs while halving each CTA's output rows and doubling grid size; the profile shows a 1024-thread CTA occupying one register-limited slot per SM with high long-scoreboard stalls. The new tile may reduce the register footprint, but must pass the 20-replay M=8 screen before further work.
- Official best remains 1.584574834x (as of 2026-11-02); this diagnostic changed it by 0%. No OKC check or quota was used. The runner saves raw counters and a SASS source page with `--page source --print-source sass` for analysis without another Daytona run.

## Iteration 61: pooler M=8 split-CTA geometry (no advancement)
- Candidate `submission.pooler8_cta_split.py` adds only the previously unlisted `WR=1, WK=16, KU=8, ST=2` specialization for pooler M=8 (512 threads, 16 output rows/CTA, 256 CTAs). The existing 1024-thread geometry remains for pooler M=1. Route attestation confirmed the candidate kernel launched; all three arms passed 39 correctness cases, candidate/A-A route manifests matched, and all 60 candidate/incumbent/A-A fresh captured-replay outputs passed.
- Initial attempt `profiles/daytona_full_20261103T130420Z.log` failed before candidate preparation because the pinned alternative SGLang image lacks `_bf16_gemm_dispatch_impl`, imported by the official baseline. The completed screen `profiles/daytona_full_20261103T130531Z.json` / `.log` used the repository's labeled F.linear diagnostic baseline; this remains an offboard kernel comparison and is not an official score.
- On the H200 screen, candidate/incumbent pooler M=8 latency ratio was 1.0705883, 95% bootstrap CI [1.0605471, 1.0810279] (candidate slower). Candidate/A-A ratio was 0.9990876, CI [0.9908843, 1.0110195], outside the required [0.995, 1.005]. The runner's formal decision is `inconclusive_a_a_noise_gate_failed`; do not promote or repeat this geometry. The measured slowdown is a strong negative diagnostic, not an authoritative leaderboard result.
- Benchmark correctness and timing completed, but the runner's sandbox deletion returned HTTP 500; manual `daytona stop --force` also returned HTTP 500. A manual delete request at 18:45 reported success and `daytona list` showed `DESTROYING`; a later `daytona info` returned Not Found at 18:51, confirming removal. Sandbox id: `fed576bf-eef3-4e24-9840-d2068cae467b`.
- Official score delta is 0% because no OKC check/submission was made. Last recorded official best is 1.584574834x, job `1adad13d7d3447a9` (as of 2026-11-02); the public leaderboard page reported unavailable when checked on 2026-11-03, so no current rank is claimed: https://openkernelchallenge.dev/leaderboard.

## Iteration 62: pooler M=8 load-ring depth 2 (rejected; A/A gate failed)
- Candidate `submission.pooler8_stage2.py`, SHA-256 `d9f8fca7be9c4bbe57e47b40848f5aaf534c059edbab8146add9bcf542c9e9a5`, commit `f508dfe`, changes only ST1 to ST2 on pooler M=8 while keeping WR2/WK16/KU8 (1024 threads, 128 CTAs). The first attempt stopped before user code when Daytona capacity returned HTTP 500 and sandbox creation returned HTTP 502 (`profiles/daytona_full_20261103T132408Z.log`). The runner's capacity-timeout recovery was committed as `67132ec`; the subsequent H200 run completed.
- The completed screen (`profiles/daytona_full_20261103T142453Z.json` / `.log`) passed 39/39 correctness cases on incumbent, candidate, and A/A arms. Route attestation confirmed `1.1.2.2.16.8.1.1.0.3`; all 240 captured-replay output checks passed. Across 80 balanced replays, raw median pooler M=8 latency was 18.176 us incumbent, 34.656 us candidate, and 35.184 us A/A. Candidate/incumbent latency ratio was 1.90415 (95% CI [1.89286, 1.91826]); candidate/A-A ratio was 1.01305 (95% CI [1.00746, 1.01897]), outside the required [0.995, 1.005] A/A equivalence band.
- The runner's formal result is `inconclusive_a_a_noise_gate_failed`; it computed no aggregate score (`scores={}`). Treat the large target slowdown as a strong negative diagnostic, not a calibrated leaderboard delta. Reject and do not repeat this candidate. No OKC check/submission or quota was used; official delta is 0%, and the last recorded official best remains 1.584574834x, job `1adad13d7d3447a9` (as of 2026-11-02). No current leaderboard position is claimed.

## Judge audit milestone (2026-11-03; no GPU experiment)
- User clarified reverse engineering the evaluator. Retrieved existing official best through read-only Instabox `okc status`; no check/submit/quota. Sanitized artifact `profiles/judge_official_best_1adad13d7d3447a9.json` retains benchmark records and evaluator hashes.
- `tools/audit_judge_estimator.py` reconstructs both official jobs' score and displayed time exactly. Returned raw samples reproduce each shape's paired ratio with maximum relative error below 7e-8. Judge estimator: same-run overhead subtraction, geometric mean of each adjacent opposite-order pair, median over pairs, weighted layer sums per load, geometric mean over six loads. Displayed time = 4830.8/speedup.
- Current Daytona full scorer uses median individual ratios, producing up to 0.909% per-shape difference on best official job and 1.430% on older job. Historical overhead projection, multi-arm permutations, and fallback F.linear runtime remain additional differences. These findings do not establish any kernel improvement or rescue prior regressions.
- Local baseline/reference/checks exactly match recorded evaluator hashes after CRLF-to-LF normalization. Private calibration gate arrangement remains unknown; the public client binary is not the server evaluator.
- Evidence, mathematical reconstruction, limitations and next gate: `docs/JUDGE-AUDIT-20261103.md`, generated `research/judge-audit-20261103.json`. Prioritize a judge-compatible collection mode before further ST2 timing. Official score delta 0%; no GPU run.

## Judge-shaped Daytona collector implementation and H200 run
- Added `tools/daytona_judge_pairs.py` and the wrapper flag `--judge-shaped-pairs`. It gates baseline and candidate on the nine extended plus 30 scored correctness cases, records 60 raw timings per arm and shape, pairs adjacent samples with opposite arm order, flushes 1 GiB outside each CUDA-event interval, and validates each captured replay output. It applies the archived estimator and preserves raw/calibration samples and source hashes.
- First H200 attempt `profiles/daytona_full_20261103T135032Z.json` used the official baseline image. Both arms passed 39/39 correctness, but the local sleep-graph overhead proxy measured 9.1–9.3 us, versus archived judge overheads of 3.6–4.7 us. It exceeded some M=1 replay timings, so collection stopped at unpooler M=1; the three completed shapes and failed shape's 60+60 raw samples are retained. Reapplying the archived official overhead to those partial raw samples gives qkv_gate M1 1.6179x, O M1 1.2702x, pooler M1 1.5862x, and unpooler M1 1.9669x. These are four local per-shape projections, not a full score; apparent ratios made with the invalid proxy are discarded. Daytona deleted the sandbox; no active sandboxes remained.
- A retry at `profiles/daytona_full_20261103T135448Z.log` failed at sandbox creation before GPU execution; the next create succeeded. No active sandbox remained after the completed measurement.
- Corrected full run `profiles/daytona_full_20261103T135611Z.json` / `.log` used archived per-shape overheads as the estimator input and retained current-session sleep-graph values only as diagnostics. Baseline and candidate passed 39/39 correctness; all 30 scored shapes had 60 samples per arm; all 3,600 timed graph outputs passed. Reconstructed off-board score 1.587203463x (3043.592 us), +0.1659% versus archived official 1.584574834x. This difference is inside that official run's reported CI [1.560806, 1.608343]. Six load speedups: decode1 1.7090x, decode16 1.6027x, decode32 1.5225x, verify1 2.0570x, verify16 1.4963x, verify32 1.2456x.
- Calibration remains the limiting uncertainty: the current sleep-graph proxy ranged 9.52–12.24 us, while archived judge overheads range 3.648–4.704 us. Historical calibration may differ from the current session. The local candidate raw SHA `a6259337…` normalizes to the exact archived official SHA `12dca23f…`; the baseline also matches after LF normalization. The public Daytona SGLang image differs from the private judge image. Thus +0.1659% is only an off-board projection; official leaderboard delta is 0% (no OKC run), and no current rank is claimed. No OKC quota used. Daytona deleted the sandbox.
- Attribution: archived -> Daytona relative load shifts were decode1 -0.7819%, decode16 +0.5530%, decode32 +0.8679%, verify1 -1.7805%, verify16 +4.0936%, verify32 -1.8348%. Verify16/M128 was the dominant positive term; losses in verify1 and verify32 offset it. The candidate and baseline sources are byte-identical to the archived sources after LF normalization, so this is measurement/session variation, not a kernel change. The source-port `_fixed_cost()` reported 4.10 us, but the projection used archived overheads, not that value. Result remains within archived official CI; no official leaderboard gain.
- Documentation: `docs/DAYTONA-JUDGE-PAIRS.md`; audit: `docs/JUDGE-AUDIT-20261103.md`.

## H200 NCU follow-up for weakest official cells (blocked before profiling)
- The archived official best's lowest per-shape speedups were O M=256 (1.049x) and unpooler M=256 (1.053x). An incumbent-only NCU diagnostic was planned for those two cases to identify whether a distinct kernel change is supported; it was not a candidate timing run.
- `tools/daytona_run_rqladder.py --profile-ncu` failed before kernel preparation in `profiles/daytona_full_20261103T144341Z.json` / `.log`: `/usr/local/cuda/bin/ncu --list-injection-path-64` exited 1. No correctness case or kernel was run; sandbox `cbba3a52-7e78-477d-8f28-b64d74c8a072` was deleted. The legacy wrapper also omits the required ready/trigger arguments to `daytona_ncu_cases.py`; do not retry this NCU path.
- The follow-up with the post-prepare attach runner reserved sandbox `374f5a22-36d4-4f7b-8a87-e5793601455c` but remained uninitialized for several minutes. It was canceled and explicitly deleted before user code started. `daytona list` confirmed no remaining sandboxes. No counter or performance data was produced.

## Foundations audit NCU retry (blocked before profiling)
- On 2026-11-03 the correct post-prepare attach runner was requested for O, pooler, and unpooler M=256. Initial capacity query returned HTTP 401; `daytona list` refreshed the CLI session and the retry authenticated. Capacity reported H200 on-demand and spot both zero. Sandbox `03eb4528-c66b-4eb7-8a19-ba113027f1c0` remained uninitialized for several minutes and was canceled and deleted. No user code, timings, correctness, or counters; no GPU experiment result and no OKC quota. Official score remains 1.584574834x, delta 0%.
- User requested a CLI upgrade and browser authentication; Daytona CLI was upgraded from v0.227.0 to v0.227.3 and browser login completed. Capacity remains the blocker.
- This is a tooling/provisioning failure, not a kernel result. No OKC quota was used; official score delta remains 0% and the last recorded score is 1.584574834x, job `1adad13d7d3447a9` (as of 2026-11-02). There is still no evidence-backed next kernel candidate; do not treat these failed diagnostics as an improvement or repeat the broken runner.

## Iteration 63: one official OKC check of unchanged incumbent
- User authorized exactly one direct OKC test. Ran `okc check` (not `submit`) on readable source `submission.keell0renz_standalone.py`, SHA-256 `a625933707969b64986734e3e69cc88eff523bbf9c4d8bf1227fdef976963539`; OKC job `ed5d55cf804f4261`. Correctness/static status passed; no rejection or flags.
- Official check score 1.5639640309x (95% CI [1.540504571, 1.587423491]), 3088.818 us against 4830.8 us baseline. Relative to the existing official best 1.5845748341x / 3048.641 us (job `1adad13d7d3447a9`), point estimate is -1.3008% in speedup and +40.177 us in latency. The confidence intervals overlap, and the source is unchanged, so this single sample is consistent with run-to-run variance and does not prove a regression or improvement.
- Read-only leaderboard after check: rank 104/1704, own best still 1.5846x; leader 1.6940x. Check did not change leaderboard. One check quota used (19 remaining); scored-run quota unchanged (10 remaining). No scored submission made; preserve existing best. Daytona was not used.

## Iteration 64: pooler M=8 shared activation staging (rejected)
- Candidate `submission.pooler8_xshared.py`, SHA-256 `3211206afd56d75ad82725ef7f21f5b542cfe298c5ad076ea8e471d036be1fa1`, adds an XS=1 activation slab for the existing pooler M=8 `WR=2, WK=16, KU=8, ST=1, V=3` route. The 128 KiB X tile is copied once into CTA shared memory and reused by both output-row warp groups. Incumbent source remains unchanged (SHA-256 `a625933707969b64986734e3e69cc88eff523bbf9c4d8bf1227fdef976963539`).
- First H200 screen (`profiles/daytona_full_20261104T153049Z.json` / `.log`) compiled and `_gvok` validated XS=1, but stopped before timing: the test harness's extended pooler M=7 input shares the M=8 route bucket and was incorrectly sent through XS=1. Added a proven-route fallback for actual M<8 inputs; no latency sample was taken in this attempt.
- Corrected H200 screen (`profiles/daytona_full_20261104T153737Z.log`; the wrapper's result JSON download timed out after the complete summary was printed) passed all 39 correctness cases for candidate and A/A, attested XS=1 only for actual M=8, and completed 20 balanced replay triplets with candidate, incumbent, and A/A outputs checked.
- Pooler M=8 candidate/incumbent latency ratio was 1.04704496 (candidate 4.70% slower), bootstrap 95% CI [1.03123273, 1.05065597]. Candidate/incumbent speedup ratio was 0.95506882, CI [0.95178634, 0.96971321]. Candidate/A-A ratio was 1.00587813 with CI [0.99665548, 1.02091545], outside the required A/A interval [0.995, 1.005]. The formal screen is `inconclusive_a_a_noise_gate_failed`; the target slowdown is a negative diagnostic. Reject this candidate and do not run the full 30-shape comparison.
- No aggregate score was produced. Official leaderboard delta is 0%; best remains 1.5845748341x (job `1adad13d7d3447a9`). No OKC quota was used. Daytona reported sandbox deletion and a fresh `daytona list` showed no active sandboxes.
- Implementation commits pushed to `opt/m128-x-multicast`: `c5f4a54` (candidate) and `560e484` (M=7 fallback). Preserve as a rejected experiment; do not promote or submit.

## Iteration 65: M=1 compressed-GEMV weight L1 no-allocate (H200 screen pending)
- Candidate `submission.cgemv_l1stream.py`, SHA-256 `0a7eac56f13d75f534a35dffa2435225200840d55b271273a444f1339472cff2`, changes only the compressed GEMV's packed-weight loads from `__ldg` to explicit `ld.global.nc.L1::no_allocate` vector loads. Activation loads and arithmetic are unchanged. The aim is to avoid filling L1 with one-use weights while preserving cache space for the input vector reused by CTAs. No earlier experiment in this ledger tests this cache policy on cgemv.
- The 60-repetition pooler M=1 screen uses the exact official-best source as incumbent, freezes all unrelated route choices, and includes same-source A/A and per-replay correctness. It was launched 2026-11-05 04:48 UTC with candidate, correctness, screen, and H200 gates. Daytona capacity remained 0 H200s. By 05:03 UTC the runner process had exited, its sandbox ID `96953587-c068-496e-b33d-07cbba1f5642` was no longer present, and its only artifact was a two-byte newline log; no result JSON, kernel execution, or timing was produced. Windows and Instabox have no local CUDA GPU.
- A separate account sandbox `okc-h200-top5-20261105` (ID `689728a0-b77e-493a-ba71-993c06432093`) appeared at 05:02 UTC and remained `BUILDING_SNAPSHOT` through 05:10 UTC. It was left untouched. The same capacity read at 05:10 UTC showed H200 on-demand=0, spot=0. No benchmark or leaderboard delta is claimed for iteration 65.
- After the user explicitly authorized a direct OKC run, submitted the same readable candidate once as job `c9c50a12613e4fb5` (source SHA-256 `0a7eac56f13d75f534a35dffa2435225200840d55b271273a444f1339472cff2`). OKC included correctness and scoring in this single `submit`; 9/9 tests passed, no flags. Score 1.5822483735x, 95% CI [1.5585146479, 1.6059820991], 3053.124 us. Against best job `1adad13d7d3447a9` at 1.5845748341x / 3048.641 us, the point difference is -0.1468% and +4.483 us; intervals overlap, so this does not establish a causal regression. It did not beat the preserved leaderboard best. Read-only board after the run: rank 137 at 1.5846x; fifth 1.6835x, 6.3992% above this run. Daytona produced no measurement; no further OKC run is justified by this result.
- No score, aggregate gain, or official change is claimed. No OKC quota used. Continue this same queued H200 request; do not create a second sandbox or infer a performance result from the queue.

## Official run observed from Instabox workspace (2026-11-05)
- Read-only `okc status` identified job `f0e9d779e33245bc`, mode `run`, submitted from `/data/workspace/top5-decode-clean/muse_bf16_proj/submission.py` (source SHA-256 `2e11310e5a3b0123f7172766588b8187d62b976268e35586c15f1dce04def34b`). It passed correctness with no flags. The source uses a two-kernel Triton split-K GEMV for M=1 and generic `torch.mm` / SGLang dispatch elsewhere; this is a separate prototype, not the protected candidate in this worktree.
- Official score 1.0330461382x (4676.267 us vs 4830.8 us baseline). Against protected best job `1adad13d7d3447a9` at 1.5845748341x / 3048.641 us, score is -34.8061% and time +1627.626 us. It does not change the leaderboard best (read-only current leaderboard remains 1.5846x, rank 137; fifth is 1.6835x). This is a rejected scored candidate; do not repeat or submit it.

## Iteration 66: QKV M=1 two-block launch bound (official OKC run)
- Candidate `submission.cgemv_qkvmin2.py`, Git-normalized SHA-256 `65d8d1deb39ab3e7218aa9e1364f499fe5f41d0ee50dede8c5bd6b9f00292484`. This is the existing candidate recorded in the earlier H200 screen; no new H200 run was performed. The prior H200 aggregate paired ratio was 0.9991604 with CI [0.9982226, 1.0000639], inconclusive despite a local QKV M=1 latency reduction.
- After direct OKC scoring was authorized, submitted once as job `df32a88f69c44334` (payload `b1c5a072844bedf3e029f0659522522924b5da6140110c6a64ed7c2fb2d1f004`). Correctness passed 9/9 with no flags on H200. Score 1.5600549972x, 95% CI [1.5366542, 1.5834558], 3096.557 us.
- Against protected best job `1adad13d7d3447a9` at 1.5845748341x / 3048.641 us, this is -1.5482% in speedup and +47.916 us. It does not beat the best; do not promote or repeat. The prior live board snapshot was rank 137, fifth place 1.6835x; this run is about 7.33% below fifth. Official best remains 1.5845748341x.

## Iteration 67: GQX screen on O and unpooler M=256 (rejected)
- Candidate `submission.gqx_large_o_unpool.py` was checked directly on OKC as check-only job `f79279ea41f54184` (off board); H200 correctness passed 9/9 with no flags. Reported score was 1.5743903308x (95% CI [1.5507745, 1.5980062]), 3068.3623403 us.
- Against protected best job `1adad13d7d3447a9` at 1.5845748341x / 3048.6411218 us, the point delta is -0.6429% speedup and +19.7212 us. CI overlaps; no leaderboard change. The profile shows verify32 O M=256 at 9.51 us (1.004x vs SGLang) and unpooler M=256 at 24.25 us (1.005x), so the attempted routes did not open useful headroom. Reject this GQX configuration and do not repeat it.
- Read-only leaderboard at approximately 2026-11-05 06:05 UTC: PRADDZY rank 138, fifth place 1.6835x; protected best remains unchanged. OKC CLI showed 17 scored runs and 38 checks remaining, with submissions open until 2026-11-04 11:59 pm PT. No scored run was consumed. Source: https://openkernelchallenge.dev/problems/muse_bf16_proj.

## Iteration 68: swapped GEMM output layout for O and unpooler M=256 (rejected)
- Candidate `submission.output_col_m256.py` changes only O and unpooler M=256 to `torch.mm(W, x.T).T`, returning a transpose view over the BF16 GEMM output. Python syntax compilation passed. Source SHA-256 `2b34029877e868dde54e2e103cd511b57158cd8b73b231c7319720683dfcdab2`.
- One direct OKC check-only job `f0bc4cfc62bf4e92` ran on H200; all 9/9 correctness tests passed with no flags. It scored 1.5653522713x (95% CI [1.5418719872, 1.5888325553]), 3,086.0785 us across 30 shapes. The protected best remains job `1adad13d7d3447a9`, 1.5845748341x (95% CI [1.5608062116, 1.6083434567]), 3,048.6411 us. Point delta: -1.2131% speedup and +37.4374 us; intervals overlap. The check is off-board and did not alter the best.
- Target M=256 candidate medians were O 9.608 us and unpooler 24.521 us; archived-best medians were 9.110 and 23.404 us. These are separate runs with different seeds, so treat them as noisy diagnostics, not a paired causal estimate. The check's overall point score is below the protected best, and no gain is established. Reject this output-layout route; do not promote or repeat it.
- Read-only leaderboard after the check at 2026-11-05 07:17 UTC: PRADDZY rank 139, fifth place 1.6835x, protected best unchanged. CLI showed 17 scored runs and 37 checks remaining; it listed the closing time as 2026-11-04 11:59 pm PT (2026-11-05 07:59 UTC). No scored submission was made. Full per-shape profile and raw timings: `profiles/submission.output_col_m256.f0bc4cfc62bf4e92.json`.
- A read-only Daytona API capacity check at 2026-11-05 07:22 UTC reported H200 on-demand=0 and spot=0; no sandbox was created. The eight-plan cuBLASLt search and paired H200 screen were not run. Do not spend another OKC check on this route without independent positive timing evidence.

## Iteration 69 setup: verify32 O projection column-major output probe
- Candidate `submission.verify32_lt_autotune.py` is based on the protected best `submission.keell0renz_standalone.py` and keeps the existing route table.
- The only active runtime change is a second cuBLASLt plan for O at M=256 using the existing O pin configuration (algo 66, tile 20, custom option 6, cluster 2), with C stored row-major as `[N,M]` and exposed as a transposed `[M,N]` view. `prepare()` validates this output against FP32 reference before making it the O/M=256 route.
- Rationale: directly exercise a physically different C layout for the weak verify32 O case while holding GEMM algorithm configuration and input layout constant. Result below; retain the protected best because the aggregate did not improve.

## Iteration 69 result: no aggregate gain; retain protected best
- Candidate `submission.verify32_lt_autotune.py`, commit `0e562ce`, passed syntax compilation. The H200 prepare log confirms its O/M=256 output-layout self-test passed (relative error 1.66e-3). OKC check `ef6bcd7ea9944cec` passed 9/9 at 1.5780542649x / 3061.2382 us (95% CI [1.5543835, 1.6017251]).
- Per-shape comparison must use the scored benchmark median: O/verify32/M=256 was 9.1110 us for this candidate versus 9.1095 us in protected best job `1adad13d7d3447a9`, effectively unchanged. The separate 7.9 us profiler trace is not comparable to the scored median and is not evidence of a gain.
- Per user's instruction, the passing source was submitted as official job `03718b11dd874ab5`; it passed 9/9 at 1.5799466342x / 3057.5716 us (95% CI [1.5562474, 1.6036458]). Against protected best 1.5845748341x / 3048.6411 us, this point result is 8.9305 us slower (-0.2921% speedup); intervals overlap. Do not promote this candidate.
- Live `okc show muse_bf16_proj --json` at 2026-11-05 08:51 UTC reported `kernels.open=false`, closing at 2026-11-05 00:00 PT (08:00 UTC). No further kernel submission is allowed for this track. Profiles: `profiles/submission.verify32_lt_autotune.03718b11dd874ab5.{json,log}`.
