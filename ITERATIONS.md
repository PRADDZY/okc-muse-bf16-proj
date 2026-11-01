# AKO4ALL Iterations

Protected incumbent: `submission.py`, SHA-256 `de35de7bc19593a043665f6fe96084f39d834927252286b3b5ce743e291a7965`.

| Iteration | Mechanism | Artifact SHA-256 | H200 evidence | Correctness | Decision |
|---|---|---|---|---|---|
| Baseline setup | Active incumbent; establish A/A and focused NCU evidence | incumbent hash above | Pending | Pending | Pending |

## Baseline diagnostic attempt 1 — H200 NCU probe (2026-10-31)

- **Parent:** protected incumbent `submission.py`, SHA-256 `de35de7bc19593a043665f6fe96084f39d834927252286b3b5ce743e291a7965`.
- **Mechanism:** correctness-gated `ncu --section SpeedOfLight` probes of qkv-gate M=1, O M=1, pooler M=1, unpooler M=1, unpooler M=8, and router M=16.
- **Prediction:** identify the measured resources behind small-load latency before writing a kernel change.
- **Budget/kill:** one Daytona H200 session; stop profiling if the sandbox TTL is approached.
- **Result:** all six profiled paths passed local correctness and NCU completed. The process printed the incumbent dispatch table and inherited cuBLASLt tuner selections. The wrapper returned `scores={}` because NCU diagnostic mode does not run aggregate timing; this is not an A/A or score result. Artifact: `profiles/daytona_full_20261031T210910Z.json` (and associated NCU report/log).
- **Decision:** `KEEP VARIANT` as diagnostic evidence; extract the report and run paired A/A separately before treating latency differences as actionable.

## Baseline diagnostic attempt 2 — paired full-benchmark A/A (2026-10-31)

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

## Iteration 1 — O-1 warp reuse (2026-10-31)

- **Parent:** protected incumbent, source SHA-256 `de35de7bc19593a043665f6e96084f39d834927252286b3b5ce743e291a7965`.
- **Mechanism:** for the O, M=1 compressed GEMV (`K=1024`, two rows/CTA), reuse the second compute warp to apply exact escape corrections and launch 64 threads/CTA instead of 96. All other shapes retain the incumbent dispatch.
- **Prediction:** remove one warp/CTA and its shared-memory reduction slot, reducing the 4,096-CTA O-1 path cost.
- **Budget/kill:** one full Daytona H200 30-shape run with 39-case correctness, dispatch/timing gates, incumbent and A/A arms; reject unless aggregate signal exceeds A/A noise and O-1 is not regressed.
- **Result:** the full run completed and all required correctness/dispatch gates passed. The raw local six-load score was candidate `1.4331x`, incumbent `1.4395x`, and A/A `1.4381x`. O-1 raw latency was candidate `8.77 us` versus incumbent `7.40 us` (SGLang `8.94 us`), so the target route regressed materially. Raw timings and confidence intervals are preserved in `profiles/daytona_full_20261031T211832Z.json` and `.log`; these are local Daytona diagnostics, not official OKC results.
- **Decision:** `REJECT`; do not promote. This change does not support the warp-reuse hypothesis for O-1. Restore the protected code in the candidate before the next independent mechanism.

## Iteration 2 — Unpooler M=128 cuBLASLt plan search (2026-10-31)

- **Parent:** protected incumbent, SHA-256 `de35de7bc19593a043665f6e96084f39d834927252286b3b5ce743e291a7965`.
- **Mechanism:** add an exact-BF16 cuBLASLt row-major plan for unpooler M=128 using the existing contiguous transposed weight copy; run the bounded mixed tile/config search during untimed preparation, selecting a plan only when its cold-L2 graph replay beats the seed by at least 1.5%.
- **Prediction:** improve the current generic `torchT` M=128 route through a better library schedule without changing math or weight representation.
- **Budget/kill:** one complete Daytona H200 benchmark with incumbent and A/A controls; preserve only if the route runs, all 39 correctness cases pass, and paired aggregate confidence supports a meaningful gain.
- **Result:** full H200 benchmark completed. Raw local six-load scores were candidate `1.4419x`, incumbent `1.4411x`, and A/A `1.4440x`; the small candidate/incumbent difference is not an actionable gain by itself. Exact route and paired confidence evidence are in `profiles/daytona_full_20261031T212403Z.json` and `.log`. These are local development measurements, not official OKC results.
- **Decision:** `KEEP VARIANT` pending extraction of the M=128 per-shape paired comparison; do not promote based on the small aggregate point estimate.

### Iteration 2 correction — candidate wiring error

- The runner's source manifest records `submission.py` SHA-256 `d58c6f...`, while the declared candidate `solution/submission.py` remained the incumbent hash `de35de...`. The unpooler M=128 plan was accidentally edited in the protected root file, not in the candidate path passed to Daytona.
- Therefore the run did **not** evaluate the intended treatment. Its score and shape timings are invalid for the hypothesis and must not be used as evidence. This attempt is classified `BUG`, not a candidate decision. The prior result summary above is superseded for optimization decisions; artifact and exact hashes remain archived for audit.
- Recovery: restore `submission.py` from the last protected commit, put the plan change only in `solution/submission.py`, then rerun the same paired H200 gate.

## Iteration 3 — Unpooler M=128 cuBLASLt plan search (correctly wired, 2026-10-31)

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

### Iteration 3 calibration correction — M=128 gain is not attributable

- A prior baseline A/A Daytona run used byte-identical source hashes (`de35de7...`) for both arms and produced a candidate/incumbent paired raw ratio of `1.005305`, 95% CI `[1.003388, 1.006956]` (`profiles/daytona_full_20261031T211310Z.json`). This is effectively the same +0.53% point shift as the correctly wired M=128 candidate run.
- Therefore the candidate's `1.005255` ratio is not evidence that the plan caused a gain; independent prepare/autotune and arm-order effects can produce that apparent shift. The existing candidate/A-A control alone did not calibrate this source-identical arm bias.
- **Final decision:** reject the M=128 plan as unproven and below the +1.5% threshold. Restore `solution/submission.py` to the protected incumbent source. Keep its source, timings, and artifacts in history for audit; no official OKC check was run.
- **Measurement implication:** future promotion requires a source-identical A/A calibration in the same run or a design that shares/fixes prepared dispatch across arms, in addition to the existing correctness, paired timing, and aggregate gates.

## Iteration 4 — Fused ANS unpooler M=256 compile repair

- **Parent:** protected incumbent `submission.py`, SHA-256 `de35de7...`; candidate is isolated in `submission.unpooler256_ans.py`.
- **Mechanism:** preserve the prototype's warp-cooperative rANS decode directly into the shared-memory BF16 WGMMA operand, then inject the missing generated SS-WGMMA BN=256 specialization into its standalone CUDA extension. This repairs the previous compile failure without changing the fused data path or math.
- **Prediction:** compile and pass all correctness gates; performance is unknown. A win large enough to affect the score is plausible only if fused decode overlaps with HBM reads and WGMMA; this experiment is a feasibility screen, not a top-five claim.
- **Budget/kill:** one full Daytona H200 30-shape run with 39-case correctness, explicit observed unpooler M=256 ANS dispatch, source/dispatch manifests, incumbent and A/A controls. Reject on any compile/correctness/manifest failure or unless the paired aggregate is >=1.5%, has a 95% CI above 1.0, and clears A/A calibration. No official OKC call.
- **Result:** the H200 extension compiled, confirming the missing-specialization fix. Correctness then failed at fused unpooler M=256 because the LUT tensor was allocated as signed `Int32` while `data_ptr<uint32_t>()` requires `UInt32`; candidate/A-A timing was withheld. The run artifact is `profiles/daytona_full_20261031T214318Z.json` and `.log`. Sandbox deletion completed. No performance result and no official OKC call.
- **Decision:** repair the host LUT dtype explicitly and repeat as a new iteration; do not infer a speedup from compilation or partial correctness.

## Iteration 5 — Fused ANS unpooler M=256 LUT dtype repair

- **Parent:** protected incumbent `submission.py`, SHA-256 `de35de7...`; isolated candidate `submission.unpooler256_ans.py`.
- **Mechanism:** keep the compiled fused ANS decoder/WGMMA kernel; allocate the packed lookup table with `UInt32` so its tensor dtype matches the CUDA wrapper's `uint32_t*` pointer contract.
- **Prediction:** candidate and same-source A/A pass all correctness cases, and the explicit `fused_ans_gqx` route is observed at unpooler M=256. Performance remains unknown.
- **Budget/kill:** one full Daytona H200 30-shape run with all correctness, route, manifest, A/A, and paired-CI gates; reject on any invalid gate or unless paired aggregate gain is >=1.5%, its 95% CI is wholly above 1.0, and A/A calibration passes. No official OKC call.
- **Result:** extension compilation and the `UInt32` binding succeeded. All prior cases passed, but the fused unpooler M=256 kernel raised `CUDA_ERROR_LAUNCH_FAILED`; the candidate and A/A timing gates stopped, so no performance score exists. Artifact: `profiles/daytona_full_20261031T214812Z.json` and `.log`. Sandbox deletion completed.
- **Decision:** no performance conclusion. Debug the fused kernel's launch/synchronization/shared-memory path from the captured source and logs before spending another H200 run; do not run official OKC.

## Iteration 6 — Fused ANS runtime-failure isolation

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
