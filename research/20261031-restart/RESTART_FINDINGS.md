# OKC BF16 restart findings

Snapshot: 2026-10-31. The leaderboard and API are volatile; refresh before an official run.

## Goal and current gap

- Public `GET /api/v1/leaderboard/muse_bf16_proj` at 2026-10-31 13:02:42 UTC: PRADDZY rank 43, score 1.5774450947x; fifth row 1.6362658255x. The required increase is 3.7289% in speedup, equal to 3.5948% lower aggregate time.
- The official scoring rule is the geometric mean of six equally weighted load speedups. Each load sums its five scored projection calls times their operation weights. The scorer in `tools/audit_scoring.py` reconstructs archived official job `eeffc67036b44877` as 1.5774450946600214x vs reported 1.5774450946600211x.
- Score sensitivity from that official profile: 20% lower latency for pooler M=256 alone -> 1.59397x; 6% lower latency across all four M<=32 loads -> 1.64388x; 12% across M>=128 -> 1.64611x; 5% across all shapes -> 1.66047x. These are arithmetic scenarios, not predictions.

## Root causes found

- Runs `091244Z`, `091910Z`, `092339Z`, `094057Z` did not run CUTLASS. The KLargeLt dispatcher returned cuBLASLt plans before consulting the modified route choice. Corrected direct-dispatch pilot `cdc844a` remains unmeasured.
- Daytona benchmark subtracted fixed 4 us while the archived official per-shape graph overhead spans 3.84-4.384 us. More critically, its `--freeze-to-incumbent` option only copied route metadata; it did not give the candidate the incumbent's selected cuBLASLt configurations.
- Work concentrated on one large M shape even though four of six score loads are M<=32. A 20% win on a single M=256 shape cannot close the aggregate gap.

## Challenge contract

- `TASK.md` and `AGENTS.md` are archived from the public problem API. Challenge calls time `kernel_fn` as CUDA graph replays, start each replay with cold L2, compare candidate and SGLang on the same fresh input, and subtract approximately 4 us of graph overhead. Correctness is checked against an FP64 reference, including 1e-4 router tolerance and weight-column probe rows.
- Weights can be repacked losslessly in untimed `prepare()`. Activations retain BF16. Submission is one Python file; no network or subprocess in the judged kernel. Top entries are rerun on scored and nearby shapes.

## Research already represented in our submission

- Current source includes vjeux's lossless 12-bit BF16 format, Nathen Fernandes's selected routes, and alygg77's selected routes. Alygg77's public H200 report describes generic large-M compressed WGMMA, split-K, and other routes that lost or were too small to matter. Repeating these ideas without changing the measured bottleneck is low priority.
- FlashInfer documents `tinygemm_bf16` as an SM90 latency-oriented warp-specialized GEMM for small batches (ideally 1-8 rows). This motivates the first isolated candidate on the four BF16 projections at M=1/8; no speedup is assumed.
- vLLM's SM90 BF16x3 router GEMM is a scheduling reference for reconstructing FP32 weights and feeding WGMMA. Our challenge permits the two-term hi/lo representation, so the direct experiment is a fused two-term version, not a claim that BF16x3 is faster.
- ZipServ's fixed-length triple bitmap / fused decompress-GEMM and Cloudflare Unweight's reconstructive matmul remain later candidates only if small-M profiling shows a bandwidth-bound bottleneck. Their throughput results are for different hardware/workloads; no transfer is assumed.

## Sources

- Official challenge and problem data: https://openkernelchallenge.dev/llms.txt ; https://openkernelchallenge.dev/problems/muse_bf16_proj ; https://openkernelchallenge.dev/api/v1/problems/muse_bf16_proj
- Live board snapshot: https://openkernelchallenge.dev/api/v1/leaderboard/muse_bf16_proj
- Public H200 negative results: https://github.com/alygg77/okc-muse-spark-kernels/blob/main/docs/NEGATIVE_RESULTS.md
- FlashInfer tiny-batch GEMM: https://docs.flashinfer.ai/generated/flashinfer.gemm.tinygemm_bf16.html
- vLLM Hopper router: https://docs.vllm.ai/en/latest/api/vllm/model_executor/layers/fused_moe/router/bf16x3_router_gemm_sm90/
- ZipServ: https://arxiv.org/abs/2603.17435
- Cloudflare Unweight: https://blog.cloudflare.com/unweight-tensor-compression/

## Current implementation state

- Branch `experiment/top5-restart-20261031` retains the incumbent path and adds calibrated graph-overhead measurement, plan-aware cuBLASLt matching, small-M NCU cases, and an offline scoring audit. `submission.py` remains the incumbent; experiment files are separate.

## Daytona screening and public H200 evidence (2026-10-31 14:11 UTC)

No OKC check or submission was run. Three off-board H200 full benchmarks passed all 39 correctness cases for every timed arm; each used the per-shape replay-overhead reference from official job `eeffc67036b44877`.

- FlashInfer TinyGEMM on all four BF16 M=1/8 projections: candidate-vs-incumbent paired six-load ratio `0.84442`, 95% CI `[0.84186, 0.84648]`; candidate-vs-A/A ratio `1.00120`, CI `[0.99858, 1.00311]`. Reject this candidate; it regressed the M=1/8 projections, especially O and unpooler.
- `submission.route_portfolio.py` without FlashInfer: optional CUTLASS route was unavailable. Paired ratio `1.00241`, CI `[0.99937, 1.00502]`; inconclusive and not a complete environment test. Artifact: `profiles/daytona_full_20261031T140006Z.json`.
- Same route portfolio with FlashInfer installed: optional routes, including CUTLASS, were eligible. Paired ratio `1.00120`, CI `[0.99893, 1.00531]`; no measurable gain. Candidate local score estimate was `1.70526x` versus same-run incumbent `1.69866x`, but the paired interval includes 1 and the source-identical A/A arm scored `1.70985x`. Do not treat standalone local scores as evidence of a gain. Artifact: `profiles/daytona_full_20261031T140311Z.json`.
- The correctly composed TinyGEMM artifact is `profiles/daytona_full_20261031T135425Z.json`; its candidate source hash is `5b90715a65c36cf62540cb8d0c045175fc70a57d5ef15e8ec54172d6a7f01c84`.

The live public leaderboard GET at 2026-10-31 14:10 UTC placed PRADDZY 43rd at `1.5774451x`; fifth place was `1.6362658x`, a `3.7289%` speedup gap. No OKC check was consumed. Require 39/39 correctness, at least a 1.5% paired aggregate improvement, and a paired 95% interval wholly above 1.0 before asking to use an official check. This screening gate does not imply that +1.5% reaches the +3.73% top-five gap.

New same-task public H200 results lower the priority of repeating compressed GEMM routes. Alygg77 reports large-M in-register decode losses and only about 0.5-1% realistic aggregate gain from low-M compression. Lee101 reports its RS-WGMMA 12-bit M=128 paths at 1.6-1.7x slower than cuBLAS, M=32 qkv only marginally faster, and v26-v30 aggregate results within noise of its incumbent. Do not repeat in-register c12 M>=128 or split-K RS-WGMMA attempts. Defer the M=256 ANS pilot unless it uses a materially different fused decode/compute design with a credible route to the Daytona check gate. Keep `submission.py` untouched while screening.

Sources: [Alygg77 measured H200 facts](https://github.com/alygg77/okc-muse-spark-kernels/blob/main/docs/H200_MEASURED_FACTS.md), [Alygg77 negative results](https://github.com/alygg77/okc-muse-spark-kernels/blob/main/docs/NEGATIVE_RESULTS.md), [Lee101 BF16 gap analysis](https://github.com/lee101/openkernels/blob/main/docs/bf16_gap_analysis.md), [Nathen Fernandes's measured H200 solution](https://github.com/NathenFernandes/muse-bf16-proj).

## Candidate correction after independent review (2026-10-31)

- `submission.rs128.py` (SHA-256 `fe0cc12e6a0fceda9880055df799a6c21e5ced481b9bd6afa713d5ff6ff75587`) was assembled as a fixed `d2s5hzwP` M=128 register-A c12 WGMMA split-K candidate. Independent review matched it to the architecture family explicitly rejected above. It was rejected before GPU execution; this is not a measured regression. The incumbent `submission.py` was not changed, and no Daytona or OKC quota was used. Provenance and rationale: `research/20261031-rs128/README.md`.
- The next eligible off-board candidate is `submission.pilot_cutlass64_forced.py`, built on the direct-dispatch fix from commit `cdc844a`. Its frozen screening source SHA-256 is `1a2b8dc48605a2d06d8faa48048a75b6cd970d49b9231ebdc2a71bb3bebe5244`. It is a conventional uncompressed CUTLASS tile64 route forced directly for pooler M=256, bypassing the KLargeLt plan that intercepted earlier route-selection attempts; this design is materially different from compressed RS-WGMMA. It requires FlashInfer headers and must prove actual `_run(... choice=['cutlass'] ...)` dispatch, all 39 correctness cases, a passing A/A interval, and a paired aggregate gain before any official check is considered.

## CUTLASS pre-timing control failure (2026-10-31 15:54 UTC)

The first H200 screening of the CUTLASS candidate passed all 39 correctness
cases for incumbent, candidate, and same-source A/A. The trace gate confirmed
the scored pooler M=256 route invoked `_run(choice=['cutlass'])` twice, and the
candidate/incumbent manifest had only the declared CUTLASS treatment change.
The harness correctly withheld timing because the A/A effective dispatch
manifest had a different `iv_router24` selector. Therefore this attempt has no
timing rows and no performance score; correctness and route activation do not
establish a speedup. The H200 sandbox was deleted and no OKC check was used.

Commit `fc435cc` fixes the route freeze so A/A copies/removes the selector to
match the reference while preserving shared read-only compressed tensor
identity. The raw, untimed profile and runner log are archived at
`profiles/daytona_full_20261031T155413Z.json` and
`profiles/daytona_full_20261031T155413Z.log`. The next run must repeat all
correctness, route, manifest, A/A, and frozen-incumbent gates before timing.

## CUTLASS tile64 H200 result (2026-10-31 16:04 UTC)

The corrected H200 run completed under PyTorch 2.14.1+cu130 with FlashInfer.
Incumbent, candidate, and same-source A/A passed 39/39 correctness cases. The
trace gate observed the scored `pooler:256` route invoke CUTLASS twice; the
manifest, incumbent freeze, timing, and A/A gates passed. A/A ratio was
`0.999472`, 95% CI `[0.996822, 1.002197]`, within `[0.995, 1.005]`.

The candidate is a conclusive aggregate regression: paired raw six-load
candidate/incumbent ratio `0.987744`, 95% CI `[0.984881, 0.989833]`. At the
modified pooler M=256 shape, candidate raw graph-replay median was `37.385 us`
versus `26.869 us` incumbent. Local raw estimates were `1.418118x` candidate
and `1.438008x` incumbent; these are off-board measurements, not OKC scores.
Reject the tile64 pooler treatment. No OKC check or submission was run. The
sandbox was deleted and Daytona CLI confirmed no active sandboxes. Result and
log: `profiles/daytona_full_20261031T160401Z.json` and
`profiles/daytona_full_20261031T160401Z.log`.

Next, follow the measured optimization order at QKV M=256. The incumbent raw
median was `19.880 us` against the TASK.md floor of `9.8 us`, leaving enough
theoretical headroom to warrant a distinct, route-proven candidate if its
design plausibly clears the 1.5% paired aggregate gate. Preserve all 39
correctness cases, A/A, frozen-route, trace, and paired-CI requirements; do
not spend an OKC check without user approval.
