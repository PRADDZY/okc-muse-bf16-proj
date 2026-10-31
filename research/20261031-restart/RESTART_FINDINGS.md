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

- Branch `experiment/top5-restart-20261031` retains the incumbent path and adds a small-M FlashInfer candidate, calibrated graph-overhead measurement, plan-aware cuBLASLt matching, small-M NCU cases, and an offline scoring audit.
- The tinygemm candidate and H200 validation remain unmeasured until a successful run on the challenge image. No new OKC quota has been used.
