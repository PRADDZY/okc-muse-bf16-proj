# S041 expert placement on Daytona H200

On 2026-11-20 a static, equal-capacity permutation cut the first NVFP4 layer's slowest-rank 4,096-row routed stage by **22.31% and 21.36%** on two held-out code corpora. At 256 verifier rows the reductions were **2.08% and 2.76%**. The official S041 serving score is 1.4578x. This experiment produced component timings and consumed zero official runs.

| Work per replay | Held-out set A, time saved (95% interval) | Held-out set B, time saved (95% interval) |
|---|---:|---:|
| 1 request x 8 verifier positions | 1.23% (-0.83 to 16.73) | 1.92% (-1.10 to 13.87) |
| 4 x 8 | 3.15% (1.00 to 9.37) | 0.45% (-0.38 to 3.08) |
| 16 x 8 | 3.51% (0.16 to 6.43) | 2.41% (1.02 to 4.79) |
| 32 x 8 | 2.08% (1.51 to 3.07) | 2.76% (1.14 to 4.42) |
| 4,096 prefill rows | 22.31% (20.58 to 23.65) | 21.36% (20.37 to 22.07) |

## What ran

- SGLang at the pinned challenge revision ran the first two trained Muse layers at TP1. Its native routed-expert response matched all captured IDs used for replay. Each file split contained 48 distinct 512-token code segments. The 24,576 calibration tokens and the two 24,576-token evaluation sets came from disjoint Python standard-library modules. The verifier-shaped inputs used eight adjacent teacher-forced positions from each of 1, 4, 16 or 32 different segments. The prefill replay used 16 segments of 256 tokens.
- The test moved the original packed expert weights, block scales, and global scales together. Both maps kept 32 unique experts on each rank and ran the same eight experts per input. The fixed map was learned from the calibration set. On held-out A/B, the busiest rank's total route count divided by the mean fell from 1.529 to 1.054 and from 1.460 to 1.035.
- After restoring the stock capture source, the setup verified the scored S041 patch. The timing used the trained layer-1 weights, captured pre-normalization activations, native gate scores and IDs, and the same S041 grouped MoE kernels. Each case used 16 paired trials, alternating arm order, a 128 MiB cache eviction before each replay, and a rotating rank order. The statistic is the median paired percentage reduction of the maximum of eight CUDA graph times. The intervals bootstrap trials within each case. At 256 rows the baseline-against-itself medians were -0.04% and -0.37%.
- A direct comparison across all 256 experts found bitwise-identical per-route results on the correctness fixture. On the native text replays the maximum relative L2 difference after rank-local sums and the ordered FP32 diagnostic reduction was 0.001764 (rounded up). Redistributing experts changes the grouping of BF16 additions. Full-model accepted output tokens and native eight-rank collectives were unmeasured.
- A preliminary test with three real checkpoint routers and synthetic activations saved 0.8% to 3.1% at 256 rows and 6.8% to 11.5% at 4,096. A deliberately concentrated workload saved about 25% and 76% respectively. Real text supplied the decision evidence.

**Decision.** Keep placement as a prefill component lead. The verifier measurements do not support spending a scored attempt on placement alone for a 2x target. Both Daytona allocations were deleted. An initial capture startup used an unregistered text-only architecture. The corrected capture used the checkpoint's registered wrapper. A local result-transfer invocation also needed a positional SDK timeout. Neither failure produced a measured performance result.

[Synthetic screen](D050-placement-run1.json) · [Native capture](D050-prefix-capture.json) · [Text timing and cleanup](D050-text-run2.json) · [Held-out A](D050-text-run2/placement-1301.json) · [Held-out B](D050-text-run2/placement-1302.json)
