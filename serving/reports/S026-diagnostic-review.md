S026 reproduces substantial mixed-routing component gains and substantial concentrated-routing regressions in two fresh H200 processes. It remains **diagnostic only, promotion_eligible=false**. These measurements do not establish full-model correctness, greedy-token agreement, or a serving score improvement. Protected S007 remains the qualified parent.

Evidence: [completed controller](../results/S026-run2.json), [seed 1301 raw report](../results/S026-run2/session-1.json), [seed 1302 raw report](../results/S026-run2/session-2.json), and [generated timing summary](../results/S026-run2-summary.json). Both processes passed all 42 declared timing cases; cleanup reports zero remaining sandboxes and zero official quota consumed. Each case has 30 alternating paired blocks. The measured minimum member durations were 20.000896 ms and 20.000223 ms. `report_experiment.summarize` reports `REVIEW_MIXED_COMPONENT_RESULTS`, all 84 timing rows valid, and zero promotion-eligible rows.

Seed 1301 completed in S026-run1 before a controller transport failure. S026-run2 preserved its report byte-for-byte and ran seed 1302 in a fresh process; it did not replace the first seed with a favorable rerun. The reports have SHA256:

- Seed 1301: `bcda17b65681f1516a69ef123a0d845ea92bd2947d9017fd075bd1336835058b`
- Seed 1302: `29e79f4ac3fa86c65e772ca8e6b2a76b0c87a35cd669c533a8ada8ac31a64b51`
- Candidate patch: `7207378a7d17ad1e5e6344cb00f9b5082d0f8e903172b5b5da8a5407368dcf60`
- Comparison parent S007 patch: `8c365412a0dc25821509619924f4a1f97e2288acb21de53e0b8708b9ddeb82b2`

The original [S018 decision](../candidates/S018-ep-tile-correction/decision.json) remains `LOCAL_NUMERICAL_GATE_FAILED`. Its predeclared exact gate failed at M32, all-local routing, iteration 0, with tile 16 versus 8: 230 unequal BF16 elements and maximum absolute difference 0.00390625. No timing was measured in that run. S026 uses the same source patch under a separately declared diagnostic policy; its PASS does not retroactively change S018's failed gate or infer any official verdict.

Numerical findings, measured on canonical routing with independent within-variant captures:

| Evidence | Seed 1301 | Seed 1302 |
|---|---:|---:|
| Alignment topology cases passed | 80 | 80 |
| Canonical checks, each exactly repeatable within both variants | 123 | 123 |
| Checks with different parent/candidate output | 57 | 57 |
| Maximum final-output absolute difference | 0.0078125 | 0.015625 |
| Maximum final-output relative L2 | 2.25084e-4 | 2.77104e-4 |
| Maximum per-case mismatch fraction | 0.312042% | 0.370789% |
| Maximum final-output BF16 ULP distance | 29,884 | 29,964 |
| Sampled full-K dot outputs checked, both arms combined | 36,864 | 36,608 |
| Samples outside the declared FP32 accumulation envelope | 0 | 0 |

All 24 instrumented stage probes first differ at GEMM1. Across both processes, the maximum stage-relative L2 differences are 1.43692e-5 at GEMM1, 2.94412e-5 after activation, and 1.13802e-4 at GEMM2. Corresponding maximum absolute differences are 0.125, 4.0, and 32.0 before final normalization/reduction. This localizes the first divergence to the tile-dependent GEMM calculation and confirms propagation through later stages. It does not by itself prove that every divergence is acceptable.

The reference examines 64 selected output columns and at most four routed rows for each of experts 0, 1, 15 and 31, retaining the full K=4096 reduction. It decodes the actual internal BF16 operands, applies an FP64 dot reference with the declared FP32 accumulation envelope, and reproduces both BF16 global-scale boundaries. GEMM2 is checked against each arm's own activation inputs. Thus the 73,472 in-envelope samples are per-stage evidence on synthetic fixtures, not an end-to-end FP64 oracle or coverage of all checkpoint values. Large ULP tails rule out a blanket one-ULP-equivalence claim. Small aggregate L2 error and exact within-variant repeatability support continued numerical investigation; they do not certify greedy-token agreement.

Representative paired speed changes are below. Each cell is **seed 1301 / seed 1302**, in percent; positive means faster. The statistic is the median of paired `parent_us / candidate_us - 1`, not the ratio of separately reported latency medians. All intervals for these rows exclude zero in both processes.

| Tokens | Mixed local MoE | Router + pooler + local MoE | Concentrated local MoE | All-local MoE |
|---:|---:|---:|---:|---:|
| 32 | +6.38 / +6.21 | +5.41 / +5.45 | -35.59 / -35.77 | -21.13 / -21.31 |
| 64 | +40.01 / +39.24 | +35.19 / +35.90 | -55.32 / -55.30 | -35.72 / -35.52 |
| 128 | +69.50 / +68.23 | +64.30 / +63.48 | -60.16 / -59.95 | -55.82 / -56.21 |
| 256 | +93.59 / +92.18 | +85.40 / +83.98 | -42.40 / -42.59 | -28.60 / -28.33 |
| 1024 | +19.51 / +19.40 | +16.60 / +16.84 | -11.71 / -11.37 | -6.07 / -6.83 |

For scale, the M256 router/pooler/local latency medians are 809.3→436.7 microseconds and 802.5→437.0 microseconds. Concentrated M128 moves in the opposite direction: 268.0→668.1 microseconds and 268.9→672.0 microseconds. M4096 and M16384 show no repeatable positive result with both confidence intervals above zero. M1/8/17 effects are small compared with the main routing-dependent changes.

Parent A/A controls expose the residual measurement bias:

| Tokens | Seed 1301 paired % [95% interval] | Seed 1302 paired % [95% interval] |
|---:|---:|---:|
| 8 | +0.134 [+0.029, +0.330] | +0.191 [+0.134, +0.284] |
| 128 | -0.081 [-0.118, -0.025] | +0.001 [-0.072, +0.030] |
| 256 | -0.662 [-0.898, -0.402] | -0.802 [-0.984, -0.662] |
| 4096 | -0.051 [-0.668, +0.174] | +0.418 [-0.153, +1.000] |

Some identical-parent controls exclude zero, so narrow paired bootstrap intervals do not capture every systematic effect. Their magnitude is much smaller than the reproduced medium-M gains and regressions; no A/A correction has been subtracted from the candidate results.

The useful result is a reproducible scheduling tradeoff, not a generally faster replacement. The synthetic router case demonstrates that the mixed-routing benefit survives inclusion of routing and the pooler on one simulated EP8 rank. It does not reveal the trained model's routing distribution or account for eight-rank synchronization, collectives, complete transformer behavior, request scheduling, TTFT, or throughput under the official workload.

Promotion remains false for two independent reasons: severe repeated regressions in valid routing patterns, and absent full-model numerical qualification. A further implementation would need a general routing-aware scheduling rationale and evidence that its decision overhead does not erase the measured gain, followed by numerical and complete-service validation. No service speedup, phase fraction, or leaderboard delta is inferred here. No original candidate decision or raw result was edited for this review.
