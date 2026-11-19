# 16-row DFlash verifier on Hopper

The candidate keeps the eight-position draft and gives each request a
16-row verifier tree with seven proposal levels. It uses the same target
weights and greedy acceptance rules. On the 19 exact-target-matching Qwen
replays, the stock chain used 560 verification calls. The 16-row tree used
475, including 125 ordinary calls near the output limit. The Qwen model
uses recurrent attention state. Its live verifier takes the stock fallback.

The H200 diagnostic used page size one, a 74,160-token full prefix, a
2,048-token sliding window, FP8 query and KV, and Muse's per-rank attention
dimensions. It timed 16 full and 46 sliding-window layers using distinct
synthetic buffers. The stock arm replays a CUDA graph. The candidate builds
and verifies the tree eagerly, accepts a synthetic branch, and moves the
chosen target KV rows. Twelve alternating paired trials cover each load.
The diagnostic excludes target and draft projections, EP8/TP8 collectives,
draft KV append, and serving scheduling.

| Requests | Stock graph median | Tree eager median | Paired cost increase | Full attention relative L2 vs direct FA3 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.91 ms | 10.31 ms | 9.41 ms | 3.28% |
| 4 | 1.39 ms | 10.22 ms | 8.82 ms | 3.40% |
| 16 | 3.28 ms | 11.92 ms | 8.64 ms | 2.89% |
| 32 | 5.92 ms | 18.42 ms | 12.49 ms | 2.26% |

The first run stopped before timing when the full-attention difference
exceeded 2%. In the follow-up diagnostic, the concatenated-context direct
FA3 reference and the tree's split FP8 attention both diverged from sampled
dense FP32 by similar amounts. That is consistent with different numerical
rounding in the two paths. The sliding-window path matched direct FA3 exactly
at all four loads. Copied target KV bytes matched at every tested layer.
The replay timings and output comparisons cover the affected components.
Full-model token agreement remains unmeasured.

The source review also found a fallback gap for other model architectures.
The worker checks backend and batch eligibility before entering the tree
path. A layer that separately requests attention sinks, relative bias,
cross-attention, noncausal masking, or LSE can still raise after scratch KV
writes. No such request was found in Muse's normal attention call. A reusable
implementation needs to reject those paths before verification begins.

The candidate is rejected for official scoring. At one and four users, the
measured stage penalty of 9.41 and 8.82 ms exceeds the respective
3.6 and 6.2 ms round-cost budgets implied by applying the proxy 24.3%
break-even to S037's median decode rates and reported acceptance. The
diagnostic consumed no official quota. The sandbox was deleted after its
outputs were retrieved.

The prototype applies [the incremental patch](wide-tree-on-s041.diff) after
the exact S041 patch on pinned source `297e54fd105e974cdf401e5b4d20253a22c16f90`.
The incremental SHA-256 is
`d7b64b36b38291da8fc1bbd258719e2b80296dcaa66adc82a20083d692531f06`.
The opt-in switch is `SGLANG_ENABLE_DFLASH_WIDE_TREE=1`. Six prototype
checks and 13 existing tree checks passed on CPU. From the
`okc-serving` campaign checkout, set `SPEC_TREE_SOURCE` to the patched
SGLang checkout and add `okc-serving` to `PYTHONPATH`. Execute the
[CPU harness](wide_tree_cpu_test.py) and run `python -m unittest serving.test_spec_tree`.

[First run](bench.log) · [Follow-up data](retry.json) ·
[Harness](../../bench_wide_dflash_verify.py) ·
[Proxy trace report](../dflash-lookahead-20261119.md)
