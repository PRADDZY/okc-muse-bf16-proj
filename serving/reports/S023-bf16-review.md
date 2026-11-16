S023 passes its predeclared local component checks in both fresh H200 processes. All 40 cases exercising the changed branch have positive paired confidence intervals in each process. This supports taking the candidate to complete-service correctness validation; it does **not** qualify production promotion or establish an official speedup. The target has only two BF16 expert layers, 0 and 61, among 62 sparse layers.

Evidence: [controller](../results/S023-run1.json), [seed 1301](../results/S023-run1/session-1.json), [seed 1302](../results/S023-run1/session-2.json), [generic summary](../results/S023-run1-summary.json), and [candidate manifest](../candidates/S023-bf16-finalize/manifest.json). Both sessions passed 72 cases; cleanup reports zero remaining sandboxes and zero official quota consumed. Each timing case contains 30 alternating pairs, with every member at least 20 ms. Minimum measured durations were 20.000929 ms and 20.001345 ms.

The patch removes the small-token Torch fallback and uses the already existing Triton finalize kernel. The kernel body, precision, signature and launch parameters are unchanged. Each process measures 40 changed cases at M1/4/8/16/31, 24 unchanged cases at M32/33/64, and eight parent A/A controls. Weights are synthetic independent fixtures with the two affected layers' actual geometry: 32 local experts of 256, top-k 8, expert hidden/intermediate 4096, simulated EP8 rank 2. The measured block includes mapping, production alignment, both expert GEMMs, SiLU, post-expert normalization and combination. It excludes the router, pooler, unpooler, collectives and complete transformer/service behavior.

Mixed-routing paired speed changes reproduce as follows. Values are percentages; positive means faster. They are medians of paired parent/candidate ratios, not ratios of separately reported latency medians.

| Tokens | Layer 0, seed 1301 | Layer 0, seed 1302 | Layer 61, seed 1301 | Layer 61, seed 1302 |
|---:|---:|---:|---:|---:|
| 1 | +20.14 | +20.09 | +19.91 | +19.54 |
| 4 | +22.33 | +22.19 | +20.76 | +20.70 |
| 8 | +12.34 | +12.15 | +11.79 | +11.68 |
| 16 | +9.55 | +9.50 | +8.09 | +8.16 |
| 31 | +7.20 | +7.33 | +6.81 | +6.80 |

Every changed-path confidence interval is positive, including all routing patterns. Across both processes, concentrated local routing improves by 9.87–13.15%, all-local routing by 3.84–10.80%, and entirely inactive local routing by 63.39–109.58%. The last group mainly exposes fixed finalize overhead and is not a service speedup estimate. Median paired savings across the changed cases are approximately 18.3–37.3 microseconds per local expert block. For example, layer 0 M8 mixed latency medians are 271.2→241.4 microseconds and 270.9→242.0 microseconds. Different routing mutations have different costs; the wide upper interval for layer 61 M1 mixed is retained in the raw reports rather than treated as a precise point estimate.

Unchanged paths and A/A controls require separate interpretation:

| Control evidence | Seed 1301 | Seed 1302 |
|---|---:|---:|
| Parent A/A paired median range | +0.012% to +0.887% | -0.009% to +0.987% |
| Unchanged M>=32 paired median range | -0.654% to +2.565% | -0.635% to +2.475% |
| Unchanged cases with a strictly negative 95% interval | 4 of 24 | 5 of 24 |
| Unchanged cases with a strictly positive 95% interval | 13 of 24 | 11 of 24 |

All unchanged M>=32 outputs are bitwise identical: 48 recorded full-block checks and 144 changing-input captured comparisons across both processes. All 48 captured A/A comparisons are also exact. Nevertheless, M32 skew has a repeated approximately 0.3–0.65% apparent regression, while the short inactive M33/M64 controls show apparent gains up to 2.57%. These effects occur without a changed device algorithm and are not attributed to the optimization. Their specific cause was not isolated. Some A/A intervals also exclude zero, so within-process bootstrap intervals alone are insufficient evidence for tiny performance claims. No control bias has been subtracted from the changed-path results.

The generic summary remains `REVIEW_MIXED_COMPONENT_RESULTS`: the raw harness marks all 64 candidate cases per process promotion-eligible, including the unchanged paths, and the generic evaluator detects their negative intervals. The audit did not edit those raw fields or override that classification. Reviewing the source distinguishes the real changed branch, which improves in all 80 cases across the two processes, from unchanged controls that exhibit small measurement effects. An eligible component row is not production approval.

Numerical gates use the pinned SGLang `test_post_expert_finalize_triton` policy, `rtol=0.02, atol=0.02`, against an independent FP32 normalization/reduction reference. FP64 comparisons are additional diagnostics. All structural, finite-output, input-preservation and repeated unchanged-GEMM checks pass. Candidate batch invariance and the existing explicit-ID/product-rounding paths also pass exact checks.

| Changed-path numerical evidence | Seed 1301 | Seed 1302 |
|---|---:|---:|
| Recorded full-block checks differing from parent | 17 of 40 | 17 of 40 |
| Unequal elements across those 40 checks | 61 | 66 |
| Maximum absolute parent/candidate difference in recorded checks | 0.0078125 | 0.00390625 |
| Captured changing-input comparisons differing from parent | 49 of 120 | 55 of 120 |
| Unequal elements across captured comparisons | 203 | 199 |
| Maximum absolute difference in captured comparisons | 0.0078125 | 0.0078125 |
| Maximum parent relative L2 versus FP64 | 0.00168554604 | 0.00170449228 |
| Maximum candidate relative L2 versus FP64 | 0.00168554604 | 0.00170449228 |

The greatest per-case increase in candidate relative L2 versus the parent, measured against the same FP64 result, is 7.73e-11 and 4.04e-12 respectively. Thus the measured aggregate numerical error is essentially unchanged. The candidate's maximum BF16 ULP distance from the correctly rounded FP64 reference is 48 and 10 in the changed cases; those are reference distances, not parent/candidate ULP distances. The unchanged stock kernel itself reaches 64 ULPs from that reference in the larger-batch controls. No universal one-ULP bound or bitwise equivalence is claimed for the changed branch.

The local evidence supports a real, repeatable reduction in BF16 finalize overhead without a measurable increase in aggregate error on these fixtures. Complete-model greedy-token agreement, eight-rank behavior and official performance remain untested. The two-layer applicability and less-than-32-token branch condition prevent extrapolating these percentages to the full model, to all requests, or to a leaderboard score. Protected S007 remains the qualified default until further validation provides that evidence.

Artifact identity:

- S023 patch SHA256: `309d989b39b83a6bf5cd52ac236033ed7500a4022ba08b578ed2127b54635f6c`
- Parent S007 patch SHA256: `8c365412a0dc25821509619924f4a1f97e2288acb21de53e0b8708b9ddeb82b2`
- Harness SHA256 recorded by controller: `ce3335fe0e7d27e0302bc1c6e23757dc1298b8e26dda099bd98ba313c73e5d76`
- Seed 1301 report SHA256: `0fd9691be960f35f80dc95ac280256338b4b69742743dabf4c3e2491f3955629`
- Seed 1302 report SHA256: `ec6634de649e6a7c87d2bb5d92dcc3676109a93958a593ac34f5e00854b1c8ca`

This review and the generated summary are new derived artifacts. Raw criteria, measurements and candidate status were left unchanged; no official action or commit was performed by this audit.
