S027 passes the actual-backend integration checks in both fresh H200 processes. All six candidate timing cases have positive paired 95% confidence intervals in each process. The measured improvement is 5.35-11.83% for request-metadata preparation plus a sequence of 62 target attention calls. This supports complete-service validation; it does not establish an official speedup. Protected S007 remains the qualified default, with its existing official result of **1.0477x**.

Evidence: [controller](../results/S027-run1.json), [seed 1301](../results/S027-run1/session-1.json), [seed 1302](../results/S027-run1/session-2.json), [summary](../results/S027-run1-summary.json), [candidate manifest](../candidates/S027-fa3-scheduler-reuse/manifest.json), and [harness](../bench_fa3_scheduler_integration.py). Both processes exit successfully with 22 lifecycle cases and eight timing cases each. The controller records zero remaining sandboxes and zero official quota consumed. Its protected parent is S007, official job `dbdc45f15a7f4581`.

The independent audit recomputed every paired median from the raw pairs, checked all 960 timing members, and reparsed both Chrome traces. Each timing case contains 30 alternating pairs; the minimum measured member durations are 20.000959 ms and 20.000288 ms. All twelve candidate intervals are positive, consistent with the generic summary's `LOCAL_SURVIVOR_REQUIRES_OFFICIAL_CHECK` decision. Component `promotion_eligible=true` is not complete-model approval.

| Batch / live prefix | Seed 1301 gain, 95% interval | Seed 1302 gain, 95% interval |
|---|---:|---:|
| 1 / 4096 | +11.813% [11.763, 11.849] | +11.815% [11.749, 11.853] |
| 4 / 4096 | +11.814% [11.655, 12.040] | +11.828% [11.519, 11.914] |
| 16 / 4096 | +8.206% [8.143, 8.515] | +8.198% [8.051, 8.498] |
| 32 / 4096 | +5.521% [5.404, 5.827] | +5.348% [5.276, 5.689] |
| 1 / 32768 | +10.744% [10.714, 10.782] | +10.700% [10.588, 10.745] |
| 16 / 2048 | +9.403% [9.275, 9.549] | +9.507% [9.223, 9.744] |

These gains are medians of paired ratios, not ratios of separately reported latency medians. Median paired savings range from 74.62 to 83.36 microseconds per sequence. For batch 1/prefix 4096, latency medians are 758.2 to 678.1 microseconds and 757.5 to 677.3 microseconds. For batch 32/prefix 4096, they are 1470.6 to 1395.5 and 1470.7 to 1396.9 microseconds.

Parent A/A controls show +0.156% and +0.172% at batch 1, with intervals excluding zero; batch 32 controls show -0.067% and -0.115%, with intervals spanning zero. Thus small repeatable measurement effects exist. They are substantially smaller than the candidate gains, and no A/A adjustment has been subtracted. Two process seeds provide replication on the same allocated H200, not independent hardware sampling.

The harness invokes the actual parent and candidate backend methods: CUDA graph buffer initialization, out-of-graph request preparation, the production in-graph hook, and `forward_extend`. The hook resets the per-forward cache before warmup/capture layer calls, so native scheduler preparation is recorded in the graph. Replay uses persistent metadata buffers while changing lengths, page mappings, queries and cache contents. Timed intervals enclose the real out-of-graph request preparation and graph replay. They use the model's 46 sliding-window and 16 full-attention layers, query width 8, physical page-table capacity 131072, page size 1, and per-TP8-rank geometry of 16 query heads, two KV heads and head dimension 64. The data are synthetic; there are no dependencies between these 62 attention calls.

All 44 lifecycle cases pass exact finite output and LSE comparisons within eager and captured modes. Each process includes 18 geometry cases and four fallback controls. The geometry matrix covers short and long prefixes, the 2048 window boundary, padded short requests, batch sizes through 33, query widths 1/7/8/9, page sizes 1/128 and split policies 0/1/2. Checks compare every active native scheduling-vector entry against fresh native preparation and require the mutable final counter to return to zero. Uninitialized alignment padding is excluded from this comparison. Timed rows check exact outputs and scheduling state; LSE checks belong to the lifecycle matrix. Eager and graph results are compared to their corresponding parent execution mode because their physical table widths can select different split schedules.

The three retained candidate graph generations have distinct scheduler tensors, survive intervening eager forwards, and continue to match the parent after recapture and changed inputs. Every eligible lifecycle case has three dictionary owners and six distinct scheduling tensors. Recorded tensor payload is 312-3480 bytes across all three generations; production-width cases retain 360, 360, 1368 and 2712 bytes at batches 1, 4, 16 and 32 respectively. These counts exclude Python objects, allocator granularity and attention workspaces. Captured dictionaries are intentionally retained for the backend lifetime, so the experiment does not establish bounded memory growth under indefinitely repeated recapture. Eager calls add no captured owners. Fallback cases provide no scheduling tensors; enabled-but-rejected fallbacks retain empty captured dictionaries.

Both processes evaluate the shipped constructor predicate against real published runtime getters. Two-batch overlap, torch compile, PDMUX, prefill context parallelism and attention data parallelism all resolve false. This validates those paths in the selected test context; the full model-runner constructor is not instantiated. Runtime fallback controls exercise forced disablement, a forced rejected-provider state, BF16 inputs and noncausal attention. The provider control does not install or validate a different native provider.

Nine lifecycle cases per process and all timing cases enable the sliding-window pool. The real backend populates separate full and SWA tables and selects the per-layer path. The fixture uses an identity full-to-SWA mapping, so it does not validate nonidentity HiCache translations, allocator eviction or the complete cache lifecycle.

Both independently reparsed traces show scheduler preparation falling from 62 launches to two: one full-attention and one sliding-window schedule. Total launches fall from 186 to 126. The remaining 124 attention and combine launches match exactly by kernel name and count. These traces cover uncaptured execution of the actual in-graph hook and 62 backend calls with graph metadata buffers; the timing evidence comes from replay. Request preparation lies outside the traced model span, while remaining included in timing.

Full transformer projections, KV writes, expert blocks, layer-to-layer dependencies, eight-rank collectives, model outputs, greedy-token agreement and serving performance remain untested. This experiment supplies no end-to-end phase fractions and supports no inference of a 2x service result. Composing S027 with S023 requires preserving the validated constituent code and still leaves their complete-model interaction unvalidated; component gains should not be added or multiplied into an official-score estimate.

Artifact identity:

- S027 patch SHA256: `8e80951b844917ff5292bcbaa39d3bf3ea8c7ab1bcbbdbf9dfaa0696328b7a81`
- S007 parent patch SHA256: `8c365412a0dc25821509619924f4a1f97e2288acb21de53e0b8708b9ddeb82b2`
- Parent/candidate backend SHA256: `a7b8d205742765e12bf0bad48b151007258736e31f6c97a03725cac6ca2c1d17` / `1e8f3ad003ae65441fb7a34ddd2a68c6287c0422746d848e9ce6bbc1740810b9`
- Executed harness SHA256: `c99faa4c3e6d0037ba7f422d22b077a74b09bd1d8a0e8b1b7e18254230207c65`
- Seed 1301 report SHA256: `741b471c50bc14cf804b3268c235230e995915ed492989434915213a3e6b23a9`
- Seed 1302 report SHA256: `d7c083e98190600a11f443c0d0d2810afaca3412a07a20c0d07f1fb75bc57b05`

This review is a new derived artifact. Raw reports, criteria, candidate status and the existing summary were left unchanged. No GPU allocation, official action, vault write or commit was performed by this audit.
