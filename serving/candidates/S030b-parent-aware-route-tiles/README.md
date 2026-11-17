# S030b: one bounded tile and packing repair

Status: SOURCE/CPU ONLY; no H200 correctness or performance result. This is not
a serving gain or a 2x claim. Exact S030 source and failed/regressing evidence
remain preserved. Comparison parent is unchanged S018.

## Evidence motivating this repair

S030-run1 process 1 passed its local numerical gates and completed all 35 timing
cells, but the controller failed before process 2 with DaytonaConnectionError.
The allocated H200 was deleted. This is unreplicated component evidence, not
full-model qualification or a score. Complete local-stage paired speedups were:

| Tokens | Mixed | Concentrated | All-local | Router + local stage |
|---|---:|---:|---:|---:|
| 32 | -6.08% | +96.80% | +26.25% | -5.61% |
| 64 | -5.77% | +120.51% | +77.26% | -5.61% |
| 128 | -3.97% | +138.51% | +96.81% | -5.06% |
| 256 | -0.32% | +37.62% | +27.41% | -0.36% |
| 1024 | -14.00% | -11.91% | -13.68% | -10.50% |

Source: `serving/results/S030-run1/session-1.json`. Unchanged controls and
all-remote rows remain in the raw record. These mixed-routing regressions reject
S030's current form; concentrated-only gains do not qualify it.

## Bounded repair

The existing S018 shape heuristic chooses BM8 at M32/64/128, BM16 at M256 and
BM48 at M1024 for this model. Original S030 forced 16/32, both over-tiling sparse
batches and down-tiling the larger batch. S030b selects a small tile equal to
min(parentBM,16) and a large tile equal to max(parentBM,32). Actual per-expert
GPU counts <=16 use the small tile, including two BM8 blocks when necessary;
larger counts use the large tile. The parent heuristic uses public tensor/model
geometry only. There are no benchmark-mode or user-concurrency branches.

Histogram and packing now share one GPU launch. Each expert program reads the
route vector once and computes a histogram with an extra inactive bin, then
writes stable, disjoint original output slots. Complexity is O(experts*routes),
not an experts*routes*experts tensor. No host count read or global count buffer
is required. Explicit padding lanes cover the BM48 case where 8192 routes round
up to 8208 entries. Capacity includes experts*(tile-1) worst-case padding.

Both GEMMs per bucket, the original shared activation and original finalizer
remain. All extra launches and packing costs are timed. Two extra GEMM calls
may still outweigh the tile gains; no net improvement is assumed.

## Validation

Eight CPU tests pass: parent tile choices, count boundaries, all combinations
of small 8/16 and large 32/48/64, inactive routes, corruption rejection, maximum
capacity, immutable S018/S030 source and the unchanged benchmark matrix.
All new Python files compile. Source validation is not GPU validation.

The wrapper keeps the original 35 timing cells, two fresh-process seeds
1301/1302, 30 alternating pairs and >=20ms per timed member. The whole-stage
relative L2 <=0.01 bound and all original independent FP64 bounds, replay,
fallback and repeatability checks remain. Table certification is extended to
every supported parent tile and full-length BM48 padding. Independent FP64
stage diagnostics additionally cover M1024 mixed/local with parent BM48.

Use registered family `route_buckets_adaptive` and `bench_route_buckets_b.py`.
A repeatable complete-stage gain must survive mixed/router and unchanged
controls; a concentrated-only result is rejected. Full-model official quality
still requires its separate gate. No official check was made by this builder.
