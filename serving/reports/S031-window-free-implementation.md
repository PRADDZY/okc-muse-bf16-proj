# S031: production SWA window freeing on exact S018

Prepared 2026-11-17. **No measured speedup yet. No official submission made by this work.**

Candidate `S031-window-free` is an independent child of the exact passing S018 source artifact (`7207378a7d17ad1e5e6344cb00f9b5082d0f8e903172b5b5da8a5407368dcf60`). Its patch SHA is `02444808a94f6159c904841e1b06fa5209e3f2c2e9de1c74405b8f2889639ef7`. S018 remains intact.

The entire new production change removes Muse's forced-False default for `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS`. The global default is already True. Explicit environment overrides remain authoritative. This is the narrow mechanism in [SGLang PR 50432](https://github.com/sgl-project/sglang/pull/50432); no newer unified allocator or write-back change is ported.

Page size 1, SWA/full capacity ratio 0.8, separate device pools, kernel/page-first HiCache and write-through policy remain unchanged. Ratio 0.4 is deliberately absent from this candidate. The patch does not modify precision, speculative selection, attention or cache matching.

## Local verification

`python -m unittest serving.test_window_free -v`: **8 tests passed**. Tests execute the exact parent/candidate hook function AST with the real pinned stdlib-only environment implementation. They establish default False versus True, preservation of explicit False/True, other default stability, non-Muse behavior, exact S018 reconstruction, unchanged flags, one-deletion scope, pinned geometry and reproducible synthetic request prefixes. Python compilation also passed.

These CPU checks do not prove cache-lifecycle correctness or performance. Windows lacks the Linux CUDA/Rust runtime needed for those checks.

## CUDA harness and gate

`bench_window_free.py --stock-root <S018 reference> --family window_free --seed 1301 --output <report.json>` uses production `SWAKVPool`, `SWATokenToKVPoolAllocator`, `UnifiedRadixCache`, `checkpoint_kv_cache`, `release_kv_cache`, real HiCache D2H/H2D, and the production draft sidecar builder. It constructs both Python and Rust trees and rejects backend fallback. No model weights or network fetch are needed.

The manifest records config hashes and exact TP8-local geometry: 62 target layers (16 FULL, 46 SWA), two 64-wide FP8 KV heads; five draft layers with one 128-wide BF16 KV head. The harness uses the actual target layer order. Per-token bytes are 4,096 FULL, 11,776 SWA, and 2,560 draft, plus real allocation padding. Device capacity is deliberately smaller than the full service and remains at ratio 0.8.

Declared synthetic cases cover window/chunk boundaries, a long shared-prefix low-load control, shared-prefix forks, 16/32 active request rows with independent completed sessions creating cache pressure, actual host eviction/reload, abort with a queued load still owned by the cache, immediate request-row reuse, and overlapping queued HiCache work. The full serving scheduler, model compute and TP8 collective ordering are not reproduced.

Correctness runs fill every layer/plane with deterministic raw byte tags, verify every resident FULL/draft byte and every live SWA byte after lifecycle transitions, require the entire active SWA window to be resident, and require exact end-of-trace slot conservation with no stale full-to-SWA mappings. A forced host roundtrip must report actual nonzero H2D bytes. This checks bytes, not approximate floating-point tolerance.

Timing runs retain the same actual cache and transfer work but omit synthetic KV production and its oracle. They report synchronized wall time, AB/BA pairs, parent A/A controls, real backup/load bytes, allocation/reclaim counts, peak FULL/SWA use, foreground tokens requiring recomputation, completion and abort counts. Synthetic allocation/transfer improvements are not translated into a serving score or a 2× prediction. Extra foreground recomputation is a rejection signal even if the cache-only timing improves.

Start with `--only window-boundaries --blocks 3` to validate integration before the full sweep. The full declared default is seven paired blocks per case and both tree cores. Hold promotion until the real lifecycle checks pass, the Rust cache stage improves beyond its A/A noise, low-load controls do not regress materially, recomputation/progress do not regress, and the full-serving correctness gate is authorized by the campaign controller.

The issue motivating this lane used a different AMD configuration and much smaller SWA ratio; our old official aggregate cache-hit rate was already approximately 0.92. A dramatic cache-hit rescue is not assumed. Whole-node locks and host tombstones prevent estimating safe capacity from `active_requests × window` alone.
