# S039 cache-stage preregistration

Status: rebased to measured S037; 21 CPU tests pass, CUDA untested. No measured gain,
official submission, score or TTFT claim. S037 is the implementation parent;
the protected scored artifact is unchanged.

The exact S037 patch is
`e3c19dcffdee69c332ade96ef520555620f261cb44c7ab3583ee4709a3462860`.
All 16 inherited source files are unchanged. The only additional cache source edit
removes Muse's forced-False override for
`SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS`. Explicit environment values
are respected. All three new artifacts have source patch
`751c8a1232c0ad7a6cac0d26878c7ae570577f5a9ec90fcd7c28dbf0cbe34e5d`;
their flags and comparison parents distinguish the stages.

| Stage | Candidate | Production ratio / target host GB | Local ratio / target host GB | Comparison |
|---|---|---|---|---|
| 08 | S039-window-free-on-s037 | .8 / 160 | .8 / 20 | Exact S037, freeing off |
| 04 | S039-window-free-on-s037-04 | .4 / 144 | .4 / 18 | Stage08, freeing on |
| 02 | S039-window-free-on-s037-02 | .2 / 128 | .2 / 16 | Stage04, freeing on |

GB means decimal1e9 bytes. The target host budget excludes the draft sidecar.
The modeled combined local host allocations are23.788/23.233/22.349GB; production
totals are190.303/185.860/178.794GB per rank, subject to allocator padding.
Every smaller-ratio configuration stays below the S034-derived reference host budget when the
draft sidecar is included. Pool capacity is not occupancy or a speed estimate.

The local full/SWA capacities are135996/108796,192355/76942,242630/48526.
They use1/8 of the device-byte budget implied by S034's recorded full capacity
and native4096/11776/2560-byte FULL/SWA/draft cells. This remains a conservative
S034-derived stress budget, not measured S037 capacity or occupancy. Each token's precision,
window2048, page1 and native62-target/5-draft-layer layout remain unchanged.
The scaled .2 pool cannot hold32 disjoint full2048-token windows. Consequently
long-pressure cases use at most16 requests; the32-fork case uses windows shorter
than2048. This tests scaled pressure, not production32 scheduling or eight-rank
host RAM. Production capacities are arithmetic, and an official check remains
necessary for the actual scheduler, peak memory and TTFT.

The benchmark uses pinned production SWAKVPool, SWATokenToKVPoolAllocator,
UnifiedRadixCache, Python and Rust tree cores, checkpoint/release paths, the
hybrid host assembler and draft sidecar registration. It refuses a tree fallback.
Correctness verifies exact live raw FULL/SWA/draft bytes through shared-prefix
forks, chunk/window boundaries, real D2H/H2D, pending-load abort, immediate request
slot reuse and complete allocator recovery. Real window-free calls and freed
slot counts are collected only in correctness passes. Synthetic bytes and their
oracle are absent from timed runs; no model recomputation is simulated as GPU
work. Foreground recomputed-token counts are mandatory separate evidence.

Each stage has one measured attempt and one explained bug-repair allowance.
Run08 first, in two fresh processes with seeds1301/1302. For each of six scenarios
and both tree cores, first pass correctness, then collect seven alternating
A/B traces and seven parent-A/A traces. Preserve every sample, transfer count,
pool size, cache hit, allocation retry, completion and recomputation count.
Correctness, progress, non-increased foreground recomputation and an actual
cache-stage gain beyond A/A variability in both processes are required before
considering the next stage. A call-count or capacity improvement alone does not
qualify. Any material timing regression stays visible for coordinator review.
Later-stage execution needs an explicit CLI switch and cannot auto-promote.

Entry: `bench_window_free_s039.py`; dependencies: `bench_window_free.py`,
`window_free_plan.py`, `bench_moe.py`. Upload both pinned JSON configs from the
candidate directory. Standard runner arguments are supported; `--only` selects
a bounded diagnostic scenario but cannot constitute the full lifecycle gate.
`--blocks` must be at least7. Constructor/setup/reset are outside timed traces;
trace timing includes synchronous CPU tree work and actual host-copy completion.
Full model compute, attention, serving scheduling, eight-rank communication and
production interlayer cache traffic are absent.

Builder supports an explicitly selected descendant using `--parent`,
`--parent-sha256` and a new `--name`. It reconstructs every ancestry link,
preferring explicit `source_parent` over a different diagnostic comparison floor,
and must reach exact S034. Any parent that changes the tested cache subsystem is
rejected. The S037 descendants are frozen; only stage08 is eligible for the
first local lifecycle screen.

Validation completed:

    python -m unittest serving.test_s039_cache serving.test_window_free -v

All19 tests passed. These cover native geometry, real pinned host-budget split
arithmetic, total host budget with draft, invalid ratio pairs, flags, source
ancestry and negative hashes, inherited source identity, synthetic prefix/pressure
constraints and noise/recomputation gates. GPU lifecycle correctness is untested.

Protocol revision 2, before any GPU execution: the saved S034 official terminal
(`S034-check16-20261117/terminal.json`) records resolved
`chunked_prefill_size=16384`. The two intended mechanism scenarios now use that
chunk size with four requests, 24,577-token prompts and an 8,192-token common
prefix. One adds background cache pressure; the other forces host loads and a
pending-load abort/reuse. Both must show **positive actually freed SWA tokens**
in both tree cores. Callback counts alone cannot pass. The existing 2,048-token
pressure case and smaller chunks remain controls and cannot establish the
mechanism. The selected geometry fits the parent pool before freeing.

Two added CPU tests execute the pinned free primitive and enforce this gate.
For an uncached first chunk with page1/window2048, the real primitive frees zero
slots at chunk2048 and14,335 slots at chunk16384. This validates the chosen
boundary arithmetic; actual GPU cache/tree execution must still establish the
real freed counts. All21 CPU tests pass. The initial unexecuted harness hashes
and protocol are retained in each manifest's `harness_protocol_history`; source
patches and launch flags are unchanged. The initial19-test receipt is archived.
