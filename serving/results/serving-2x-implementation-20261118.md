# Serving implementation: memory, projection, cache

Protected scored best remains S007 at 1.0477x. Completed L16 checks are
indicative throughput measurements, not full-ladder scores:

| Artifact | L16 multiplier | Throughput/GPU | Later TTFT | Stock later TTFT |
|---|---:|---:|---:|---:|
| S018 | 1.067 | 13129.6 | 0.342 s | 0.339 s |
| S029b | 1.373 | 16890.3 | 4.135 s | 0.356 s |
| S034 | 1.374 | 16917.0 | 1.518 s | 0.339 s |

S034 versus S029b throughput differs by only 0.073%; this does not establish
a reproducible service gain. Both later checks have explicit later-TTFT
violations despite `passed=true`. S034 would need at most 0.678 s against its
stock comparator. S034's reported weight memory rises 12.875 GiB relative to
stock, while full KV capacity falls from 1,889,034 to 1,087,974 tokens. Raw
terminal evidence is preserved in each official result directory. No new
official status request was made to persist it.

## Execution order and decision gates

1. D037: unchanged S034 versus exact S018 with sixty actual expert modules,
   all allocated before real loader postprocessing. Two fresh processes per
   arm, no between-layer allocator cleanup. Record allocated, reserved,
   inactive split, driver memory and registered/unregistered storage. The
   224 MiB-per-layer fragmentation arithmetic is a hypothesis until measured.
2. Only if D037 reproduces fragmentation: initial-pack-only cleanup in the
   allowed expert hook, before the next layer allocates packed weights.
   Require >=90% recovery of the reproduced excess, final clean residency
   within 0.5 GiB of matched S018, unchanged packed bytes and reload/graph
   contracts. Then the authorized L16 check; no official polling.
3. S038: narrow Hopper small-pooler eligibility, M<=8, unchanged workspace and
   unpooler. One-H200 arithmetic and 62-weight timing cannot validate native
   TP8 gather or establish a serving score. Actual TP8 remains a prerequisite
   or needs a separately approved exploratory official check.
4. S039: window-free at ratio0.8 first, then gated fixed-ratio0.4/H144 and
   ratio0.2/H128 variants. Real Python/Rust cache lifecycle, KV identity,
   foreground recompute, host transfers, progress and memory budget checks.
   Scaled local tests explicitly exclude production32-window residency proof.
5. One bounded CPU-count metadata-fill experiment after the primary screens.

An early full-ladder score is the selected strategy after a memory-repaired
candidate passes L16; present the exact artifact and evidence for approval.
Do not project component timing directly into a 2x score. S007 and S034 are
immutable fallbacks. Daytona tests are serialized and own allocations cleaned
up. No repeated OKC polling and no new official request in this source milestone.

## Initial validation

D037 builder verifies exact source and parent hashes and freezes unchanged
patch/flags. CPU contracts cover stranded versus releasable allocator blocks,
rejection of wrong parent source, and restoration after a child failure.
Initial source milestone: f0b37d6.

## D037 completed: allocator fragmentation reproduced twice

`D037-run1.json` completed PASS on an explicitly requested/verified H200;
both fresh process pairs passed and the sandbox was deleted (remaining=0).
The second pair reversed arm order. Both produced identical memory results:

| After normal final cleanup, GiB | S018 | Unchanged S034 | S034 minus S018 |
|---|---:|---:|---:|
| Live Torch allocation | 50.625315 | 50.625229 | -0.000086 |
| Allocator reserved | 50.720703 | 63.533203 | +12.812500 |
| Inactive split | 0.095388 | 12.907974 | +12.812586 |

Every S034 run retains59 inactive224MiB blocks, each beside a live288MiB
packed weight inside a512MiB segment. These account for12.90625GiB; the
comparison's net excess is12.8125GiB because S018 has its own~96MiB slack.
The live tensor inventories differ by only30,720 bytes. This establishes
multilayer allocator fragmentation, not duplicate live weight storage.
It closely explains the official12.875GiB weight-accounting increase, but
the diagnostic omits non-expert weights and cannot claim full-model recovery.
Leaderboard delta from D037: none; this was an unchanged-source diagnostic.

S037 is now frozen as exact S034 plus device-aware synchronize/empty_cache
inside the initial-packing branch, before new packed allocations. Reload does
not enter this branch. Next test repeats the matched S018 comparison and
the actual production loading/reload/graph validator in two fresh processes.
The source parent is S034; the memory comparison parent is S018. Packed layout,
numerical kernels, workspace, launch flags and protected artifacts are unchanged.

## S037 completed: 12.90625GiB reclaimed; L16 check accepted

`S037-run1.json` passed both fresh H200 process pairs and both full production
loading validators; its sandbox was deleted. Each pair measured S037 clean
reserved50.626953125GiB versus S01850.720703125GiB. S037 recovers12.90625GiB
against unchanged S034; all59 large stranded blocks disappear. Remaining
inactive split is1,851,392 bytes. Actual live storage inventories match D037
exactly, including all60 layers and unregistered packed weights.

Both validators passed small and full4096/4096/32-expert fresh loading,
same-pointer reload, packed-byte equality to a fresh load, exact eager/captured
reload outputs, changed-weight sensitivity, remote-zero graph replay, fallback
dispatch/execution and zero-scale output. The explicit review checks recovery,
absolute S018 floor, checkpoint/live inventory conservation, source ancestry,
fresh-process identity, allocator environment and complete loader contracts.
See `S037-memory-review.json`; this qualifies a CHECK, not a score.

The exact patch is `e3c19dcffdee69c332ade96ef520555620f261cb44c7ab3583ee4709a3462860`.
L16 check `0edf98cc5d754bff` was accepted using the remaining daily check.
Receipt: `official/S037-check16-20261118/request.json`. The user monitors it;
no watcher or status polling was started. Official throughput/TTFT/capacity
and leaderboard delta remain unmeasured. No scored submission was made.

S038 is source-validated and undergoing its first one-H200 projection screen.
S039/S040 remain source-only. Cache review found that 2048-token pressure chunks
can make window freeing a no-op; representative16384-token chunks (from actual
S034 startup arguments) and positive freed-token evidence are being added
before its first GPU run. Neither source-only lane has a measured speed claim.
