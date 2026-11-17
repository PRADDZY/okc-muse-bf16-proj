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
GPU reproduction is pending at this milestone.
