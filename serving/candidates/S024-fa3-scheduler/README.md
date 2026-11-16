# S024: FA3 scheduler metadata diagnostic

This artifact contains the exact protected S007 patch and flags, with **no
production source delta**. It is not eligible for an official check or promotion.
The separate harness compares internal FA3 scheduler preparation with supplying
the existing native API's metadata once per full/sliding attention geometry.

`bench_fa3_scheduler.py` runs the actual target's 62-layer order (46 sliding,
16 full), local Q16/KV2/head64, causal SWA window 2047, FP8 E4M3 caches, and
production page size 1. The target config is byte-pinned alongside this file.
Timing uses the production CUDA graph's 131072-column page table, independently
of live context length. Only live physical KV pages and a zero sink page are
allocated; unused table columns remain zero through every mutation. Preparation
reads max-K from the actual table width, preserving native auto-split selection.
At batch32, the two int32 tables total 32 MiB; extending their capacity does not
expand the synthetic KV allocation. Reports include input allocation sizes and
the observed CUDA allocator peak. These are diagnostic memory measurements,
not a production peak-memory claim.
Extra correctness cases cover page128, query1/7/9, nearby request counts,
the sliding-window boundary, long context and forced splits. Four correctness
cases also exercise the full graph table width at batches1/4/16/32.

Both timing arms use the same installed FA3 provider and synthetic Q/K/V inputs.
Every candidate graph replay includes fresh native scheduler preparation. It
does not cache request-derived results across forwards. Each layer has distinct
cache storage. Outputs and LSE must be byte-equal; scheduling vectors are checked
on their live elements, excluding unspecified alignment padding. The mutable
counter is at the END of this pin's metadata and must reset after each call.
Every changing-replay gate independently prepares the current live scheduling
vectors and compares them to the captured graph's metadata. Preparation receives
no new-K prefix lengths because no new K tensor is passed: native attention
ignores that wrapper argument in this case, while the preparation helper would
otherwise add its lengths to the cache lengths.

The native source expected by the pin is `sgl-project/sgl-attn@f89bc230`.
Supplying metadata skips preparation but may add counter-reset launches and
disables preparation-to-attention PDL. The trace must establish 62 internal
preparations versus two shared preparations, while recording ALL GPU launches.
There is no predeclared performance win.

Timing uses 30 alternating pairs of at least 20 ms per arm, plus two parent A/A
controls. The existing controller supplies two independent processes. The
measured unit is an attention-call sequence, not a transformer: projections,
normalization, KV writes, layer-to-layer hidden-state dependencies, collectives,
HiCache, checkpoint tokens, TTFT and serving throughput are outside its scope.
Only a repeatable positive result justifies preparing a separate production
backend patch and its integration tests.

Harness dependencies: `bench_moe.py`, `paired_timing.py`, and this directory's
`target-config-6b5fa7b.raw.json` uploaded beside the harness. The manifest lists
the unchanged pinned source files needed for independent reference verification.
