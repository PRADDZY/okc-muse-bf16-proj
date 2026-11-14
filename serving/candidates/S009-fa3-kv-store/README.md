# S009: FA3 FP8 cache-store fusion

Status: **REJECTED for this round: unresolved exact pre-attention mismatch.**
S009-run2 on 2026-11-14 passed all 65,536 conversion encodings and eight unchanged
default-policy cases, then failed exact Q/K/cache-stage comparison with FA3
attention disabled. No timing was reached. The failing geometry and tensor were
not recorded, so the cause remains unresolved. Source inspection rules out a
missing BF16 rounding step; changed row grouping/compiler behavior is only a
hypothesis. See `results/S009-run2/postmortem.md`. Both allocations were deleted.
No further repair this round, no OKC quota used, and no measured performance gain.

Run S009-run1 stopped at the exhaustive cast gate before any timing: its
first recorded mismatches were negative BF16 NaNs `0xff81` through `0xff90`.
The failed source and manifest are preserved under `results/S009-run1`.

This independent patch targets stock SGLang commit
`297e54fd105e974cdf401e5b4d20253a22c16f90`. It changes only the Muse attention
call site, the FA backend's opt-in cache-buffer accessor, and the existing
fused QK norm/RoPE operation. It does not change a loader, weights, attention
precision, scales, reduction formula, backend launch flags, or FA3 itself.

The eligible path is BF16 Muse projection, head dimension 64, FA3, FP8 E4M3
cache, decode/target verification, and pinned Torch 2.14.1. The existing
accessor excludes translated/unified or sharded pools, MLA, cross attention,
CP, DCP masks, skipped caches, and unequal head geometry. The new opt-in
additionally rejects explicit K/V scales and noncontiguous cache buffers.
Other paths retain stock behavior, including the default TRT conversion.

Static review tightened admission to the exact plain `MHATokenToKVPool`
type, directly or inside an exact `SWAKVPool`, with unquantized NHD storage.
Special subclasses or quantized getters can expose a view that differs from
the storage updated by their setter, so those paths remain stock. Fusion
also requires successful `can_use_store_cache` for the actual FP8 row-byte
widths. The stock naive fallback writes slot zero; its JIT writer skips zero
and asserts bounds. A failed JIT capability check therefore declines fusion.
The benchmark forces this failure for full and SWA pools and checks the
original padding behavior, as well as model/helper rejection.

For eligible calls, the existing QK normalization kernel also converts Q/K/V
and writes K/V to the actual physical full or SWA cache slots. It preserves
the BF16 rounding before and after RoPE and leaves the returned BF16 K
unclamped. The launch configuration uses the original QK row count so adding
V rows cannot cross a stock normalization configuration threshold. FP8 uses
round-to-nearest-even saturation plus explicit canonical positive NaN;
the intended reference is the pinned CUDA Torch conversion, not a tolerance.

The public pool getter is retained, including its HiCache layer-transfer
waits. Slot zero remains padding. Invalid negative/upper-bound locations
raise a device assertion. The accessor uses already resolved SWA locations;
the writer never translates addresses.

Build from the project root, supplying a read-only pinned checkout:

```text
python -m serving.build_s009 --source /path/to/pinned/sglang
```

After applying the patch in the pinned H200 image, run:

```text
python serving/bench_fa3.py --stock-root /path/to/unpatched/sglang --family fa3 --seed 1 --output report.json
```

The benchmark depends on the existing `bench_moe.py` and `paired_timing.py`.
It imports the stock fused op from the separate unpatched root and uses the
real pool setters and installed FA3 kernel. Required gates include all
65,536 BF16-to-FP8 encodings, all BF16 raw-V encodings through scatter,
exact Q/K/full-cache bytes, normalization configuration boundaries,
changing graph inputs and locations, full/SWA physical maps, padding,
device bounds assertions in isolated child processes, unchanged default
policies, and real FA3 outputs. Restore tests use the stock LayerDoneCounter
and asynchronous pinned-host prefix copies in both idle and active cases;
each side receives an independently delayed copy so a stock wait cannot
mask a missing candidate wait.

Only after those gates pass does it measure both the QK/cast/cache stage and
the enclosing real FA3 stage with 30 alternating stock/candidate pairs, each
member at least 20 ms. All 24 cases have stable geometry-and-scope names.
The report and separate stock/candidate profiler traces are required. Run
two fresh processes with different seeds before promoting. Reject on any
byte/output mismatch, unexpected fallback, missing launch-count evidence,
or regression at the target workload geometry. Isolated timings do not
prove full-server throughput, TTFT, eight-rank behavior, or HiCache overlap
performance; those remain separate gates.

Reference conversion implementation:
[Torch v2.14.1 CUDA Copy.cu](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/cuda/Copy.cu#L71-L89).
CUDA 13 on Hopper uses `__nv_cvt_bfloat16raw_to_fp8` with SATFINITE; it bypasses
the generic CPU header's signed-NaN implementation. The one permitted repair
changes only NaN sign canonicalization. All finite/Inf conversion, arithmetic,
launch configurations, and admission guards remain unchanged. The revised
cast gate persists every mismatching BF16/expected-FP8/actual-FP8 hex row
before asserting, and records positive and negative NaN samples even on success.
