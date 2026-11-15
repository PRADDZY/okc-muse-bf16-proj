# S012: preserve the DFlash FA4 Q stride

**Round status (2026-11-15):** LOCAL SURVIVOR. Production noncausal SWA2048/page1 checks pass in two fresh H200 processes; included in S017. Official gain is unmeasured.

Evidence: `../../results/foundations-20261115.md`.

Candidate composed on the exact scored S007 artifact. No official serving
result beyond S007 is established. The builder never edits the nested checkout.

The ordinary DFlash draft TARGET_VERIFY FA4 path can pass an aligned BF16 hd128
Q view from packed QKV directly to FA4. The existing QK norm/RoPE, cache writer,
attention implementation and projection arithmetic are unchanged. The helper
keeps the original contiguous fallback for other types, widths, alignment,
strides or gradient inputs. The caller excludes target runners, non-DFlash,
local-attention decomposition, cascade and cross-attention. CP, skipped-cache
and MLA branches are unchanged. The hd256 workaround remains unchanged.

Expected removed work is one Q materialization per draft layer, five per complete
draft block. Q-copy removal is confirmed by the saved component traces. No TP8-wide
gain can be inferred from the component benchmark.

Build with `python -m serving.build_s012`. Validate in the pinned H200 image with:

```text
python serving/bench_fa4.py --stock-root /tmp/okc/reference --family fa4_q --seed 1201 --output report.json
```

The reference must be reconstructed S007. The harness checks source identity,
executes the actual parent/candidate backend method and real MHA cache writer,
table QK norm/RoPE and FA4, and uses TP8-local draft geometry (eight Q heads,
one KV head, hd128, hidden8192) with synthetic BF16 projection weights. It checks
exact bytes for attention, explicit LSE, complete caches and enclosing projection
output, untouched cache rows, alignment/stride fallback, both compilation orders,
ragged and padded rows, page1/128, windowed/full attention, default/split-KV,
long positions and changing CUDA graph inputs. It records real CuTe LSE requests.

The enclosing timings include QKV projection, QK norm/RoPE, cache store, FA4 and
output projection. Helper attention timings are not promotion eligible. Every
case uses 30 alternating paired blocks of at least20ms and fresh inputs, with a
separate synchronized profiler trace. Require two fresh processes, exact gates,
attributed Q-copy removal and no enclosing regression before retaining locally.
Stop on numerical/layout failures or missing attribution. Full TP8 collectives,
checkpoint tokens, five-layer model integration, speculative acceptance, HiCache
restore, TTFT, throughput and official scoring remain unvalidated.
