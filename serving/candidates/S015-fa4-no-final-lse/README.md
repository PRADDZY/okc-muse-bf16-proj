# S015: omit unrequested final FA4 LSE

**Round status (2026-11-15):** REJECTED. Correctness passes on the configured draft path, but batches1/32 regress in both processes. Excluded from S017.

Evidence: `../../results/foundations-20261115.md`.

Untested GPU candidate, composed on the exact scored S007 artifact independently
of S012. No gain or serving result is established.

The FA4 KV-cache wrapper currently forces final LSE production even when its
caller requests only attention output. This candidate honors the false request
for inference-only BF16 hd128 paged attention without extra callbacks, scales,
MLA or sinks. Requested LSE, gradients and unsupported features retain the
existing behavior. Split-KV partial LSE and combination remain unchanged; only
the unused final allocation/store is eligible for removal. CUDA graph replay
already amortizes allocation, so no removed attention launch is claimed.

Build with `python -m serving.build_s015`. Validate in the pinned H200 image with:

```text
python serving/bench_fa4.py --stock-root /tmp/okc/reference --family fa4_lse --seed 1501 --output report.json
```

The reference is reconstructed S007. The shared harness runs the actual backend,
cache writer and FA4, validates exact output/cache bytes and explicit LSE,
observes final-LSE absence in the real CuTe return, and preserves request, gradient,
dtype, width, sink and callback fallbacks. Default and forced split-KV, ragged
queries, page1/128, windowed attention, long context and graph replay mutation
are included. Enclosing QKV projection/norm/RoPE/cache/FA4/output-projection
timings are the promotion scope; helper timings are marked ineligible.

Require two fresh processes, 30 AB/BA paired blocks of at least20ms, exact gates,
real final-LSE omission evidence and no enclosing regression. Stop on any
numerical mismatch or missing required partial/final LSE. Synthetic one-rank
tests do not establish TP8 model correctness, speculative acceptance, HiCache,
TTFT, server throughput or an official score.
