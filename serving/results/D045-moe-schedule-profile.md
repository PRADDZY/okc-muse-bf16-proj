# S037 routed expert timing and dependency waits

The diagnostic used the byte-identical S037 patch that scored **1.4286×** and
one NVIDIA H200. It used two distinct layers on each of eight sequential
logical expert ranks. The rank fixtures shared replicated router and pooler
weights per layer, inputs and routing decisions. Expert weights were distinct
across both ranks and layers. Every timing replay followed a 128 MiB device
buffer pass. Reports preserve all eight rank timings and take the maximum
inside each trial before computing the median.

| Rows | Path | Slowest-rank median per layer, two processes |
| --- | --- | ---: |
| 8 | Router, pooler and experts | 152.4–153.6 µs |
| 32 | Router, pooler and experts | 213.1–213.7 µs |
| 128 | Router, pooler and experts | 283.5–283.8 µs |
| 256 | Router, pooler and experts | 316.5–316.8 µs |
| 256 | Experts with forced skew | 356.0 µs |
| 4,096 | Router, pooler and experts | 1,286.4–1,286.5 µs |
| 16,384 | Router, pooler and experts | 4,617.2–4,626.6 µs |
| 16,384 | Experts with forced skew | 12,810.1–12,811.6 µs |

The separate instrumented CUDA module preserved the original tensor output
bit-for-bit on the inputs it profiled. It saw **0 blocked second-multiply tiles
out of 41,488** across two processes. These samples cover staged verify and
prefill shapes. They do not measure distributed communication or a serving
score. The instrumented producer counters are separate from the cold
unmodified timing. The per-kernel snapshots are a single replay on the
median-slowest rank and may not correspond to the slowest rank in that replay,
particularly under intentionally changing skew.

The first attempt stopped before measuring the first shape because the shared
fixture dropped the router callable. The retry restored the fixture entry
point and both H200 processes passed. No official quota was used.

[First attempt](D045-run1.json) · [Passing retry](D045-run2.json) ·
[Seed 1301](D045-run2/session-1.json) · [Seed 1302](D045-run2/session-2.json)
