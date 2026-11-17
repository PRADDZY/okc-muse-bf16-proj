# S030 route-count Marlin buckets

Status: CPU contracts passed; H200 correctness and performance are unmeasured.
No official check, score or leaderboard improvement is claimed.

This candidate descends from the immutable S018 patch
`7207378a7d17ad1e5e6344cb00f9b5082d0f8e903172b5b5da8a5407368dcf60`.
It replaces one globally selected Marlin row tile with two disjoint route tables.
An actual GPU histogram selects tile 16 for local expert counts 1–16 and tile 32
for larger counts. A stable packing kernel preserves original output slots.
Both FC1 calls finish before one original activation, followed by both FC2 calls
and the original post-expert normalization and weighted combine. No weights,
activation precision, reduction flags, route scores or required outputs change.

The path applies to expert-parallel CUDA BF16 batches with at least 32 tokens,
at most 8,192 routes and at most 64 local experts. All other geometries retain
S018. Counts stay on the GPU; graph replay supports changing counts and routing.
No third-party implementation was copied.

The benchmark includes the histogram, packing, extra GEMM calls, activation and
finalizer. The router benchmark also includes routing and pooling. It covers
mixed, concentrated, all-local and all-remote routing, affected batches 32–1,024,
unchanged controls 8, 31 and 4,096, and parent/parent controls. Two separate
processes use seeds 1301/1302, each with 30 alternating pairs and at least 20 ms
per measured member. There is no analytical speedup assumption.

Before timing, it requires exact agreement with an independent CPU route oracle,
live-route CUDA graph replay, exact repeatability, and exact fallback parity.
Selected FC1/FC2 outputs must satisfy an independent FP64 decoded-operand bound,
including both BF16 rounding boundaries. Every mutated whole-stage correctness
sample must be finite and have relative L2 error at most 0.01 against S018.
This fixed screen permits a survivor to proceed to full-model validation; it
does not certify official quality or supply a serving-score estimate. A hard
failure is retained rather than relaxed after seeing results.

CPU validation: 10 focused tests passed, covering tile boundaries, ragged and
adversarial routes, empty buckets, duplicate/missing ownership, source scope,
unchanged arithmetic options, parent identity and the fixed numerical screen.
All five Python implementation/harness files compile locally.

Open H200 risks are Triton compilation, zero-length bucket behavior in Marlin,
changed tile reduction order, and overhead from two additional GEMM launches.
Only measured complete-stage improvements can justify continuing this lane.
