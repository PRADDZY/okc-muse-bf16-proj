# Serving campaign - 2026-11-13

Accepted objective: maximize the verified full-track serving score, targeting top five
and then first. The board is hidden. No serving score exists yet; BF16 results are not
the serving baseline. Existing Daytona credits only; at most two on-demand H200s.
Ask Pratik before every official check and every scored submission.

## Protected state

- Parent: serving preflight commit `4c87038`, official SGLang base `297e54fd105e974cdf401e5b4d20253a22c16f90`.
- Official serving best: none. Component results cannot promote an official best.
- Source patch plus flags are the submission interface. No precision changes or omitted work.
- Full-model cache and external GPU rentals remain deferred. Sessions have a four-hour cap.

## Implementation and evidence checklist

- [x] Pin source, image, rules, credentials and H200 runtime readiness.
- [ ] Build paired whole-stage comparison, route proof and exact correctness checks.
- [ ] S001: fuse expert-ID mapping; preserve sentinels, dtypes, strides and CPU fallback.
- [ ] Local-count alignment ablation, separately from sorted-prefix scheduling.
- [ ] Certified sorted-prefix EP specialization, producer metadata and both C++ guards.
- [ ] Pre-expert norm overlap with the existing router stream, without duplicate norm.
- [ ] Paired DFlash candidate gather, verified on two H200s.
- [ ] Official candidate checks, each after individual user approval.
- [ ] Scored candidate, combined-winner validation and protected best.
- [ ] Final-day freeze and queued submission with deadline buffer.

## Measurement contract

Use the pinned stock implementations and the complete changed local stage. Mapping and
Marlin tests use valid synthetic NVFP4 weights and one EP rank with 32 local experts;
these are component evidence, not a full-model score. Use 30 alternating paired timing
blocks of at least 20 ms, two fresh processes, graph replay with changed inputs,
strided/ragged cases and local/remote routing. Record profiler path evidence separately.
Stop a family after three valid comparable misses; bugs and platform failures are recorded
separately. No unchanged retry after a platform failure without evidence of recovery.

After S001-diagnostic, floating stage outputs are screened with a documented local BF16
envelope (rtol=1/64, atol=1e-4), with exactness/error statistics retained and stock A/A
comparisons. This is not the official token-agreement gate. Mapping and route topology
remain exact checks. Synthetic top-k routes must be unique. No candidate changes arithmetic
precision. Official correctness remains pending even when component screening passes.

## Experiments

- S001-run1: correctness failure at M=32 concentrated routing; no whole-stage timing.
  Mapping passed 50 exact checks; profiler six launches -> one; helper roughly 10.4 ->
  3.5 us. This is NOT a serving gain. Stock repeatability has not yet been diagnosed.
  GPU deleted, remaining=0. Official quota=0, leaderboard delta=unmeasured.
- S002-run1: Daytona HTTP 400 before allocation while S001 held an H200. No measurement,
  no candidate conclusion. Resource admission diagnosis required before retry.
  Remaining run-labelled sandboxes=0; official quota=0; leaderboard delta=unmeasured.
- S002-run2: same HTTP 400 before allocation after shortening the sandbox name.
  That disproves the name-length hypothesis. Stop concurrent allocations; retry only
  after the first sandbox is deleted, with sanitized API rejection detail recorded.
  No GPU allocated and no timing; official quota=0; leaderboard delta=unmeasured.
- S001-diagnostic: stock itself is not bit-repeatable on the concentrated synthetic case.
  Candidate/stock max error=0.001953125, mean=2.154e-7; stock/stock max=0.00390625,
  means=1.836e-7 and 2.709e-7. Mapped IDs are exactly equal. Generator included duplicate
  expert IDs, unlike actual top-k routing; fix this before performance conclusions.
  No whole-stage timing, no official result; cleanup remaining=0. Preserve the evidence,
  require exact mapping/route-table checks and separately characterize stock variability.
