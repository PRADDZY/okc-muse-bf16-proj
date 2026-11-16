# Serving optimization implementation — 2026-11-15

The protected official score is **S007: 1.0477x**, job `dbdc45f15a7f4581`.
This round has produced source candidates and CPU checks, with **no new GPU
measurement and no leaderboard delta**. No official request or submission was made.
The objective of reaching the top five remains open.

## Implemented mechanisms and qualification

| Candidate | Mechanism | Current boundary |
|---|---|---|
| S018 | Use global expert count when selecting Marlin's EP token tile for globally replicated routes | Source plus independent CPU route tests; exact BF16 GPU output and complete-stage timing pending |
| S019 | Decode the actual Marlin BF16 operands into bounded transient scratch, then run existing Hopper grouped GEMM | FC1 screen only; model dispatcher unchanged; GPU compiler, underflow and numerical gates pending |
| S020 | Shard target pooler/unpooler output channels while retaining full K, then gather | Default off; CPU dispatch tests pass; one-GPU arithmetic and multi-rank collective validation pending |
| S021 | Shared-budget packed draft trees with request-local copy proposals and exact target acceptance | Experimental, default off; worker integration under review; CPU contracts only, no full-model qualification |

Each candidate descends independently from the exact S007 source. No unmeasured
combination has replaced the protected best. All patches remain readable source.

## Resource decision and attempted run

`S019-run1.json` preserves the allocation failure. Daytona rejected the explicit
H200 request with `Total GPU limit exceeded. Maximum allowed: 1.` The usage API had
reported a limit of two, while another workload occupied one GPU. No sandbox was
created for this attempt, no kernel ran, and no performance comparison exists.

The user explicitly instructed us to keep the unrelated L40S workload running and
continue code/CPU checks. Its GPU and controller were left alone. Preflight now
uses the observed creation limit together with current usage to reject an impossible
allocation before retrying creation. A future accepted allocation must explicitly
request H200 and verify every returned device before setup.

## Correctness and reporting boundaries

- The Marlin CPU oracle reconstructs packed weights and processed scale bit fields
  independently, including native BF16 multiplication and global-scale ordering.
  Normal BF16 decoded operands do not establish matching tensor-core underflow
  behavior; dense and sparse underflow probes must run on H200 first.
- FC1 includes routing, decoding, schedules, grouped GEMM and scaling. Small
  probes use a predeclared independent numerical envelope; large live outputs
  currently receive finite-output checks only. Such timings cannot promote a
  serving submission. FC2/SiLU integration remains conditional on a complete FC1 win.
- Single-GPU projection measurements exclude communication and may benefit from
  a smaller weight shard fitting in cache. They cannot establish full-stage gains.
- Tree proposal/attention/KV CPU contracts do not prove CUDA graph capture,
  FA3 numerical behavior, scheduler lifecycle or full-model token identity.
- Reports retain unpaired construction costs as diagnostics, with no invented
  speedup. Component-only flags prevent automatic official-stage promotion.

## Next executable gates

1. Finish source review, artifact application/hash checks and CPU validation.
2. When a Daytona H200 slot is available, use fresh run IDs and the existing
   two-process runner; preserve every numerical or infrastructure failure.
3. Run the small S019 decoder/underflow gates before timing full FC1. Stop that
   path if complete FC1 loses; do not integrate FC2 based on GEMM-only timing.
4. Screen S018 exact complete MoE and S020 projection arithmetic independently.
5. Validate S021 tree construction, FA3 full/SWA visibility and cache behavior
   before any acceptance or throughput claim. Full-model validation remains a
   separate requirement; a single H200 cannot emulate the eight-rank service.

No additional OKC check or scored submission is authorized by this checkpoint.
