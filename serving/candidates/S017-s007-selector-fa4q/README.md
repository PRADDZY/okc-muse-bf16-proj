# S017: S007 plus direct selector outputs and strided draft queries

Patch SHA256: `f5e96c103724624aa7824e96ad3f62233a5005c2a6def7557cf4a6b7f800d7d9`.
Pinned SGLang base: `297e54fd105e974cdf401e5b4d20253a22c16f90`.
Comparison parent: scored S007, job `dbdc45f15a7f4581`, score **1.0477x**.
No launch overrides.

This full patch includes S007's source changes plus two measured additions:

- S008 writes selector results into the existing output buffers, removing three
  publication copies without changing sampling, RNG or selected tokens.
- S012 passes the aligned BF16 query view from packed QKV directly to FA4,
  removing one materialization per draft attention call. Unsupported layouts
  use the original copy. Projection, norm, RoPE and attention arithmetic remain
  exact in the tested cases.

The draft configuration is pinned to revision
`46c90f412549c472941a68382d91a99e5e6372a0`: TP8-local Q8/KV1/head128,
hidden8192, five noncausal layers with SWA2048, page1/NHD. The benchmark verifies
the configured backend window(2047,2047) and real CuTe arguments.

## Validation

Both required subsystems must pass on this exact installed full patch against
reconstructed S007. Each uses two fresh processes, 30 alternating paired blocks
of at least20ms, exact correctness gates and separate trace attribution.

- `S017-selector-run1`: PASS; complete TP1 sampler at batch16 improved
  +0.702% and +0.734%. No statistically clear enclosing regression.
- `S017-fa4-run1`: PASS; configured enclosing attention speedups at batch1/16/32
  were +10.743/+7.455/+4.866% and +10.804/+7.027/+4.538%. All production
  intervals are positive, with exact output/cache and trace gates passing.

These are synthetic single-rank component measurements. They do not measure
full-model TP8 behavior, HiCache interaction, acceptance, TTFT, throughput,
leaderboard score or rank. Five sequential fixture calls are not a full five-layer
transformer test. A separately approved official check is required.

Excluded: S013 (unvalidated timing), S014 (regression), S015 (production-stage
regressions), S016 (mixed results and incomplete replication).

Evidence and full experiment history: `../../results/foundations-20261115.md`.

## Prepared official check

Prepared on Instabox for one16-user check; remote patch/flags hashes and clean
pinned-base apply check pass. Receipt: `preparations/20261115-S017-users16.json`.
No OKC check or scored submission has been executed for S017. The preparation
uses the cached rules snapshot to honor the no-web-fetch instruction; live rules
and open state are explicitly unverified. CLI account status reports3 checks
and1 scored run remaining. Separate user approval is required before execution.
