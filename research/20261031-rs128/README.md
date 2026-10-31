# RS128 M128 candidate (rejected before measurement)

## Status

This candidate was statically prepared but **not run on Daytona or OKC**. Do
not spend GPU time on it without new evidence that materially changes the
known result. Its M=128 register-A c12 WGMMA split-K design falls in the same
family that the checked same-task H200 findings explicitly advise against
repeating. No architecture or bottleneck difference was established that
would justify an exception. This is a research rejection, not a measured
candidate regression.

## Provenance

- Upstream: `chenwainuo/okc`, commit `3d418e1625f6de2075b5684a27ddbc3d1442422d`.
- Upstream `muse_bf16_proj/submission.py` SHA-256: `bb50079be2ed74d65bb7109f1432fbc7a49bbe70913d247c254717cd0f27f712`.
- Parent incumbent `submission.py` SHA-256: `de35de7bc19593a043665f6fe96084f39d834927252286b3b5ce743e291a7965`.
- License: Apache-2.0; full upstream license text is in `licenses/chenwainuo-okc-Apache-2.0.txt`.
- Candidate: `submission.rs128.py`, derived from the current incumbent and containing the fixed `d2s5hzwP` RS128 route.
- Candidate SHA-256: `fe0cc12e6a0fceda9880055df799a6c21e5ced481b9bd6afa713d5ff6ff75587`.

The candidate uses the upstream lossless pack and its matching escape-table encoding as one unit. It does not reinterpret the incumbent's packed weights. Only `qkv_gate`, `pooler`, and `unpooler` at M=128 are routed to RS128, with K splits 7, 4, and 2 respectively. Other shapes fall through to the unchanged incumbent dispatch. The fixed route rejects escape-cursor overflow and validates exact one-hot weight columns, random/outlier numerical error, and reduction counter reset before becoming selectable.

Before enabling each route, it queries the compiled kernel's active CTA residency and verifies the full `N/128 * KS` grid fits concurrently on the detected GPU. The kernel retains its bounded zero-counter polling and traps if the expected co-residency is not met.

## Rejection rationale

The route replaces the incumbent M128 implementation with packed-W staging,
register-A WGMMA, and BF16 TMA split-K reduction into a zeroed output. The
previous positive hypothesis was less weight traffic and no FP32 partial
write/readback. However, [the restart findings](../20261031-restart/RESTART_FINDINGS.md) record same-task
H200 results that disfavor this exact design family: Lee101 reports M=128
RS-WGMMA paths 1.6–1.7x slower than cuBLAS and advises against repeating
in-register c12 M>=128 or split-K RS-WGMMA. The code review found no material
distinction that would justify another measurement. Sources checked
2026-10-31: https://github.com/lee101/openkernels/blob/main/docs/bf16_gap_analysis.md
and https://github.com/alygg77/okc-muse-spark-kernels/blob/main/docs/NEGATIVE_RESULTS.md.

The candidate remains archived to preserve provenance and the rejected
hypothesis. The incumbent `submission.py` was never modified. Candidate hash
`fe0cc12e6a0fceda9880055df799a6c21e5ced481b9bd6afa713d5ff6ff75587` identifies
the unmeasured source only; it has no performance result.

Daytona measurements are off-board development data. Do not use an OKC check without first notifying the user and waiting for their response.
