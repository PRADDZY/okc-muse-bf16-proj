S025's existing 2048-token compact draft-window option is rejected for **complete-stage regression**. Both fresh H200 processes pass the declared component correctness checks, but every candidate shape is slower, with every paired confidence interval below zero. Close this configuration without another tuning/retry loop. Protected S007 remains unchanged at its official 1.0477x; no new official job or score is established.

Evidence: [completed controller](../results/S025-run2.json), [seed 1301](../results/S025-run2/session-1.json), [seed 1302](../results/S025-run2/session-2.json), and [generic summary](../results/S025-run2-summary.json). Both processes finish 16 correctness snapshots and 10 timing rows, comprising five parent A/A controls and five candidate comparisons. Cleanup reports zero remaining sandboxes, completed at 2026-11-16 17:45:26 UTC; official quota consumed is zero. All rows remain `promotion_eligible=false`. The generic summarizer emits `REVIEW_MIXED_COMPONENT_RESULTS` because this diagnostic explicitly disables promotion eligibility; the source-aware decision here is `REJECT_COMPLETE_STAGE_REGRESSION`.

The measured unit is one enclosing local draft-attention stage for `batch * 8` query tokens across five independent synthetic native-window layers. It includes worker CPU length bounds and sums, compact mapping rebuild when enabled, actual production out-of-graph replay metadata, then the captured QKV-input copies, QK normalization/RoPE, BF16 KV writes and five FA4 calls. Timing uses synchronized `perf_counter` wall time around preparation and graph replay; CUDA-event intervals are supplementary. These are microseconds per enclosing stage, not per generated token or individual attention kernel. Draft projections/MLPs, selector, TP8 collectives, full runner input assembly and request scheduling are absent.

Both arms use the exact S007 source patch. Their resolved worker configuration differs only in draft window: parent `None`/compact-cache false; candidate `2048`/true. Both retain static graph context/page-table capacity 131072, absolute RoPE positions, native bidirectional attention bounds `(2047, 2047)`, and the same global KV allocation. Only the draft's logical mapping is compacted. The actual metadata path is `init_forward_metadata_out_graph` with persistent buffers; it runs outside the model graph on each replay. All these identities are recorded in the raw reports.

Paired speed changes are the median of `parent_us / candidate_us - 1` across pairs; they are not ratios of the separately reported latency medians. Negative means slower. Mixed rows cycle through prefixes `context // (1 + row % 4)` and use shared-prefix mappings; the two batch-1 rows are uniform. Commit snapshots mutate by offsets 0, 1, 8 and 3.

| Batch / base context | Seed 1301 parent -> candidate us | Paired change [95% interval] | Seed 1302 parent -> candidate us | Paired change [95% interval] |
|---|---:|---:|---:|---:|
| 1 / 2048 | 98.45 -> 110.57 | -11.149% [-11.232, -10.783] | 97.75 -> 110.52 | -11.702% [-11.750, -11.504] |
| 4 / 8192 mixed | 108.60 -> 121.28 | -10.509% [-10.535, -10.411] | 109.60 -> 122.64 | -10.681% [-10.731, -10.640] |
| 16 / 8192 mixed | 151.86 -> 168.32 | -9.810% [-9.893, -9.721] | 151.91 -> 168.23 | -9.664% [-9.734, -9.623] |
| 32 / 16384 mixed | 203.94 -> 219.38 | -7.042% [-7.145, -6.916] | 203.24 -> 219.56 | -7.417% [-7.453, -7.379] |
| 1 / 65536 | 97.17 -> 109.31 | -11.057% [-11.123, -10.806] | 98.32 -> 109.86 | -10.830% [-10.907, -10.659] |

The differences between reported latency medians range from +11.54 to +16.46 us. This is the observed net cost of the complete candidate stage. There is no component profile decomposing those differences, so the result does not attribute a particular number of microseconds to host planning, mapping rebuild, metadata or FA4 alone. It establishes that compacting the logical context does not improve the measured enclosing stage under this protocol, including at the long 65536-token prefix.

Each timing row contains 30 alternating paired blocks. Across both processes, all 1,200 arm blocks meet the 20 ms wall-time minimum; the per-process minima are 21.854077 and 21.903435 ms. The minimum supplementary CUDA intervals are 21.810047 and 21.879328 ms. Identical-parent A/A median paired changes range from -1.216% to +0.986% in seed 1301 and -0.444% to +0.246% in seed 1302; several intervals exclude zero. This exposes residual systematic timing effects not captured by the narrow paired bootstrap intervals. Their observed magnitudes are smaller than all reproduced candidate regressions; no A/A correction was subtracted.

Correctness scope:

- Each process passes 16 pre-timing snapshots covering prefix 0, boundaries 2047/2048/2049, mixed 128/2049/8192/16384, long 65536, shared prefixes and changing commit states. Reports record 1,440 exact attended-ID checks per process. Physical key ordering, absolute positions, unchanged prepared QKV, BF16 cache writes, unrelated KV entries and persistent metadata pointers are checked exactly. Captured replay validation also changes inputs through all four commit offsets.
- Both arms pass the unchanged pinned FA4 reference policy: maximum error <= twice the low-precision reference maximum error plus 1e-5; mean error <= 1.5 times the low-precision reference mean error; outputs finite. Of 80 layer comparisons in each process's 16 snapshots, 25 are bitwise equal across arms and 55 differ. Maximum parent/candidate absolute difference is 0.0009765625 in both processes; maximum mean difference is 2.23765e-5 / 2.31980e-5. These differences were evaluated under the predeclared reference budget, not a relaxed post-result gate.
- Maximum per-layer relative L2 against the upcast reference is 0.00239717 / 0.00241845; maximum absolute reference error is 0.0078125 in both processes. These are synthetic attention-output diagnostics. Selected-proposal equivalence, released-checkpoint behavior and full-model correctness remain explicitly **UNTESTED**. The result is not a claim of model-equivalent output or an official correctness pass.

The earlier [S025-run1](../results/S025-run1.json) failed during setup, before benchmark execution, because its 14 reference hashes were computed from Windows CRLF checkout bytes instead of pinned LF Git-object bytes. Its [setup failure](../results/S025-run1/setup.log) is preserved, and its cleanup reports zero remaining sandboxes. The repair changed reference provenance and CPU attestation tests only: all 14 references are now checked against exact blobs at `297e54fd105e974cdf401e5b4d20253a22c16f90`, including an isolated S007 reconstruction. The source patch, harness, flags, output tolerances and timing policy used for run2 were unchanged. Run1 supplies no numerical or performance measurement.

Artifact identities:

- S007/S025 source patch: `8c365412a0dc25821509619924f4a1f97e2288acb21de53e0b8708b9ddeb82b2`.
- Frozen benchmark: `0c7760c0f82636ff4e90e0fb6aae75c3dc9bdd0b34a7e75885a81fdd3e92d2e7`.
- Candidate flags: `5837db04f2e444e667e5fe24d0343e2bb7ec706854e7ed9c253fdf8143197aba`.
- Seed 1301 raw report: `b172a911b8aefa1e775bfcf183e38d6e6b3fe21ab6a26eb4359ff84118cad798`.
- Seed 1302 raw report: `d770c5b7707025e515726f6e6c8ab5fd146fb19a2ec30f34539178b8b55ca6ba`.

Do not promote or reopen this losing window configuration on the strength of a smaller logical key extent or isolated attention timing. The completed enclosing measurements are the decision evidence; no service-speedup or leaderboard delta is inferred.
