# Serving validation round, 2026-11-16

Protected official best: **S007, 1.0477x**, scored job `dbdc45f15a7f4581`.
These are component comparisons against that exact source artifact, not new
serving scores or estimates of leaderboard position. No new official run is
authorized or consumed in this round. Existing S018 check `827ee8fe22654896`
was still queued at 17:22 UTC.

| Lane | Result | Decision |
|---|---|---|
| S023 BF16 finalize | Both processes pass 72 cases. All 40 changed-path intervals per process are positive; mixed routing improves 6.8-22.3%. | Concrete local candidate for service correctness validation. Only two layers and M<32 are changed; small numerical differences remain. |
| S024 FA3 scheduler reuse | Both processes pass 18 correctness geometries and eight timing cases. All six candidate intervals are positive, 5.76-12.10% over the complete 62-attention sequence. Exact output/LSE gates pass. | Gate for production integration met; S027 is in progress. S024 itself has unchanged S007 production source. |
| S025 compact draft window | Both processes pass correctness; all ten complete-cost comparisons regress 7.0-11.7%, with negative upper confidence bounds. | Exclude the flag; no attention-only speed claim. |
| S026 EP tile diagnostic | Two processes reproduce M256 router/pooler/local gains of 85.40% and 83.98%, but M128 concentrated routing regresses 60.16% and 59.95%. | Routing-dependent opportunity, not promotion-ready. Original S018 exact-output failure preserved; sampled numerical diagnostics do not prove model token agreement. |

Evidence and limitations:

- [BF16 review](../reports/S023-bf16-review.md), [controller](S023-run1.json), [summary](S023-run1-summary.json).
- [FA3 review](../reports/S024-scheduler-review.md), [controller](S024-run1.json), [summary](S024-run1-summary.json), [integration design](../reports/S024-integration-design.md).
- [Draft-window retry](S025-run2.json). The [first attempt](S025-run1.json) stopped before benchmarking because reference hashes used Windows CRLF bytes. Corrected hashes attest pinned Git blobs; benchmark, flags, patch and numerical/timing policies were unchanged. The failed manifest is retained.
- [EP review](../reports/S026-diagnostic-review.md), [resumed controller](S026-run2.json), [summary](S026-run2-summary.json). A transport failure interrupted the first controller after seed 1301 finished; its exact evidence was retained and only missing seed 1302 was run.

Timing uses 30 alternating paired blocks, each arm at least 20 ms, and two fresh
processes. S025 uses enclosing synchronized wall timing so CPU and device
preparation are included. Raw records are immutable. Generic classifications
are retained, including S023's mixed result from small unchanged-path effects;
its source-aware review explains the distinction.

All runs explicitly request and verify H200. Completed runs confirm zero
remaining run-owned sandboxes. The latest full CPU suite passed 189 tests;
the subsequent pinned-byte attestation repair passed all 14 targeted tests.
Milestones and raw results are pushed to `serving/marlin-campaign`.

Remaining authorized work: implement and GPU-validate
S027's actual backend lifecycle, update this report and Obsidian, and prepare
the strongest reviewable candidate. Full-model correctness and an official
score require a separately authorized official run. Component gains must not
be multiplied into the 1.0477x score.
