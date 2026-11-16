# Serving validation round, 2026-11-16

Protected official best: **S007, 1.0477x**, scored job `dbdc45f15a7f4581`.
These are component comparisons against that exact source artifact, not new
serving scores or estimates of leaderboard position. No new official run is
authorized or consumed in this round. Existing S018 check `827ee8fe22654896`
was last observed queued at 17:49 UTC. The user took over job monitoring; no further polling or watcher is running from this work.

| Lane | Result | Decision |
|---|---|---|
| S023 BF16 finalize | Both processes pass 72 cases. All 40 changed-path intervals per process are positive; mixed routing improves 6.8-22.3%. | Concrete local candidate for service correctness validation. Only two layers and M<32 are changed; small numerical differences remain. |
| S024 FA3 scheduler reuse | Both processes pass 18 correctness geometries and eight timing cases. All six candidate intervals are positive, 5.76-12.10% over the complete 62-attention sequence. Exact output/LSE gates pass. | Gate met and S027 integration passed. S024 itself has unchanged S007 production source. |
| S027 production FA3 integration | Two fresh processes pass 44 lifecycle cases total and all 12 candidate intervals, 5.35-11.83% faster including real request metadata preparation. Exact outputs/LSE and recapture checks pass. | Current recommendation for one separately authorized service check. |
| S025 compact draft window | Both processes pass correctness; all ten complete-cost comparisons regress 7.0-11.7%, with negative upper confidence bounds. | Exclude the flag; no attention-only speed claim. |
| S026 EP tile diagnostic | Two processes reproduce M256 router/pooler/local gains of 85.40% and 83.98%, but M128 concentrated routing regresses 60.16% and 59.95%. | Routing-dependent opportunity, not promotion-ready. Original S018 exact-output failure preserved; sampled numerical diagnostics do not prove model token agreement. |

Evidence and limitations:

- [BF16 review](../reports/S023-bf16-review.md), [controller](S023-run1.json), [summary](S023-run1-summary.json).
- [FA3 review](../reports/S024-scheduler-review.md), [controller](S024-run1.json), [summary](S024-run1-summary.json), [integration design](../reports/S024-integration-design.md).
- [S027 integration review](../reports/S027-integration-review.md), [controller](S027-run1.json), [summary](S027-run1-summary.json).
- [Draft-window review](../reports/S025-window-review.md) and [retry](S025-run2.json). The [first attempt](S025-run1.json) stopped before benchmarking because reference hashes used Windows CRLF bytes. Corrected hashes attest pinned Git blobs; benchmark, flags, patch and numerical/timing policies were unchanged. The failed manifest is retained.
- [EP review](../reports/S026-diagnostic-review.md), [resumed controller](S026-run2.json), [summary](S026-run2-summary.json). A transport failure interrupted the first controller after seed 1301 finished; its exact evidence was retained and only missing seed 1302 was run.

Timing uses 30 alternating paired blocks, each arm at least 20 ms, and two fresh
processes. S025 uses enclosing synchronized wall timing so CPU and device
preparation are included. Raw records are immutable. Generic classifications
are retained, including S023's mixed result from small unchanged-path effects;
its source-aware review explains the distinction.

All runs explicitly request and verify H200. Completed runs confirm zero
remaining run-owned sandboxes. The final full CPU suite passed 208 tests, including pinned-byte attestation and integration contracts.
Milestones and raw results are pushed to `serving/marlin-campaign`.

The planned four-lane validation and conditional FA3 production integration are complete.
S027 is the exact-artifact GPU-qualified recommendation. S028 combines S023 and
S027 in separate files, with byte-identical constituent source, unchanged S007
files, and isolated Git apply/hash/compile validation. Its combined artifact
has not been GPU qualified and is not the current official-check recommendation.
See [S028 source validation](../candidates/S028-bf16-fa3-reuse/source-validation.json).

The S027 staging attempt timed out fetching the live public contract before
any remote artifact write or account/job query. The candidate is ready locally;
remote staging is not claimed. No additional status query or watcher will run
unless the user requests it. Full-model correctness and an official score
require a separately authorized official run. Component gains must not be
multiplied into the protected 1.0477x score.
