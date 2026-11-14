# Serving resource-audit implementation round — 2026-11-14

The bounded local round is complete. S008 is the sole new local survivor. S007's
previously approved 16-user official check remains intact. The user subsequently
approved scoring the unchanged S007 patch: job `dbdc45f15a7f4581` was accepted
at 17:15:33 UTC (22:45 IST) and remains queued as of 17:18:50 UTC.
Official validation is not complete and no serving leaderboard score has been
established. Both accepted jobs have read-only observers.

| Candidate | Whole enclosing-stage evidence | Decision |
|---|---|---|
| S008 selector output writes | Two processes: batch1 +0.217/+0.198%; batch16 +0.608/+0.618%. Exact output/RNG checks pass. Three DtoD copies removed. | Local survivor; users1 artifact staged, not submitted. |
| S009 target FA3 cache writes | Repaired cast matches all65,536 encodings, but subsequent pre-attention exact comparison fails. No timings. | Rejected after one correctness repair. |
| S010 broad draft cache writes | Prefix append +3.05–3.64%, but large ordinary materialization regresses. Exactness passes. | Rejected; retained as evidence for a narrower variant. |
| S010b prefix-only admission | Prefix append +3.32–3.64%, but ordinary1 materialization -1.451/-1.226%; ordinary1024 also regresses. Exactness passes. | Rejected; draft family closed for this round. |

Every completed timing run has two fresh processes,30 alternating pairs per case,
and every accepted stock/candidate block is at least20ms. These synthetic single-
H200 measurements do not establish TP8, full-model token agreement, TTFT, or score.
All seven run-owned allocations were deleted and each result records remaining=0.
The local round consumed no additional OKC quota. The separately approved S007
scored submission subsequently used today's one scored attempt; two checks remain.
Official and leaderboard deltas are unmeasured.

The failed S008 first attempt was an empty-view assertion in the benchmark; its
source stayed unchanged. S010's first attempt stopped on an incorrect helper import,
fixed without numerical changes. S010b's GPU tests completed before a transient
Windows report-read lock interrupted controller cleanup. The interruption snapshot
is preserved; explicit run-label cleanup recovered the allocation. The controller
now retries transient reads and reconciles cleanup after unexpected observation
errors; three focused tests pass. No timing was rerun for that controller failure.

Implemented supporting work: single-writer official watcher with60s polls, identity
checks, backoff, nonzero-CLI JSON support and immutable terminal capture; separate
per-attempt official staging with explicit load and exact patch/flags hashes;
single-H200 family routing; matching two-process coverage and gain gates. Watcher
and preparation tests pass. Git history preserves every artifact, failure and repair.

The running observers preserve terminal metrics or failure reasons for check job
`c8d9794b97264d9f` and scored job `dbdc45f15a7f4581`. The scored run covers all
four official loads, with unchanged patch and flags. Its receipt records exactly
one submission; API mode `run` denotes scoring. The broader goal remains
user-paused. Further checks and scored runs need individual permission under the
accepted campaign. No automatic resubmission or cancellation is scheduled.

Evidence: `S008-run2.json`, `S008-run2-summary.json`, `S008-trace-review.json`,
`S009-run2/postmortem.md`, `S010-run2-summary.json`, `S010b-run1-summary.json`, and
`official/S007-check16-20261114/`, and `official/S007-scored-20261114/`.
Candidate `decision.json` files are the local
promotion record; `../CAMPAIGN.md` is the campaign record.
