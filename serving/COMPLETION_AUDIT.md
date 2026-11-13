# Serving plan completion audit

Observed 2026-11-13 19:42 UTC (2026-11-14 IST). The full plan is **not complete**.
This audit preserves the accepted scope; a component speedup does not establish a
serving score, token agreement, memory compliance, TTFT compliance or leaderboard rank.

| Requirement | Evidence inspected | State |
|---|---|---|
| Exact source/image and live scoring contract | `snapshots/contract.json`, `results/contract-refresh-20261113-1913.json`, per-run `setup.log` and manifests | Verified pinned base/image; critical live contract unchanged |
| Benchmark dimensions correspond to the target | `results/model-dimension-audit-20261113.json`, pinned checkpoint config SHA | Verified 8192 model width, 4096 expert width/intermediate, 256 experts, top-8, norm epsilons; weights remain synthetic |
| Readable source within permitted paths | Candidate artifact application/hash/Python compilation test; `prepare_official` structural validation | Passed for exact S007 source hash; 9439-byte patch, no flag overrides |
| S001 mapping fusion with exact output/fallback behavior | `results/S001-run3/session-*.json`, S007-run1 mapping checks, fused-kernel traces | 50 exact mapping cases/process; implementation/path verified; isolated timing held after duration audit |
| S002 local-count alignment isolated from prefix work | `results/S002-run3`, candidate source and decision | Implemented and rejected after regressions; no official quota spent. Timing duration caveat retained |
| S003 prefix producer, EP guards and stable arithmetic | `results/S003-run1`, `results/S003b-run1`, exact candidate source and Marlin signatures | Original failed; repair passed 144 producer and 16 arithmetic cases/process; isolated timing held after duration audit |
| S004 same BF16 norm, no duplication/input mutation, real overlap | `results/S004-run2/session-*.json`, `trace-analysis.json` | 11 exact stage cases/process; overlap proved; isolated timing held after duration audit |
| S005 paired DFlash gather with exact-ID guard/fallback | S005b patch and source application checks; `results/S005-run1.json` | Implemented; GPU correctness/performance UNTESTED. Creation API enforces one GPU; required two-GPU test blocked |
| Two fresh processes,30 AB/BA pairs per shape,20 ms minimum after input mutation | Raw paired timings, `results/timing-protocol-audit-20261113.json`, four `test_paired_timing` regression tests | Earlier runs fail the minimum-duration requirement. Harness and promotion gate repaired; S007-run2 passes all 1320 blocks, minimum 20.006559 ms. Three retained isolated candidates are being revalidated once each |
| Combine only observed mechanisms; test all changes against stock | S007 `parents.json`, unchanged source hash, `bench_norm.py` toggling stock helper/model/expert methods | S007-run2 exact checks, both path traces and corrected-duration timing passed |
| Report every run and compare with official score | `CAMPAIGN.md`, per-run JSON/logs, `report_experiment.py` | Local outcomes retained, including failures; official delta explicitly unmeasured |
| Official full-model checks at primary and opposite loads | Live `okc serve jobs --json` returned `[]`; account still3 checks/1 scored available | Not started. ONE users16 S007 permission request pending; corrected timing must also pass |
| Scored submission and protected official best | Live jobs/account state | Not started; no serving score or protected official best |
| Final-day freeze and buffered final submission | Campaign procedure; live deadline 2026-11-20 08:00UTC | Future requirement, not completed or scheduled. Freeze target 02:00 UTC; submission needs individual permission |
| Reports, milestones and cleanup | Git milestone commits, Obsidian session/project/daily/board, completed run cleanup fields | Reports saved and pushed; completed runs remaining=0. S007-run2 cleanup remaining=0; S001-run4 owns one live H200 under bounded supervisor/TTL |

The current official candidate hash is
`8c365412a0dc25821509619924f4a1f97e2288acb21de53e0b8708b9ddeb82b2`.
The timing repair changes only the local harness, not this patch. It does not
authorize an official check or change the user-approved resource limits.

Next decisions: finish one corrected-duration validation each for S001, S003b and
S004; keep the rejected variants closed. S007 is independently validated as a
combination, with all 1320 measured blocks meeting 20 ms and all 22 paired confidence
intervals positive. Its official check still requires the pending individual approval.
Keep DFlash and official gates incomplete; do not infer plan completion from these
local results.
