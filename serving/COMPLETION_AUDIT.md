# Serving plan completion audit

This November 14 audit is historical. S007 subsequently passed at 1.0477x;
see `results/official/protected-best.json` and the
[November 15 implementation report](results/optimization-implementation-20261115.md)
for the current round. The overall top-five objective remains unfulfilled.

Observed 2026-11-14 13:46 UTC (19:16 IST). The full plan is **not complete**.
This audit preserves the accepted scope; a component speedup does not establish a
serving score, token agreement, memory compliance, TTFT compliance or leaderboard rank.

| Requirement | Evidence inspected | State |
|---|---|---|
| Exact source/image and live scoring contract | `snapshots/contract.json`, S007 `official-prepared.json` refreshed 03:03 UTC, per-run `setup.log` and manifests | Verified pinned base/image; critical live contract unchanged |
| Benchmark dimensions correspond to the target | `results/model-dimension-audit-20261113.json`, pinned checkpoint config SHA | Verified 8192 model width, 4096 expert width/intermediate, 256 experts, top-8, norm epsilons; weights remain synthetic |
| Readable source within permitted paths | Candidate artifact application/hash/Python compilation test; `prepare_official` structural validation | Passed for exact S007 source hash; 9439-byte patch, no flag overrides |
| S001 mapping fusion with exact output/fallback behavior | `results/S001-run4`, fused-kernel traces | Passed both corrected-duration processes; 50 exact mapping and 16 exact stage cases/process |
| S002 local-count alignment isolated from prefix work | `results/S002-run3`, candidate source and decision | Implemented and rejected after regressions; no official quota spent. Timing duration caveat retained |
| S003 prefix producer, EP guards and stable arithmetic | `results/S003-run1`, `results/S003b-run2`, exact source and Marlin signatures | Original failed; repair passed corrected-duration timing, 144 producer and 16 arithmetic cases/process |
| S004 same BF16 norm, no duplication/input mutation, real overlap | `results/S004-run3`, `trace-analysis.json` | Both corrected-duration processes passed; 11 exact stage cases/process; overlap proved in both traces |
| S005 paired DFlash gather with exact-ID guard/fallback | S005b patch and source application checks; `results/S005-run1.json` | Implemented; GPU correctness/performance UNTESTED. Creation API enforces one GPU; required two-GPU test blocked |
| Two fresh processes, 30 AB/BA pairs per shape, 20 ms minimum after input mutation | `results/retained-candidate-audit-20261114.json`, raw paired timings, duration audits, four timing regression tests | Passed for all three retained changes and S007: 5760 accepted blocks meet 20 ms. Earlier deficient runs remain preserved and superseded |
| Combine only observed mechanisms; test all changes against stock | S007 `parents.json`, unchanged source hash, `bench_norm.py` toggling stock helper/model/expert methods | S007-run2 exact checks, both path traces and corrected-duration timing passed |
| Report every run and compare with official score | `CAMPAIGN.md`, per-run JSON/logs, `report_experiment.py` | Local outcomes retained, including failures; official delta explicitly unmeasured |
| Official full-model checks at primary and opposite loads | `results/official/S007-check16-20261114/`: accepted job `c8d9794b97264d9f`, queued, result null; 2 checks/1 scored available | One approved 16-user check started; its result and the opposite-load gate remain pending |
| Scored submission and protected official best | Live jobs/account state | Not started; no serving score or protected official best |
| Final-day freeze and buffered final submission | Campaign procedure; live deadline 2026-11-20 08:00 UTC | Future requirement, not completed or scheduled. Freeze target 02:00 UTC; submission needs individual permission |
| Reports, milestones and cleanup | Git milestone commits, Obsidian session/project/daily/board, `results/closeout-20261114.json` | Reports saved; completed runs remaining=0 and live query finds zero experiment sandboxes |

The current official candidate hash is
`8c365412a0dc25821509619924f4a1f97e2288acb21de53e0b8708b9ddeb82b2`.
The timing repair changes only the local harness, not this patch. It does not
authorize an official check or change the user-approved resource limits.

The bounded local revalidation round is complete. S007 is independently validated
as a combination, with all 1320 measured blocks meeting 20 ms and all 22 paired
confidence intervals positive. Its approved 16-user official check is queued as `c8d9794b97264d9f`; monitor that
job without submitting it again. Further official runs require separate approval. DFlash needs a genuine two-GPU allocation, which the existing
tier rejected; the user declined a quota increase. Do not retry rejected experiments
or claim full plan completion while these requirements remain unmet.
