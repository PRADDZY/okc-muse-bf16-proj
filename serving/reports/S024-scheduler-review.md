# S024: scheduler reuse passes its bounded integration gate

Observed 2026-11-16. Both fresh H200 processes passed 18 correctness geometries
and all eight timing cases. The six complete 62-attention-call comparisons have
positive paired 95% intervals in both processes. The two remaining cases are
parent A/A controls. All blocks meet the 20 ms minimum with 30 paired samples.

| Requests / query width / context | Seed 1301 speedup | Seed 1302 speedup |
|---|---:|---:|
| 1 / 8 / 4096 | 10.443% | 10.463% |
| 4 / 8 / 4096 | 11.818% | 12.095% |
| 16 / 8 / 4096 | 8.162% | 8.122% |
| 32 / 8 / 4096 | 5.760% | 5.797% |
| 1 / 8 / 32768 | 10.194% | 10.154% |
| 16 / 8 / 2048 | 9.518% | 9.480% |

These are median paired S007/candidate ratios, not serving scores. Each timing
case uses production graph page-table capacity 131072, separate per-layer FP8
Q/K/V data, local TP8 head geometry, and the real 46-SWA/16-full layer order.
Preparation is included inside every candidate replay. The test excludes
projections, KV writes, transformer dependencies and TP8 collectives.

Outputs and LSE were bitwise equal in the correctness gates. Changing replays
also check live scheduling vectors, page-table padding, current lengths and
the reset counter. Both traces show 62 to 2 preparation launches and 186 to 126
total GPU launches; reset and combine costs are included. A/A medians range
from -0.183% to -0.086%, much smaller than the measured candidate gains.

Decision: proceed with the approved production integration, separately named
S027, and validate actual backend warmup/capture/replay lifecycle. S024 itself
contains no production source change beyond S007 and is not a submission.
The integration design is [recorded separately](S024-integration-design.md).

Evidence: [controller](../results/S024-run1.json),
[paired summary](../results/S024-run1-summary.json),
[seed 1301](../results/S024-run1/session-1.json),
[seed 1302](../results/S024-run1/session-2.json), and both saved Chrome traces.
The controller confirms zero remaining sandboxes and zero official quota used.
Protected official score remains S007 1.0477x; leaderboard delta is unmeasured.
