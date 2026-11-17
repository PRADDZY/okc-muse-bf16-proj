# S033: byte-bounded route-plan/gather fusion

**Decision: REJECT current form.** S033-run2 passed two H200 processes with
96 exact-output checks and 19 timing cases each, but the enclosing M1 gain
was only 0.057-0.149%, with repeated zero/eight-route and M8-router losses.
The single permitted repair corrected the benchmark's missing no-grad context;
the candidate patch was unchanged. No further tuning or official submission.
See `../../results/s033-followup-20261117.md` for all retained tradeoffs.

This is a descendant of exact S029b. One ordinary upstream-dependent CTA
plans routes, synchronizes after scatter, then performs the original row copy
and remote-output zeroing. It removes the separate gather launch only for
at most 32 routes and 64 KiB total BF16 row bytes. The persistent GEMM keeps
its existing downstream dependency wait. Larger calls retain both kernels.

No GEMM arithmetic, packing, reduction, expert map, finalizer, weights or launch
flags change. All inputs remain live on every replay. The byte bound is generic
and fixed before timing; no workload identity or host route-count read is used.

Validate exact graph/eager results against S029b for local, mixed, concentrated
and remote routing; cross both route/byte boundaries and mutated replays;
profile the removed launch. One candidate, with one identified-bug repair at
most. Require repeatable M1 gain and unchanged larger complete stages. No
official score or submission is authorized by source tests alone.
