# S033: byte-bounded route-plan/gather fusion

Source-only descendant of exact S029b. One ordinary upstream-dependent CTA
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
