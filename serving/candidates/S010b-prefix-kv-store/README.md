# S010b: prefix-commit-only draft KV fusion

GPU validation pending. This narrows S010's runtime admission to prefix commits
(`cache_loc_2d` present). Ordinary prefill retains the stock materialization and
cache writers, irrespective of token count. No numerical kernel code changes.

S010-run2 demonstrated exact output in two processes and +3.05–3.64% enclosing
append gains for prefix workloads, but regressed on large ordinary materialization.
Those results justify this one mode restriction; they do not validate its new
artifact. Run the same ordinary and prefix coverage, two fresh processes, 30 pairs
of at least20ms, exact full-cache/graph/fallback checks and profiler evidence.
The harness explicitly verifies ordinary direct-store rejection and retains all
ordinary timing cases in its promotion report. No shape cutoff or parameter sweep.

No official quota consumed by building this artifact; no leaderboard delta measured.
