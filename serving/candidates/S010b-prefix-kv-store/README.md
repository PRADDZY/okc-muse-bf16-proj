# S010b: prefix-commit-only draft KV fusion

Status: **rejected this round for remaining ordinary-path regression**. This narrows S010's runtime admission to prefix commits
(`cache_loc_2d` present). Ordinary prefill retains the stock materialization and
cache writers, irrespective of token count. No numerical kernel code changes.

S010-run2 demonstrated exact output in two processes and +3.05–3.64% enclosing
append gains for prefix workloads, but regressed on large ordinary materialization.
Those results justify this one mode restriction; they do not validate its new
artifact. Run the same ordinary and prefix coverage, two fresh processes, 30 pairs
of at least20ms, exact full-cache/graph/fallback checks and profiler evidence.
The harness explicitly verifies ordinary direct-store rejection and retains all
ordinary timing cases in its promotion report. No shape cutoff or parameter sweep.

S010b-run1 passed exactness in two processes and repeated +3.32–3.64% prefix append
gains, but ordinary1 materialization regressed -1.451/-1.226% and ordinary1024
-0.107/-0.365%. The ordinary callback path still invokes the modified generic
kernel with DIRECT_STORE=False; it is not an unmodified compiled stock kernel.
No cause is established. Do not stage this artifact or continue sweeping this round.
All1680 timing blocks meet20ms. Both GPU processes completed and traces were saved;
a Windows controller read-lock interruption during cleanup was recovered, with
zero run-owned sandboxes verified. No OKC quota used; leaderboard delta unmeasured.
