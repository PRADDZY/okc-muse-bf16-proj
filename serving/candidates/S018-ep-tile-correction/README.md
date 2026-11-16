# S018: EP occupancy denominator

Status as of November 16: local exact-output gate failed before timing. One
explicitly authorized users16 official check was submitted as `827ee8fe22654896`
and was last observed queued. It is not qualified for deployment. Parent: S007, 1.0477x,
patch SHA256 `8c365412a0dc25821509619924f4a1f97e2288acb21de53e0b8708b9ddeb82b2`.

The Marlin tile heuristic receives the global token/top-k table even on an EP
rank. S007 estimates routes per expert by dividing that table's size by the
number of local experts. S018 divides by the global expert count when an expert
map is present. The tile options and 0.9 threshold stay unchanged; non-EP keeps
the local count. All expert operations, precision, routing, normalization, and
combination remain present. No histogram or GPU-to-host synchronization is added.

For a uniform 256-expert, top-8, EP8 fixture, the estimator selects tile 8 instead
of 16 at 32 tokens, 8 instead of 48 at 128 tokens, and 16 instead of 64 at 256
tokens. Concentrated routing can favor larger tiles, so it is explicitly tested.
These tile changes are not measured speedups.

## Validation and stop conditions

Run `bench_ep_tiles.py` on the pinned H200 image, referencing exact S007 through
`--stock-root`. Upload `bench_moe.py`, `bench_workspace.py`, and `paired_timing.py`.
The benchmark uses two fresh processes via the experiment runner, seeds 1301 and
1302, with 30 alternating paired timing blocks of at least 20 ms per arm.

Before timing, an independent CPU oracle orders logical routes by expert and
original top-k slot. It pads a separate table for every tile and checks that all
tables represent the same logical routes. The live producer's route ownership,
padding counts, and inactive-prefix metadata are certified separately. This
avoids reusing S007's padded table under a different tile, which the older
`identical_routes` fixture cannot handle.

The full local MoE result must be finite and exactly equal in BF16 under those
canonical tables. A separately captured parent control must also be exact.
Activation values, route IDs, and route scores change between replays. Any
failure stops the benchmark before timing; the gate is not relaxed. Production
sorting remains live during timings, and its differences are reported separately
because within-expert scatter order is nondeterministic.

Cases include mixed, all-remote, all-local, and concentrated routes, tokens
1/8/17/32/128/256/1024/4096/16384, complete local MoE, and router+pooler+local MoE.
This is a single local EP8 rank. It does not measure inter-rank communication or
claim a serving-score delta. Stage gains and regressions must be reviewed before
any full-node validation.

CPU oracle tests pass (5 tests). On November 15, Daytona's active-sandbox limit
blocked GPU testing; S018 had no GPU run or official submission that day.

November 16 update: `S018-run1` passed 80 alignment topology cases, then failed
exact BF16 output at 32 all-local tokens (tile16 vs tile8): 230 unequal elements,
maximum absolute difference 0.00390625; independent parent control was exact.
No timing ran. The sandbox was deleted. See `decision.json`; this local gate
failure does not establish the pending official check's correctness result.
