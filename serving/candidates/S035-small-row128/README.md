# S035: 128-row grouped MoE tasks for small calls

Rejected descendant of exact S034 after two H200 processes. M1 enclosing
router gains 12.3-12.9%, but M8 loses 2.7-2.8% and all-local M8 loses about22%.
All exact checks pass; no official submission or leaderboard delta. See
`local-decision-20261117.json` and `../../results/s035-followup-20261117.md`.

A single
readable CUDA header is compiled at 128 or 256 output rows. Calls with at most
64 routes use 128 rows; larger calls and explicit CTA-pair requests use 256.
The fixed boundary is not changed after observing the experiment's results.

Each 128-row task loads one contiguous half of the existing packed 256-row
weight block. K chunks retain their physical 18-row stride; the TMA box loads
nine rows. Four consumer warps retain two 16-row units each, the complete K
loop, exact decode, BF16 scale boundaries and FP32 SiLU/product arithmetic.
FC1 writes 64 intermediate columns; FC2 writes 128 output columns. Task and
FC1 completion counts double, while intermediate/output layouts stay intact.

No weights are duplicated or repacked. Workspace allocations, route planning
algorithm, gather, post-expert norm/combine, FA3 reuse and flags remain intact.
The same 220160-byte dynamic shared allocation and register caps are retained;
this candidate does not claim two resident CTAs per SM. The 256-row pair path
is unchanged. S033 launch fusion and BF16-finalize changes are excluded.

Required gates: exact eager/mutated graph parent comparisons, both widths,
route boundaries64/65, fixed local counts0/1/2/4/8 and duplicate experts,
M1/M8 mixed/local/concentrated/remote, unchanged larger controls, delayed
handoff stress, compiled row-width query and the existing SASS hazard check.
Measure complete local MoE and enclosing router in two fresh processes with
30 paired blocks of at least20ms. One candidate and at most one identified
bug repair: reject on material M8 regression, without a threshold sweep.
No full-serving or leaderboard gain follows from component measurements.
