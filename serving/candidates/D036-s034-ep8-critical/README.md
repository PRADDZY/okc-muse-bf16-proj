# D036: S034 versus S018 across eight expert ownership maps

Diagnostic only. The source patch and flags are byte-identical to submitted
S034; no new optimization is introduced and no official request is authorized
by this diagnostic. S035 remains rejected.

The existing local comparisons observed one EP8 rank at a time without forming
a shared global routing trial. This diagnostic uses eight distinct local weight
fixtures, the same input/scores/distinct top-eight IDs, and all ownership maps.
Each trial compares the maximum of eight parent latencies with the maximum of
eight candidate latencies. It never takes a maximum after median aggregation.

Two H200 processes measure fourteen synthetic route scenarios and two A/A
controls, thirty paired blocks per case, at least20ms per arm and rank. Rank
order and A/B order rotate. All rank timings and route counts are preserved.
The original independent numerical probes remain; every rank and a FP32 sum
must pass the local1% relative-L2 diagnostic budget. This is not an official
full-model numerical tolerance. No rank-local renormalization is introduced.

One device runs the rank fixtures sequentially. There are no EP collectives,
concurrent GPU effects, actual model weights, router, attention or request
service. Synthetic scenario frequencies are not workload frequencies. The
result can reveal a local critical-rank regression, but cannot certify a
serving score or cancel an official numerical failure.

Budget: one diagnostic and at most one identified harness repair; report all
outcomes. No posthoc S035 threshold or other kernel tuning is part of this run.
