# Foundations audit - 2026-11-03

Protected submission and official score remain unchanged. `tools/audit_foundations.py`
generates `research/foundations-inventory-20261103.json` from the archived official
job and existing NCU CSV. Declared backends are source selections, not proof of
the runtime route. Only five of 30 shapes have existing counter profiles.

The NCU CSV unit row identifies `dram__bytes.sum.per_second` as Tbyte/s. Pooler
M=8 measured 3.419590 TB/s under NCU; 71.208549% is DRAM active cycles, not GB/s.
This corrects the earlier 71.24 GB/s statement in the evaluator milestone below.
NCU instrumentation and cache treatment make its duration diagnostic only.

The standalone composite's Chen `sel` and `rq` selectors and AG algorithm
data were missing from helper snapshots. Snapshots now expose selected scalar
fields and algorithm words. The freeze operation fails closed when those
representations differ; it does not rebuild or transfer nested resources. This
is a partial attestation, not proof that packing, launch descriptors, fallback,
or captured graph nodes match. A mismatch needs an explicit safe local-plan
rebuild before a comparison can proceed. Historical results are unchanged.

Existing measurements do not establish a new faster kernel. M=128 activation
cuts and M=8 stage/split changes are already recorded in ITERATIONS.md; do not
repeat them. No GPU benchmark or OKC quota was used for this milestone.

## Work accounting

The inventory now records the logical M, N, K dimensions, weight, activation
and output byte counts, and matrix FLOPs for every case. Logical weight bytes
are not measured memory traffic: supported lossless compression changes the
physical representation. The contract requires 1024 unpooler output rows at
M <= 8 and 8192 above that boundary; the inventory reflects this.

The source's M=1 cgemv already packs BF16 weights into a 12-bit main plane,
plus exact per-CTA escape corrections. For pooler the main plane alone is
50,331,648 bytes. Existing NCU measurements report 3.503 TB/s for pooler M=1
and 3.420 TB/s for pooler M=8, with the respective instrumented times 15.136
and 15.616 us. These are not the judge's graph times. They do not establish how
much traffic is avoidable, nor justify discarding lossless escape corrections.

The M=128 production-matched weight-only versus weight-plus-activation cuts
found a 1.168 us pooler increment, 0.864 us QKV increment and 0.928 us
unpooler increment. These are incomplete diagnostic cuts, not removable time
or guaranteed speedups. Prior multicast and parameter variants were closed
under their recorded gates. Host-only Python dispatch and preparation work are
not CUDA graph replay work, so removing them is not a demonstrated score win.

O, pooler and unpooler M=256 use the pinned AG route in the source, conditional
on successful plan creation; fallback can change the actual route. Existing
archived measurements alone do not establish their GPU nodes, traffic, or
recoverable time. Profile the actual route before choosing a change.
