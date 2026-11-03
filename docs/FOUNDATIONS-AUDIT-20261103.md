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
