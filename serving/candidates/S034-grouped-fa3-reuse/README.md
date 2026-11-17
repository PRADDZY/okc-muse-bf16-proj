# S034: exact S029b plus FA3 scheduler reuse

Status: SOURCE ONLY / GPU UNTESTED. No gain, full-model correctness or official
result has been established for this exact artifact.

The sole change from S029b-hopper-grouped-deps is the source-identical S027
flashattention_backend.py implementation. All 14 S029b source files and the
launch flags are preserved byte-for-byte. No BF16-finalize, S033 launch-fusion,
cache-allocation or other optimization is included. This does not repair the
observed S029b one-token grouped-MoE latency tradeoff.

S027 previously passed two fresh H200 processes with exact attention outputs/LSE
and 5.35-11.83% improvement in request metadata plus a sequence of 62 independent
attention calls. Those measurements are constituent evidence, not S034 results
or an expected serving/leaderboard speedup. No constituent gains are combined.

The builder reconstructs all three pinned input artifacts, extracts only the
S027 delta against S007, and proves that its backend and native FA3 reference
inputs are unchanged in S029b. The manifest records both parent and constituent
identities, all inherited source hashes, harness hashes and target config hash.

The existing actual-backend harness is applicable without changing its gates:
S029b's backend has the exact parent hash required by that harness, contains no
reuse helper, and shares all native FA3 reference files. Legacy S007 report
labels describe identical subsystem source; the controller's comparison_parent
and benchmark_reference_identity identify exact S029b as the A/B reference.
The harness measures the added attention delta; it does not remeasure MoE.

Run the exact artifact through its registered family (allocates H200; not run
by the builder):

    python -m serving.run_experiment S034-grouped-fa3-reuse --output serving/results/S034-run1.json

Required: two fresh processes/seeds 1301 and 1302; 30 alternating pairs of at
least 20 ms per member; all 22 lifecycle cases and six measured candidate cases;
retain A/A controls, exact outputs/LSE, live scheduling-vector/reset checks,
three capture generations and trace confirmation of 62 to two prepare launches.
Preserve the current numerical and timing policies. No official action is
performed by this builder or authorized by the source-only artifact.

Remaining limitations: the fixture seeds model-runner fields, uses identity
SWA translation, omits KV writes, layer dependencies and TP8 collectives, and
does not bound indefinitely repeated graph recapture ownership. The production
guard/provider must enable in the full runner. Only an official full-model
check can establish combined correctness, memory fit and serving behavior.
