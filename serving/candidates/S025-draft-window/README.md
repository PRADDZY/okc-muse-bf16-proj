# S025: existing compact draft-window option on unchanged S007

CPU prepared; GPU, full-model correctness and selected-proposal equivalence are
untested. No official result or performance claim. The patch is byte-identical
to S007 (`8c365412a0dc25821509619924f4a1f97e2288acb21de53e0b8708b9ddeb82b2`).
The sole launch change is `--speculative-draft-window-size 2048`.

The released DFlash2 config at revision
`46c90f412549c472941a68382d91a99e5e6372a0` has five bidirectional sliding-attention
layers, each with native window 2048. The pinned model converts this to FA4's
inclusive `(2047, 2047)` bounds. Compacting the mapping to the latest 2048
committed keys plus all eight verify slots therefore retains every attended
key. The first retained committed key can be outside a particular query's
mask; it is not an omitted required key. RoPE positions remain absolute.

This is a model-derived invariant, not permission to reduce another drafter's
context or to shrink this model's native attention window. The target mapping,
target attention and global KV allocation remain unchanged.

## Predeclared component protocol

Run `bench_draft_window.py --stock-root <reconstructed-S007> --seed <seed>
--family draft_window --output <report>`. The experiment controller runs fresh
processes with seeds 1301 and 1302. Dependencies are `bench_fa4.py`,
`bench_moe.py`, `paired_timing.py` and the pinned
`draft-config-46c90f4.raw.json` snapshot. No extra package is installed.

Both arms use unchanged pinned source. The candidate calls the actual
`DFlashWorkerV2._compute_compact_draft_seq_lens` and
`_rebuild_compact_draft_cache`. Each worker reads its own temporary runtime
context through `get_spec().speculative_draft_window_size`, exactly as the
production constructor does: parent `None`, candidate `2048`. Preparation
branches on `worker.use_compact_draft_cache`. Reports record both resolved
values and verify the uploaded flags bytes against the manifest hash.

Both call the actual `FlashAttentionBackend.init_cuda_graph_state`, then
`init_forward_metadata_out_graph(in_capture=True)` outside capture to bind
persistent metadata buffers. Each replay calls `init_forward_metadata_out_graph`
outside the model graph, which reaches `_apply_cuda_graph_metadata` and
`normal_decode_set_metadata`, followed by the captured `forward_extend` calls.
This matches the production DFlash decode graph path, whose metadata glue is
disabled. Both arms retain the official static context/page-table capacity
of 131072 from the pinned launch contract. Physical synthetic KV allocation
and sampled prefix coverage remain bounded as described below. The compact
mapping does not reduce the graph's static width. Exact checks cover buffer
pointer stability and every live page-table entry after changing inputs.

Each measured stage includes actual host length-bound planning and sums,
device-side length/mapping work, production replay metadata,
absolute-position QK normalization/RoPE, BF16 KV writes and five FA4 calls.
Both use the same global five-layer KV allocation, physical IDs and values;
the compact arm receives a shorter mapping, not a smaller KV tensor.

The timing clock is synchronized `perf_counter` enclosing repeated preparation
and model-graph replay calls, so both CPU preparation and GPU work are included.
CUDA event intervals are recorded as supplementary diagnostics. Input mutation
and complete scheduler/runner input assembly remain outside this component.
These timings do not predict whole-serving performance on their own.
The five calls are independent synthetic layer inputs, not an entire draft
transformer: no MLPs, released weights, selector, TP8 collectives or real
accepted-token computation are represented. Selected-proposal equivalence is
explicitly `UNTESTED` in every report and all rows are
`promotion_eligible=false` until full-model validation.

Structural requirements are exact: retained mapping equals the committed
suffix plus current verify slots; every query attends to exactly the same
ordered physical key IDs; absolute positions and prepared QKV are unchanged;
the BF16 writes match and unrelated global cache entries remain untouched.
Cases cover prefixes 0, 2047/2048/2049, mixed 128/2049/8192/16384, and 65536.
Input mutation models no-prior-commit, rejected-draft (one committed bonus),
all-accepted (eight commits), partial-accept (three commits), and new prefix-hit
snapshots using fixed tensor addresses. This is cache-state coverage, not a
claim to have exercised a full request scheduler or prefix-cache loader.

Floating-point output policy is frozen before the first GPU run. Both arms
must pass the pinned paged FA4 test's BF16 reference budget:

- maximum error <= 2 * PyTorch low-precision-reference maximum error + 1e-5;
- mean error <= 1.5 * PyTorch low-precision-reference mean error;
- all outputs finite.

The reference is the pinned CuTe `attention_ref`, with FP32 internal arithmetic
and its original BF16 output cast. Its comparison path uses `upcast=False,
reorder_ops=True`, as the upstream `test_flash_attn_kvcache` does. The test source
hash is recorded in `manifest.json`. Bitwise output equality and relative L2
are reported, not assumed. No failed tolerance is changed after observing a
result. Structural or numerical failure stops timing.

Each measured shape includes an independent parent A/A capture and A/B
comparison, each with 30 alternating paired blocks lasting at least 20 ms per
arm. Inputs, physical mapping and prefix lengths change between replays. Cases
cover batches 1/4/16/32, long and mixed prefixes, and shared-prefix mappings.
The geometric mean of these microbenchmarks is not a serving score.

CPU checks: `python -m unittest serving.test_draft_window -v`. They verify
attention-domain equivalence, page alignment and host bounds, negative cases,
changing prefix snapshots, all-five-layer config invariants and exact artifact
provenance. CPU checks do not establish GPU compilation or runtime success.
They also reject hardcoded window resolution, selection by arm index instead
of the resolved worker flag, and replay ordering that omits current metadata
preparation.
