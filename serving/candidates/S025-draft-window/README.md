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
`_rebuild_compact_draft_cache`. Both call the actual
`FlashAttentionBackend.init_forward_metadata` and `forward_extend`.
Each measured stage includes device-side length/mapping work, metadata,
absolute-position QK normalization/RoPE, BF16 KV writes and five FA4 calls.
Both use the same global five-layer KV allocation, physical IDs and values;
the compact arm receives a shorter mapping, not a smaller KV tensor.

CPU planning uses fixed safe upper bounds. CUDA graph timings include the
device metadata operations but exclude Python/scheduler wall time. They cannot
alone predict the net effect of the production worker's additional host work.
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
