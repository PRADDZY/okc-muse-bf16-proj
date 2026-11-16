# S024 conditional FA3 integration design

**Status: design only. S024 has not passed its GPU gate.** No S024 GPU result
artifact was present when this document was prepared. Its diagnostic candidate
still contains the exact S007 patch, with no production attention change.
Implement this design only after both fresh-process S024 screens show a
repeatable positive whole-attention-sequence result with passing correctness,
timing and trace checks. This would authorize integration testing, not establish
a serving speedup or authorize an official submission.

Base: `serving/sglang@297e54fd105e974cdf401e5b4d20253a22c16f90`.
Native FA3 source: `sgl-project/sgl-attn@f89bc2306632d1ec5f97b014dded4254f5b4a907`.
The native sources below were inspected through authenticated `gh`.

The implementation should primarily change
`python/sglang/srt/layers/attention/flashattention_backend.py` under that base:

| Method or field | Minimal change |
|---|---|
| `FlashAttentionMetadata` | Add `fa3_verify_scheduler_cache`, separate from existing normal-decode `scheduler_metadata`. |
| `init_forward_metadata` | Keep its fresh metadata object per eager forward; initialize the new cache lazily. |
| `init_forward_metadata_in_graph` | Clear the Python reuse dictionary at the beginning of every eligible invocation, including warmups and capture. |
| New private preparation helper | Validate eligibility, construct a complete scheduling key, and call the existing native `get_scheduler_metadata` only on a cache miss. |
| `forward_extend` | After selecting the actual page table, lengths, Q and KV views, obtain the shared metadata and pass it to the existing paged FA3 call. Preserve stock fallback with `None`. |
| Graph buffer ownership | Keep strong references to each captured cache dictionary for the corresponding graph lifetime; do not rely only on the backend's current `forward_metadata` pointer. |

The first implementation should cover native sgl-kernel FA3 on Hopper,
target-worker causal fixed-width verify with `topk <= 1`, FP8 Q/K/V, and
ordinary paged full/sliding attention. Retain stock behavior for ragged verify,
draft workers, CP/attention-DP, local/chunked/cascade/cross attention, KV
sharding, nonstandard layouts or attention modifiers, and overlapping graph
execution. Resolve support from capabilities and arguments, without model-name,
layer-count, user-count or challenge-specific branches.

The cache key includes device and dtype; batch and total-Q; max-Q; **actual
page-table width times page size**; Q/KV head counts and Q/V dimensions; window
and causal settings; softcap presence; split, pack-GQA and SM-margin policy;
and identities of the live cache-length and cu-Q tensors. Use each layer's
actual dimensions. Per-layer Q/K/V values and KV allocation pointers are not
scheduling dependencies. Different full/SWA geometries must not share a buffer.

No new K is appended inside this attention call. Preparation must receive
`cu_seqlens_k_new=None` and `max_seqlen_k_new=0`: native attention ignores the
wrapper's new-K prefix argument when `k_new` is absent, but the preparation
helper consumes that prefix unconditionally. Require `Q.shape[0] == B * maxQ`:
native attention can use actual total-Q in its split heuristic, whereas the
helper substitutes `B * maxQ`. Keep ragged layouts on the stock path.

Lifecycle evidence from the pinned source:

| Source under `serving/sglang/` | Evidence |
|---|---|
| `python/sglang/srt/layers/attention/flashattention_backend.py:890` | Eager initialization constructs a fresh `FlashAttentionMetadata`. |
| `python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:1402` | `run_once` invokes in-graph metadata preparation before the model forward. |
| `python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py:162` | Two warmups call the forward callback. The actual graph capture calls it again at line 203. |
| `python/sglang/srt/layers/attention/flashattention_backend.py:2549` | Target graph tables are allocated at static `max_num_pages`. |
| `python/sglang/srt/layers/attention/flashattention_backend.py:2835` | Captured target metadata binds `[:bs, :]`, retaining the full column capacity. |
| `python/sglang/srt/layers/attention/flashattention_backend.py:3189` | Target replay leaves `max_seq_len_k` unset; it is not the correct native paged bound. |
| `python/sglang/srt/layers/attention/flashattention_backend.py:1790` | The paged extend call currently supplies no scheduler metadata. |
| `python/sglang/srt/model_executor/runner_backend/full_cuda_graph_backend.py:235` | Graph cleanup resets graphs before clearing the graph/output dictionaries. |

Clearing only during out-of-graph capture setup is incorrect: warmup would
populate the cache, and the actual capture could omit preparation entirely.
Clearing in the in-graph hook makes the first matching attention layer record
preparation during capture. Each graph replay then reruns those preparation
kernels against the freshly updated GPU lengths, followed by the layer calls.
There is no Python dictionary lookup or refresh during ordinary graph replay.
Do not use `cache.setdefault(key, prepare())`, which evaluates preparation even
on a hit.

Retain captured cache dictionaries separately from transient warmup caches.
Audit same-bucket recapture and graph variants before choosing the owner
container: replacing a bucket's metadata must not drop buffers still referenced
by another live graph. A backend keepalive collection can protect capture
generations; release entries only after their graphs have been reset. Merely
starting `init_cuda_graph_state` is not proof that old graphs are dead. Measure
retained metadata memory, including recaptures, in integration validation.

Native counter and scheduling evidence:

- [Metadata preparation and packed layout](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/flash_api.cpp#L513): scheduling vectors are followed by a mutable **end** semaphore. Alignment padding is unspecified.
- [Native launch/reset path](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/flash_api.cpp#L1213): split combine resets the semaphore; supplied-metadata non-split attention launches an explicit reset afterward.
- [Preparation launcher](https://github.com/sgl-project/sgl-attn/blob/f89bc2306632d1ec5f97b014dded4254f5b4a907/hopper/flash_fwd_launch_template.h): supplying metadata skips internal preparation and changes preparation-to-attention PDL behavior. Count all reset and attention launches when assessing performance.

Reuse is sequential on one stream; the mutable semaphore forbids concurrent
sharing. Verify the selected FA3 provider matches the helper's native provider.
Do not add a redundant counter-reset kernel unless testing demonstrates an
uncovered native path; any such change requires fresh sequence timings.

Required integration gates after a positive S024 diagnostic:

1. Actual backend eager forwards and two warmups followed by capture; prove
   exactly one preparation per distinct geometry in each Python forward.
2. Replays with changed lengths, page IDs, padded request tails, bucket shrink
   and growth, full/SWA interleaving, auto/forced splits and full table capacity.
3. Exact outputs/LSE, fresh live scheduling vectors, unchanged read-only vector
   elements and zero end counters after calls; preserve stock fallback behavior.
4. Same-bucket recapture/graph variants, buffer ownership and memory accounting;
   no concurrent reuse of a captured semaphore.
5. Actual-backend graph trace and complete attention-sequence timing in two
   fresh processes, including all preparation/reset work. The diagnostic's
   synthetic 62-call result alone does not validate backend lifecycle glue,
   full-model token agreement, HiCache behavior, TTFT or serving throughput.
