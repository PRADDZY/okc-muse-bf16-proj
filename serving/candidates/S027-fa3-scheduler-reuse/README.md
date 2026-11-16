# S027: FA3 target-verify scheduler reuse

S027 is the protected S007 patch plus one changed production file:
`python/sglang/srt/layers/attention/flashattention_backend.py`. It contains no
S023 BF16 change or launch-flag override. `python -m serving.build_s027`
reconstructs the exact parent from Git objects and exports the candidate without
editing the shared nested checkout.

The separate [S024 screen](../../reports/S024-scheduler-review.md) passed both
fresh processes. Those synthetic attention-sequence results justify this
integration experiment; they do not establish S027 correctness, performance,
full-model agreement or an official score. S024's patch and results remain
unchanged.

The new path prepares native FA3 scheduling once per distinct geometry inside
each target-verify forward, then supplies it to matching layers. It uses actual
FP8 dtype, head dimensions, page-table capacity, window, split policy and live
length/cu-Q identities. Full and sliding layers have separate counters. The
existing normal-decode scheduler path is unchanged.

Eligibility is limited to native sgl-kernel FA3 on Hopper, causal fixed-width
target verification without softcap, and ordinary paged FP8 MHA. The constructor
preserves fallback for draft workers, MLA, CP/attention-DP, KV sharding,
two-batch overlap, torch.compile and PDMUX. The call path also excludes ragged,
cascade/local/cross attention, nonstandard modifiers, unsupported dtype/layout
and a different FA3 provider. These are capability checks, not model/load IDs.

Eager metadata is freshly constructed for each forward. The existing in-graph
metadata hook clears the Python cache before every warmup and capture, so the
first matching layer records preparation inside the model graph. Replays run
that recorded preparation against current GPU lengths. New-K prefix arguments
are absent in preparation because no new K tensor is appended by the attention
call. Static graph max-K comes from the actual table width, not live length.

The native f89bc implementation resets its mutable end semaphore after each
supplied-metadata call, in combine or a separate zero kernel. The patch adds no
reset and preserves native attention precision, split selection and output
operations. The experiment counts all preparation, attention, combine and
reset launches.

Captured dictionaries are retained for the backend lifetime so same-bucket
recapture cannot free buffers referenced by older graphs. Warmup and eager
caches are not retained. This conservative ownership policy grows with the
number of capture generations; it is not bounded independently of historical
recaptures. In both recorded S027 processes, every eligible lifecycle case kept
three captured dictionaries and six distinct scheduling tensors. At batch32
with page-table capacity 131072, their combined tensor payload was **2712 bytes
across all three captures** (904 bytes per capture), replacing the earlier
incorrect 3592-byte estimate. Across eligible cases the recorded totals were
312–3480 bytes. These measurements exclude Python objects, allocator granularity
and attention workspaces; they do not establish whole-model peak memory or
bounded growth under indefinitely repeated recapture. Evidence:
[seed 1301](../../results/S027-run1/session-1.json),
[seed 1302](../../results/S027-run1/session-2.json), and the
[integration review](../../reports/S027-integration-review.md). Reclamation
tied to graph teardown would require separate lifecycle validation.

The integration harness must use actual backend initialization, eager metadata,
warmup, capture, replay and `forward_extend` methods against the exact S007
backend. It must exercise changed lengths and page IDs, padded request tails,
full/SWA pools, eager/graph interleaving, two captures on the same backend,
counter resets, provider and unsupported-mode fallbacks. It must evaluate the
real runtime-context guard fields as well as CPU stubs.

Required GPU gates are exact outputs/LSE and live scheduling vectors; correct
capture ownership and page bounds; two fresh processes; six complete 62-layer
timing shapes and two independent parent A/A controls; 30 alternating pairs
with at least 20 ms per arm; and graph/launch evidence. The actual-backend unit
still excludes transformer projections, released weights, inter-layer model
dependencies, TP8 communication, HiCache lifecycle and official greedy tokens.

CPU checks: `python -m unittest serving.test_fa3_scheduler_reuse -v` and the
candidate artifact apply/hash suite. Runtime integration remains untested until
the controller records its result. No official submission follows automatically.
