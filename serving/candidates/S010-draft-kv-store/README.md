# S010 draft KV materialize-to-cache

Status: source/static checks passed; GPU correctness and performance **untested**.
No official score or leaderboard gain is established.

The existing stacked BF16 KV projection and RMSNorm/RoPE computation now have
an optional direct cache destination. The verified plain MHA NHD BF16 path can
write into the five existing cache pointer tables, eliminating temporary K/V
materialization stores and the five pool scatter launches. Prefix writes mask
columns at or beyond each request's commit length before reading a destination.
Physical locations are used directly. Ordinary writes skip reserved slot zero;
prefix writes retain it when committed. The callback
path remains for other pool types, layouts, dtypes, scales, or invalid metadata.
The arithmetic body and rounding conversions are unchanged.

`serving/build_s010.py --source <pinned-sglang-checkout>` builds this independent
patch from commit `297e54fd105e974cdf401e5b4d20253a22c16f90` with `git show`.
It does not edit the nested checkout. The patch includes only the materialize
helper and DFlash worker; there are no launch flag overrides.

`serving/bench_draft_kv.py --stock-root <saved-original-sglang> --family draft_kv
--seed 1301 --output <report.json>` requires one H200 and the pinned SGLang image.
Upload `bench_moe.py` and `paired_timing.py` beside it. The stock root must contain
both changed source files from the pinned commit before applying the patch.

The benchmark uses real pinned materialize, worker append, MHA setters, and
context FC/RMSNorm methods. Dimensions match TP8 DFlash2: five layers, one local
KV head, head width 128, hidden width 8192, and context FC 40960 to 8192.
RMSNorm epsilon is 1e-5 and RoPE theta is 500000. It covers complete cache equality,
commit lengths 0 through 8, shuffled physical slots across page boundaries,
slot-zero contracts, ignored invalid suffix destinations, strided inputs/destinations,
fragmented high addresses and the last valid slot, forced unavailable-JIT callback
fallback, unchanged input, and nine graph input-mutation replays.
Fourteen timing cases measure complete materialization and FC/norm plus append
with 30 alternating paired blocks of at least 20 ms on each side.

Local results must be judged on the complete stages, especially FC/norm plus
append; an isolated store speedup does not establish serving improvement. Reject
on any correctness failure, an unreachable direct path, an enclosing-stage
regression, or nonrepeatable timing. Full-model attention, speculative acceptance,
TP8 execution and serving score still require separate authorized validation.

## Static review correction before the first GPU run

Independent review traced beyond the pool setter into its JIT implementation.
`kvcache.py` defaults `reserved_skip_index` to zero; `kvcache.cuh` always asserts
`0 <= index < size_limit` and then skips that reserved slot. The naive fallback
instead writes zero, while the prefix-valid tiled writer writes committed zero.
The initial untested artifact did not distinguish these contracts.

The corrected ordinary fast path requires the same cached `can_use_store_cache`
probe to succeed, passes the real pool capacity, keeps `tl.device_assert` enabled
with `debug=True`, and returns before writing zero or an invalid slot. Prefix
behavior is unchanged. CPU checks prove the guard/fallback and assertion wiring;
the H200 exact-cache gate must still validate execution. Invalid ordinary bounds
are not deliberately launched in the main benchmark because a device assertion
would destroy its CUDA context. No invalid earlier artifact was GPU-tested.
