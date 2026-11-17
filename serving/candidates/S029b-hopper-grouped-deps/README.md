# S029b: pinned-base dependency repair

## Validated artifact and official check (2026-11-17)

Two independent H200 processes passed 47 cases each, including numerical,
real loading/reload, mutated-input CUDA graph replay and memory gates. The
enclosing router/pooler/local-MoE sequence is about 18% faster at M8, 44-49%
at M128/M256 and 111-112% at M4096/M16384 versus exact S018. These timings
cover one EP8 rank and exclude EP collectives and the full serving pipeline.
The one-token mixed case is about 4.2% slower in the second process
(+2.136us latency); empty-rank overhead is also retained in the evidence.

The original strict review rejected those regressions. An explicit CHECK-only
review accepts the bounded under-3us costs for one official full-model check,
with all numerical gates unchanged. See `strict-review-rejected.json` and
`check-review-20261117.json`. No full-serving gain is established.

Users16 check **68250caff407446b** was accepted once at 10:30:40 UTC on
November 17. Result unknown; monitoring belongs to the user. No scored run
was submitted. Evidence: `../../results/S029b-run2-recovered.json` and
`../../results/official/S029b-check16-20261117/request.json`.

## Dependency-repair checkpoint (before GPU validation)

S029-run2 reached CUDA compilation and failed before execution because pinned
SGLang lacks `sgl_kernel/ptx/async.cuh`. There is no performance result.
The exact failed patch is preserved in `results/S029-run2/candidate.patch.diff`.

This is the one bounded repair: import only the host TMA descriptor builder used
from that upstream header, into `sgl_kernel/nvfp4_sm90_tma.cuh`. Its unused device
copy helpers and their barrier-header dependency are omitted. The helper is from
the same PR50801 head as the kernel. Its original source hash and provenance are
recorded in the manifest. The kernel's include/namespace and JIT cache name are
the only other changes from S029. Device arithmetic and scheduling are identical.

The complete in-tree include closure resolves against the exact pinned git
objects. Matching LaunchKernel, runtime device/smem helpers, TensorMatcher,
symbolic types and error-checking APIs were inspected. Clean pinned-base patch
application and all14file hashes pass. CUDA system/TVM headers still require
actual compilation; this source audit does not claim a compiler pass.

Patch size133,123bytes. SHA256:
`cb10cc4d8792708319f4c398b5640e55f320b6d02780a7c248473e63272a5193`.

The numerical and one-copy memory design is unchanged from S029's README.
The original five CPU contracts pass for the unchanged device/packing logic.
Numerical GPU gates, production load/reload ownership, conversion/scratch peaks,
graph replay, repeated timing and full-serving correctness remain mandatory.
At that checkpoint no official submission was eligible. No repairs remained
under this campaign's one-repair policy. Subsequent validation and the explicit
check-only decision are recorded above.
