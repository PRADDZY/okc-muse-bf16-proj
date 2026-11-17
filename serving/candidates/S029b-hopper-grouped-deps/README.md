# S029b: pinned-base dependency repair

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
No official submission is eligible yet. No repairs remain under this campaign's
one-repair policy.
