# S014 DFlash paired preload

**Round status (2026-11-15):** REJECTED. Both processes passed correctness but the enclosing runner stage regressed by approximately42-50%. Excluded from S017.

Evidence: `../../results/foundations-20261115.md`.

Independent delta over exact scored S007; family `verify_preload`. No launch overrides.

The ordinary non-DP DFlash target path stages graph inputs in `prepare_for_verify`
and immediately forwards the same batch. A one-use lease permits that second load
to omit the two already-completed IDs/positions copies. The worker explicitly
opts in, and a scoped target call clears the lease on replay, eager fallback or
exception. Other callers keep their original copies. PDMux, two-batch overlap,
pipeline parallelism, ragged verify, LoRA, draft workers and non-CUDA are excluded.

Every registry `fill_from`/`copy_slots` and ordinary replay-copy operation invalidates
the shared-input generation. The lease checks the same batch, stream, source and
destination views, planned sizes/key and available normal tensor version counters.
No allocation or inference-mode policy is changed. Inference tensors have no version
counter: correctness relies on the audited immediate DFlash interval having no source
or graph-buffer kernel writers. Arbitrary external CUDA writes inside that interval
are outside this contract; this is not a general same-pointer copy optimization.

`python -m unittest serving.test_verify_preload -v` tests the CPU ownership/call-order
contract without torch. The GPU harness executes actual S007/candidate `load_batch`
and registry code with a small captured consumer graph. It covers changing/reused
inputs, replaced tensors, normal tensor mutations, intervening writers/preloads,
fallback and padded bucket transitions. It asserts two-to-zero copy calls in the
second-load trace and retains `.trace.json`.

Both GPU-event and synchronized host-wall measurements enclose eager staging and
graph replay, using 30 alternating AB/BA pairs with both sides at least 20 ms.
Capturing the enclosing Python fixture would remove the bookkeeping being measured,
so `bench_moe.compare` is not used for this host-dependent mechanism; its common
bootstrap and duration-enforced `paired_timing` protocol are reused.

This is a synthetic runner fixture, not full-server or TP8/EP8 validation. No GPU
measurements or official checks have been performed for this artifact. Kill on
incorrect output/padding, missing copy removal, bookkeeping regression, or lack of
repeatable enclosing benefit. Full DFlash acceptance and collective integration
still require the official eight-GPU check.
