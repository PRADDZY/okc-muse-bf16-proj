# S023 BF16 finalize

Parent: protected S007 (`8c365412a0dc25821509619924f4a1f97e2288acb21de53e0b8708b9ddeb82b2`).
Only the small-token Torch fallback in `muse_spark_post_expert_finalize_triton.py`
changes relative to that parent. The existing Triton kernel, its precision,
signature, inactive-slot handling and `round_product` behavior stay identical.
This follows the source change in upstream PR 50802; no upstream performance
claim is treated as a measurement of this artifact.

The pinned target config excludes layers 0 and 61 from NVFP4. Their Hopper
implementation calls this finalize helper without slot IDs, reaching the removed
fallback for fewer than 32 tokens. The other 60 expert layers are NVFP4; this
change does not imply a similar gain across all 62 layers.

`python -m serving.build_s023` reconstructs the exact parent and exports through
`build_candidates.export`. It does not alter the shared SGLang checkout.

GPU protocol (execution owned by the coordinating controller):

- Two fresh processes, seeds 1301 and 1302, on one H200.
- Independent synthetic fixtures for the geometry of layers 0 and 61: EP8 rank
  2, 32 local experts of 256, hidden/intermediate 4096, top-k 8. No collectives.
- Complete local expert path: mapping, production alignment, gate/up GEMM,
  SiLU, down GEMM, post-expert norm and weighted reduction. Router, pooler,
  unpooler and server scheduling are outside this measurement.
- Tokens 1, 4, 8, 16, 31, 32, 33, 64 with mixed, concentrated, all-local and
  inactive routing. Inputs change between paired blocks.
- Thirty AB/BA graph timing pairs, each member at least 20 ms. Independent
  parent A/A graph controls at 1, 8, 31 and 32 tokens for both fixtures.
- Exact input/shape/dtype/inactive-route checks, repeated unchanged GEMM output,
  candidate batch invariance, and unchanged >=32, explicit-ID and product-rounding
  controls. Changed arithmetic uses the pinned finalize unit test's declared
  `rtol=0.02, atol=0.02` against an independent FP32 reference. FP64 errors and
  BF16 ULP distances are reported separately. This tolerance does not establish
  official greedy-token agreement.

Required uploaded harness files: `bench_bf16_finalize.py`, `bench_moe.py`,
`bench_workspace.py`, `paired_timing.py`, plus the standard `setup_experiment.py`.
The manifest requests preservation of the unchanged BF16 module as a reference.
The controller must register family `bf16_finalize` as one GPU, no trace, and
upload the workspace helper. It provides the two-process orchestration.

CPU verification: `python -m unittest serving.test_bf16_finalize -v` and
`python -m py_compile serving/build_s023.py serving/bench_bf16_finalize.py
serving/test_bf16_finalize.py`. GPU results remain untested until the controller
runs this artifact. There is no service speedup estimate or official score.
