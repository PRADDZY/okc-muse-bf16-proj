# S009-run2: rejected before timing

Decision: stop S009 for this round. The one permitted correctness repair was
used for CUDA NaN canonicalization. No further candidate edits or GPU run
follow from this diagnosis.

The exact failed patch and source manifest are retained as
`candidate.patch.diff` and `source-manifest.json`. Patch SHA256:
`d570d853e445de0ef83e2785f24f9ca3b75e4c37e057afb07824d18527edac1d`.

## Measured facts

- The device was H200, with Torch 2.14.1+cu130 and Triton 3.8.0; seed 1301.
- All 65,536 BF16-to-FP8 patterns passed byte-for-byte against CUDA Torch.
  Recorded positive and negative NaN samples both produced `0x7f` on both sides.
- All eight unchanged default-policy cases passed: BF16/FP8 cache dtypes,
  RoPE/no-RoPE, and token counts 7/57.
- The subsequent ungraphed stage check failed at `bench_fa3.py:446`, inside
  `AttentionCase.check(attention=False)`, at its combined exactness assertion.
- That call had attention disabled. This is a **pre-attention Q/K/cache
  mismatch**, not a measured FA3 output mismatch.
- The report did not identify the failing token count, full/SWA choice,
  RoPE choice, differing tensor, mismatch count, or differing values.
  It also did not record how many earlier configurations in that loop passed.
- No timing cases completed. No speedup or serving-score conclusion is valid.
  Official quota use was zero and remaining sandboxes were zero after cleanup.

Evidence: `session-1.json`, `session-1.log`, and the enclosing
`../S009-run2.json` run record in the main campaign results.

## What source inspection establishes

The missing-no-RoPE-BF16-rounding hypothesis is ruled out at source level.
The stock kernel line

```python
if FP8_KV_STORE:
    x = x.to(QKV.dtype.element_ty).to(tl.float32)
```

is outside the `HAS_ROPE` branch and remains in the candidate. S009 sets
`FP8_KV_STORE=True` for the admitted FP8 store. It therefore explicitly
rounds through BF16 even without RoPE. This is source evidence, not proof of
the exact generated instruction sequence.

The passing default-policy tests use `HAS_KV_STORE=True` on both the stock
and candidate side. Both therefore group 20 Q/K/V heads per token. They do
not validate equivalence of the unfused QK path against the fused store path.

The failed stage comparison uses stock QK-only grouping of 18 heads per token
versus candidate Q/K/V grouping of 20. S009 retains the original QK row count
when selecting `BLOCK_M` and warp count, but changes the grid, per-token row
grouping, masks and epilogue dataflow. Matching those launch parameters does
not prove identical compiler reduction/RoPE arithmetic.

## Remaining hypotheses, not findings

Changed row grouping or epilogue lowering could have changed floating-point
instruction ordering or rounding. Cache addressing, padding, or another stage
integration difference also remains possible. The combined assertion cannot
distinguish those causes. No generated code or tensor-specific failure bytes
were captured, so the actual cause is **unknown**.

This postmortem makes no further optimization proposal. It records the failed
candidate without weakening the exactness requirement or spending another run.
