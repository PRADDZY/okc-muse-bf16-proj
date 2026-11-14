# S009-run1 cast failure and one scoped repair

Failed patch SHA256:
`8de46cdc60d6df80be0b1c2d7cc7b8dc5d33c6726981fa42560e9224b7d4d220`.
The exact failed patch and source hashes are retained in `candidate.patch.diff`
and `source-manifest.json` beside this note.

Run 1 used Torch 2.14.1+cu130 and Triton 3.8.0 on H200. It failed the first
exhaustive BF16 conversion gate, before timing. The log recorded its first
16 mismatch indices, 65409–65424 (`0xff81`–`0xff90`, negative BF16 NaNs).
It did not record the complete mismatch count or expected/actual bytes.
No performance result exists from that run.

Authenticated inspection of
[pinned PyTorch CUDA Copy.cu](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/cuda/Copy.cu#L71-L89)
shows that CUDA 13 and SM >= 89 use
`__nv_cvt_bfloat16raw_to_fp8(..., __NV_SATFINITE, __NV_E4M3)`.
This bypasses the generic Float8_e4m3fn header whose scalar implementation
preserves NaN sign. The observed failure begins exactly at negative NaNs,
consistent with the CUDA intrinsic's canonical positive NaN behavior.

The repair changes the explicit NaN result from sign-preserving `0x7f/0xff`
to canonical `0x7f`. Finite values, infinities, RMS reduction, BF16 rounding,
RoPE, cache mapping, launch configuration and admission remain unchanged.
The repaired exhaustive gate writes all input/expected/actual mismatch hex
rows to the report before raising; positive/negative NaN sample bytes are
also recorded when it passes. Another arithmetic/cast failure rejects this
candidate family; this repair is not evidence of a speedup or serving result.
