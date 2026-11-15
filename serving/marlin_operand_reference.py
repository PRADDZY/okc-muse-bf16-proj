"""CPU reference for the pinned NVFP4 Marlin *internal* BF16 operands.

This is benchmark support, not a serving implementation or a hardware MMA oracle.
Sources in pinned SGLang 297e54fd:
  kernels/jit/csrc/gemm/marlin/gptq_marlin_repack.cuh
  kernels/jit/csrc/gemm/marlin/dequant.h
  srt/layers/quantization/marlin_utils{,_fp4}.py

The processed scale buffer contains encoded bit fields, NOT ordinary FP8 values.
The global scale is deliberately excluded from the reconstructed operands. Marlin
rounds the FP32 accumulator to BF16 before its BF16 global-scale multiplication.

Only the non-act-order, group-size-16, BF16 NVFP4 path is represented. Layout
functions accept a single expert and return logical [N, K] or [N, K/16] arrays.
MMA/WGMMA subnormal handling and summation order require GPU validation; see
https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-instructions-wgmma-mma
"""

from __future__ import annotations

import math
import numpy as np


def _check_shape(size_k: int, size_n: int) -> None:
    if size_k <= 0 or size_k % 16 or size_n <= 0 or size_n % 64:
        raise ValueError("The non-permuted Marlin tile requires K % 16 == 0 and N % 64 == 0")


def bf16_to_float32(bits) -> np.ndarray:
    """Expand raw BF16 bits without performing floating-point arithmetic."""
    words = np.asarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return words.view(np.float32)


def float_to_bf16_bits(values) -> np.ndarray:
    """Round binary64 inputs directly to BF16, ties to even, with gradual underflow.

    Avoid casting through FP32: that can double-round a BF16 subnormal product.
    Exact products of two BF16 values fit in binary64, including underflow cases.
    NaN payloads are canonicalized; signed zero and infinity are retained.
    """
    values = np.asarray(values, dtype=np.float64)
    sign = np.where(np.signbit(values), 0x8000, 0).astype(np.uint16)
    absolute = np.abs(values)
    finite = np.isfinite(absolute)
    safe = np.where(finite & (absolute != 0), absolute, 1.0)
    _, exponent = np.frexp(safe)
    exponent = exponent.astype(np.int32) - 1
    normal = exponent >= -126
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        significand = np.rint(np.ldexp(safe, 7 - exponent)).astype(np.int64)
        carry = significand == 256
        normal_bits = ((exponent + 127 + carry.astype(np.int32)) << 7)
        normal_bits += np.where(carry, 0, significand - 128)
        normal_bits = np.where(exponent + carry.astype(np.int32) > 127, 0x7F80, normal_bits)
        subnormal_bits = np.rint(np.ldexp(np.where(normal, 0.0, safe), 133)).astype(np.int64)
    magnitude = np.where(normal, normal_bits, subnormal_bits)
    magnitude = np.where(absolute == 0, 0, magnitude)
    magnitude = np.where(np.isinf(absolute), 0x7F80, magnitude)
    magnitude = np.where(np.isnan(absolute), 0x7FC0, magnitude)
    return sign | magnitude.astype(np.uint16)


def bf16_mul_bits(left, right) -> np.ndarray:
    """IEEE BF16 multiplication with one final BF16 rounding."""
    a = bf16_to_float32(left).astype(np.float64)
    b = bf16_to_float32(right).astype(np.float64)
    with np.errstate(invalid="ignore"):
        return float_to_bf16_bits(a * b)


def marlin_weight_locations(size_k: int, size_n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return packed word indices and nibble shifts for every logical [N,K].

    Inverting the CUDA repacker gives:
      lane = 4*(n % 8) + (k % 8)//2; warp = (n % 64)//16
      nibble = 2*((n % 16)//8) + (k % 16)//8 + 4*(k % 2).
    Each 16x64 tile contains 128 uint32 words, indexed lane*4 + warp.
    """
    _check_shape(size_k, size_n)
    n, k = np.arange(size_n)[:, None], np.arange(size_k)[None, :]
    tile = (k // 16) * (size_n // 64) + n // 64
    word = tile * 128 + (4 * (n % 8) + (k % 8) // 2) * 4 + (n % 64) // 16
    nibble = 2 * ((n % 16) // 8) + (k % 16) // 8 + 4 * (k % 2)
    return word, nibble * 4


def unpack_marlin_codes(packed, size_k: int, size_n: int) -> np.ndarray:
    """Invert packed uint32/int32 Marlin weights to uint8 [N,K] FP4 codes."""
    words = np.asarray(packed).astype(np.uint32, copy=False).reshape(-1)
    if words.size != size_k * size_n // 8:
        raise ValueError("Packed weight size does not match K and N")
    indices, shifts = marlin_weight_locations(size_k, size_n)
    return ((words[indices] >> shifts) & 15).astype(np.uint8)


def pack_marlin_codes_reference(codes) -> np.ndarray:
    """Literal CPU forward repacker, independent of the inverse index formula."""
    codes = np.asarray(codes)
    if codes.ndim != 2:
        raise ValueError("Expected [N,K] codes")
    size_n, size_k = codes.shape
    _check_shape(size_k, size_n)
    if np.any((codes < 0) | (codes > 15)):
        raise ValueError("FP4 codes must fit in four bits")
    output = np.zeros(size_n * size_k // 8, dtype=np.uint32)
    pack_order = (0, 2, 4, 6, 1, 3, 5, 7)
    for kt in range(size_k // 16):
        for nt in range(size_n // 64):
            base = (kt * (size_n // 64) + nt) * 128
            for warp in range(4):
                for lane in range(32):
                    col, row = warp * 16 + lane // 4, (lane % 4) * 2
                    vals = [int(codes[nt * 64 + col + dn, kt * 16 + row + dk])
                            for dn in (0, 8) for dk in (0, 1, 8, 9)]
                    word = sum(vals[source] << (4 * i) for i, source in enumerate(pack_order))
                    output[base + lane * 4 + warp] = word
    return output.reshape(size_k // 16, size_n * 2)


def marlin_scale_locations(size_k: int, size_n: int) -> np.ndarray:
    """Return processed-byte locations for logical group scales [N,K/16]."""
    _check_shape(size_k, size_n)
    n, g = np.arange(size_n)[:, None], np.arange(size_k // 16)[None, :]
    original = g * size_n + n
    if size_k == 16:
        perm = np.array([2 * i + j for i in range(4) for j in (0, 1, 8, 9, 16, 17, 24, 25)])
    else:
        perm = np.array([i + 8 * j for i in range(8) for j in range(8)])
    inverse = np.argsort(perm)
    first = (original // len(perm)) * len(perm) + inverse[original % len(perm)]
    return (first // 4) * 4 + np.array([0, 2, 1, 3])[first % 4]


def unpermute_marlin_scale_bytes(processed, size_k: int, size_n: int) -> np.ndarray:
    """Recover logical [N,K/16] processed bytes; these are NOT FP8 values."""
    scales = np.asarray(processed, dtype=np.uint8).reshape(-1)
    if scales.size != size_n * size_k // 16:
        raise ValueError("Processed scale size does not match K and N")
    return scales[marlin_scale_locations(size_k, size_n)]


def fp8_e4m3fn_to_float64(raw) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.uint8)
    exponent, mantissa = (raw >> 3) & 15, raw & 7
    normal = np.ldexp(1.0 + mantissa.astype(np.float64) / 8, exponent.astype(int) - 7)
    value = np.where(exponent == 0, mantissa.astype(np.float64) * 2.0**-9, normal)
    value = np.where((exponent == 15) & (mantissa == 7), np.nan, value)
    return np.where(raw & 128, -value, value)


def process_nvfp4_scale_bytes_reference(raw_fp8) -> np.ndarray:
    """CPU forward transform of nonnegative finite checkpoint E4M3FN scales.

    Input is raw [N,K/16] E4M3FN bytes; output matches Marlin's [K/16,N]
    processed byte buffer. This follows FP16 conversion, multiplication by128,
    int16 shift, then selection of each high byte (little-endian CUDA).
    """
    raw = np.asarray(raw_fp8, dtype=np.uint8)
    if raw.ndim != 2:
        raise ValueError("Expected [N,K/16] scale bytes")
    size_n, groups = raw.shape
    _check_shape(groups * 16, size_n)
    values = fp8_e4m3fn_to_float64(raw)
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Marlin checkpoint scales must be nonnegative and finite")
    perm = ([i + 8 * j for i in range(8) for j in range(8)] if groups > 1 else
            [2 * i + j for i in range(4) for j in (0, 1, 8, 9, 16, 17, 24, 25)])
    reordered = values.T.reshape(-1, len(perm))[:, perm].reshape(-1, 4)[:, [0, 2, 1, 3]]
    half = (reordered.astype(np.float16) * np.float16(128)).astype(np.float16)
    bits = half.view(np.uint16)
    return (((bits.astype(np.uint32) << 1) >> 8) & 255).astype(np.uint8).reshape(groups, size_n)


def marlin_fragment_bits(codes, processed_scale_bytes) -> np.ndarray:
    """Reproduce dequant<BF162,FE2M1,true>, scale decode, then __hmul2."""
    codes = np.asarray(codes, dtype=np.uint16)
    scales = np.asarray(processed_scale_bytes, dtype=np.uint16)
    if np.any(codes > 15) or np.any(scales > 255):
        raise ValueError("Expected four-bit codes and eight-bit processed scales")
    raw_b = ((codes & 8) << 12) | ((codes & 7) << 6)
    raw_s = ((scales & 128) << 7) | ((scales & 127) << 4)
    return bf16_mul_bits(raw_b, raw_s)


def marlin_operand_bits(packed, processed_scales, size_k: int, size_n: int) -> np.ndarray:
    """Exact internal BF16 weight operand bits, without the global scale."""
    codes = unpack_marlin_codes(packed, size_k, size_n)
    scales = unpermute_marlin_scale_bytes(processed_scales, size_k, size_n)
    return marlin_fragment_bits(codes, np.repeat(scales, 16, axis=1))


def apply_marlin_global_scale(accumulator, global_scale_bits) -> np.ndarray:
    """Match accumulator-to-BF16 rounding followed by BF16 scale multiplication."""
    return bf16_mul_bits(float_to_bf16_bits(accumulator), global_scale_bits)


def dot_fp32_diagnostic(a_bits, b_bits, *, ftz_inputs=False, ftz_products=False,
                        ftz_accumulator=False) -> np.float32:
    """Sequential FP32 FMA diagnostic, NOT an MMA/WGMMA summation emulator.

    FTZ alternatives expose sensitivity; PTX does not specify which alternative
    any tensor-core implementation chooses. Product flushing is modeled before
    addition; otherwise one binary64-exact BF16 product is added then rounded.
    """
    a, b = np.broadcast_arrays(bf16_to_float32(a_bits), bf16_to_float32(b_bits))
    minimum = float(np.finfo(np.float32).tiny)
    acc = np.float32(0)
    for left, right in zip(a.reshape(-1), b.reshape(-1)):
        left, right = float(left), float(right)
        if ftz_inputs:
            left = math.copysign(0.0, left) if abs(left) < minimum else left
            right = math.copysign(0.0, right) if abs(right) < minimum else right
        product = left * right
        if ftz_products and abs(product) < minimum:
            product = math.copysign(0.0, product)
        acc = np.float32(float(acc) + product)
        if ftz_accumulator and abs(float(acc)) < minimum:
            acc = np.float32(math.copysign(0.0, float(acc)))
    return acc


def underflow_probe() -> dict:
    """A normal-BF16-input fixture where FP32 FTZ changes the final output."""
    a = np.full(4096, float_to_bf16_bits(2.0**-8), dtype=np.uint16)
    b = np.full(4096, marlin_fragment_bits(1, 0xB0), dtype=np.uint16)
    scale = float_to_bf16_bits(2.0**119)
    gradual = dot_fp32_diagnostic(a, b)
    flushed = dot_fp32_diagnostic(a, b, ftz_accumulator=True)
    sparse_a = np.zeros_like(a)
    sparse_a[0] = a[0]
    sparse_gradual = dot_fp32_diagnostic(sparse_a, b)
    sparse_flushed = dot_fp32_diagnostic(sparse_a, b, ftz_accumulator=True)
    return {
        "a": float(bf16_to_float32(a[0])),
        "b": float(bf16_to_float32(b[0])),
        "k": int(a.size),
        "product": float(bf16_to_float32(a[0])) * float(bf16_to_float32(b[0])),
        "fp32_min_normal": float(np.finfo(np.float32).tiny),
        "gradual_accumulator": float(gradual),
        "ftz_accumulator": float(flushed),
        "gradual_final": float(bf16_to_float32(apply_marlin_global_scale(gradual, scale))),
        "ftz_final": float(bf16_to_float32(apply_marlin_global_scale(flushed, scale))),
        "one_nonzero_activation_gradual_final": float(
            bf16_to_float32(apply_marlin_global_scale(sparse_gradual, scale))),
        "one_nonzero_activation_ftz_final": float(
            bf16_to_float32(apply_marlin_global_scale(sparse_flushed, scale))),
        "conclusion": "Hardware MMA versus WGMMA must be tested; CPU cannot certify equivalence.",
    }


if __name__ == "__main__":
    import json
    print(json.dumps(underflow_probe(), indent=2))
