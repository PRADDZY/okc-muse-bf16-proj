"""Independent layout and bit-arithmetic checks; no Torch, CUDA or model data."""

import ast
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import struct
from types import SimpleNamespace
import unittest
from fractions import Fraction

import numpy as np

from marlin_operand_reference import (
    apply_marlin_global_scale, bf16_mul_bits, bf16_to_float32,
    dot_fp32_diagnostic, float_to_bf16_bits, fp8_e4m3fn_to_float64,
    marlin_fragment_bits, marlin_operand_bits, marlin_weight_locations,
    pack_marlin_codes_reference, process_nvfp4_scale_bytes_reference,
    underflow_probe, unpack_marlin_codes, unpermute_marlin_scale_bytes,
)


def _scalar_bf16(bits):
    return struct.unpack(">f", struct.pack(">I", int(bits) << 16))[0]


@lru_cache(maxsize=1)
def _production_decoder_source():
    """Read the exact exported new source file without importing Torch/Triton."""
    root = Path(__file__).parent / "candidates/S019-prefill-grouped"
    path = "python/sglang/kernels/ops/moe/marlin_prefill.py"
    manifest = json.loads((root / "manifest.json").read_text())
    patch = (root / "patch.diff").read_bytes()
    if hashlib.sha256(patch).hexdigest() != manifest["patch_sha256"]:
        raise AssertionError("S019 patch identity differs from its manifest")
    header = "diff --git a/" + path + " b/" + path + "\n"
    section = patch.decode().split(header, 1)[1].split("diff --git ", 1)[0]
    if "new file mode" not in section:
        raise AssertionError("Expected new standalone decoder source")
    source = "".join(line[1:] for line in section.splitlines(True)
                     if line.startswith("+") and not line.startswith("+++"))
    entry = next(entry for entry in manifest["files"] if entry["path"] == path)
    if hashlib.sha256(source.encode()).hexdigest() != entry["candidate_sha256"]:
        raise AssertionError("Extracted decoder source identity differs")
    return source


def _source_function(source, name, namespace):
    node = next(node for node in ast.parse(source).body
                if isinstance(node, ast.FunctionDef) and node.name == name)
    node.decorator_list = []
    for argument in node.args.args:
        argument.annotation = None
    node.returns = None
    scope = dict(namespace)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])),
                 "exported_source_cpu_check", "exec"), scope)
    return scope[name]


class _DecodeTensor:
    def __init__(self, shape, dtype, *, device="cuda:0", cuda=True, contiguous=True):
        self.shape, self.dtype = shape, dtype
        self.ndim = len(shape)
        self.device, self.is_cuda = device, cuda
        self.contiguous_value = contiguous

    def is_contiguous(self):
        return self.contiguous_value

    def view(self, dtype):
        return _DecodeTensor(self.shape, dtype, device=self.device)


def _fraction_bf16_rne(value):
    """Scalar exact-rational oracle, independent of NumPy frexp rounding."""
    sign = 0x8000 if value < 0 else 0
    value = abs(value)
    if not value:
        return sign
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    if value < Fraction(2) ** exponent:
        exponent -= 1
    step = Fraction(2) ** max(exponent - 7, -133)
    q, remainder = divmod(value / step, 1)
    q = int(q)
    if remainder > Fraction(1, 2) or (remainder == Fraction(1, 2) and q % 2):
        q += 1
    if exponent < -126:
        return sign | q
    if q == 256:
        exponent, q = exponent + 1, 128
    if exponent > 127:
        return sign | 0x7F80
    return sign | ((exponent + 127) << 7) | (q - 128)


def _pack_using_upstream_test_permutation(codes):
    """Third route, from pinned test_marlin_utils.py's tensor permutation."""
    n, k = codes.shape
    perms = []
    for i in range(32):
        one = [16 * row + i // 4 + 8 * block
               for block in (0, 1)
               for row in (2*(i % 4), 2*(i % 4)+1, 2*(i % 4+4), 2*(i % 4+4)+1)]
        for j in range(4):
            perms.extend(p + 256*j for p in one)
    perms = np.array(perms).reshape(-1, 8)[:, [0, 2, 4, 6, 1, 3, 5, 7]].ravel()
    q = codes.T.reshape(k//16, 16, n//16, 16).transpose(0, 2, 1, 3)
    q = q.reshape(k//16, n*16).reshape(-1, 1024)[:, perms].reshape(k//16, n*16)
    words = np.zeros((k//16, n*2), dtype=np.uint32)
    for pos in range(8):
        words |= q[:, pos::8].astype(np.uint32) << (4*pos)
    return words


class OperandReferenceTests(unittest.TestCase):
    def test_bf16_all_finite_values_round_trip(self):
        bits = np.arange(65536, dtype=np.uint16)
        finite = (bits & 0x7F80) != 0x7F80
        np.testing.assert_array_equal(float_to_bf16_bits(bf16_to_float32(bits[finite])), bits[finite])

    def test_bf16_rounding_edges(self):
        cases = [(0.0, 0), (-0.0, 0x8000), (2.0**-134, 0),
                 (3*2.0**-134, 2), (2.0**-133, 1), (2.0**-126, 0x80),
                 (1+2.0**-8, 0x3F80), (1+3*2.0**-8, 0x3F82),
                 (float("inf"), 0x7F80), (-float("inf"), 0xFF80)]
        for value, expected in cases:
            self.assertEqual(int(float_to_bf16_bits(value)), expected)
        self.assertEqual(int(float_to_bf16_bits(float("nan"))) & 0x7FFF, 0x7FC0)

    def test_three_independent_layout_paths_and_signed_storage(self):
        rng = np.random.default_rng(808)
        for n, k in ((64, 16), (128, 32), (192, 80), (256, 64)):
            codes = rng.integers(0, 16, (n, k), dtype=np.uint8)
            packed = pack_marlin_codes_reference(codes)
            np.testing.assert_array_equal(packed, _pack_using_upstream_test_permutation(codes))
            np.testing.assert_array_equal(unpack_marlin_codes(packed.view(np.int32), k, n), codes)
            words, shifts = marlin_weight_locations(k, n)
            positions = words * 8 + shifts // 4
            np.testing.assert_array_equal(np.sort(positions.ravel()), np.arange(n*k))

    def test_scale_layout_and_known_processed_values(self):
        rng = np.random.default_rng(99)
        for n, groups in ((64, 1), (128, 4), (192, 5)):
            raw = rng.integers(0, 127, (n, groups), dtype=np.uint8)
            processed = process_nvfp4_scale_bytes_reference(raw)
            decoded = unpermute_marlin_scale_bytes(processed, groups*16, n)
            for row in range(n):
                for group in range(groups):
                    value = float(fp8_e4m3fn_to_float64(raw[row, group]))
                    half_bits = struct.unpack("<H", struct.pack("<e", value*128))[0]
                    self.assertEqual(int(decoded[row, group]), ((half_bits << 1) >> 8) & 255)
        known = np.full((64, 2), 0x38, dtype=np.uint8)  # E4M3FN 1.0
        self.assertTrue(np.all(process_nvfp4_scale_bytes_reference(known) == 0xB0))

    def test_all_codes_and_all_processed_scale_bytes_exact(self):
        codes, scales = np.arange(16)[:, None], np.arange(256)[None, :]
        actual = marlin_fragment_bits(codes, scales)
        # This encoding yields zero or normal BF16 B operands. The meaningful
        # tensor-core underflow concern is products/accumulation, not B inputs.
        self.assertFalse(np.any(((actual & 0x7F80) == 0) & ((actual & 0x7F) != 0)))
        for code in range(16):
            for scale in range(256):
                # Direct bit masks from two independent CUDA fragment slots.
                q = code << 12
                b_bits = ((q & 0x80008000) | ((q & 0x70007000) >> 6)) & 0xFFFF
                q = scale << 8
                s_bits = (((q & 0x80008000) >> 1) | ((q & 0x7F007F00) >> 4)) & 0xFFFF
                left, right = _scalar_bf16(b_bits), _scalar_bf16(s_bits)
                expected = _fraction_bf16_rne(Fraction(left) * Fraction(right))
                if left == 0 or right == 0:
                    expected = (b_bits ^ s_bits) & 0x8000
                elif expected == 0 and math.copysign(1, left*right) < 0:
                    expected = 0x8000
                self.assertEqual(int(actual[code, scale]), expected, (code, scale))

    def test_all_checkpoint_scales_and_all_codes_composed(self):
        raw = np.tile(np.arange(127, dtype=np.uint8), (64, 1))
        codes = np.tile(np.arange(raw.shape[1]*16, dtype=np.uint32) % 16, (64, 1)).astype(np.uint8)
        packed = pack_marlin_codes_reference(codes)
        scales = process_nvfp4_scale_bytes_reference(raw)
        bits = marlin_operand_bits(packed, scales, codes.shape[1], 64)
        logical = unpermute_marlin_scale_bytes(scales, codes.shape[1], 64)
        expected = marlin_fragment_bits(codes, np.repeat(logical, 16, axis=1))
        np.testing.assert_array_equal(bits, expected)
        # Normalizing the encoded scale as ordinary FP8 is incorrect.
        self.assertEqual(int(logical[0, 56]), 0xB0)

    def test_signed_zero_and_tiny_scale_are_not_algebraically_replaced(self):
        self.assertEqual(int(marlin_fragment_bits(8, 0xB0)), 0x8000)
        self.assertEqual(int(marlin_fragment_bits(9, 0)), 0x8000)
        # E4M3FN minimum positive scale is processed to0x68, not numeric0.25 BF16.
        raw = np.full((64, 2), 1, dtype=np.uint8)
        self.assertTrue(np.all(process_nvfp4_scale_bytes_reference(raw) == 0x68))
        self.assertEqual(int(marlin_fragment_bits(7, 0x68)), 0)
        self.assertNotEqual(float(bf16_to_float32(marlin_fragment_bits(1, 0xB0))), 0)

    def test_global_scale_stays_after_bf16_rounding(self):
        acc, scale = 1.00390625, float_to_bf16_bits(1.0078125)
        result = apply_marlin_global_scale(acc, scale)
        folded = float_to_bf16_bits(acc * float(bf16_to_float32(scale)))
        self.assertNotEqual(int(result), int(folded))

    def test_fp32_ftz_is_a_material_gpu_validation_requirement(self):
        probe = underflow_probe()
        self.assertLess(probe["product"], probe["fp32_min_normal"])
        self.assertGreaterEqual(probe["b"], probe["fp32_min_normal"])
        self.assertEqual(probe["gradual_final"], 8.0)
        self.assertEqual(probe["ftz_final"], 0.0)
        self.assertEqual(probe["one_nonzero_activation_gradual_final"], 2.0**-9)
        self.assertEqual(probe["one_nonzero_activation_ftz_final"], 0.0)
        a = np.full(4096, float_to_bf16_bits(2.0**-8), dtype=np.uint16)
        b = np.full(4096, marlin_fragment_bits(1, 0xB0), dtype=np.uint16)
        self.assertEqual(float(dot_fp32_diagnostic(a, b, ftz_products=True)), 0.0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            unpack_marlin_codes(np.zeros(1, dtype=np.uint32), 16, 64)
        with self.assertRaises(ValueError):
            pack_marlin_codes_reference(np.zeros((63, 16), dtype=np.uint8))
        for raw in (0x7F, 0xFF, 0xB8):
            with self.assertRaises(ValueError):
                process_nvfp4_scale_bytes_reference(np.full((64, 2), raw, dtype=np.uint8))

    def test_production_scale_index_inverts_independent_forward_permutation(self):
        index = _source_function(_production_decoder_source(), "_marlin_scale_index", {})
        for n, k in ((64, 16), (320, 16), (128, 32), (320, 128), (256, 4096)):
            # Forward permutation from pinned get_scale_perms; this does not use
            # marlin_scale_locations or the production inverse index algebra.
            perm = ([i + 8*j for i in range(8) for j in range(8)] if k > 16 else
                    [2*i + j for i in range(4) for j in (0, 1, 8, 9, 16, 17, 24, 25)])
            logical = np.arange(n * (k // 16), dtype=np.int64)
            packed = logical.reshape(-1, len(perm))[:, perm]
            packed = packed.reshape(-1, 4)[:, [0, 2, 1, 3]].reshape(-1)
            rows = np.arange(n)[:, None]
            cols = np.arange(0, k, 16)[None, :]
            locations = index(rows, cols, n, k)
            np.testing.assert_array_equal(packed[locations], cols // 16 * n + rows)
        self.assertEqual(index(1, 0, 64, 16), 2)
        self.assertEqual(index(1, 0, 64, 32), 8)

    def test_production_decoder_rejects_bad_metadata_before_launch(self):
        calls = []
        class Kernel:
            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    calls.append((grid, args, kwargs))
                return launch
        torch = SimpleNamespace(int32="int32", uint8="uint8", float8_e4m3fn="fp8", bfloat16="bf16")
        decode = _source_function(_production_decoder_source(), "decode_marlin_bf16", {
            "torch": torch, "triton": SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b),
            "_decode_marlin_bf16": Kernel(),
        })
        q = _DecodeTensor((3, 1, 128), "int32")
        scales = _DecodeTensor((3, 1, 64), "fp8")
        out = _DecodeTensor((1, 64, 16), "bf16")
        decode(q, scales, out, 2)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], (1, 1))
        self.assertEqual(calls[0][1][5], 2)
        invalid = [
            (q, scales, out, -1), (q, scales, out, 3), (q, scales, out, 1.0),
            (q, scales, _DecodeTensor((0, 64, 16), "bf16"), 0),
            (q, _DecodeTensor((2, 1, 64), "fp8"), out, 0),
            (_DecodeTensor((3, 1, 128), "int64"), scales, out, 0),
            (q, _DecodeTensor((3, 1, 64), "fp16"), out, 0),
            (q, scales, _DecodeTensor((1, 64, 16), "fp16"), 0),
            (q, scales, _DecodeTensor((1, 64, 16), "bf16", cuda=False), 0),
            (q, _DecodeTensor((3, 1, 64), "fp8", device="cuda:1"), out, 0),
            (q, scales, _DecodeTensor((1, 64, 16), "bf16", contiguous=False), 0),
            (_DecodeTensor((3, 128), "int32"), scales, out, 0),
            (q, scales, _DecodeTensor((1, 0, 16), "bf16"), 0),
        ]
        for arguments in invalid:
            with self.assertRaises(ValueError):
                decode(*arguments)
        self.assertEqual(len(calls), 1, "invalid metadata reached GPU launch")

    def test_window_mapping_oracle_catches_owner_and_padding_corruption(self):
        source = Path(__file__).with_name("bench_prefill.py").read_text()
        certify = _source_function(source, "certify_pair_mapping", {"np": np})
        ids = np.array([-1, 8, 9, 8, 23, 16, 8])
        counts = np.zeros(32, dtype=np.int64)
        counts[[8, 9, 16, 23]] = [3, 1, 1, 1]
        offsets = np.array([0] * 9 + [128] + [256] * 7 + [384] * 7 + [512] * 9)
        mapping = np.array([-1, 2, 128, 0, 384, 256, 1])
        self.assertEqual(certify(ids, mapping, counts, offsets, 128), 6)
        for slot, row in ((1, 1), (1, 3), (1, 128), (0, 0)):
            bad = mapping.copy()
            bad[slot] = row
            with self.assertRaises(AssertionError):
                certify(ids, bad, counts, offsets, 128)
        bad_counts = counts.copy()
        bad_counts[8] += 1
        with self.assertRaises(AssertionError):
            certify(ids, mapping, bad_counts, offsets, 128)
        bad_offsets = offsets.copy()
        bad_offsets[-1] += 128
        with self.assertRaises(AssertionError):
            certify(ids, mapping, counts, bad_offsets, 128)

    def test_prepared_windows_keep_cute_offset_pointers_aligned(self):
        tree = ast.parse(_production_decoder_source())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MarlinPrefillFC1")
        init = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
        start = next(i for i, node in enumerate(init.body) if isinstance(node, ast.Assign)
                     and ast.unparse(node.targets[0]) == "self.window")
        end = next(i for i in range(start + 1, len(init.body)) if isinstance(init.body[i], ast.Assign))
        wrapper = ast.parse("def select(self, window):\n    pass\n").body[0]
        wrapper.body = init.body[start:end]
        namespace = {}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])),
                     "exported_window_validation", "exec"), namespace)
        for experts, window in ((1, 8), (2, 8), (3, 8), (32, 4), (32, 8), (32, 32)):
            namespace["select"](SimpleNamespace(e=experts), window)
        for experts, window in ((32, 1), (32, 2), (32, 6)):
            with self.assertRaises(ValueError):
                namespace["select"](SimpleNamespace(e=experts), window)


if __name__ == "__main__":
    unittest.main()
