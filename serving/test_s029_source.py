"""CPU contracts for S029: execute the real pack functions with a NumPy shim.

This does not certify CUDA arithmetic, WGMMA subnormals, Torch dispatch, or speed.
The GPU harness must independently roundtrip the actual Torch-produced layout.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from serving import build_s029 as build
from serving.marlin_operand_reference import (
    bf16_mul_bits, bf16_to_float32, fp8_e4m3fn_to_float64,
    marlin_fragment_bits, process_nvfp4_scale_bytes_reference,
    unpermute_marlin_scale_bytes,
)


FP8 = object()


class Tensor(np.ndarray):
    """Only the integer/FP16 tensor subset used by the unchanged upstream pack."""
    @property
    def device(self):
        return None

    def to(self, dtype):
        return tensor(np.asarray(self).astype(dtype))

    def contiguous(self):
        return tensor(np.ascontiguousarray(self))

    def view(self, *args, **kwargs):
        if args == (FP8,):
            return Float8View(self)
        if len(args) == 1 and isinstance(args[0], type):
            return np.ndarray.view(self, *args, **kwargs)
        return self.reshape(*args)

    def index_select(self, dim, indices):
        return tensor(np.take(self, np.asarray(indices), axis=dim))

    def permute(self, *dims):
        return tensor(self.transpose(dims))


class Float8View:
    def __init__(self, raw):
        self.raw = raw

    def to(self, dtype):
        return tensor(fp8_e4m3fn_to_float64(self.raw).astype(dtype))


def tensor(value):
    return np.asarray(value).view(Tensor)


def pack_functions():
    source = build.pack_source(build.upstream(build.PACK))
    tree = ast.parse(source)
    names = {"kperm_index", "_scale_code", "_decode4_layout", "_pack_one"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    for node in nodes:
        for argument in node.args.args:
            argument.annotation = None
        node.returns = None
    positions = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == "_POS" for t in node.targets))
    scope = {
        "_POS": ast.literal_eval(positions),
        "torch": SimpleNamespace(
            int64=np.int64, int32=np.int32, int16=np.int16, uint8=np.uint8,
            float16=np.float16, float8_e4m3fn=FP8,
            arange=lambda n, device=None: tensor(np.arange(n)),
            zeros_like=lambda value: tensor(np.zeros_like(value)),
            stack=lambda values, dim: tensor(np.stack(values, axis=dim)),
            where=lambda c, a, b: tensor(np.where(c, a, b)),
        ),
    }
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    exec(compile(module, "S029 exported pack functions", "exec"), scope)
    return scope


class S029Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pack = pack_functions()

    def test_kperm_is_bijection_and_mma_group_scale_consistent(self):
        actual = np.asarray(self.pack["kperm_index"](4096))
        np.testing.assert_array_equal(np.sort(actual), np.arange(4096))
        p = np.arange(4096)
        expected = p // 64 * 64 + 16 * ((p // 2) % 4) + 4 * ((p % 64) // 16) + 2 * ((p // 8) % 2) + p % 2
        np.testing.assert_array_equal(actual, expected)

    def test_all_nonnegative_finite_fp8_scales_match_independent_marlin(self):
        raw = np.arange(127, dtype=np.uint8)
        actual = self.pack["_scale_code"](tensor(raw))
        expanded = np.resize(raw, (256, 16))
        processed = process_nvfp4_scale_bytes_reference(expanded)
        logical = unpermute_marlin_scale_bytes(processed, 256, 256)
        np.testing.assert_array_equal(np.resize(actual, logical.shape), logical)

    def test_real_pack_code_and_scale_addresses_match_each_logical_element(self):
        rng = np.random.default_rng(2901)
        n, k = 512, 256
        codes = rng.integers(0, 16, (n, k), dtype=np.uint8)
        raw_scales = rng.integers(0, 127, (n, k // 16), dtype=np.uint8)
        # Include all signed codes under zero scales: upstream masking lost -0.
        raw_scales[:16, 0] = 0
        codes[:16, :16] = np.arange(16, dtype=np.uint8)[:, None]
        checkpoint = codes[:, ::2] | (codes[:, 1::2] << 4)
        packed = tensor(np.empty((n // 256, k // 64, 16, 576), dtype=np.uint8))
        self.pack["_pack_one"](tensor(checkpoint), tensor(raw_scales), packed)
        words = np.ascontiguousarray(packed[..., :512]).view(np.uint32).reshape(n // 256, k // 64, 16, 128)
        # Independent address reconstruction from the MMA row/lane mapping.
        ni, ki = np.indices((n, k))
        group, tile, rr, lane_group = ni // 256, ni // 16 % 16, ni // 8 % 2, ni % 8
        chunk, q, kk, half, j = ki // 64, ki % 64 // 16, ki % 16 // 4, ki % 4 // 2, ki % 2
        word = words[group, chunk, tile, (4 * lane_group + q) * 4 + kk]
        pos = np.asarray(self.pack["_POS"])[2 * half + rr, j]
        actual_codes = sum(((word >> pos[..., bit]) & 1) << bit for bit in range(4)).astype(np.uint8)
        actual_scales = packed[group, chunk, tile, 512 + (4 * lane_group + q) * 2 + rr]
        expected_scales = unpermute_marlin_scale_bytes(
            process_nvfp4_scale_bytes_reference(raw_scales), k, n)
        expected_scales = np.repeat(expected_scales, 16, axis=1)
        np.testing.assert_array_equal(actual_codes, codes)
        np.testing.assert_array_equal(actual_scales, expected_scales)
        # Independently reconstruct the C++ bit fields and BF16 product.
        c, s = actual_codes.astype(np.uint16), actual_scales.astype(np.uint16)
        b_bits = ((c & 8) << 12) | ((c & 7) << 6)
        s_bits = ((s & 128) << 7) | ((s & 127) << 4)
        np.testing.assert_array_equal(bf16_mul_bits(b_bits, s_bits),
                                      marlin_fragment_bits(codes, expected_scales))
        self.assertEqual(int(bf16_mul_bits(b_bits, s_bits)[8, 0]), 0x8000)

    def test_all_compute_paths_share_the_repaired_rounding_boundaries(self):
        source = build.kernel_source(build.upstream(build.KERNEL))
        self.assertEqual(source.count("stage_tile<AW>(acc,"), 2)
        self.assertEqual(source.count("copy_out(s_tl"), 2)
        self.assertNotIn("9.223372036854775808e18f", source)
        self.assertNotIn("__bfloat162float(__float2bfloat16(__fdividef", source)
        self.assertIn("__hmul2(__floats2bfloat162_rn(a, b), sc)", source)
        self.assertIn("const float sl = __fdividef(gv, 1.f + __expf(-gv));", source)
        self.assertIn("o[x] = __float2bfloat16(sl * __bfloat162float(up[x]));", source)

    def test_export_keeps_parent_and_installs_build_guard(self):
        target = build.ROOT / "candidates" / build.NAME
        manifest = json.loads((target / "manifest.json").read_text())
        patch = (target / "patch.diff").read_bytes()
        self.assertEqual(hashlib.sha256(patch).hexdigest(), manifest["patch_sha256"])
        self.assertLess(len(patch), 400_000)
        parent, _ = build.parent_updates()
        for path, source in parent.items():
            if path != build.MUSE:
                self.assertEqual((build.STAGED / path).read_text(encoding="utf-8"), source)
        loader = (build.STAGED / build.LOADER).read_text()
        self.assertLess(loader.index("post_build(library)"), loader.index("module = _load(library)"))
        op = (build.STAGED / build.OP).read_text()
        self.assertIn("post_build=require_no_rs_wgmma_hazard", op)


if __name__ == "__main__":
    unittest.main()
