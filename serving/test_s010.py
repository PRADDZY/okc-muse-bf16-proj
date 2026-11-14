"""CPU checks for S010's layout admission and unchanged numerical body."""
import ast
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest

from serving import build_candidates as build
from serving.build_s010 import KERNEL, WORKER, updates


class Tensor:
    def __init__(self, shape, dtype, device, contiguous=True):
        self.shape, self.dtype, self.device = shape, dtype, device
        self.ndim, self.contiguous = len(shape), contiguous

    def numel(self):
        value = 1
        for dim in self.shape:
            value *= dim
        return value

    def is_contiguous(self):
        return self.contiguous


class Pool:
    pass


class S010AdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (build.SOURCE / ".git").exists():
            build.SOURCE = Path(__file__).resolve().parents[2] / "okc-serving/serving/sglang"
        cls.changed = updates()
        cls.original = build.stock(KERNEL)
        tree = ast.parse(cls.changed[WORKER])
        worker = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                      and node.name == "DFlashWorkerV2")
        node = next(node for node in worker.body if isinstance(node, ast.FunctionDef)
                    and node.name == "_direct_draft_kv_store")
        torch = SimpleNamespace(bfloat16="bf16", uint64="u64", int32="i32", int64="i64")
        cls.memory_pool = SimpleNamespace(can_use_store_cache=lambda *args: True)
        scope = {"torch": torch, "MHATokenToKVPool": Pool, "memory_pool": cls.memory_pool}
        exec(compile(ast.Module(body=[node], type_ignores=[]), WORKER, "exec"), scope)
        cls.guard = staticmethod(scope[node.name])

    def setUp(self):
        device = SimpleNamespace(type="cuda", index=0)
        pool = Pool()
        pool.dtype = pool.store_dtype = "bf16"
        pool.size, pool.page_size = 896, 128
        pool.kv_cache_layout, pool.use_hnd = "nhd", False
        pool.is_quantized_kv_cache = False
        pool.head_num, pool.head_dim, pool.v_head_dim, pool.start_layer = 1, 128, 128, 0
        pool.k_buffer = [Tensor((1024, 1, 128), "bf16", device) for _ in range(5)]
        pool.v_buffer = [Tensor((1024, 1, 128), "bf16", device) for _ in range(5)]
        pool.k_data_ptrs = Tensor((5,), "u64", device)
        pool.v_data_ptrs = Tensor((5,), "u64", device)
        helper = SimpleNamespace(n_layers=5, num_kv_heads=1, head_dim=128, rotary_dim=128,
                                 k_norm_weights=Tensor((5, 128), "bf16", device),
                                 eps_values=Tensor((5,), "f32", device),
                                 flat_kv_weight_t=Tensor((8192, 1280), "bf16", device))
        layers = [SimpleNamespace(self_attn=SimpleNamespace(
            attn=SimpleNamespace(layer_id=i, k_scale=None, v_scale=None))) for i in range(5)]
        self.worker = SimpleNamespace(draft_model=SimpleNamespace(layers=layers),
            draft_model_runner=SimpleNamespace(token_to_kv_pool=pool), _fused_kv_helper=helper)
        self.hidden = Tensor((72, 8192), "bf16", device)
        self.loc = Tensor((72,), "i64", device)
        self.loc_2d = Tensor((9, 8), "i64", device, contiguous=False)
        self.commits = Tensor((9,), "i32", device, contiguous=False)

    def admitted(self, worker=None, prefix=True):
        return self.guard(worker or self.worker, self.hidden, self.loc,
                          self.loc_2d if prefix else None, self.commits if prefix else None)

    def test_plain_and_strided_prefix_admitted(self):
        self.assertIsNotNone(self.admitted())
        self.assertIsNotNone(self.admitted(prefix=False))
        for layer in self.worker.draft_model.layers:
            layer.self_attn.attn.k_scale = layer.self_attn.attn.v_scale = 1.0
        self.assertIsNotNone(self.admitted())

    def test_incompatible_pool_metadata_falls_back(self):
        for attribute, value in (("kv_cache_layout", "hnd"), ("use_hnd", True),
                                 ("dtype", "fp8"), ("store_dtype", "u8"),
                                 ("is_quantized_kv_cache", True), ("head_num", 2),
                                 ("v_head_dim", 64), ("k_data_ptrs", None),
                                 ("start_layer", 1)):
            worker = deepcopy(self.worker)
            setattr(worker.draft_model_runner.token_to_kv_pool, attribute, value)
            self.assertIsNone(self.admitted(worker), attribute)

    def test_pool_subclasses_fall_back(self):
        class OtherPool(Pool):
            pass
        self.worker.draft_model_runner.token_to_kv_pool.__class__ = OtherPool
        self.assertIsNone(self.admitted())

    def test_noncontiguous_cache_falls_back(self):
        self.worker.draft_model_runner.token_to_kv_pool.k_buffer[3].contiguous = False
        self.assertIsNone(self.admitted())

    def test_nonunit_and_tensor_scales_fall_back(self):
        for value in (0.5, self.commits):
            self.worker.draft_model.layers[3].self_attn.attn.v_scale = value
            self.assertIsNone(self.admitted())

    def test_commit_shape_and_dtype_fall_back(self):
        self.commits.shape = (8,)
        self.assertIsNone(self.admitted())
        self.commits.shape, self.commits.dtype = (9,), "f32"
        self.assertIsNone(self.admitted())

    def test_missing_layer_falls_back(self):
        self.worker.draft_model.layers.pop()
        self.assertIsNone(self.admitted())

    def test_invalid_rotary_or_norm_metadata_falls_back(self):
        for attribute, value in (("rotary_dim", 127), ("rotary_dim", 256),
                                 ("k_norm_weights", self.hidden),
                                 ("eps_values", self.commits)):
            worker = deepcopy(self.worker)
            setattr(worker._fused_kv_helper, attribute, value)
            self.assertIsNone(self.admitted(worker), attribute)

    def test_unavailable_jit_rejects_ordinary_but_retains_prefix(self):
        old = self.memory_pool.can_use_store_cache
        try:
            self.memory_pool.can_use_store_cache = lambda *args: False
            self.assertIsNone(self.admitted(prefix=False))
            self.assertIsNotNone(self.admitted(prefix=True))
        finally:
            self.memory_pool.can_use_store_cache = old

    def test_ordinary_assert_and_zero_skip_are_separate_from_prefix(self):
        tree = ast.parse(self.changed[KERNEL])
        kernel = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                      and node.name == "_fused_norm_rope_kernel_stacked")
        direct = next(node for node in kernel.body if isinstance(node, ast.If)
                      and isinstance(node.test, ast.Name) and node.test.id == "DIRECT_STORE")
        prefix = direct.body[0]
        self.assertEqual(ast.unparse(prefix.test), "PREFIX_WIDTH")
        self.assertNotIn("device_assert", ast.unparse(prefix.body))
        ordinary = ast.unparse(prefix.orelse)
        self.assertIn("tl.device_assert(in_bounds", ordinary)
        self.assertIn("slot == 0", ordinary)
        self.assertIn("CACHE_CAPACITY", ordinary)
        self.assertIn("debug=not bool(prefix_width)", self.changed[KERNEL])

    def test_numerical_body_unchanged(self):
        start, end = "    offs = tl.arange(0, BLOCK_HD)", "\n\ndef _fused_norm_rope_stacked("
        def body(source):
            return source[source.index(start):source.index(end)]
        self.assertEqual(body(self.original), body(self.changed[KERNEL]))

    def test_all_changed_python_parses(self):
        for path, source in self.changed.items():
            ast.parse(source, filename=path)


if __name__ == "__main__":
    unittest.main()
