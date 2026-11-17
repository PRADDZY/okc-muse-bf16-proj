"""CPU contracts for the exact S034 derivative and its diagnostic qualification.

The source AST tests isolate one branch without importing a CUDA-only serving
runtime. GPU tests publish the real runtime context; these doubles never stand
in for that configuration in an execution benchmark.
"""
import ast
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from serving import build_s038 as build
from serving import bench_pooler_hopper as bench
from serving.compose_foundations import read_base_source


class Tensor:
    def __init__(self, shape, dtype="bf16", contiguous=True, start=0):
        self.shape, self.dtype, self.device = shape, dtype, "cuda:0"
        self.contiguous_value, self.start = contiguous, start
    def dim(self):
        return len(self.shape)
    def is_contiguous(self):
        return self.contiguous_value
    def contiguous(self):
        return self
    def __getitem__(self, item):
        return Tensor((item.stop - item.start, self.shape[1]), start=item.start)


class Comm:
    def __init__(self, world=8):
        self.world_size, self.rank = world, 0
        self.disabled, self.has_multicast = False, True
        self.max_push_size = 128 * 1024
        self.config = SimpleNamespace(num_push_blocks=132)


@lru_cache(maxsize=None)
def source(path):
    return read_base_source(path)


def function_from_source(text, name, namespace):
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef) and n.name == name)
    future = ast.ImportFrom(module="__future__", names=[ast.alias("annotations")], level=0)
    scope = dict(namespace)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[])), name, "exec"), scope)
    return scope[name]


def method_ast(text, method):
    cls = next(n for n in ast.parse(text).body if isinstance(n, ast.ClassDef) and n.name == "MuseSpark1xMoE")
    return ast.dump(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method))


class PoolerHopperContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = build.parent_artifact()
        cls.before = cls.parent.sources[build.MODEL]
        cls.after = build.candidate_source(cls.before)

    def test_exact_parent_and_only_one_changed_line(self):
        self.assertEqual(self.parent.manifest["patch_sha256"], build.PARENT_PATCH_SHA256)
        self.assertEqual(hashlib.sha256(self.before.encode()).hexdigest(), build.PARENT_MODEL_SHA256)
        self.assertEqual(self.after.replace(build.AFTER, build.BEFORE), self.before)
        self.assertEqual(self.before.count(build.BEFORE), 1)
        self.assertEqual(self.after.count(build.AFTER), 1)
        changed = [p for p, value in build.candidate_sources().items() if value != self.parent.sources[p]]
        self.assertEqual(changed, [build.MODEL])
        with self.assertRaisesRegex(ValueError, "exact S034"):
            build.candidate_source(self.before + "\n")
        compile(self.after, build.MODEL, "exec")

    def test_unpooler_and_workspace_lifecycle_unchanged(self):
        for method in ("__init__", "_reduce_and_unpool", "_defers_unpool_gather"):
            self.assertEqual(method_ast(self.before, method), method_ast(self.after, method), method)
        for path in (bench.HELPER, bench.GATHER):
            self.assertNotIn(path, build.candidate_sources())
        self.assertIn("SMALL_PROJECTION_MAX_TOKENS = 8", source(bench.GATHER))

    def runtime(self, capability=(9, 0), world=8):
        gpu = SimpleNamespace(get_device_capability=lambda _: capability)
        torch = SimpleNamespace(bfloat16="bf16", cuda=gpu)
        supported = function_from_source(source(bench.GATHER), "gemm_ag_supported",
            {"torch": torch, "SMALL_PROJECTION_MAX_TOKENS": 8, "MAX_TOKENS": 512, "_VEC": 8})
        comm = Comm(world)
        namespace = {"_is_cpu": False, "torch": torch,
            "get_parallel": lambda: SimpleNamespace(tp_group=SimpleNamespace(ca_comm=comm)),
            "gemm_ag_supported": supported, "gemm_ag": lambda *args: "gather",
            "bf16_gemm_dispatch": lambda *args: "replicated"}
        parent = bench.pooler_branch(self.before, namespace)
        candidate = bench.pooler_branch(self.after, namespace)
        model = SimpleNamespace(tp_size=world, pre_expert_proj=SimpleNamespace(weight=Tensor((4096, 8192))))
        return comm, model, parent, candidate

    def test_actual_callsite_and_helper_only_add_hopper_one_to_eight(self):
        module = SimpleNamespace(CustomAllReduceV2=Comm)
        with patch.dict(sys.modules, {"sglang.srt.distributed.device_communicators.custom_all_reduce_v2": module}):
            for capability in ((9, 0), (10, 0), (10, 3), (10, 7), (8, 0)):
                comm, model, parent, candidate = self.runtime(capability)
                comm.max_push_size = 4 * 1024 * 1024
                for m in (0, 1, 4, 7, 8, 9, 32, 64, 512, 513):
                    x = Tensor((m, 8192))
                    expected_parent = "gather" if capability == (10, 3) and 1 <= m <= 512 else "replicated"
                    expected_candidate = ("gather" if capability == (9, 0) and 1 <= m <= 8 else expected_parent)
                    self.assertEqual(parent(model, x, False), expected_parent, (capability, m))
                    self.assertEqual(candidate(model, x, False), expected_candidate, (capability, m))
                    self.assertEqual(candidate(model, x, True), "replicated")

    def test_communicator_layout_and_capacity_fallbacks(self):
        module = SimpleNamespace(CustomAllReduceV2=Comm)
        with patch.dict(sys.modules, {"sglang.srt.distributed.device_communicators.custom_all_reduce_v2": module}):
            for world in (1, 2, 4, 8):
                comm, model, _, candidate = self.runtime(world=world)
                self.assertEqual(candidate(model, Tensor((8, 8192)), False),
                                 "gather" if world in (4, 8) else "replicated")
            changes = ({"disabled": True}, {"has_multicast": False}, {"max_push_size": 8 * 4096 * 2 - 1},
                       {"config": SimpleNamespace(num_push_blocks=1)})
            for change in changes:
                comm, model, _, candidate = self.runtime()
                for key, value in change.items():
                    setattr(comm, key, value)
                self.assertEqual(candidate(model, Tensor((8, 8192)), False), "replicated", change)
            for bad in (Tensor((4096, 8192), dtype="fp16"), Tensor((4096, 8192), contiguous=False),
                        Tensor((4096, 4096)), Tensor((4097, 8192))):
                _, model, _, candidate = self.runtime()
                model.pre_expert_proj.weight = bad
                self.assertEqual(candidate(model, Tensor((8, 8192)), False), "replicated")

    def test_serial_shards_keep_full_k_and_original_row_order(self):
        calls = []
        def dispatch(x, weight, bias):
            calls.append((x.shape, weight.shape, weight.start, bias))
            return weight.start
        local = function_from_source(source(bench.HELPER), "gemm_local", {})
        with patch.dict(sys.modules, {"sglang.srt.layers.quantization.unquant": SimpleNamespace(bf16_gemm_dispatch=dispatch)}):
            got = [local(SimpleNamespace(world_size=8, rank=r), Tensor((8, 8192)), Tensor((4096, 8192)))
                   for r in range(8)]
        self.assertEqual(got, list(range(0, 4096, 512)))
        self.assertTrue(all(x == (8, 8192) and w == (512, 8192) and bias is None for x, w, _, bias in calls))

    def test_empirical_envelope_never_relaxes_and_does_not_label_algorithm_wrong(self):
        for ulps in (0, 1, 2):
            self.assertEqual(bench.screen_state(True, ulps), "LOCAL_SCREEN_PASS_REQUIRES_TP8_AND_OFFICIAL")
        for ulps in (3, 1000, 65534):
            self.assertEqual(bench.screen_state(True, ulps), "NUMERICAL_REVIEW_REQUIRED")
        self.assertEqual(bench.screen_state(False, 0), "STRUCTURAL_FAIL")
        self.assertEqual(bench.screen_state(True, 0, finite=False), "STRUCTURAL_FAIL")
        self.assertEqual(bench.ordered_bf16_bits(0x0000), bench.ordered_bf16_bits(0x8000))
        self.assertEqual(bench.ordered_bf16_bits(0x3f81) - bench.ordered_bf16_bits(0x3f80), 1)
        self.assertEqual(bench.ordered_bf16_bits(0xbf80) - bench.ordered_bf16_bits(0xbf81), 1)
        # Opposite tiny nonzero values stay distinct after signed-zero normalization.
        self.assertEqual(bench.ordered_bf16_bits(1) - bench.ordered_bf16_bits(0x8001), 2)

    def test_source_attestation_rejects_extra_runtime_edits(self):
        with tempfile.TemporaryDirectory(prefix="s038-contract-") as temp:
            root = Path(temp)
            for directory, text in ((root / "reference", self.before), (root / "runtime", self.after)):
                destination = directory / bench.MODEL
                destination.parent.mkdir(parents=True)
                destination.write_text(text, encoding="utf-8", newline="\n")
            manifest = {"comparison_parent": {"patch_sha256": build.PARENT_PATCH_SHA256},
                        "benchmark_reference_files": []}
            got = bench.source_attestation(root / "reference", root / "runtime", manifest)
            self.assertEqual(got[bench.MODEL], hashlib.sha256(self.after.encode()).hexdigest())
            path = root / "runtime" / bench.MODEL
            path.write_text(self.after + "\n", encoding="utf-8", newline="\n")
            with self.assertRaisesRegex(ValueError, "one-line"):
                bench.source_attestation(root / "reference", root / "runtime", manifest)

    def test_builder_refuses_any_existing_artifact(self):
        with tempfile.TemporaryDirectory(prefix="s038-existing-") as temp:
            root = Path(temp)
            (root / "candidates" / build.NAME).mkdir(parents=True)
            with patch.object(build, "ROOT", root):
                with self.assertRaisesRegex(ValueError, "overwrite"):
                    build.main()

    def test_geometry_and_recorded_scope_are_not_a_service_prediction(self):
        self.assertEqual((bench.LAYERS, bench.N, bench.K, bench.SHARDS), (62, 4096, 8192, 8))
        self.assertEqual(bench.NUMERICAL_TOKENS, tuple(range(1, 9)))
        self.assertEqual(bench.LAYERS * bench.N * bench.K * 2, 4160749568)
        self.assertEqual(bench.LAYERS * bench.N * bench.K * 2 // bench.SHARDS, 520093696)
        text = Path(bench.__file__).read_text()
        tree = ast.parse(text)
        # Neither the benchmark nor source patch may change PyTorch precision flags.
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                self.assertFalse(any("torch.backends" in ast.unparse(t) for t in node.targets))
        self.assertIn('"native_gather_validation": "NOT_RUN" if world == 1', text)
        self.assertIn('"promotion_eligible": False', text)


if __name__ == "__main__":
    unittest.main()
