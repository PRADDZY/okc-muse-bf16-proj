"""CPU behavioral contracts for the exported S027 backend methods."""
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

from serving.build_s027 import BACKEND, CONFIG_NAME, CONFIG_SHA, NAME, candidate_source
from serving import build_candidates as build
from serving.common import ROOT
from serving.foundation_candidates import PARENT, PARENT_SHA256, parent_source


class Tensor:
    def __init__(self, shape, dtype="fp8", device="cuda:0", contiguous=True, last_stride=1):
        self.shape, self.ndim = tuple(shape), len(shape)
        self.dtype, self.device = dtype, device
        self.is_cuda = device.startswith("cuda")
        self.contiguous, self.last_stride = contiguous, last_stride

    def numel(self):
        return math.prod(self.shape)

    def is_contiguous(self):
        return self.contiguous

    def stride(self, dim):
        assert dim == -1
        return self.last_stride


def mode(verify=True, draft_extend=False):
    return SimpleNamespace(is_target_verify=lambda: verify,
                           is_draft_extend_v2=lambda: draft_extend)


class SchedulerReuseContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = parent_source(BACKEND)
        cls.updated = candidate_source(cls.parent)
        cls.tree = ast.parse(cls.updated)
        cls.backend_class = next(n for n in cls.tree.body
                                 if isinstance(n, ast.ClassDef) and n.name == "FlashAttentionBackend")

    def setUp(self):
        self.capture = False
        cuda = SimpleNamespace(is_current_stream_capturing=lambda: self.capture)
        torch = SimpleNamespace(float8_e4m3fn="fp8", int32="int32", cuda=cuda)
        methods = [n for n in self.backend_class.body if isinstance(n, ast.FunctionDef)
                   and n.name in ("_reset_fa3_verify_scheduler_cache", "_get_verify_scheduler_metadata",
                                  "init_forward_metadata_in_graph")]
        namespace = {"torch": torch, "ForwardBatch": object}
        exec(compile(ast.Module(body=methods, type_ignores=[]), "exported-S027", "exec"), namespace)
        backend_type = type("ExportedBackendMethods", (), {n.name: namespace[n.name] for n in methods})
        self.backend = backend_type()
        self.backend._fa3_verify_reuse_enabled = True
        self.backend._fa3_verify_native_provider = True
        self.backend._fa3_verify_graph_caches = []
        self.backend._capture_unified_verify_metadata = lambda fb: False
        self.backend.topk, self.backend.num_splits = 1, 0
        self.backend.forward_metadata = SimpleNamespace(fa3_verify_scheduler_cache=None)
        self.calls = []
        def prepare(**kwargs):
            self.calls.append(kwargs)
            return object()
        self.backend._get_scheduler_metadata = prepare
        self.fb = SimpleNamespace(forward_mode=mode(), spec_info=SimpleNamespace())
        self.args = dict(forward_batch=self.fb, q=Tensor((32, 16, 64)),
            key_cache=Tensor((16417, 1, 2, 64)), value_cache=Tensor((16417, 1, 2, 64)),
            page_table=Tensor((4, 131072), "int32"), cache_seqlens=Tensor((4,), "int32"),
            cu_seqlens_q=Tensor((5,), "int32"), max_seqlen_q=8,
            window_size=(-1, -1), causal=True, softcap=0.)

    def call(self, **updates):
        return self.backend._get_verify_scheduler_metadata(**{**self.args, **updates})

    def test_effective_native_arguments_and_static_page_bound(self):
        self.call()
        args = self.calls[0]
        self.assertEqual(args["max_seqlen_k"], 131072)
        self.assertEqual((args["batch_size"], args["max_seqlen_q"], args["num_heads"],
                          args["num_heads_k"], args["headdim"], args["headdim_v"]),
                         (4, 8, 16, 2, 64, 64))
        self.assertIs(args["cache_seqlens"], self.args["cache_seqlens"])
        self.assertIs(args["cu_seqlens_q"], self.args["cu_seqlens_q"])
        for key in ("cu_seqlens_k", "cu_seqlens_k_new", "seqused_q", "leftpad_k", "pack_gqa"):
            self.assertIsNone(args[key], key)
        self.assertEqual((args["max_seqlen_k_new"], args["sm_margin"], args["attention_chunk"]), (0, 0, 0))
        self.assertFalse(args["has_softcap"])

    def test_per_layer_storage_does_not_prevent_same_geometry_reuse(self):
        first = self.call()
        second = self.call(q=Tensor((32, 16, 64)), key_cache=Tensor((16417, 1, 2, 64)),
                           value_cache=Tensor((16417, 1, 2, 64)))
        self.assertIs(first, second)
        self.assertEqual(len(self.calls), 1)

    def test_full_and_sliding_geometries_do_not_share_mutable_counter(self):
        full, sliding = self.call(), self.call(window_size=(2047, 0))
        self.assertIsNot(full, sliding)
        self.assertIs(sliding, self.call(window_size=(2047, 0)))
        self.assertEqual(len(self.calls), 2)

    def test_all_live_geometry_changes_get_fresh_schedules(self):
        original = self.call()
        variants = [dict(page_table=Tensor((4, 8192), "int32")),
            dict(q=Tensor((32, 8, 64))), dict(value_cache=Tensor((16417, 1, 2, 128))),
            dict(key_cache=Tensor((16417, 1, 1, 64)), value_cache=Tensor((16417, 1, 1, 64))),
            dict(key_cache=Tensor((129, 128, 2, 64)), value_cache=Tensor((129, 128, 2, 64)),
                 page_table=Tensor((4, 1024), "int32")),
            dict(cache_seqlens=Tensor((4,), "int32")),
            dict(cu_seqlens_q=Tensor((5,), "int32")),
            dict(q=Tensor((28, 16, 64)), max_seqlen_q=7)]
        for changed in variants:
            self.assertIsNot(original, self.call(**changed))
        self.backend.num_splits = 1
        self.assertIsNot(original, self.call())
        self.assertEqual(len(self.calls), 1 + len(variants) + 1)

    def test_warmups_and_capture_reset_cache_before_early_return(self):
        old = self.call()
        for _ in range(2):
            self.backend.init_forward_metadata_in_graph(self.fb)
            new = self.call()
            self.assertIsNot(old, new)
            old = new
        self.assertEqual(self.backend._fa3_verify_graph_caches, [])
        self.capture = True
        self.backend.init_forward_metadata_in_graph(self.fb)
        captured = self.call()
        self.assertIsNot(old, captured)
        self.assertEqual(len(self.backend._fa3_verify_graph_caches), 1)
        self.assertIn(captured, self.backend._fa3_verify_graph_caches[0].values())

    def test_recapture_and_eager_rebinding_keep_older_graph_buffers_owned(self):
        self.capture = True
        captured = []
        for _ in range(2):
            self.backend.init_forward_metadata_in_graph(self.fb)
            captured.append(self.call())
        self.capture = False
        self.backend.forward_metadata = SimpleNamespace(fa3_verify_scheduler_cache=None)
        eager = self.call()
        self.assertTrue(all(eager is not item for item in captured))
        self.assertEqual(len(self.backend._fa3_verify_graph_caches), 2)
        for owner, tensor in zip(self.backend._fa3_verify_graph_caches, captured):
            self.assertIn(tensor, owner.values())

    def test_unsupported_arguments_fall_back_without_preparation(self):
        variants = [dict(causal=False), dict(softcap=1.), dict(q=Tensor((31, 16, 64))),
            dict(q=Tensor((32, 16, 64), dtype="bf16")),
            dict(q=Tensor((32, 16, 64), device="cpu")),
            dict(value_cache=Tensor((16417, 1, 2, 64), last_stride=2)),
            dict(value_cache=Tensor((16417, 1, 1, 64))),
            dict(page_table=None), dict(cache_seqlens=None), dict(cu_seqlens_q=None),
            dict(cache_seqlens=Tensor((4,), "int64")),
            dict(cu_seqlens_q=Tensor((5,), "int32", contiguous=False)),
            dict(page_table=Tensor((3, 131072), "int32")),
            dict(forward_batch=SimpleNamespace(forward_mode=mode(False), spec_info=None)),
            dict(forward_batch=SimpleNamespace(forward_mode=mode(),
                                               spec_info=SimpleNamespace(ragged_verify_layout=object())))]
        for changed in variants:
            with self.subTest(changed=changed):
                self.assertIsNone(self.call(**changed))
        for attr, value in (("_fa3_verify_reuse_enabled", False), ("_fa3_verify_native_provider", False),
                            ("topk", 2)):
            original = getattr(self.backend, attr)
            setattr(self.backend, attr, value)
            self.assertIsNone(self.call())
            setattr(self.backend, attr, original)
        self.assertEqual(self.calls, [])

    def test_constructor_disables_unvalidated_execution_modes(self):
        constructor = next(n for n in self.backend_class.body
                           if isinstance(n, ast.FunctionDef) and n.name == "__init__")
        assignment = next(n for n in ast.walk(constructor) if isinstance(n, ast.Assign)
                          and any(isinstance(t, ast.Attribute) and t.attr == "_fa3_verify_reuse_enabled"
                                  for t in n.targets))
        expression = compile(ast.Expression(assignment.value), "enable-guard", "eval")
        subject = SimpleNamespace(fa_impl_ver=3, is_draft_runner=False, use_mla=False,
            _disable_scheduler_metadata_precompute=False, _kv_shard_pool=None)
        execution = SimpleNamespace(overlap=SimpleNamespace(enable_two_batch_overlap=False),
                                    graph=SimpleNamespace(enable_torch_compile=False))
        disagg = SimpleNamespace(enable_pdmux=False)
        scope = {"self": subject, "device_capability": (9, 0),
                 "get_exec": lambda: execution, "get_disagg": lambda: disagg}
        self.assertTrue(eval(expression, scope))
        for owner, field, value in ((subject, "fa_impl_ver", 4), (subject, "is_draft_runner", True),
            (subject, "use_mla", True), (subject, "_disable_scheduler_metadata_precompute", True),
            (subject, "_kv_shard_pool", object()), (execution.overlap, "enable_two_batch_overlap", True),
            (execution.graph, "enable_torch_compile", True), (disagg, "enable_pdmux", True)):
            previous = getattr(owner, field)
            setattr(owner, field, value)
            self.assertFalse(eval(expression, scope), field)
            setattr(owner, field, previous)
        scope["device_capability"] = (10, 0)
        self.assertFalse(eval(expression, scope))

    def test_constructor_guard_paths_exist_in_pinned_runtime_schema(self):
        cases = (("exec_.py", "ExecGraph", "exec.graph", "enable_torch_compile"),
                 ("exec_.py", "ExecOverlap", "exec.overlap", "enable_two_batch_overlap"),
                 ("disagg.py", "Disagg", "disagg", "enable_pdmux"))
        for filename, class_name, namespace, field in cases:
            tree = ast.parse(build.stock("python/sglang/srt/arg_groups/fields/" + filename))
            declaration = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
            fields = {n.target.id for n in declaration.body
                      if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
            self.assertIn(field, fields)
            path = next(n for n in declaration.body if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == "_NS_PATH" for t in n.targets))
            self.assertEqual(ast.literal_eval(path.value), namespace)

    def test_artifact_is_exact_parent_plus_attention_backend(self):
        target = ROOT / "candidates" / NAME
        manifest = json.loads((target / "manifest.json").read_text())
        self.assertEqual(manifest["changed_from_parent"], [BACKEND])
        self.assertEqual(manifest["comparison_parent"]["patch_sha256"], PARENT_SHA256)
        self.assertEqual((target / "flags").read_bytes(), (ROOT / "candidates" / PARENT / "flags").read_bytes())
        self.assertEqual(hashlib.sha256((target / "patch.diff").read_bytes()).hexdigest(), manifest["patch_sha256"])
        entry = next(e for e in manifest["files"] if e["path"] == BACKEND)
        self.assertEqual(hashlib.sha256(self.updated.encode()).hexdigest(), entry["candidate_sha256"])
        self.assertEqual(hashlib.sha256((target / CONFIG_NAME).read_bytes()).hexdigest(), CONFIG_SHA)
        with self.assertRaises(ValueError):
            candidate_source(self.updated)

    def test_existing_decode_logic_is_unchanged(self):
        parent_class = next(n for n in ast.parse(self.parent).body
                            if isinstance(n, ast.ClassDef) and n.name == "FlashAttentionBackend")
        for name in ("_compute_scheduler_metadata", "forward_decode", "init_forward_metadata",
                     "_apply_cuda_graph_metadata", "_bind_metadata_buffers", "init_cuda_graph_state"):
            before = next(n for n in parent_class.body if isinstance(n, ast.FunctionDef) and n.name == name)
            after = next(n for n in self.backend_class.body if isinstance(n, ast.FunctionDef) and n.name == name)
            self.assertEqual(ast.dump(before), ast.dump(after), name)


if __name__ == "__main__":
    unittest.main()
