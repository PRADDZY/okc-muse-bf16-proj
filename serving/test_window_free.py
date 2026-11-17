"""CPU contracts for S031; production cache/transfer correctness needs CUDA."""
import ast
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from serving import build_s031 as candidate
from serving import bench_window_free as bench
from serving.common import ROOT


class WindowFreeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = candidate.build.stock(candidate.HOOK)
        cls.updated = candidate.candidate_source(cls.parent)
        spec = importlib.util.spec_from_file_location("s031_real_environment", ROOT / "sglang/python/sglang/srt/environ.py")
        cls.environ = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.environ)

    def invoke(self, source, *, explicit=None, architecture="MuseSparkForConditionalGeneration"):
        # Execute the exact hook function/constant AST with real stdlib-only
        # upstream EnvField implementation. Config retrieval is a local stub.
        names = {"MUSE_SPARK_ARCHITECTURES", "MUSE_SPARK_ENV_DEFAULTS"}
        tree = ast.parse(source)
        nodes = [n for n in tree.body if (isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in names for t in n.targets)) or (
            isinstance(n, ast.FunctionDef) and n.name in ("_muse_spark_arch_of", "apply_muse_spark_env_defaults"))]
        scope = dict(envs=self.environ.envs, Any=object, resolving_view=lambda x: x,
            parse_connector_type=lambda x: "local", ConnectorType=SimpleNamespace(INSTANCE="instance"),
            get_config=lambda *a, **k: SimpleNamespace(architectures=[architecture]),
            logger=logging.getLogger("s031-test"))
        exec(compile(ast.Module(body=nodes, type_ignores=[]), "real-muse-hook", "exec"), scope)
        args = SimpleNamespace(model_path="fixture", trust_remote_code=False, revision=None,
                               model_config_parser="auto", quantization="modelopt_fp4")
        with patch.dict(os.environ):
            for field, _ in scope["MUSE_SPARK_ENV_DEFAULTS"]:
                os.environ.pop(field.name, None)
            os.environ.pop(bench.FLAG, None)
            if explicit is not None:
                os.environ[bench.FLAG] = str(int(explicit))
            scope["apply_muse_spark_env_defaults"](args)
            flag = self.environ.envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS
            return flag.get(), flag.is_set(), {field.name: field.get() for field, _ in scope["MUSE_SPARK_ENV_DEFAULTS"]}

    def test_parent_false_candidate_global_true(self):
        self.assertEqual(self.invoke(self.parent)[:2], (False, True))
        self.assertEqual(self.invoke(self.updated)[:2], (True, False))

    def test_explicit_override_preserved_on_both_sources(self):
        for source in (self.parent, self.updated):
            for explicit in (False, True):
                with self.subTest(candidate=source == self.updated, explicit=explicit):
                    self.assertEqual(self.invoke(source, explicit=explicit)[:2], (explicit, True))

    def test_other_defaults_unchanged_and_non_muse_unaffected(self):
        old = self.invoke(self.parent)[2]
        old.pop(bench.FLAG)
        self.assertEqual(old, self.invoke(self.updated)[2])
        self.assertEqual(self.invoke(self.parent, architecture="Other")[0],
                         self.invoke(self.updated, architecture="Other")[0])

    def test_change_is_one_deletion_and_not_idempotently_reapplied(self):
        self.assertEqual(self.parent.replace(candidate.REMOVED, ""), self.updated)
        with self.assertRaises(ValueError):
            candidate.candidate_source(self.updated)

    def test_export_keeps_exact_parent_and_flags(self):
        target = ROOT / "candidates" / candidate.NAME
        manifest = json.loads((target / "manifest.json").read_text())
        self.assertEqual(manifest["comparison_parent"]["patch_sha256"], candidate.PARENT_SHA)
        self.assertEqual(manifest["changed_from_parent"], [candidate.HOOK])
        self.assertEqual(manifest["patch_sha256"], hashlib.sha256((target / "patch.diff").read_bytes()).hexdigest())
        old = candidate.parent_sources()
        for entry in manifest["files"]:
            if entry["path"] != candidate.HOOK:
                self.assertEqual(hashlib.sha256(old[entry["path"]].encode()).hexdigest(), entry["candidate_sha256"])
        self.assertEqual((target / "flags").read_bytes(), (ROOT / "candidates" / candidate.PARENT / "flags").read_bytes())

    def test_geometry_is_derived_from_pinned_model_configs(self):
        manifest = json.loads((ROOT / "candidates" / candidate.NAME / "manifest.json").read_text())
        geometry = manifest["benchmark_geometry"]
        self.assertEqual([i for i, k in enumerate(geometry["target_layer_types"]) if k == "full_attention"], list(range(1, 62, 4)))
        self.assertEqual(geometry["target_head_dim"] * geometry["target_kv_heads_per_tp8_rank"] * 2 * 16, 4096)
        self.assertEqual(geometry["draft_head_dim"] * geometry["draft_kv_heads_per_tp8_rank"] * 2 * 2 * geometry["draft_layers"], 2560)

    def test_workload_prefixes_and_growth_are_repeatable(self):
        for case in bench.SCENARIOS:
            a, b = bench.tokens_for(case, 0, 0), bench.tokens_for(case, 1, 0)
            self.assertEqual(a[:case.shared], b[:case.shared])
            self.assertNotEqual(a[case.shared:], b[case.shared:])
            self.assertEqual(bench.tokens_for(case, 0, 1)[:len(a)], a)
            self.assertLess(case.prompt + (case.turns - 1) * case.growth, 131072)

    def test_harness_uses_real_paths_and_refuses_core_fallback(self):
        source = (ROOT / "bench_window_free.py").read_text()
        for spelling in ("UnifiedRadixCache(params=params)", "SWATokenToKVPoolAllocator(",
                         "self.cache.init_hicache(args, params)", "checkpoint_kv_cache(req, self.cache)",
                         "release_kv_cache(req, self.cache, checkpoint=not abort)",
                         "self.cache._tree_core_backend == core", "torch.equal(buf[ids[mask]], expected)"):
            self.assertIn(spelling, source)
        self.assertNotIn("_simulate_backup", source)
        self.assertNotIn("set_component_device_value_raw", source)


if __name__ == "__main__":
    unittest.main()
