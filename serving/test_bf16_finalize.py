"""CPU contracts for the S023 patch, routing coverage and declared protocol."""
import ast
import hashlib
import json
from pathlib import Path
import random
import subprocess
import tempfile
import unittest

from serving import build_candidates as build
from serving.build_s023 import BF16, FINALIZE, NAME, PINNED_TEST, candidate_source
from serving.common import ROOT
from serving.foundation_candidates import PARENT, PARENT_SHA256, parent_source, parent_updates


def function_node(source, name):
    return next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)


def load_cpu_contracts():
    path = ROOT / "bench_bf16_finalize.py"
    tree = ast.parse(path.read_text())
    constants = {"TOKENS", "MODES", "LAYERS", "RTOL", "ATOL", "POLICY"}
    nodes = [n for n in tree.body if isinstance(n, ast.Assign)
             and any((isinstance(t, ast.Name) and t.id in constants)
                     or isinstance(t, ast.Tuple) for t in n.targets)]
    nodes.append(function_node(path.read_text(), "route_rows"))
    namespace = {"random": random}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


class Bf16FinalizeContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = parent_source(FINALIZE)
        cls.updated = candidate_source(cls.source)
        cls.contracts = load_cpu_contracts()
        cls.manifest = json.loads((ROOT / "candidates" / NAME / "manifest.json").read_text())

    def test_kernel_body_and_signature_are_identical(self):
        name = "_post_expert_norm_weighted_sum_kernel"
        self.assertEqual(ast.dump(function_node(self.source, name)),
                         ast.dump(function_node(self.updated, name)))
        name = "fused_post_expert_norm_weighted_sum"
        before, after = function_node(self.source, name), function_node(self.updated, name)
        self.assertEqual(ast.dump(before.args), ast.dump(after.args))
        fallback = [n for n in before.body if isinstance(n, ast.If)
                    and "_MIN_TOKENS_FOR_FUSED" in ast.unparse(n.test)]
        self.assertEqual(len(fallback), 1)
        before.body.remove(fallback[0])
        self.assertEqual(ast.dump(before), ast.dump(after))
        self.assertNotIn("_MIN_TOKENS_FOR_FUSED", self.updated)

    def test_transformation_rejects_unexpected_threshold(self):
        with self.assertRaises(AssertionError):
            candidate_source(self.source.replace("_MIN_TOKENS_FOR_FUSED = 32", "_MIN_TOKENS_FOR_FUSED = 64"))
        with self.assertRaises(StopIteration):
            candidate_source(self.updated)

    def test_export_is_exact_parent_plus_one_file(self):
        directory = ROOT / "candidates" / NAME
        patch = (directory / "patch.diff").read_bytes()
        self.assertEqual(hashlib.sha256(patch).hexdigest(), self.manifest["patch_sha256"])
        self.assertEqual(self.manifest["changed_from_parent"], [FINALIZE])
        self.assertEqual(self.manifest["comparison_parent"]["patch_sha256"], PARENT_SHA256)
        self.assertEqual((directory / "flags").read_bytes(),
                         (ROOT / "candidates" / PARENT / "flags").read_bytes())
        expected = {**parent_updates(), FINALIZE: self.updated}
        with tempfile.TemporaryDirectory(prefix="okc-s023-contract-") as temporary:
            root = Path(temporary)
            for entry in self.manifest["files"]:
                if entry["stock_sha256"]:
                    target = root / entry["path"]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(build.stock(entry["path"]).encode())
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "-"],
                           input=patch, cwd=root, capture_output=True, check=True)
            self.assertEqual(set(expected), {e["path"] for e in self.manifest["files"]})
            for entry in self.manifest["files"]:
                actual = (root / entry["path"]).read_bytes()
                self.assertEqual(actual, expected[entry["path"]].encode())
                self.assertEqual(hashlib.sha256(actual).hexdigest(), entry["candidate_sha256"])

    def test_routing_domains_distinctness_and_skew(self):
        rows = self.contracts["route_rows"]
        for seed in (1301, 1302):
            for m in self.contracts["TOKENS"]:
                for mode in self.contracts["MODES"]:
                    ids = rows(m, mode, seed)
                    self.assertEqual(len(ids), m)
                    for row in ids:
                        self.assertEqual(len(row), 8)
                        self.assertEqual(len(set(row)), 8)
                        self.assertTrue(all(0 <= e < 256 for e in row))
                        if mode in ("local", "skew"):
                            self.assertTrue(all(64 <= e < 96 for e in row))
                        elif mode == "inactive":
                            self.assertTrue(all(e < 64 or e >= 96 for e in row))
                    if mode == "skew":
                        self.assertTrue(all(row == ids[0] for row in ids))
        for args in ((-1, "mixed", 1), (1, "invalid", 1)):
            with self.assertRaises(ValueError):
                rows(*args)
        self.assertEqual(rows(0, "mixed", 1), [])
        self.assertNotEqual(rows(31, "mixed", 1301), rows(31, "mixed", 1302))

    def test_numerical_policy_is_pinned_not_fitted(self):
        test_source = build.stock(PINNED_TEST)
        test = function_node(test_source, "test_post_expert_finalize_triton")
        checks = [n for n in ast.walk(test) if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute) and n.func.attr == "assert_close"]
        self.assertEqual(len(checks), 1)
        kwargs = {k.arg: ast.literal_eval(k.value) for k in checks[0].keywords}
        self.assertEqual(kwargs, {"rtol": self.contracts["RTOL"], "atol": self.contracts["ATOL"]})
        policy = self.manifest["numerical_policy"]
        self.assertEqual(policy["source_sha256"], hashlib.sha256(test_source.encode()).hexdigest())
        self.assertEqual(policy["rtol"], kwargs["rtol"])
        self.assertEqual(policy["atol"], kwargs["atol"])

    def test_protocol_and_reference_coverage(self):
        protocol = self.manifest["benchmark_protocol"]
        self.assertEqual(protocol["seeds"], [1301, 1302])
        self.assertEqual(protocol["fresh_processes"], 2)
        self.assertEqual(protocol["paired_blocks"], 30)
        self.assertEqual(protocol["minimum_member_ms"], 20)
        self.assertEqual(protocol["tokens"], list(self.contracts["TOKENS"]))
        self.assertEqual(protocol["routing"], list(self.contracts["MODES"]))
        self.assertEqual(protocol["affected_layers"], list(self.contracts["LAYERS"]))
        self.assertEqual(protocol["parent_AA_tokens"], [1, 8, 31, 32])
        self.assertEqual(self.manifest["benchmark_reference_files"], [
            {"path": BF16, "stock_sha256": hashlib.sha256(build.stock(BF16).encode()).hexdigest()}])
        for name in self.manifest["harness_dependencies"]:
            self.assertTrue((ROOT / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
