"""CPU contracts for the S024 FA3 diagnostic, without importing torch."""
import ast
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from serving import bench_fa3_scheduler as diagnostic


ROOT = Path(__file__).parent


class GeometryContracts(unittest.TestCase):
    def test_paged_bound_is_physical_table_width(self):
        g = diagnostic.Geometry(3, 9, 2048, 128)
        self.assertEqual(g.pages_per_request, 17)
        self.assertEqual(g.max_k, 2176)
        self.assertNotEqual(g.max_k, g.context + g.query)

    def test_graph_capacity_is_independent_of_live_kv_storage(self):
        bounded = diagnostic.Geometry(32, 8, 4096)
        graph = replace(bounded, max_context=diagnostic.GRAPH_CONTEXT_CAPACITY)
        self.assertEqual(graph.max_k, 131072)
        self.assertEqual(graph.table_pages_per_request, 131072)
        self.assertEqual(graph.pages_per_request, bounded.pages_per_request)
        self.assertEqual(graph.input_storage_bytes(62)["kv"], bounded.input_storage_bytes(62)["kv"])
        self.assertEqual(graph.input_storage_bytes(62)["page_tables"], 32 * 1024 * 1024)
        with self.assertRaisesRegex(ValueError, "capacity"):
            replace(bounded, max_context=4096)

    def test_preparation_preserves_every_native_scheduling_argument(self):
        lengths, cu_q = object(), object()
        g = diagnostic.Geometry(4, 8, 4096, 1, 2)
        args = g.preparation((2047, 0), "fp8", lengths, cu_q)
        self.assertEqual(set(args), {
            "batch_size", "max_seqlen_q", "max_seqlen_k", "num_heads", "num_heads_k",
            "headdim", "headdim_v", "cache_seqlens", "qkv_dtype", "cu_seqlens_q",
            "cu_seqlens_k", "cu_seqlens_k_new", "seqused_q", "leftpad_k", "page_size",
            "max_seqlen_k_new", "causal", "window_size", "attention_chunk", "has_softcap",
            "num_splits", "pack_gqa", "sm_margin"})
        self.assertIs(args["cache_seqlens"], lengths)
        self.assertIs(args["cu_seqlens_q"], cu_q)
        # Native attention ignores wrapper cu_seqlens_k_new without new K, but
        # native preparation consumes it unconditionally. Keep effective args.
        self.assertIsNone(args["cu_seqlens_k_new"])
        self.assertEqual(args["max_seqlen_k_new"], 0)
        self.assertEqual((args["qkv_dtype"], args["num_splits"], args["window_size"]),
                         ("fp8", 2, (2047, 0)))
        self.assertEqual(args["max_seqlen_k"], 4104)
        self.assertFalse(args["has_softcap"])
        self.assertIsNone(args["cu_seqlens_k"])

    def test_counter_is_after_vectors_and_padding_is_excluded(self):
        g = diagnostic.Geometry(3, 8, 4096)
        self.assertEqual(g.metadata_size((-1, -1)), 17)
        self.assertEqual(g.active_metadata_indices((-1, -1)),
                         [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14])
        self.assertEqual(g.metadata_size((2047, 0)), 13)
        self.assertNotIn(12, g.active_metadata_indices((2047, 0)))

    def test_native_window_canonicalization_at_short_context(self):
        short = diagnostic.Geometry(4, 8, 128)
        self.assertEqual(short.vector_count((2047, 0)), 4)
        long = replace(short, context=4096)
        self.assertEqual(long.vector_count((2047, 0)), 3)

    def test_query_one_head64_removes_causal_swizzle_for_full_attention(self):
        g = diagnostic.Geometry(1, 1, 4096)
        self.assertEqual(g.vector_count((-1, -1)), 3)
        self.assertEqual(replace(g, head_dim=128).vector_count((-1, -1)), 4)
        self.assertEqual(g.vector_count((2047, 0)), 3)

    def test_geometry_key_distinguishes_shape_layout_and_policy(self):
        g = diagnostic.Geometry(4, 8, 4096)
        for field, value in (("batch", 3), ("query", 7), ("context", 2048),
                             ("page", 128), ("splits", 2), ("q_heads", 8),
                             ("kv_heads", 1), ("head_dim", 128), ("value_dim", 128),
                             ("causal", False), ("max_context", 131072)):
            self.assertNotEqual(g, replace(g, **{field: value}), field)

    def test_bounded_matrix_covers_production_and_adversarial_geometry(self):
        cases = diagnostic.correctness_geometries()
        self.assertTrue({1, 4, 16, 32, 3, 15, 17, 31, 33} <= {x.batch for x in cases})
        self.assertTrue({1, 7, 8, 9} <= {x.query for x in cases})
        self.assertTrue({2047, 2048, 2049, 32768} <= {x.context for x in cases})
        self.assertEqual({x.splits for x in cases}, {0, 1, 2})
        for case in diagnostic.timing_geometries():
            self.assertEqual((case.page, case.query, case.splits, case.causal), (1, 8, 0, True))
            self.assertEqual(case.max_k, 131072)
        production_width = [case for case in cases if case.max_context == 131072]
        self.assertEqual({case.batch for case in production_width}, {1, 4, 16, 32})


class DiagnosticArtifact(unittest.TestCase):
    def test_prepare_uses_actual_table_width_and_rejects_geometry_drift(self):
        fixture = object.__new__(diagnostic.Sequence)
        fixture.geometry = diagnostic.Geometry(4, 8, 4096, max_context=131072)
        fixture.torch = SimpleNamespace(float8_e4m3fn="fp8")
        fixture.native = SimpleNamespace(get_scheduler_metadata=lambda **args: args)
        fixture.lengths, fixture.cu_q = object(), object()
        fixture.tables = {(-1, -1): SimpleNamespace(shape=(4, 131072))}
        args = fixture.prepare((-1, -1))
        self.assertEqual(args["max_seqlen_k"], 131072)
        self.assertIs(args["cache_seqlens"], fixture.lengths)
        fixture.tables[(-1, -1)].shape = (4, 4104)
        with self.assertRaises(AssertionError):
            fixture.prepare((-1, -1))

    def test_timing_and_control_rows_expose_reporter_token_field(self):
        tree = ast.parse(Path(diagnostic.__file__).read_text())
        rows = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute) and node.func.attr == "update"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in ("aa", "result")]
        self.assertEqual(len(rows), 2)
        for row in rows:
            fields = {keyword.arg: keyword.value for keyword in row.keywords}
            self.assertIn("tokens", fields, "Paired report rows require tokens")
            expression = compile(ast.Expression(fields["tokens"]), "timing-row", "eval")
            for geometry in diagnostic.timing_geometries():
                self.assertEqual(eval(expression, {"geometry": geometry}),
                                 geometry.batch * geometry.query)

    def test_actual_target_config_hash_and_layer_order(self):
        config, proof = diagnostic.load_config()
        self.assertEqual(len(config["layer_types"]), 62)
        self.assertEqual(proof["layer_type_counts"], {"sliding_attention": 46, "full_attention": 16})
        self.assertEqual(config["layer_types"][:2], ["sliding_attention", "full_attention"])

    def test_target_config_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text('{"text_config": {}}')
            with self.assertRaisesRegex(AssertionError, "hash mismatch"):
                diagnostic.load_config(path)

    def test_diagnostic_carries_exact_parent_and_cannot_claim_production_delta(self):
        target = ROOT / "candidates/S024-fa3-scheduler"
        parent = ROOT / "candidates/S007-map-norm-prefix"
        self.assertEqual((target / "patch.diff").read_bytes(), (parent / "patch.diff").read_bytes())
        self.assertEqual((target / "flags").read_bytes(), (parent / "flags").read_bytes())
        manifest = json.loads((target / "manifest.json").read_text())
        self.assertEqual(manifest["patch_sha256"], diagnostic.PARENT_SHA256)
        self.assertEqual(manifest["changed_from_parent"], [])
        self.assertFalse(manifest["production_patch_delta"])
        self.assertEqual(manifest["family"], "fa3_scheduler")
        self.assertEqual(hashlib.sha256((target / "patch.diff").read_bytes()).hexdigest(),
                         diagnostic.PARENT_SHA256)

    def test_stage_prepares_inside_call_and_retains_metadata_lifetime(self):
        # Execute the actual stage orchestration with fake native operations.
        fixture = object.__new__(diagnostic.Sequence)
        fixture.unique_windows = ((2047, 0), (-1, -1))
        fixture.windows = ((2047, 0), (-1, -1), (2047, 0))
        calls, counter = [], [0]
        def prepare(window):
            counter[0] += 1
            token = (window, counter[0])
            calls.append(("prepare", token))
            return token
        fixture.prepare = prepare
        fixture.call = lambda index, metadata: (index, metadata)
        first = fixture.stage(True)
        second = fixture.stage(True)
        self.assertEqual(len(calls), 4)
        self.assertIs(first[0][0][1], first[0][2][1])
        self.assertIs(first[0][0][1], first[1][0])
        self.assertNotEqual(first[1], second[1])
        baseline = fixture.stage(False)
        self.assertEqual(len(calls), 4)
        self.assertEqual(baseline[1], ())
        self.assertTrue(all(metadata is None for _, metadata in baseline[0]))

    def test_trace_separates_prepare_count_from_total_launch_count(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.json"
            path.write_text(json.dumps({"traceEvents": [
                {"ph": "X", "name": "FA3_SCHED_SUPPLIED", "ts": 10, "dur": 20},
                {"cat": "kernel", "name": "prepare_varlen_num_blocks_kernel", "ts": 11},
                {"cat": "kernel", "name": "attention", "ts": 12},
                {"cat": "kernel", "name": "zero_counter", "ts": 13}]}))
            result = diagnostic.trace_counts(path)["FA3_SCHED_SUPPLIED"]
            self.assertEqual(result["prepare_launches"], 1)
            self.assertEqual(result["total_gpu_launches"], 3)


if __name__ == "__main__":
    unittest.main()
