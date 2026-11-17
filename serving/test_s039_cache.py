"""CPU budget/source/protocol contracts; CUDA cache correctness is still untested."""
import ast
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from serving import build_s039 as build
from serving import compose_foundations as compose
from serving import bench_window_free_s039 as bench
from serving import window_free_plan as plans
from serving.common import ROOT


class S039Contracts(unittest.TestCase):
    def test_exact_native_cells_from_pinned_configs(self):
        target = json.loads((ROOT / "candidates/S027-fa3-scheduler-reuse/target-config-6b5fa7b.raw.json").read_text())["text_config"]
        draft = json.loads((ROOT / "snapshots/draft-config-46c90f4.raw.json").read_text())
        cell = 2 * target["head_dim"] * (target["num_key_value_heads"] // 8)
        self.assertEqual(cell * target["layer_types"].count("full_attention"), plans.FULL_BYTES)
        self.assertEqual(cell * target["layer_types"].count("sliding_attention"), plans.SWA_BYTES)
        self.assertEqual(2 * 2 * draft["head_dim"] * (draft["num_key_value_heads"] // 8) * draft["num_hidden_layers"], plans.DRAFT_BYTES)

    def test_fixed_budget_is_not_capacity_times_window(self):
        reference = plans.BASELINE.allocation()
        for stage, (_, candidate) in plans.STAGES.items():
            with self.subTest(stage=stage):
                production, local = candidate.allocation(), candidate.allocation(8)
                self.assertLessEqual(production["device_bytes"], reference["device_bytes"])
                self.assertLessEqual(local["device_bytes"], reference["device_bytes"] / 8)
                self.assertLessEqual(production["combined_host_bytes"], reference["combined_host_bytes"] + 100000)
                self.assertEqual(local["target_host_bytes"], candidate.local_host_gb * 10**9)
                self.assertGreater(local["combined_host_bytes"], local["target_host_bytes"])
        self.assertEqual([plans.STAGES[s][1].local_host_gb for s in ("08", "04", "02")], [20, 18, 16])
        self.assertLess(plans.STAGES["02"][1].allocation(8)["swa_tokens"], 32 * 2048)
        self.assertGreater(plans.STAGES["02"][1].allocation()["swa_tokens"], 32 * 2048 + 16384)

    def test_real_pinned_host_split_and_draft_sidecar_accounting(self):
        path = ROOT / "sglang/python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py"
        node = next(n for n in ast.parse(path.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == "_split_hicache_size")
        scope = {"Any": object}
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
        for _, candidate in plans.STAGES.values():
            allocation = candidate.allocation(8)
            full, swa = allocation["full_tokens"], allocation["swa_tokens"]
            pools = (SimpleNamespace(host_capacity_bytes=(full + 1) * plans.FULL_BYTES),
                     SimpleNamespace(host_capacity_bytes=(swa + 1) * plans.SWA_BYTES))
            full_gb, swa_gb = scope["_split_hicache_size"](candidate.local_host_gb, pools)
            self.assertAlmostEqual(full_gb + swa_gb, candidate.local_host_gb)
            # Independent target pools reserve a sentinel page; draft exactly
            # follows the target FULL host tokens, with no extra sentinel.
            host_full = int(full_gb * 1e9 // plans.FULL_BYTES) + 1
            host_swa = int(swa_gb * 1e9 // plans.SWA_BYTES) + 1
            actual = host_full * (plans.FULL_BYTES + plans.DRAFT_BYTES) + host_swa * plans.SWA_BYTES
            self.assertLess(abs(actual - allocation["combined_host_bytes"]), actual * .001)

    def test_unknown_budget_and_partial_pair_rejected(self):
        for ratio, host in ((.1, 128), (.4, 160), (.2, 144), (.8, 20)):
            with self.assertRaises(ValueError):
                plans.CachePlan(ratio, host, True)
        with self.assertRaises(ValueError):
            plans.stage_plan("sweep")

    def test_flags_preserve_parent_and_separate_fixed_changes(self):
        flags = b"# protected flags\n--chunked-prefill-size 8192\n"
        self.assertEqual(build.flags_for(flags, "08"), flags)
        self.assertEqual(build.flags_for(flags, "04"), flags + b"--swa-full-tokens-ratio 0.4\n--hicache-size 144\n")
        for changed in (b"--hicache-size 160\n", b"--swa-full-tokens-ratio=0.8\n"):
            with self.assertRaises(ValueError):
                build.flags_for(changed, "08")

    def test_synthetic_forks_preserve_prefix_and_fit_scaled_full_budget(self):
        for case in bench.SCENARIOS:
            last_turn = case.turns - 1
            tokens = [bench.legacy.tokens_for(case, user, last_turn) for user in range(case.concurrency)]
            unique = case.shared + sum(len(row) - case.shared for row in tokens)
            self.assertLess(unique, plans.BASELINE.local_full_capacity)
            for user, row in enumerate(tokens):
                previous = bench.legacy.tokens_for(case, user, 0)
                self.assertEqual(row[:len(previous)], previous)
                self.assertEqual(row[:case.shared], tokens[0][:case.shared])
            if case.concurrency == 32:
                self.assertLess(max(map(len, tokens)), 2048)
                self.assertLess(unique, plans.STAGES["02"][1].allocation(8)["swa_tokens"])

    def test_stage_summary_requires_gain_beyond_aa_and_no_recompute(self):
        pairs = [{"stock": 100, "candidate": 90}] * 7
        counters = [{"stock": {"foreground_recompute_tokens": 50},
                     "candidate": {"foreground_recompute_tokens": 50}}] * 7
        result = bench.paired_summary(pairs, counters, [-1, 1], lambda _: [9, 12])
        self.assertTrue(result["beats_aa_noise"])
        self.assertTrue(result["recompute_no_regression"])
        self.assertFalse(bench.paired_summary(pairs, counters, [-15, 15], lambda _: [9, 12])["beats_aa_noise"])
        counters = [{"stock": {"foreground_recompute_tokens": 50},
                     "candidate": {"foreground_recompute_tokens": 51}}]
        self.assertFalse(bench.paired_summary(pairs, counters, [-1, 1], lambda _: [9, 12])["recompute_no_regression"])

    def test_production_chunk_cases_require_actual_freeing_not_callbacks(self):
        pressure = [c for c in bench.SCENARIOS if c.name in bench.PRODUCTION_PRESSURE_CASES]
        self.assertEqual(len(pressure), 2)
        for case in pressure:
            self.assertEqual(case.chunk, 16384)
            self.assertGreater(case.prompt, case.chunk)
            counts = {arm: {"window_free_calls": 100, "window_free_tokens": 0}
                      for arm in ("stock", "candidate")}
            with self.assertRaisesRegex(AssertionError, "no actual"):
                bench.require_mechanism(case, counts, False)
            counts["candidate"]["window_free_tokens"] = 1
            self.assertTrue(bench.require_mechanism(case, counts, False)["requires_positive_freeing"])
            with self.assertRaisesRegex(AssertionError, "stock"):
                bench.require_mechanism(case, counts, True)
            counts["stock"]["window_free_tokens"] = 2
            self.assertTrue(bench.require_mechanism(case, counts, True)["requires_positive_freeing"])
        control = next(c for c in bench.SCENARIOS if c.name == "pressure-16")
        self.assertEqual(control.chunk, 2048)
        self.assertFalse(bench.require_mechanism(control, {}, False)["requires_positive_freeing"])

    def test_actual_pinned_free_primitive_distinguishes_2048_from_16384(self):
        path = ROOT / "sglang/python/sglang/srt/mem_cache/common.py"
        node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)
                    and n.name == "free_swa_out_of_window_slots")
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        scope = {"ComponentType": SimpleNamespace(SWA="SWA"),
                 "ceil_align": lambda value, page: ((value + page - 1) // page) * page}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future, node], type_ignores=[])), str(path), "exec"), scope)
        class Row:
            def __getitem__(self, index):
                return list(range(20000))[index[1]]
        for chunk, protected, expected in ((2048, 0, 0), (4096, 2048, 0), (16384, 0, 14335)):
            state = {"evicted": 0}
            kv = SimpleNamespace(holds_kv=True, cache_protected_len=protected, req_pool_idx=0,
                get_evicted_seqlen=lambda _: state["evicted"],
                set_evicted_seqlen=lambda _, value: state.update(evicted=value),
                swa_dead_lo=lambda _: protected)
            freed = []
            scope["free_swa_out_of_window_slots"](SimpleNamespace(kv=kv), chunk - 1,
                sliding_window_size=2048, page_size=1,
                req_to_token_pool=SimpleNamespace(req_to_token=Row()),
                token_to_kv_pool_allocator=SimpleNamespace(free_swa_segment=lambda ids, **_: freed.extend(ids)))
            self.assertEqual(len(freed), expected)

    def test_wrong_ancestor_and_cache_mutating_descendant_rejected(self):
        anchor = compose.Artifact({"name": build.PARENT, "patch_sha256": build.PARENT_SHA}, {}, b"", "manifest")
        descendant = compose.Artifact({"name": "explicit-descendant", "patch_sha256": "new",
            "comparison_parent": {"candidate": build.PARENT, "patch_sha256": build.PARENT_SHA}},
            {build.HOOK: "changed cache hook"}, b"", "manifest")
        with patch.object(compose, "load_artifact", return_value=anchor):
            with self.assertRaises(ValueError):
                build.verified_parent(build.PARENT, "wrong", lambda _: "base")
        with patch.object(compose, "load_artifact", side_effect=[descendant, anchor]):
            with self.assertRaisesRegex(ValueError, "cache subsystem"):
                build.verified_parent("explicit-descendant", "new", lambda _: "base")
        unknown = compose.Artifact({"name": "old-S018", "patch_sha256": "old"}, {}, b"", "manifest")
        with patch.object(compose, "load_artifact", return_value=unknown):
            with self.assertRaisesRegex(ValueError, "not a verified S034"):
                build.verified_parent("old-S018", "old", lambda _: "base")

    def test_explicit_descendant_may_change_unrelated_weight_setup(self):
        anchor = compose.Artifact({"name": build.PARENT, "patch_sha256": build.PARENT_SHA}, {}, b"", "anchor")
        descendant = compose.Artifact({"name": "memory-repair", "patch_sha256": "new",
            "comparison_parent": {"candidate": build.PARENT, "patch_sha256": build.PARENT_SHA}},
            {"python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py": "new memory setup"}, b"", "descendant")
        with patch.object(compose, "load_artifact", side_effect=[descendant, anchor]):
            selected, chain = build.verified_parent("memory-repair", "new", lambda _: "base")
        self.assertIs(selected, descendant)
        self.assertEqual(len(chain), 2)

    def test_source_parent_wins_over_distinct_comparison_floor(self):
        anchor = compose.Artifact({"name": build.PARENT, "patch_sha256": build.PARENT_SHA}, {}, b"", "anchor")
        descendant = compose.Artifact({"name": "memory-repair", "patch_sha256": "new",
            "source_parent": {"candidate": build.PARENT, "patch_sha256": build.PARENT_SHA},
            "comparison_parent": {"candidate": "S018-memory-floor", "patch_sha256": "old"}}, {}, b"", "descendant")
        with patch.object(compose, "load_artifact", side_effect=[descendant, anchor]):
            _, chain = build.verified_parent("memory-repair", "new", lambda _: "base")
        self.assertEqual(chain[-1]["candidate"], build.PARENT)


class S039ExportContracts(unittest.TestCase):
    def test_exported_fixed_set_preserves_exact_parent_sources(self):
        read_base = lru_cache(None)(compose.read_base_source)
        parent, chain = build.verified_parent(build.PARENT, build.PARENT_SHA, read_base)
        previous = build.PARENT
        patch_hash = None
        for stage in ("08", "04", "02"):
            name = build.NAME + ("" if stage == "08" else "-" + stage)
            candidate = compose.load_artifact(ROOT / "candidates" / name, read_base)
            self.assertEqual(candidate.manifest["comparison_parent"]["candidate"], previous)
            for path, source in parent.sources.items():
                self.assertEqual(candidate.sources[path], source)
            self.assertEqual(set(candidate.sources) - set(parent.sources), {build.HOOK})
            self.assertEqual(candidate.sources[build.HOOK], read_base(build.HOOK).replace(build.REMOVED, ""))
            self.assertEqual(candidate.manifest["cache_plan"], plans.stage_plan(stage))
            self.assertEqual(candidate.flags, build.flags_for(parent.flags, stage))
            if patch_hash is not None:
                self.assertEqual(candidate.manifest["patch_sha256"], patch_hash)
            patch_hash = candidate.manifest["patch_sha256"]
            previous = name
            for path, expected in candidate.manifest["harness_sha256"].items():
                self.assertEqual(compose.sha256((ROOT / path).read_bytes()), expected)


if __name__ == "__main__":
    unittest.main()
