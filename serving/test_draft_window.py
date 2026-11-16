"""CPU-only independent attention-domain and immutable-candidate contracts."""
import ast
import hashlib
import json
from pathlib import Path
import random
import unittest


ROOT = Path(__file__).parent


def oracles():
    path = ROOT / "bench_draft_window.py"
    tree = ast.parse(path.read_text())
    names = {"compact_layout", "attended_physical_ids", "certified_compact_row"}
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    scope = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope


ORACLE = oracles()


class DraftWindowTests(unittest.TestCase):
    def test_boundaries_preserve_every_attended_physical_id(self):
        rng = random.Random(1301)
        for prefix in (0, 1, 2047, 2048, 2049, 2055, 4096, 8192, 65536):
            row = list(range(prefix + 8))
            rng.shuffle(row)
            compact, start, count = ORACLE["certified_compact_row"](row, prefix, row[prefix:])
            self.assertEqual(start + count, prefix)
            for query in range(8):
                self.assertEqual(ORACLE["attended_physical_ids"](row, prefix, query),
                                 ORACLE["attended_physical_ids"](compact, count, query))

    def test_page_alignment_preserves_domain_and_host_envelope(self):
        for page in (1, 16, 128):
            for prefix in range(2020, 2330):
                row = list(range(prefix + 8))
                compact, start, count = ORACLE["certified_compact_row"](row, prefix, row[prefix:], page=page)
                self.assertEqual(start % page, 0)
                self.assertLessEqual(count, min(prefix, 2048 + (page if page > 1 else 0)))
                for query in (0, 7):
                    self.assertEqual(ORACLE["attended_physical_ids"](row, prefix, query),
                                     ORACLE["attended_physical_ids"](compact, count, query))

    def test_shorter_window_and_rebased_query_are_detectable(self):
        prefix = 8192
        row = list(range(prefix + 8))
        compact, _, count = ORACLE["certified_compact_row"](row, prefix, row[prefix:], window=1024)
        self.assertNotEqual(ORACLE["attended_physical_ids"](row, prefix, 0),
                            ORACLE["attended_physical_ids"](compact, count, 0))
        self.assertNotEqual(list(range(2048, 2056)), list(range(prefix, prefix + 8)))

    def test_rebuild_replaces_rejected_and_prefix_hit_snapshots(self):
        row = [100000 + i for i in range(9000)]
        previous = None
        for prefix in (2047, 2048, 2055, 2050, 8192, 128):
            block = row[prefix:prefix + 8]
            compact, start, count = ORACLE["certified_compact_row"](row, prefix, block)
            self.assertEqual(compact[count:], block)
            self.assertEqual(compact[:count], row[start:prefix])
            if previous is not None:
                self.assertNotEqual(previous, compact)
            previous = compact

    def test_candidate_keeps_parent_source_and_existing_flag(self):
        directory = ROOT / "candidates/S025-draft-window"
        parent = ROOT / "candidates/S007-map-norm-prefix"
        patch = (directory / "patch.diff").read_bytes()
        self.assertEqual(patch, (parent / "patch.diff").read_bytes())
        manifest = json.loads((directory / "manifest.json").read_text())
        self.assertEqual(hashlib.sha256(patch).hexdigest(), manifest["patch_sha256"])
        self.assertEqual((directory / "flags").read_text().strip(), "--speculative-draft-window-size 2048")
        self.assertEqual(manifest["changed_from_parent"], [])
        self.assertFalse(manifest["promotion_eligible"])
        for item in manifest["benchmark_reference_files"]:
            self.assertEqual(hashlib.sha256((ROOT / "sglang" / item["path"]).read_bytes()).hexdigest(),
                             item["stock_sha256"])

    def test_fixture_all_five_layers_have_native_window(self):
        config = json.loads((ROOT / "snapshots/draft-config-46c90f4.raw.json").read_text())
        self.assertEqual(config["layer_types"], ["sliding_attention"] * 5)
        self.assertEqual(config["sliding_window"], 2048)
        self.assertFalse(config["is_causal"])

    def test_invalid_geometry_rejected(self):
        for args in ((-1, 2048, 1), (1, 0, 1), (1, 2048, 0)):
            with self.assertRaises(ValueError):
                ORACLE["compact_layout"](*args)


if __name__ == "__main__":
    unittest.main()
