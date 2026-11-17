"""S030b bounded tile repair, parent preservation and padding capacity contracts."""
import ast
import hashlib
import random
import unittest

from serving import build_s030b as builder
from serving import compose_foundations as compose
from serving.common import ROOT
from serving.route_bucket_adaptive_reference import bucket_tiles, route_buckets, certify_buckets


class AdaptiveRouteTests(unittest.TestCase):
    def test_parent_heuristic_geometry_and_bucket_tiles(self):
        expected = {32: 8, 64: 8, 128: 8, 256: 16, 1024: 48}
        for tokens, tile in expected.items():
            selected = next(b for b in (8, 16, 32, 48, 64) if tokens * 8 / 256 / b < 0.9)
            self.assertEqual(selected, tile)
        self.assertEqual([bucket_tiles(p) for p in (8, 16, 32, 48, 64)],
                         [(8, 32), (16, 32), (16, 32), (16, 48), (16, 64)])

    def test_sparse_threshold_multiple_small_blocks_and_all_tiles(self):
        ids = [0] * 8 + [1] * 9 + [2] * 16 + [3] * 17 + [4] * 32 + [5] * 33 + [-1] * 5
        for parent in (8, 16, 32, 48, 64):
            counts, tables = route_buckets(ids, 32, parent)
            self.assertTrue(certify_buckets(ids, counts, tables, parent))
            small, large = bucket_tiles(parent)
            self.assertEqual(tables[small][2][0], 40 if small == 8 else 48)
            self.assertEqual(set(tables[small][1]), {0, 1, 2})
            self.assertEqual(set(tables[large][1]), {3, 4, 5})

    def test_nondyadic_padding_above_vector_extent_and_capacity(self):
        rng = random.Random(1301)
        for experts in (1, 3, 32, 64):
            for rows in (1, 31, 255, 1027, 8192):
                for ids in ([0] * rows, [-1] * rows, [rng.randrange(-1, experts) for _ in range(rows)]):
                    for parent in (8, 16, 32, 48, 64):
                        counts, tables = route_buckets(ids, experts, parent)
                        self.assertTrue(certify_buckets(ids, counts, tables, parent))
                        for tile, (routes, owners, meta) in tables.items():
                            capacity = (rows + experts * (tile - 1) + tile - 1) // tile * tile
                            self.assertLessEqual(meta[0], capacity)
                            self.assertEqual(len(routes), len(owners) * tile)
        _, tables = route_buckets([0] * 8192, 32, 48)
        self.assertEqual(tables[48][2], [8208, 0])
        self.assertEqual(tables[48][0][-16:], [8192] * 16)

    def test_invalid_domain_or_corrupted_metadata_fails(self):
        for parent in (0, 24, 96):
            with self.assertRaises(ValueError):
                bucket_tiles(parent)
        for ids, experts in (([-2], 32), ([32], 32), ([0], 0), ([0], 65)):
            with self.assertRaises(ValueError):
                route_buckets(ids, experts, 8)
        ids = [0] * 16 + [1] * 17
        counts, tables = route_buckets(ids, 32, 8)
        tables[8][0][1] = 0
        with self.assertRaises(AssertionError):
            certify_buckets(ids, counts, tables, 8)


class AdaptiveSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = compose.load_artifact(ROOT / 'candidates' / builder.previous.PARENT)
        cls.source = builder.candidate_source(cls.parent.sources[builder.previous.MUSE])
        cls.method = next(n for n in ast.walk(ast.parse(cls.source))
                          if isinstance(n, ast.FunctionDef) and n.name == '_marlin_expert_outputs')

    def test_original_s030_and_parent_unchanged(self):
        for name, digest in ((builder.previous.PARENT, builder.previous.PARENT_SHA),
            (builder.previous.NAME, '975ecbd32fb3411b7ee844635146c608e87a320004163eadb3bd0f86f01e529e')):
            self.assertEqual(hashlib.sha256((ROOT / 'candidates' / name / 'patch.diff').read_bytes()).hexdigest(), digest)

    def test_parent_selection_precedes_adaptive_call_and_fallback_stays(self):
        text = ast.unparse(self.method)
        self.assertLess(text.index('for block_size_m in _MARLIN'), text.index('if expert_map is not None and'))
        self.assertIn('marlin_route_buckets(local_topk_ids, self.num_local_experts, block_size_m)', text)
        guard = next(n for n in self.method.body if isinstance(n, ast.If) and '8192' in ast.unparse(n.test))
        self.assertIn('moe_align_block_size', ast.unparse(ast.Module(body=guard.orelse, type_ignores=[])))
        self.assertEqual(sum(isinstance(n, ast.For) and ast.unparse(n.iter) == 'route_tables'
                             for n in self.method.body), 2)

    def test_single_pack_launch_inactive_bin_and_explicit_padding(self):
        helper = (ROOT / 'route_bucket_adaptive_kernel.py').read_text()
        self.assertEqual(helper.count('_pack[('), 1)
        self.assertEqual(helper.count('tl.histogram('), 1)
        self.assertIn('num_local_experts + 1', helper)
        self.assertIn('count + pad', helper)
        for forbidden in ('.cpu(', '.item(', 'atomic_add', '_histogram[('):
            self.assertNotIn(forbidden, helper)

    def test_benchmark_matrix_and_bound_remain_original(self):
        base = (ROOT / 'bench_route_buckets.py').read_bytes()
        self.assertEqual(hashlib.sha256(base).hexdigest(),
                         '88773345f31db11aac44deaa5d788b7f8fe3baac060860de4ad9506750fd2569')
        wrapper = (ROOT / 'bench_route_buckets_b.py').read_text()
        self.assertIn('campaign.main()', wrapper)
        self.assertIn('original_numerical_stage_checks(layer, functions, report, save)', wrapper)
        self.assertIn("((1024, 'mixed'), (1024, 'local'))", wrapper)
        self.assertIn('(8, 16, 32, 48, 64)', wrapper)


if __name__ == '__main__':
    unittest.main()
