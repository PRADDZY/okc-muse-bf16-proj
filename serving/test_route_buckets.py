"""CPU contracts for S030 ownership, counts, fallback and immutable provenance."""
import ast
import hashlib
import random
import unittest

from serving.build_s030 import candidate_source, parent_sources, MUSE, PARENT_SHA
from serving.common import ROOT
from serving.route_bucket_reference import certify_buckets, route_buckets


class RouteBucketTests(unittest.TestCase):
    def test_sparse_dense_boundary(self):
        ids = [0] * 16 + [1] * 17 + [2] * 32 + [3] * 33 + [-1] * 7
        counts, tables = route_buckets(ids, 4)
        self.assertEqual(counts, [16, 17, 32, 33])
        self.assertEqual(tables[16][1], [0])
        self.assertEqual(tables[32][1], [1, 2, 3, 3])
        self.assertEqual(tables[16][2], [16, 0])
        self.assertEqual(tables[32][2], [128, 0])
        self.assertTrue(certify_buckets(ids, counts, tables))

    def test_all_remote_and_empty_bucket(self):
        for ids in ([], [-1] * 256, [0] * 8, [0] * 8192):
            counts, tables = route_buckets(ids, 32)
            self.assertTrue(certify_buckets(ids, counts, tables))
            if all(owner == -1 for owner in ids):
                self.assertEqual(tables, {16: ([], [], [0, 0]), 32: ([], [], [0, 0])})

    def test_stable_unique_coverage_with_ragged_counts(self):
        rng = random.Random(1301)
        for experts in (1, 3, 32, 64):
            for routes in (1, 31, 255, 1027, 8192):
                ids = [rng.randrange(-1, experts) for _ in range(routes)]
                counts, tables = route_buckets(ids, experts)
                self.assertTrue(certify_buckets(ids, counts, tables))
                for tile, (rows, owners, _) in tables.items():
                    self.assertLessEqual(len(rows), ((routes + experts * (tile - 1) + tile - 1) // tile) * tile)
                    self.assertEqual(owners, sorted(owners))
                    for expert in set(owners):
                        actual = [row for row in rows if row < routes and ids[row] == expert]
                        self.assertEqual(actual, [i for i, owner in enumerate(ids) if owner == expert])

    def test_detect_duplicate_wrong_owner_and_extent(self):
        ids = [0] * 16 + [1] * 17
        counts, tables = route_buckets(ids, 2)
        bad = {tile: (list(rows), list(owners), list(meta)) for tile, (rows, owners, meta) in tables.items()}
        bad[16][0][1] = 0
        with self.assertRaises(AssertionError):
            certify_buckets(ids, counts, bad)
        bad = {tile: (list(rows), list(owners), list(meta)) for tile, (rows, owners, meta) in tables.items()}
        bad[32][1][0] = 0
        with self.assertRaises(AssertionError):
            certify_buckets(ids, counts, bad)
        with self.assertRaises(AssertionError):
            certify_buckets(ids, [15, 18], tables)

    def test_invalid_domain(self):
        for ids, experts in (([-2], 32), ([32], 32), ([0], 0), ([0], 65)):
            with self.assertRaises(ValueError):
                route_buckets(ids, experts)


class SourceContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = parent_sources()
        cls.candidate = candidate_source(cls.sources[MUSE])
        cls.tree = ast.parse(cls.candidate)
        cls.model = next(n for n in cls.tree.body if isinstance(n, ast.ClassDef) and n.name == 'MuseSpark1xFp4Experts')
        cls.method = next(n for n in cls.model.body if isinstance(n, ast.FunctionDef) and n.name == '_marlin_expert_outputs')

    def test_parent_hash_unchanged(self):
        path = ROOT / 'candidates/S018-ep-tile-correction/patch.diff'
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), PARENT_SHA)

    def test_two_bucket_loops_and_shared_activation(self):
        loops = [n for n in self.method.body if isinstance(n, ast.For) and ast.unparse(n.iter) == 'route_tables']
        self.assertEqual(len(loops), 2)
        calls = [n for n in ast.walk(self.method) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        gemms = [n for n in calls if n.func.id == 'moe_wna16_marlin_gemm']
        self.assertEqual(len(gemms), 2)
        self.assertEqual(sum(n.func.id == 'silu_and_mul' for n in calls), 1)
        for gemm in gemms:
            options = {k.arg: ast.literal_eval(k.value) for k in gemm.keywords if isinstance(k.value, ast.Constant)}
            self.assertFalse(options['use_atomic_add'])
            self.assertTrue(options['use_fp32_reduce'])
            self.assertTrue(options['expert_ids_are_sorted'])
            self.assertTrue(options['has_inactive_prefix_count'])

    def test_only_expert_method_changed(self):
        parent = self.sources[MUSE]
        begin = parent.index('    def _marlin_expert_outputs(')
        end = parent.index('    def _forward_marlin(', begin)
        new_end = self.candidate.index('    def _forward_marlin(', begin)
        self.assertEqual(parent[:begin], self.candidate[:begin])
        self.assertEqual(parent[end:], self.candidate[new_end:])
        self.assertLessEqual(max(map(len, self.candidate.splitlines())), 400)

    def test_fallback_retains_parent_heuristic(self):
        guard = next(n for n in self.method.body if isinstance(n, ast.If) and '8192' in ast.unparse(n.test))
        fallback = ast.unparse(ast.Module(body=guard.orelse, type_ignores=[]))
        self.assertIn('self.global_num_experts', fallback)
        self.assertIn('moe_align_block_size', fallback)
        self.assertIn('route_tables =', fallback)
        helper = (ROOT / 'route_bucket_kernel.py').read_text()
        self.assertNotIn('.item(', helper)
        self.assertNotIn('.cpu(', helper)
        self.assertNotIn('atomic_add', helper)

    def test_fixed_whole_stage_gate_and_oracle_assertion(self):
        source = (ROOT / 'bench_route_buckets.py').read_text()
        tree = ast.parse(source)
        constants = {node.targets[0].id: ast.literal_eval(node.value)
            for node in tree.body if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Constant)}
        self.assertEqual(constants['MAX_RELATIVE_L2'], 0.01)
        self.assertNotIn('validator=bench.finite_stage', source)
        self.assertIn("check['outside_fp32_envelope'] == 0", source)
        self.assertIn("assert stage_screen(a, b)", source)
        self.assertIn("'eligible for full-model gate; not certified for official score'", source)


if __name__ == '__main__':
    unittest.main()
