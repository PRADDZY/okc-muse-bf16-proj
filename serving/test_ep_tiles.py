"""CPU-only adversarial tests for the independent cross-tile route oracle."""
import ast
from collections import Counter
from pathlib import Path
import random
import unittest


def load_oracle():
    path = Path(__file__).with_name("bench_ep_tiles.py")
    tree = ast.parse(path.read_text())
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                and node.name in ("canonical_route_lists", "logical_routes")]
    namespace = {}
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["canonical_route_lists"], namespace["logical_routes"]


canonical, logical = load_oracle()


class CanonicalRouteTests(unittest.TestCase):
    def test_known_padding_and_inactive_blocks(self):
        tokens, owners, metadata = canonical([1, -1, 0, 1, -1], 3, 2)
        self.assertEqual(tokens, [1, 4, 5, 2, 5, 5, 0, 3, 5])
        self.assertEqual(owners, [-1, 0, 1])
        self.assertEqual(metadata, [9, 1])

    def test_topology_survives_distinct_padding(self):
        rng = random.Random(1301)
        for count in (0, 1, 7, 256, 1032):
            ids = [rng.randrange(-1, 32) for _ in range(count)]
            expected = sorted(enumerate(ids))
            counts = Counter(ids)
            for block in (8, 16, 32, 48, 64):
                tokens, owners, metadata = canonical(ids, block, 256)
                self.assertEqual(logical(tokens, owners, metadata[0], block, ids), expected)
                self.assertEqual(metadata[0], sum((n + block - 1) // block * block for n in counts.values()))
                self.assertEqual(metadata[1], (counts[-1] + block - 1) // block)
                for expert in set(ids):
                    ordered = [route for route in tokens if route < count and ids[route] == expert]
                    self.assertEqual(ordered, [i for i, value in enumerate(ids) if value == expert])

    def test_reusing_another_tiles_padding_is_rejected(self):
        ids = [-1, 0, 1, 1, 2]
        tokens, owners, metadata = canonical(ids, 8, 3)
        with self.assertRaises(AssertionError):
            logical(tokens, owners, metadata[0], 16, ids)

    def test_duplicate_missing_and_wrong_owner_are_rejected(self):
        ids = [-1, 0, 1, 1]
        tokens, owners, metadata = canonical(ids, 2, 2)
        bad_tokens = list(tokens)
        bad_tokens[-1] = bad_tokens[-2]
        with self.assertRaises(AssertionError):
            logical(bad_tokens, owners, metadata[0], 2, ids)
        bad_owners = list(owners)
        bad_owners[-1] = 0
        with self.assertRaises(AssertionError):
            logical(tokens, bad_owners, metadata[0], 2, ids)

    def test_invalid_domains_are_rejected(self):
        for ids, tile, experts in (([-2], 8, 32), ([32], 8, 32), ([], 0, 32), ([], 8, 0)):
            with self.assertRaises(ValueError):
                canonical(ids, tile, experts)


if __name__ == "__main__":
    unittest.main()
