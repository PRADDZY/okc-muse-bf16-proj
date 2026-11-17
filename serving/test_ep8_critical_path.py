import unittest

import numpy as np

from serving.ep8_critical_path import CASES, make_routes, paired_rank_maxima, rank_route_counts


class EP8Contracts(unittest.TestCase):
    def test_distinct_global_routes_and_complete_ownership(self):
        for case in CASES:
            for iteration in range(10):
                ids = make_routes(case, 1301, iteration)
                owners = [(ids >= rank * 32) & (ids < (rank + 1) * 32) for rank in range(8)]
                np.testing.assert_array_equal(np.sum(owners, axis=0), np.ones_like(ids))
                self.assertEqual(rank_route_counts(ids), [int(x.sum()) for x in owners])
                if case["mode"] == "partition":
                    self.assertEqual(sorted(x for x in rank_route_counts(ids) if x), sorted(case["partition"]))
                if case["mode"] == "shared":
                    np.testing.assert_array_equal(np.sort(ids, axis=1), np.tile(np.sort(ids[0]), (len(ids), 1)))

    def test_deterministic_but_mutated_route_fixture(self):
        for case in CASES:
            np.testing.assert_array_equal(make_routes(case, 1301, 0), make_routes(case, 1301, 0))
            self.assertFalse(np.array_equal(make_routes(case, 1301, 0), make_routes(case, 1301, 1)))

    def test_maximum_precedes_summary_with_changing_critical_rank(self):
        samples = []
        for rank in range(8):
            stock = [1.0] * 8
            stock[rank] = 100.0
            samples.append({"stock": stock, "candidate": [50.0] * 8})
        result = paired_rank_maxima(samples)
        self.assertEqual(result["stock_us"], 100)
        self.assertEqual(result["speedup_percent"], 100)
        self.assertEqual(result["median_paired_saved_us"], 50)
        self.assertEqual([p["stock_critical_ranks"] for p in result["pairs"]], [[i] for i in range(8)])

    def test_arms_can_have_different_critical_ranks(self):
        value = paired_rank_maxima([{"stock": [100] + [10] * 7, "candidate": [5, 200] + [5] * 6}])
        self.assertEqual(value["speedup_percent"], -50)
        self.assertEqual(value["pairs"][0]["candidate_critical_ranks"], [1])

    def test_invalid_timings_and_duplicate_routes_rejected(self):
        for bad in ([], [{"stock": [1] * 7, "candidate": [1] * 8}],
                    [{"stock": [float('nan')] * 8, "candidate": [1] * 8}],
                    [{"stock": [1] * 8, "candidate": [0] * 8}]):
            with self.assertRaises(ValueError):
                paired_rank_maxima(bad)
        with self.assertRaises(ValueError):
            rank_route_counts(np.zeros((1, 8), dtype=np.int32))
        with self.assertRaises(ValueError):
            make_routes({"tokens": 1, "mode": "partition", "partition": [7]}, 1, 1)


if __name__ == '__main__':
    unittest.main()
