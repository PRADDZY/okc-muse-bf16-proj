import unittest

from serving.paired_timing import timed_pair
from serving.report_experiment import timing_protocol


class PairedTiming(unittest.TestCase):
    def test_faster_route_retimes_both_sides_without_changing_order(self):
        calls = []
        def measure(graph, repeats):
            calls.append((graph, repeats))
            return repeats * {"a": 0.04, "b": 0.02}[graph]
        pair, block = timed_pair((("candidate", "b"), ("stock", "a")), 100, 20, measure)
        self.assertEqual([x[0] for x in calls], ["b", "a", "b", "a"])
        self.assertEqual(calls[0][1], calls[1][1])
        self.assertEqual(calls[2][1], calls[3][1])
        self.assertGreaterEqual(min(block["elapsed_ms"].values()), 20)
        self.assertAlmostEqual(pair["stock"] / pair["candidate"], 2)
        self.assertTrue(timing_protocol({"pairs": [pair] * 30, "timing_blocks": [block] * 30, "blocks": 30})[0])

    def test_slowest_rank_to_reach_minimum_controls_repeats(self):
        pair, block = timed_pair((("stock", 0), ("candidate", 1)), 100, 20,
                                 lambda graph, count: count * 0.25, lambda value: value / 2)
        self.assertEqual(block["attempts"], 2)
        self.assertGreaterEqual(block["synchronized_minimum_ms"], 20)

    def test_bad_timing_and_bounded_nonconvergence_fail(self):
        for value in (0, float("nan"), float("inf")):
            with self.assertRaises(RuntimeError):
                timed_pair((("stock", 0), ("candidate", 1)), 10, 20, lambda g, n: value)
        with self.assertRaises(RuntimeError):
            timed_pair((("stock", 0), ("candidate", 1)), 10, 20, lambda g, n: 1, max_attempts=2)

    def test_original_short_blocks_cannot_promote(self):
        case = {"pairs": [{"stock": 90, "candidate": 78}] * 30,
                "repeats_per_block": 100, "blocks": 30}
        self.assertEqual(timing_protocol(case), (False, 7.8))


if __name__ == "__main__":
    unittest.main()
