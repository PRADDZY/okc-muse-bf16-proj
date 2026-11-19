import json
from pathlib import Path
import unittest

from serving.serving_frontier import estimate_score, reconstruct_score


RECEIPTS = Path(__file__).with_name("results") / "official"


def receipt(directory):
    return json.loads((RECEIPTS / directory / "terminal.json").read_text(encoding="utf-8"))


class ServingFrontierTests(unittest.TestCase):
    def setUp(self):
        self.s037 = receipt("S037-scored-20261118")

    def test_reconstructs_both_official_scores_from_credited_ratios(self):
        for data, expected in (
            (receipt("S007-scored-20261114"), 1.0477),
            (self.s037, 1.4286),
        ):
            with self.subTest(score=expected):
                result = reconstruct_score(data)
                self.assertEqual(round(result["reconstructed_score"], 4), expected)
                self.assertEqual(result["official_score"], expected)

    def test_log_log_interpolation_and_observed_endpoint(self):
        result = estimate_score(self.s037, self.s037)
        self.assertAlmostEqual(result["estimated_score"], 1.4275807136, places=8)
        self.assertEqual(result["points"][0]["candidate_loads"], [1, 4])
        endpoint = result["points"][-1]
        self.assertEqual(endpoint["tok_s_per_gpu"], 17912)
        self.assertEqual(endpoint["candidate_loads"], [32])

    def test_partial_check_uses_s037_only_when_explicit_and_marks_assumptions(self):
        candidate = receipt("S041-check32-20261119")
        with self.assertRaisesRegex(ValueError, "missing candidate loads"):
            estimate_score(candidate, self.s037)
        result = estimate_score(candidate, self.s037, assume_baseline=True)
        self.assertEqual(result["assumed_loads"], [1, 4, 16])
        self.assertEqual(result["observed_loads"], [32])
        self.assertTrue(result["points"][0]["uses_assumptions"])
        self.assertTrue(result["points"][2]["uses_assumptions"])
        self.assertFalse(result["points"][-1]["uses_assumptions"])

    def test_unattained_fast_stock_target_leaves_score_unknown(self):
        rungs = self.s037["data"]["result"]["rungs"]
        rungs[0]["tok_s_per_user_e2e"] = 100
        result = estimate_score(self.s037, self.s037)
        self.assertIsNone(result["estimated_score"])
        self.assertIsNone(result["points"][0]["tok_s_per_gpu"])

    def test_explicit_assumed_candidate_rows_retain_provenance(self):
        baseline = self.s037["data"]["result"]["rungs"]
        rows = [
            {**rung, "source": "assumed", "tok_s_per_gpu": rung["tok_s_per_gpu"] * 1.3172,
             "tok_s_per_user_e2e": rung["tok_s_per_user_e2e"] * 1.3172}
            for rung in baseline
        ]
        result = estimate_score({"rungs": rows}, self.s037)
        self.assertAlmostEqual(result["estimated_score"], 2.0, places=5)
        self.assertEqual(result["observed_loads"], [])
        self.assertEqual(result["assumed_loads"], [1, 4, 16, 32])


if __name__ == "__main__":
    unittest.main()
