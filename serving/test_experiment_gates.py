"""Protect allocation requirements and cross-process promotion evidence."""
import json
from pathlib import Path
import tempfile
import unittest

from serving.report_experiment import summarize
from serving.run_experiment import benchmark_spec


class ExperimentGates(unittest.TestCase):
    def test_local_draft_changes_do_not_request_two_gpus(self):
        for family in ("selector", "draft_kv", "draft_kv_prefix", "fa3",
                       "ep_tiles", "prefill_grouped", "projection_shard", "spec_tree"):
            self.assertEqual(benchmark_spec(family)[1], 1)
        self.assertEqual(benchmark_spec("dflash")[1], 2)
        with self.assertRaises(ValueError):
            benchmark_spec("misspelled-family")

    def summary(self, intervals, names=("stage", "stage"), *, deployable=True, diagnostic=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "run.json"
            path.write_text(json.dumps({"candidate": "test", "status": "PASS", "remaining_sandboxes": 0,
                "sessions": [{"status": "PASS"}, {"status": "PASS"}]}))
            directory = root / "run"
            directory.mkdir()
            for index, interval in enumerate(intervals):
                case = {"name": names[index], "tokens": 8, "stock_us": 30, "candidate_us": 25,
                        "speedup_percent": 20, "paired_bootstrap_95_percent": interval,
                        "pairs": [{"stock": 30, "candidate": 25}] * 30,
                        "blocks": 30, "repeats_per_block": 1000}
                if diagnostic:
                    case = {"measurement": "tree construction", "median_us": 25}
                (directory / f"session-{index+1}.json").write_text(json.dumps(
                    {"cases": [case], "deployable": deployable}))
            return summarize(path)

    def test_one_process_gain_cannot_promote(self):
        self.assertEqual(self.summary(([1, 3], [-1, 1]))["decision"], "REVIEW_MIXED_COMPONENT_RESULTS")
        self.assertEqual(self.summary(([1, 3], [1, 3]))["decision"], "LOCAL_SURVIVOR_REQUIRES_OFFICIAL_CHECK")

    def test_different_case_coverage_cannot_promote(self):
        self.assertEqual(self.summary(([1, 3], [1, 3]), ("walk", "full"))["decision"],
                         "INCOMPLETE_COMPONENT_VALIDATION")

    def test_component_only_success_cannot_promote(self):
        result = self.summary(([1, 3], [1, 3]), deployable=False)
        self.assertEqual(result["decision"], "REVIEW_MIXED_COMPONENT_RESULTS")
        self.assertTrue(all(not row["promotion_eligible"] for row in result["rows"]))

    def test_unpaired_tree_cost_is_diagnostic_not_speedup(self):
        result = self.summary(([1, 3], [1, 3]), deployable=False, diagnostic=True)
        self.assertEqual(result["decision"], "INCOMPLETE_COMPONENT_VALIDATION")
        self.assertEqual(result["rows"], [])
        self.assertEqual(len(result["diagnostics"]), 2)
        self.assertIsNone(result["official_score"])


if __name__ == "__main__":
    unittest.main()
