"""Protect allocation requirements and cross-process promotion evidence."""
import json
from pathlib import Path
import tempfile
import unittest

from serving.report_experiment import summarize
from serving.run_experiment import benchmark_spec


class ExperimentGates(unittest.TestCase):
    def test_local_draft_changes_do_not_request_two_gpus(self):
        for family in ("selector", "draft_kv", "draft_kv_prefix", "fa3"):
            self.assertEqual(benchmark_spec(family)[1], 1)
        self.assertEqual(benchmark_spec("dflash")[1], 2)
        with self.assertRaises(ValueError):
            benchmark_spec("misspelled-family")

    def summary(self, intervals, names=("stage", "stage")):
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
                (directory / f"session-{index+1}.json").write_text(json.dumps({"cases": [case]}))
            return summarize(path)

    def test_one_process_gain_cannot_promote(self):
        self.assertEqual(self.summary(([1, 3], [-1, 1]))["decision"], "REVIEW_MIXED_COMPONENT_RESULTS")
        self.assertEqual(self.summary(([1, 3], [1, 3]))["decision"], "LOCAL_SURVIVOR_REQUIRES_OFFICIAL_CHECK")

    def test_different_case_coverage_cannot_promote(self):
        self.assertEqual(self.summary(([1, 3], [1, 3]), ("walk", "full"))["decision"],
                         "INCOMPLETE_COMPONENT_VALIDATION")


if __name__ == "__main__":
    unittest.main()
