import json
from pathlib import Path
import tempfile
import unittest

from serving.dflash_lookahead_replay import evaluate, evaluate_with_parity, load_trace, oracle_rounds, select_paths


def record(offset, target, *, prompt=0):
    ids = [list(range(100 + step * 16, 116 + step * 16)) for step in range(7)]
    scores = [[[2.0] + [0.0] * 15 for _ in range(16)] for _ in range(7)]
    return dict(
        offset=offset, anchor=99 if offset == 0 else 100, target_token=target,
        prompt_index=prompt, candidate_ids=ids, scores=scores,
        stock_tokens=[row[0] for row in ids],
    )


class LookaheadReplay(unittest.TestCase):
    def test_lookahead_can_trade_root_probability_for_a_better_suffix(self):
        row = record(0, 100)
        row["scores"][0][0] = [0.2, 0.0] + [-100.0] * 14
        row["scores"][1][0] = [0.0] * 16
        row["scores"][1][1] = [20.0] + [0.0] * 15
        greedy, lookahead = select_paths(row["candidate_ids"], row["scores"])
        self.assertEqual(greedy[0], 100)
        self.assertEqual(lookahead[0], 101)

    def test_oracle_can_take_a_shorter_commit(self):
        # Taking the maximum at offset zero reaches three slow rounds. Taking
        # one token first reaches a position that can finish in one round.
        self.assertEqual(oracle_rounds([3, 5, 1, 1, 1, 1]), 2)

    def test_replay_compares_the_same_completions(self):
        rows = [record(0, 100), record(1, 100), record(2, 100)]
        stock = {"cases": [{"prompt_index": 0, "output_ids": [99, 100, 100, 100],
                            "verify_ct": 2}]}
        report = evaluate(rows, stock, bootstrap_samples=10)
        self.assertEqual(report["rounds"], {"stock": 2, "lookahead": 2, "oracle": 2})
        self.assertEqual(report["verified_output_tokens"], 3)
        self.assertEqual(report["tokens_per_round"]["stock"], 1.5)
        self.assertTrue(report["stock_reference_passed"])

    def test_rejects_missing_or_duplicate_positions(self):
        for rows in ([record(0, 100), record(2, 100)],
                     [record(0, 100), record(0, 100)]):
            with self.subTest(offsets=[row["offset"] for row in rows]):
                with self.assertRaisesRegex(ValueError, "offset"):
                    evaluate(rows)

    def test_rejects_inconsistent_greedy_tokens(self):
        row = record(0, 100)
        row["stock_tokens"][0] = 101
        with self.assertRaisesRegex(ValueError, "stock path"):
            evaluate([row])

    def test_rejects_inconsistent_stock_verify_count(self):
        with self.assertRaisesRegex(ValueError, "round count"):
            evaluate([record(0, 100)],
                     {"cases": [{"prompt_index": 0, "output_ids": [99, 100],
                                 "verify_ct": 9}]})

    def test_rejects_inconsistent_reference_output_ids(self):
        with self.assertRaisesRegex(ValueError, "output IDs"):
            evaluate([record(0, 100)],
                     {"cases": [{"prompt_index": 0, "output_ids": [99, 101],
                                 "verify_ct": 1}]})

    def test_rejects_nonfinite_scores(self):
        row = record(0, 100)
        row["scores"][0][0][11] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            evaluate([row])

    def test_parity_report_preserves_diagnostic_and_rejected_cases(self):
        rows = [record(0, 100, prompt=index) for index in range(4)]
        stock = {"cases": [dict(prompt_index=index, output_ids=[99, 100], verify_ct=1)
                           for index in range(4)]}
        stock["cases"][3]["verify_ct"] = 2
        parity = {"cases": [dict(prompt_index=index, same_shape=same, target_equal=target)
                            for index, (same, target) in enumerate(
                                [(True, True), (True, False), (False, False), (True, True)])]}
        report = evaluate_with_parity(rows, stock, parity)
        self.assertEqual(report["target_only_mismatch"], [1])
        self.assertEqual(report["stock_vs_trace_mismatch"], [2])
        self.assertIn("round count", report["stock_replay_mismatch"][3])
        self.assertEqual(report["strict_target_parity"]["prompts"], 1)
        self.assertEqual(report["same_verify_shape"]["prompts"], 2)

    def test_loads_utf8_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.jsonl"
            trace.write_text(json.dumps(record(0, 100)) + "\n", encoding="utf-8")
            self.assertEqual(load_trace(trace), [record(0, 100)])


if __name__ == "__main__":
    unittest.main()
