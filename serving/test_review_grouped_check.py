"""CPU-only fail-closed checks for S029b's explicit CHECK review path."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from serving import review_grouped_check as audit


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def session(seed):
    numerical = []
    for name, h, i, count in (("heterogeneous-real-k", 256, 128, 3),
        ("heterogeneous-real-k", 4096, 128, 3), ("dense", 4096, 128, 1),
        ("sparse", 4096, 128, 1), ("full-muse-geometry", 4096, 4096, 1)):
        numerical.extend({"name": name, "hidden": h, "intermediate": i, "experts": [
            {"checked_rows": 1, "activation_outside_bound": 0, "fc2_outside_bound": 0}]}
            for _ in range(count))
    finite = {"expected_finite": True, "actual_finite": True, "relative_l2": 0.0001}
    loading = []
    for h, i, e in ((256, 128, 3), (4096, 4096, 32)):
        size = e * 3 * h * i * 9 // 16
        loading.append({"shape": {"H": h, "I": i, "E": e}, "checkpoint_bytes": size,
            "initial_conversion": {"extra_peak_bytes": 100}, "reload_conversion": {"extra_peak_bytes": 100},
            "ownership": {"packed_codes_scale_bytes": size, "retained_checkpoint_bytes": 0,
                "global_scale_bytes": e * 8, "unique_packed_allocations": 4},
            **dict.fromkeys(("reload_same_pointers", "reload_matches_fresh_pack", "reload_matches_fresh_output_exact",
                "changed_weights_change_output", "eager_matches_replay", "all_remote_replay_zero"), True)})
    cases = []
    for name, m in audit.expected_cases().items():
        control = name.startswith(("parent-AA-", "candidate-BB-"))
        stock, candidate, ci = 40.0, 20.0, [90.0, 110.0]
        if control:
            candidate, ci = 40.0, [-1.0, 1.0]
        elif name.endswith("-remote"):
            candidate, ci = 41.0, [-3.0, -1.0]
        elif name == "local-m1-mixed":
            candidate, ci = 41.0, [-4.0, 2.0]
        case = {"name": name, "tokens": m, "stock_us": stock, "candidate_us": candidate,
            "speedup_percent": (stock / candidate - 1) * 100, "paired_bootstrap_95_percent": ci,
            "local_correctness_pass": True, "correctness_comparisons": [finite.copy() for _ in range(3)],
            "pairs": [{"stock": stock, "candidate": candidate} for _ in range(30)],
            "blocks": 30, "repeats_per_block": 1000}
        if control:
            case["promotion_eligible"] = False
        cases.append(case)
    args = ({}, {"capability": "(8, 0)"}, {"capability": "(10, 0)"}, {"dtype": "torch.float16"},
            {"h": "320"}, {"i": "192"}, {"group": "32"}, {"e": "1025"})
    fallbacks = [{"arguments": a, "grouped": index == 0} for index, a in enumerate(args)]
    fallbacks[1]["original_marlin_loading_and_execution"] = True
    return {"status": "PASS", "family": audit.FAMILY, "seed": seed, "reference": "S018",
        "serving_promotion_eligible": True, "device": "NVIDIA H200", "cases": cases,
        "numerical_checks": numerical, "underflow_checks": [{**finite, "sparse": sparse,
            "exact": True, "unequal_elements": 0} for sparse in (False, True)],
        "replay_checks": [{**finite, "tokens": m, "routing": mode} for m, mode in audit.local_cases()],
        "zero_scale_and_empty_local_pass": True, "loading": loading, "fallbacks": fallbacks,
        "scratch_checks": [{"tokens": m, "parent_peak_bytes": 100, "candidate_peak_bytes": 80,
            "extra_peak_bytes": -20} for m in audit.TOKENS],
        "replacement_weight_bytes": 905969920, "marlin_weight_bytes": 905969792}


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.folder = self.root / "candidates" / audit.CANDIDATE
        self.folder.mkdir(parents=True)
        content = b"synthetic test artifact, never submitted"
        self.patcher = patch.object(audit, "PATCH", hashlib.sha256(content).hexdigest())
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        (self.folder / "patch.diff").write_bytes(content)
        (self.folder / "flags").write_bytes(b"pinned flags")
        self.manifest = {"name": audit.CANDIDATE, "patch_sha256": audit.PATCH, "base": audit.BASE,
            "comparison_parent": audit.PARENT, "family": audit.FAMILY}
        write(self.folder / "manifest.json", self.manifest)
        for name in audit.HARNESS:
            (self.root / name).write_text("synthetic harness fixture " + name)
        self.run_path = self.root / "results" / "run.json"
        self.run = {"candidate": audit.CANDIDATE, "patch_sha256": audit.PATCH, "base_commit": audit.BASE,
            "comparison_parent": copy.deepcopy(audit.PARENT), "family": audit.FAMILY,
            "artifact_family": audit.FAMILY, "image": audit.IMAGE, "run_id": "test-run",
            "flags_sha256": audit.sha(self.folder / "flags"),
            "harness_sha256": {name: audit.sha(self.root / name) for name in audit.HARNESS},
            "status": "PASS", "remaining_sandboxes": 0,
            "sessions": [{"index": i, "status": "PASS", "exit_code": 0, "cases": 47} for i in (1, 2)]}
        self.sessions = [session(1301), session(1302)]
        self.save()

    def save(self):
        write(self.run_path, self.run)
        for i, data in enumerate(self.sessions, 1):
            write(self.run_path.with_suffix("") / f"session-{i}.json", data)

    def review(self):
        self.save()
        return audit.review(self.run_path, root=self.root)

    def case(self, name, process=1):
        return next(c for c in self.sessions[process - 1]["cases"] if c["name"] == name)

    def test_complete_mixed_evidence_is_check_only_and_all_losses_stay_visible(self):
        before = self.run_path.read_bytes()
        result = self.review()
        self.assertEqual(result["automatic_decision"], "REVIEW_MIXED_COMPONENT_RESULTS")
        self.assertEqual(len(result["rows"]), 94)
        self.assertEqual(len(result["negative_ci_rows"]), 14)
        self.assertTrue(all(c["case"].endswith("remote") for c in result["negative_ci_rows"]))
        self.assertEqual([r["interpretation"] for r in result["m1_mixed"]], ["inconclusive"] * 2)
        self.assertFalse(result["score_authorized"])
        self.assertEqual(result["allowed_mode"], "check")
        self.assertEqual(self.run_path.read_bytes(), before)

    def test_incomplete_controller_or_missing_second_process_is_rejected(self):
        self.run["status"] = "FAIL"
        with self.assertRaisesRegex(ValueError, "finish"):
            self.review()
        self.run["status"] = "PASS"
        self.run["sessions"].pop()
        with self.assertRaisesRegex(ValueError, "Two successful"):
            self.review()

    def test_identity_and_source_changes_rejected(self):
        for key, bad in (("patch_sha256", "other"), ("comparison_parent", {}), ("base_commit", "other")):
            with self.subTest(key=key):
                original = self.run[key]
                self.run[key] = bad
                with self.assertRaises(ValueError):
                    self.review()
                self.run[key] = original
        (self.root / audit.HARNESS[0]).write_text("changed benchmark")
        with self.assertRaisesRegex(ValueError, "source changed"):
            self.review()

    def test_distinct_process_seed_required(self):
        self.sessions[1]["seed"] = 1301
        with self.assertRaisesRegex(ValueError, "Process identity"):
            self.review()

    def test_missing_or_failed_each_correctness_family_rejected(self):
        for key in ("numerical_checks", "underflow_checks", "replay_checks", "loading", "fallbacks", "scratch_checks"):
            with self.subTest(key=key):
                original = self.sessions[1][key]
                self.sessions[1][key] = []
                with self.assertRaises(ValueError):
                    self.review()
                self.sessions[1][key] = original
        self.sessions[1]["numerical_checks"][0]["experts"][0]["fc2_outside_bound"] = 1
        with self.assertRaisesRegex(ValueError, "numerical bound"):
            self.review()

    def test_tolerance_memory_and_loading_not_relaxed(self):
        self.sessions[1]["replay_checks"][0]["relative_l2"] = 0.01001
        with self.assertRaisesRegex(ValueError, "relative L2"):
            self.review()
        self.sessions[1]["replay_checks"][0]["relative_l2"] = 0.0001
        self.sessions[1]["loading"][1]["initial_conversion"]["extra_peak_bytes"] = audit.LIMIT + 1
        with self.assertRaisesRegex(ValueError, "2 GiB"):
            self.review()
        self.sessions[1]["loading"][1]["initial_conversion"]["extra_peak_bytes"] = 100
        self.sessions[1]["loading"][1]["reload_same_pointers"] = False
        with self.assertRaisesRegex(ValueError, "reload_same_pointers"):
            self.review()

    def test_timing_and_mutated_replay_required(self):
        self.case("router-m128", 2)["repeats_per_block"] = 1
        with self.assertRaisesRegex(ValueError, "invalid timing"):
            self.review()
        self.case("router-m128", 2)["repeats_per_block"] = 1000
        self.case("router-m128", 2)["correctness_comparisons"].pop()
        with self.assertRaisesRegex(ValueError, "Captured replay"):
            self.review()

    def test_router_or_other_work_uncertain_gain_rejected(self):
        for name in ("router-m128", "local-m8-mixed", "local-m256-concentrated"):
            with self.subTest(name=name):
                item = self.case(name, 2)
                original = item["paired_bootstrap_95_percent"]
                item["paired_bootstrap_95_percent"] = [-1, 1]
                with self.assertRaisesRegex(ValueError, "not reproduced"):
                    self.review()
                item["paired_bootstrap_95_percent"] = original

    def test_m1_significant_work_regression_rejected(self):
        self.case("local-m1-mixed", 2)["paired_bootstrap_95_percent"] = [-4, -1]
        with self.assertRaisesRegex(ValueError, "Significant work-bearing"):
            self.review()

    def test_explicit_m1_check_tradeoff_keeps_original_rejection_and_loss(self):
        self.case("local-m1-mixed", 2)["paired_bootstrap_95_percent"] = [-4, -1]
        self.save()
        result = audit.review(self.run_path, root=self.root, allow_bounded_m1_tradeoff=True)
        self.assertEqual(result["original_strict_review"]["decision"], "REJECT")
        self.assertEqual(result["m1_mixed"][1]["interpretation"], "measured regression")
        self.assertFalse(result["score_authorized"])
        receipt = self.root / "review.json"
        write(receipt, result)
        verified = audit.validate_review_receipt(receipt, self.run_path, audit.CANDIDATE,
                                                self.manifest, root=self.root)
        self.assertEqual(verified[0]["original_strict_review"]["decision"], "REJECT")
        self.case("local-m1-mixed", 2)["candidate_us"] = 43
        self.save()
        with self.assertRaisesRegex(ValueError, "One-token mixed"):
            audit.review(self.run_path, root=self.root, allow_bounded_m1_tradeoff=True)

    def test_m1_tradeoff_cannot_hide_other_regression_or_correctness_failure(self):
        self.case("local-m1-mixed", 2)["paired_bootstrap_95_percent"] = [-4, -1]
        self.case("router-m128", 2)["paired_bootstrap_95_percent"] = [-4, -1]
        self.save()
        with self.assertRaisesRegex(ValueError, "Significant work-bearing"):
            audit.review(self.run_path, root=self.root, allow_bounded_m1_tradeoff=True)
        self.case("router-m128", 2)["paired_bootstrap_95_percent"] = [90, 110]
        self.sessions[1]["replay_checks"][0]["relative_l2"] = 0.02
        self.save()
        with self.assertRaisesRegex(ValueError, "relative L2"):
            audit.review(self.run_path, root=self.root, allow_bounded_m1_tradeoff=True)

    def test_empty_rank_bound_is_strict(self):
        self.case("local-m256-remote", 2)["candidate_us"] = 43.0
        with self.assertRaisesRegex(ValueError, "<3 us"):
            self.review()

    def test_rows_cannot_be_hidden_or_dropped(self):
        self.case("local-m1-remote")["promotion_eligible"] = False
        with self.assertRaisesRegex(ValueError, "hidden"):
            self.review()
        del self.case("local-m1-remote")["promotion_eligible"]
        self.case("local-m1-remote")["serving_promotion_eligible"] = False
        with self.assertRaisesRegex(ValueError, "hidden"):
            self.review()
        del self.case("local-m1-remote")["serving_promotion_eligible"]
        self.sessions[0]["cases"].pop()
        with self.assertRaises(ValueError):
            self.review()

    def test_saved_receipt_is_recomputed_and_bound_to_exact_artifact(self):
        result = self.review()
        receipt_path = self.root / "receipt.json"
        write(receipt_path, result)
        receipts = audit.validate_review_receipt(receipt_path, self.run_path, audit.CANDIDATE,
                                                 self.manifest, root=self.root)
        self.assertEqual(receipts[0]["decision"], "REVIEW_MIXED_COMPONENT_RESULTS")
        self.assertEqual(receipts[0]["review_sha256"], audit.sha(receipt_path))
        self.sessions[1]["cases"][0]["speedup_percent"] += 1
        self.save()
        with self.assertRaisesRegex(ValueError, "no longer matches"):
            audit.validate_review_receipt(receipt_path, self.run_path, audit.CANDIDATE,
                                          self.manifest, root=self.root)

    def test_resumed_process_must_match_original_source_and_copied_bytes(self):
        source = self.root / "results" / "previous.json"
        previous = copy.deepcopy(self.run)
        previous.update(status="FAIL", run_id="prior-run", sessions=previous["sessions"][:1])
        write(source, previous)
        write(source.with_suffix("") / "session-1.json", self.sessions[0])
        (source.with_suffix("") / "session-1.log").write_bytes(b"finished process")
        (self.run_path.with_suffix("") / "session-1.log").write_bytes(b"finished process")
        copied = {name: audit.sha(source.with_suffix("") / name) for name in ("session-1.json", "session-1.log")}
        self.run.update(resume_from=str(source), resumed_evidence={"source_report": str(source),
            "source_report_sha256": audit.sha(source), "source_run_id": "prior-run",
            "completed_seed": 1301, "remaining_seed": 1302, "process_files_sha256": copied})
        self.assertIn("resumed_evidence", self.review()["source_chain"])
        (self.run_path.with_suffix("") / "session-1.log").write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "Copied process evidence"):
            self.review()


if __name__ == "__main__":
    unittest.main()
