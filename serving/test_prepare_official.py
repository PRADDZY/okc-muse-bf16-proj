"""Exact-artifact subsystem gates and cached-contract preparation behavior."""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from serving import prepare_official as prepare
from serving.prepare_official import preparation_path


def candidate_manifest(*, composite=True):
    result = {"family": "foundation_composite" if composite else "selector",
              "patch_sha256": "exact-composite-patch", "base": "pinned-base"}
    if composite:
        result["validation_families"] = ["selector", "fa4_q"]
        result["comparison_parent"] = {"candidate": "S007", "patch_sha256": "parent-patch"}
    return result


def write_evidence(root, manifest, family, *, name="candidate", eligible=True, suffix=""):
    path = root / (family + suffix + ".json")
    run = {"candidate": name, "patch_sha256": manifest["patch_sha256"],
           "base_commit": manifest["base"], "comparison_parent": manifest.get("comparison_parent"),
           "family": family, "artifact_family": manifest["family"],
           "status": "PASS", "remaining_sandboxes": 0,
           "sessions": [{"status": "PASS"}, {"status": "PASS"}]}
    path.write_text(json.dumps(run))
    directory = path.with_suffix("")
    directory.mkdir()
    case = {"name": "enclosing" if eligible else "helper", "tokens": 8,
            "stock_us": 30, "candidate_us": 25, "speedup_percent": 20,
            "paired_bootstrap_95_percent": [1, 3], "promotion_eligible": eligible,
            "pairs": [{"stock": 30, "candidate": 25}] * 30,
            "blocks": 30, "repeats_per_block": 1000}
    for index in (1, 2):
        (directory / f"session-{index}.json").write_text(json.dumps(
            {"status": "PASS", "family": family, "cases": [case]}))
    return path


def write_contract(path, *, opened=False):
    contract = {"base": {"commit": "pinned-base"}, "open": opened,
        "rules": {"allowed_prefix": "python/sglang/", "forbidden_prefixes": [],
                  "allowed_suffixes": [".py"], "max_patch_bytes": 400000,
                  "max_line_chars": 400, "forbidden_words": []},
        "launch": {}, "launch_flags": {}, "rungs": [], "min_cli": "0.0.0",
        "check": {"users": [1, 4, 16, 32]}}
    snapshot = {"contract": contract, "observed_at": "snapshot-time",
                "source": "https://example.invalid/contract",
                "critical_sha256": prepare.digest(prepare.contract_identity(contract))}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot))
    return contract


class PreparationTests(unittest.TestCase):
    def test_separate_attempts_preserve_original_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            receipt = root / "official-prepared.json"
            receipt.write_text('{"status":"APPROVED_CHECK_SUBMITTED","job_id":"original"}')
            original = receipt.read_bytes()
            first = preparation_path(root, "users1-first")
            first.parent.mkdir()
            first.write_text("{}")
            with self.assertRaises(ValueError):
                preparation_path(root, "users1-first")
            self.assertNotEqual(first, preparation_path(root, "users1-second"))
            self.assertEqual(receipt.read_bytes(), original)

    def test_attempt_cannot_escape_preparations(self):
        for attempt in ("../overwrite", "/absolute", "a/b", "", "a" * 97):
            with self.subTest(attempt=attempt), self.assertRaises(ValueError):
                preparation_path(Path("candidate"), attempt)


class EvidenceTests(unittest.TestCase):
    def test_composite_requires_all_exact_subsystems_and_orders_receipts(self):
        manifest = candidate_manifest()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selector = write_evidence(root, manifest, "selector")
            attention = write_evidence(root, manifest, "fa4_q")
            receipts = prepare.validate_evidence("candidate", manifest, [attention, selector])
            self.assertEqual([item["family"] for item in receipts], ["selector", "fa4_q"])
            self.assertTrue(all(len(item["session_sha256"]) == 2 for item in receipts))
            self.assertEqual(receipts[0]["report_sha256"], hashlib.sha256(selector.read_bytes()).hexdigest())

    def test_missing_duplicate_and_unrelated_family_rejected(self):
        manifest = candidate_manifest()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            selector = write_evidence(root, manifest, "selector")
            unrelated = write_evidence(root, manifest, "norm")
            for paths, message in (([selector], "Missing.*fa4_q"),
                                   ([selector, selector], "Duplicate.*selector"),
                                   ([unrelated], "Unrelated.*norm")):
                with self.subTest(paths=paths), self.assertRaisesRegex(SystemExit, message):
                    prepare.validate_evidence("candidate", manifest, paths)

    def test_other_candidate_patch_base_or_parent_cannot_supply_coverage(self):
        manifest = candidate_manifest(composite=False)
        for field, value in (("candidate", "other"), ("patch_sha256", "constituent-patch"),
                             ("base_commit", "other-base"), ("comparison_parent", {"wrong": True})):
            with tempfile.TemporaryDirectory() as temporary:
                path = write_evidence(Path(temporary), manifest, "selector")
                data = json.loads(path.read_text())
                data[field] = value
                path.write_text(json.dumps(data))
                with self.subTest(field=field), self.assertRaises(SystemExit):
                    prepare.validate_evidence("candidate", manifest, [path])

    def test_controller_label_cannot_disguise_other_subsystem_sessions(self):
        manifest = candidate_manifest(composite=False)
        with tempfile.TemporaryDirectory() as temporary:
            path = write_evidence(Path(temporary), manifest, "selector")
            session = path.with_suffix("") / "session-2.json"
            data = json.loads(session.read_text())
            data["family"] = "norm"
            session.write_text(json.dumps(data))
            with self.assertRaisesRegex(SystemExit, "Session family/status"):
                prepare.validate_evidence("candidate", manifest, [path])

    def test_helper_only_gain_cannot_qualify(self):
        manifest = candidate_manifest(composite=False)
        with tempfile.TemporaryDirectory() as temporary:
            path = write_evidence(Path(temporary), manifest, "selector", eligible=False)
            with self.assertRaisesRegex(SystemExit, "Resolve the component evidence"):
                prepare.validate_evidence("candidate", manifest, [path])

    def test_single_candidate_legacy_report_remains_compatible(self):
        manifest = candidate_manifest(composite=False)
        with tempfile.TemporaryDirectory() as temporary:
            path = write_evidence(Path(temporary), manifest, "selector")
            data = json.loads(path.read_text())
            data.pop("artifact_family")
            data.pop("comparison_parent")
            path.write_text(json.dumps(data))
            self.assertEqual(prepare.validate_evidence("candidate", manifest, [path])[0]["family"], "selector")

    def test_composite_without_families_or_with_duplicates_rejected(self):
        manifest = candidate_manifest()
        for families in (None, [], ["selector", "selector"], "selector", ["foundation_composite"]):
            invalid = dict(manifest)
            if families is None:
                invalid.pop("validation_families")
            else:
                invalid["validation_families"] = families
            with self.subTest(families=families), self.assertRaises(SystemExit):
                prepare.validation_families(invalid)


class ContractTests(unittest.TestCase):
    def test_cached_mode_never_fetches_or_claims_live_open(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "contract.json"
            snapshot_contract = write_contract(path, opened=False)
            with patch.object(prepare, "get_json", side_effect=AssertionError("network forbidden")) as fetching:
                contract, metadata = prepare.resolve_contract(16, cached_contract=True, snapshot_path=path)
            fetching.assert_not_called()
            self.assertEqual(contract, snapshot_contract)
            self.assertFalse(metadata["live_contract_verified"])
            self.assertFalse(metadata["live_open_verified"])
            self.assertFalse(metadata["contract_snapshot"]["open_at_snapshot"])
            self.assertEqual(metadata["contract_snapshot"]["file_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_default_mode_retains_live_fetch_and_open_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "contract.json"
            contract = write_contract(path)
            with patch.object(prepare, "get_json", return_value=dict(contract, open=True)) as fetching:
                _, metadata = prepare.resolve_contract(16, snapshot_path=path)
            fetching.assert_called_once_with(prepare.API + "/serving")
            self.assertTrue(metadata["live_contract_verified"])
            self.assertTrue(metadata["live_open_verified"])
            with patch.object(prepare, "get_json", return_value=contract), self.assertRaisesRegex(SystemExit, "closed"):
                prepare.resolve_contract(16, snapshot_path=path)

    def test_cached_load_and_snapshot_identity_are_checked(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "contract.json"
            write_contract(path)
            with self.assertRaisesRegex(SystemExit, "cached contract"):
                prepare.resolve_contract(99, cached_contract=True, snapshot_path=path)
            data = json.loads(path.read_text())
            data["critical_sha256"] = "wrong"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(SystemExit, "identity"):
                prepare.resolve_contract(16, cached_contract=True, snapshot_path=path)

    def test_cached_cli_still_checks_account_and_stages_exact_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root / "candidates" / "candidate"
            directory.mkdir(parents=True)
            source_patch = b"diff --git a/python/sglang/a.py b/python/sglang/a.py\n--- a/python/sglang/a.py\n+++ b/python/sglang/a.py\n@@ -1 +1 @@\n-old = 1\n+new = 2\n"
            flags = b"# No launch overrides.\n"
            manifest = candidate_manifest(composite=False)
            manifest["patch_sha256"] = hashlib.sha256(source_patch).hexdigest()
            (directory / "patch.diff").write_bytes(source_patch)
            (directory / "manifest.json").write_text(json.dumps(manifest))
            (directory / "flags").write_bytes(flags)
            evidence = write_evidence(root, manifest, "selector")
            write_contract(root / "snapshots" / "contract.json", opened=False)
            ok = SimpleNamespace(returncode=0, stdout="", stderr="")
            commands = []
            def remote(command):
                commands.append(command)
                if "rev-parse" in command:
                    return SimpleNamespace(returncode=0, stdout=manifest["base"] + "\n", stderr="")
                if "sha256sum" in command:
                    sha = (hashlib.sha256(flags).hexdigest() if command.endswith("/flags")
                           else manifest["patch_sha256"])
                    return SimpleNamespace(returncode=0, stdout=sha + " artifact\n", stderr="")
                return ok
            config = {"remote_workspace": "/workspace", "ssh": ["fake-ssh"], "okc": "/bin/okc"}
            account = {"limits": {"checks": {"left": 1}}}
            with (patch.object(prepare, "ROOT", root),
                  patch.object(prepare, "settings", return_value=config),
                  patch.object(prepare, "get_json", side_effect=AssertionError("network forbidden")) as fetching,
                  patch.object(prepare, "remote_okc", return_value=SimpleNamespace(
                      returncode=0, stdout=json.dumps(account))) as status,
                  patch.object(prepare, "remote", side_effect=remote),
                  patch.object(prepare.subprocess, "run", return_value=SimpleNamespace(
                      returncode=0, stderr=b"")) as upload,
                  redirect_stdout(io.StringIO())):
                prepare.main(["candidate", "--evidence", str(evidence), "--attempt", "cached-test", "--cached-contract"])
            fetching.assert_not_called()
            status.assert_called_once_with("serve", "status", "--json")
            self.assertEqual([call.kwargs["input"] for call in upload.call_args_list], [source_patch, flags])
            self.assertTrue(any("apply --check" in command for command in commands))
            self.assertTrue(any("status --porcelain" in command for command in commands))
            receipt = json.loads((directory / "preparations" / "cached-test.json").read_text())
            self.assertEqual(receipt["evidence"], str(evidence))
            self.assertEqual(receipt["validation_families"], ["selector"])
            self.assertFalse(receipt["live_contract_verified"])
            self.assertFalse(receipt["live_open_verified"])
            self.assertEqual(receipt["official_quota_consumed"], 0)
            self.assertEqual(receipt["status"], "AWAITING_INDIVIDUAL_USER_PERMISSION")


if __name__ == "__main__":
    unittest.main()
