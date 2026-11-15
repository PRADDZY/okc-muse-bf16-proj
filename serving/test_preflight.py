import json
from pathlib import Path
import tempfile
import unittest
from serving.common import ROOT, version, contract_identity
from serving.model_cache import verify_files, download_files
from serving.preflight import Check, Report, allocation_checks
from serving.validate import parse_flags, validate_flags, validate_patch

CONTRACT = json.loads((ROOT / "snapshots/contract.json").read_text(encoding="utf-8"))["contract"]


def stuck_worker(output, run_id):
    import time
    from serving.common import write_json
    write_json(output, {"status": "RUNNING", "phase": "stuck", "run_id": run_id})
    time.sleep(60)


class DeadlineTests(unittest.TestCase):
    def test_stuck_sdk_worker_is_killed_and_never_passes(self):
        from serving.supervisor import supervise
        import time
        with tempfile.TemporaryDirectory() as tmp:
            started = time.monotonic()
            result = supervise(stuck_worker, Path(tmp) / "report.json", "test-deadline",
                               {"stuck": 0.1}, total_seconds=10, reconcile=False)
            self.assertEqual(result["status"], "FAIL")
            self.assertIn("deadline", result["error"].lower())
            self.assertLess(time.monotonic() - started, 15)


PATCH = b'''diff --git a/python/sglang/example.py b/python/sglang/example.py
index 3367afd..b926d53 100644
--- a/python/sglang/example.py
+++ b/python/sglang/example.py
@@ -1 +1 @@
-answer = 1
+answer = 2
'''


class PatchTests(unittest.TestCase):
    def test_valid_patch(self):
        self.assertEqual(validate_patch(PATCH, CONTRACT["rules"]), [])

    def test_forbidden_path_and_traversal(self):
        for path in (b"python/sglang/srt/model_loader/x.py", b"python/sglang/../x.py", b"test/x.py", b"python/sglang/x.so"):
            with self.subTest(path=path):
                self.assertTrue(validate_patch(PATCH.replace(b"python/sglang/example.py", path), CONTRACT["rules"]))

    def test_header_path_cannot_escape(self):
        self.assertTrue(validate_patch(PATCH.replace(b"+++ b/python/sglang/example.py", b"+++ b/outside.py"), CONTRACT["rules"]))

    def test_limits(self):
        self.assertTrue(validate_patch(PATCH + b"+" + b"x" * 401 + b"\n", CONTRACT["rules"]))
        self.assertTrue(validate_patch(PATCH + b" " * CONTRACT["rules"]["max_patch_bytes"], CONTRACT["rules"]))

    def test_binary_rename_symlink_mode(self):
        for extra in (b"GIT binary patch\n", b"rename from x\n", b"new file mode 120000\n", b"old mode 100644\n"):
            self.assertTrue(validate_patch(PATCH + extra, CONTRACT["rules"]))

    def test_empty_not_a_candidate(self):
        self.assertTrue(validate_patch(b"", CONTRACT["rules"]))

    def test_forbidden_identifier(self):
        self.assertTrue(validate_patch(PATCH + b"+KC_RESULT = 1\n", CONTRACT["rules"]))

    def test_empty_new_file_in_mixed_patch(self):
        extra = b"diff --git a/python/sglang/empty.py b/python/sglang/empty.py\nnew file mode 100644\nindex 0000000..e69de29\n"
        self.assertTrue(validate_patch(PATCH + extra, CONTRACT["rules"]))

    def test_existing_symlink_patch(self):
        self.assertTrue(validate_patch(PATCH.replace(b"100644", b"120000"), CONTRACT["rules"]))


class FlagTests(unittest.TestCase):
    def test_formats(self):
        flags = parse_flags("# comment\n--chunked-prefill-size 8192\n--no enable-hierarchical-cache\n--some-switch\n")
        self.assertEqual(flags["--chunked-prefill-size"], "8192")
        self.assertIsNone(flags["--enable-hierarchical-cache"])
        self.assertEqual(flags["--some-switch"], "")
        self.assertEqual(validate_flags(flags, CONTRACT), [])

    def test_fixed_flags_add_drop_and_globs(self):
        for line in ("--dtype bf16", "--no context-length", "--quantization=other", "--hicache-storage-backend file"):
            self.assertTrue(validate_flags(parse_flags(line), CONTRACT))

    def test_ambiguous_or_duplicate(self):
        for text in ("--foo --dtype", "--foo x y", "--no x y", "--foo x\n--foo y", "not-a-flag value"):
            with self.assertRaises(ValueError):
                parse_flags(text)


class ResourceTests(unittest.TestCase):
    def test_cli_versions_with_v_prefix(self):
        self.assertEqual(version("Daytona CLI version v0.231.1\n"), (0, 231, 1))
        self.assertEqual(version("okc 0.8.0"), (0, 8, 0))

    def test_fragmented_capacity_does_not_pass(self):
        capacity = {"capacity": [{"gpuType": "H200", "availableOnDemand": 62,
                                  "availableSandboxes": [{"gpuCount": 8, "onDemand": 0}]}]}
        usage = {"regionUsage": [{"regionId": "earth", "sandboxClass": "container", "totalGpuQuota": 2,
                                 "currentGpuUsage": 0, "maxCpuPerGpu": 16, "maxMemoryPerGpu": 192, "maxDiskPerGpu": 512}]}
        results = {c.name: c for c in allocation_checks(capacity, usage, {"gpu": 8, "cpu": 128, "memory": 1536, "disk": 2048})}
        self.assertEqual(results["daytona.h200_node_capacity"].status, "BLOCKED")
        self.assertEqual(results["daytona.gpu_quota"].status, "BLOCKED")
        self.assertEqual(results["daytona.memory_limit"].status, "PASS")

    def test_missing_node_information_is_not_pass(self):
        checks = allocation_checks({"capacity": [{"gpuType": "H200", "availableOnDemand": 100}]}, {},
                                   {"gpu": 8, "cpu": 128, "memory": 1536, "disk": 2048})
        self.assertEqual(checks[-1].status, "UNTESTED")

    def test_create_api_limit_overrides_larger_advertised_quota(self):
        capacity = {"capacity": [{"gpuType": "H200", "availableSandboxes": [
            {"gpuCount": 1, "onDemand": 10}]}]}
        row = {"regionId": "earth", "sandboxClass": "container", "totalGpuQuota": 2,
               "currentGpuUsage": 1, "maxCpuPerGpu": 16, "maxMemoryPerGpu": 192, "maxDiskPerGpu": 512}
        resources = {"gpu": 1, "cpu": 16, "memory": 96, "disk": 128}
        used = allocation_checks(capacity, {"regionUsage": [row]}, resources, observed_total_gpu_limit=1)
        self.assertEqual(used[0].status, "BLOCKED")
        self.assertEqual(used[0].detail["remaining"], 0)
        row["currentGpuUsage"] = 0
        freed = allocation_checks(capacity, {"regionUsage": [row]}, resources, observed_total_gpu_limit=1)
        self.assertEqual(freed[0].status, "PASS")

    def test_report_never_passes_untested_required_gate(self):
        report = Report("static")
        report.add("credentials", "PASS", "ok")
        report.add("stock", "UNTESTED", "pending")
        self.assertEqual(report.result()["status"], "UNTESTED")
        report.add("model_access", "BLOCKED", "403")
        self.assertEqual(report.result()["status"], "BLOCKED")
        report.add("patch", "FAIL", "forbidden")
        self.assertEqual(report.result()["status"], "FAIL")


class IntegrityTests(unittest.TestCase):
    def test_streaming_download_validates_bytes_without_file_locks(self):
        from unittest.mock import MagicMock, patch
        import hashlib
        model = {"repository": "owner/model", "revision": "revision", "files": [
            {"path": "weights.bin", "size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}]}
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = iter((b"a", b"bc"))
        with tempfile.TemporaryDirectory() as tmp, patch("requests.get", return_value=response) as get:
            root = Path(tmp)
            download_files(root, model, None)
            self.assertEqual((root / "weights.bin").read_bytes(), b"abc")
            self.assertEqual(verify_files(root, model), 1)
            download_files(root, model, None)
            self.assertEqual(get.call_count, 1, "Verified file should be reused without another download")

    def test_streaming_download_rejects_corrupt_content(self):
        from unittest.mock import MagicMock, patch
        import hashlib
        model = {"repository": "owner/model", "revision": "revision", "files": [
            {"path": "weights.bin", "size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}]}
        response = MagicMock()
        response.__enter__.return_value = response
        response.iter_content.return_value = iter((b"bad",))
        with tempfile.TemporaryDirectory() as tmp, patch("requests.get", return_value=response):
            with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
                download_files(Path(tmp), model, None)

    def test_corrupt_and_missing_model_files(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = {"files": [{"path": "weights.bin", "size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}]}
            with self.assertRaises(RuntimeError):
                verify_files(root, model)
            (root / "weights.bin").write_bytes(b"abc")
            self.assertEqual(verify_files(root, model), 1)
            (root / "weights.bin").write_bytes(b"abd")
            with self.assertRaises(RuntimeError):
                verify_files(root, model)

    def test_critical_contract_drift(self):
        import copy
        other = copy.deepcopy(CONTRACT)
        other["tracks"]["serving"]["open"] = not other["tracks"]["serving"]["open"]
        self.assertEqual(contract_identity(CONTRACT), contract_identity(other))
        other["base"]["commit"] = "wrong-base"
        self.assertNotEqual(contract_identity(CONTRACT), contract_identity(other))

    def test_cleanup_skips_destroyed_sandboxes(self):
        from types import SimpleNamespace
        from serving.storage_smoke import cleanup_run
        class Client:
            def list(self, query, request_timeout=None):
                return iter([SimpleNamespace(state="destroyed")])
        self.assertEqual(cleanup_run(Client(), "fixture"), 0)


if __name__ == "__main__":
    unittest.main()
