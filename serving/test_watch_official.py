"""Failure/restart tests for the read-only official observer; no network calls."""
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from serving.watch_official import single_writer, watch


class ObserverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.receipt = {"job_id": "accepted-job", "kind": "check", "server_content_hash": "hash"}
        (self.root / "request.json").write_text(json.dumps(self.receipt))
        self.calls, self.events, self.sleeps = [], [], []

    def response(self, status, result=None, code=0, **overrides):
        data = {"id": "accepted-job", "board": "serving", "mode": "check",
                "content_hash": "hash", "status": status, "result": result, **overrides}
        return SimpleNamespace(stdout=json.dumps(data), returncode=code)

    def run_sequence(self, sequence):
        iterator = iter(sequence)
        def query(*args):
            self.calls.append(args)
            item = next(iterator)
            if isinstance(item, Exception):
                raise item
            return item
        return watch(self.root, query=query, sleep=self.sleeps.append, emit=self.events.append)

    def test_success_and_delayed_result_then_restart_without_query(self):
        self.run_sequence([self.response("queued"), self.response("running"),
                           self.response("done"), self.response("done", {"passed": True})])
        self.assertEqual(self.sleeps, [60, 60, 60])
        original = (self.root / "terminal.json").read_bytes()
        watch(self.root, query=lambda *a: self.fail("Restart queried completed job"), emit=self.events.append)
        self.assertEqual(original, (self.root / "terminal.json").read_bytes())
        self.assertTrue(self.events[-1]["already_recorded"])
        self.assertTrue(all(c == ("serve", "status", "accepted-job", "--json") for c in self.calls))

    def test_nonzero_exit_preserves_failure_result(self):
        self.run_sequence([self.response("failed", {"error": "server crash"}, code=1)])
        self.assertEqual(json.loads((self.root / "terminal.json").read_text())["data"]["status"], "failed")
        self.assertFalse(self.sleeps)

    def test_transport_errors_back_off_and_recover(self):
        self.run_sequence([self.response("queued"), subprocess.TimeoutExpired("ssh", 60),
                           SimpleNamespace(stdout="not JSON", returncode=255),
                           OSError("secret must not appear"), self.response("running"),
                           self.response("done", {"passed": True})])
        self.assertEqual(self.sleeps, [60, 120, 240, 300, 60])
        self.assertNotIn("secret must not appear", (self.root / "observations.jsonl").read_text())

    def test_mismatch_rejected_unknown_status_keeps_polling(self):
        self.run_sequence([self.response("done", {}, id="different-job"),
                           self.response("new-server-state"), self.response("done", {})])
        self.assertIn("observation_error", self.events[0])
        self.assertIn("warning", self.events[1])
        self.assertEqual(json.loads((self.root / "terminal.json").read_text())["data"]["id"], "accepted-job")

    def test_concurrent_writer_rejected(self):
        with single_writer(self.root):
            with self.assertRaises(OSError):
                watch(self.root, query=lambda *a: self.fail("Second observer queried"), once=True)

    def test_duplicate_is_terminal_without_new_submission(self):
        self.run_sequence([self.response("duplicate", duplicate_of="existing-original")])
        self.assertEqual(len(self.calls), 1)
        self.assertTrue(self.events[-1]["terminal"])


if __name__ == "__main__":
    unittest.main()
