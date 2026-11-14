"""Controller observation failures must not strand a run-owned allocation."""
import unittest
from unittest.mock import MagicMock, patch

from serving import supervisor


class SupervisorRecovery(unittest.TestCase):
    def test_transient_windows_read_lock_retries(self):
        with patch.object(supervisor.Path, "read_text", side_effect=[PermissionError(), '{"phase":"benchmark"}']), \
                patch.object(supervisor.time, "sleep") as sleep:
            self.assertEqual(supervisor.read_report("unused"), {"phase": "benchmark"})
            sleep.assert_called_once_with(0.05)

    def test_persistent_read_lock_is_bounded(self):
        with patch.object(supervisor.Path, "read_text", side_effect=PermissionError()) as read, \
                patch.object(supervisor.time, "sleep"):
            with self.assertRaises(PermissionError):
                supervisor.read_report("unused")
            self.assertEqual(read.call_count, 6)

    def test_unexpected_observation_failure_still_reconciles(self):
        worker, cleanup = MagicMock(), MagicMock()
        worker.is_alive.side_effect = [True, True, False]
        worker.exitcode = -15
        cleanup.is_alive.return_value = False
        context = MagicMock()
        context.Process.side_effect = [worker, cleanup]
        with patch.object(supervisor.multiprocessing, "get_context", return_value=context), \
                patch.object(supervisor, "read_report", side_effect=[PermissionError(),
                    {"phase": "benchmark", "status": "RUNNING"}, {"remaining_sandboxes": 0}]), \
                patch.object(supervisor, "write_json"):
            report = supervisor.supervise(lambda *args: None, "unused.json", "test-run", {}, 30)
        self.assertEqual(report["status"], "FAIL")
        self.assertEqual(report["remaining_sandboxes"], 0)
        self.assertIn("PermissionError", report["error"])
        worker.terminate.assert_called_once()
        cleanup.start.assert_called_once()
        self.assertIs(context.Process.call_args_list[1].kwargs["target"], supervisor._cleanup)


if __name__ == "__main__":
    unittest.main()
