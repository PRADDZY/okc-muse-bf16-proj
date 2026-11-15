"""Atomic report publication survives transient Windows sharing violations."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from serving import common


class AtomicJsonWriteTests(unittest.TestCase):
    def test_transient_replace_denial_preserves_old_report_until_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "report.json"
            destination.write_text('{"phase":"previous"}')
            original = destination.read_bytes()
            real_replace = Path.replace
            attempts = []
            def replace(pending, target):
                attempts.append(pending)
                self.assertEqual(destination.read_bytes(), original)
                self.assertEqual(json.loads(pending.read_text()), {"phase": "finished", "label": "✓"})
                if len(attempts) < 3:
                    raise PermissionError("temporary sharing violation")
                return real_replace(pending, target)
            with patch.object(Path, "replace", replace), patch.object(common.time, "sleep") as sleep:
                common.write_json(destination, {"phase": "finished", "label": "✓"})
            self.assertEqual(len(attempts), 3)
            self.assertEqual(sleep.call_count, 2)
            self.assertEqual(json.loads(destination.read_text(encoding="utf-8"))["phase"], "finished")
            self.assertEqual(list(Path(temporary).glob("*.tmp")), [])

    def test_permanent_denial_is_bounded_preserves_report_and_original_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "report.json"
            destination.write_text('{"phase":"previous"}')
            original = destination.read_bytes()
            error = PermissionError("persistent sharing violation")
            with patch.object(Path, "replace", side_effect=error) as replace, \
                    patch.object(common.time, "sleep") as sleep:
                with self.assertRaises(PermissionError) as raised:
                    common.write_json(destination, {"phase": "next"})
            self.assertIs(raised.exception, error)
            self.assertEqual(replace.call_count, 20)
            self.assertEqual(sleep.call_count, 19)
            self.assertTrue(all(call.args == (0.1,) for call in sleep.call_args_list))
            self.assertEqual(destination.read_bytes(), original)
            self.assertEqual(list(Path(temporary).glob("*.tmp")), [])

    def test_other_filesystem_errors_are_not_retried(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "report.json"
            error = OSError("non-permission failure")
            with patch.object(Path, "replace", side_effect=error) as replace, \
                    patch.object(common.time, "sleep") as sleep:
                with self.assertRaises(OSError) as raised:
                    common.write_json(destination, {})
            self.assertIs(raised.exception, error)
            replace.assert_called_once()
            sleep.assert_not_called()
            self.assertFalse(destination.exists())
            self.assertEqual(list(Path(temporary).glob("*.tmp")), [])

    def test_serialization_failure_never_creates_pending_or_changes_old_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "report.json"
            destination.write_text("old")
            with self.assertRaises(TypeError):
                common.write_json(destination, {"unsupported": object()})
            self.assertEqual(destination.read_text(), "old")
            self.assertEqual(list(Path(temporary).glob("*.tmp")), [])

    def test_overlapping_writers_use_distinct_pending_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "report.json"
            real_replace = Path.replace
            pending_paths = []
            def replace(pending, target):
                pending_paths.append(pending)
                if len(pending_paths) == 1:
                    common.write_json(destination, {"writer": "inner"})
                    self.assertEqual(json.loads(destination.read_text()), {"writer": "inner"})
                return real_replace(pending, target)
            with patch.object(Path, "replace", replace):
                common.write_json(destination, {"writer": "outer"})
            self.assertEqual(len(set(pending_paths)), 2)
            self.assertEqual(json.loads(destination.read_text()), {"writer": "outer"})
            self.assertEqual(list(Path(temporary).glob("*.tmp")), [])

    def test_cleanup_denial_does_not_mask_publication_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "report.json"
            destination.write_text("old")
            error = PermissionError("publication failed")
            with patch.object(Path, "replace", side_effect=error), \
                    patch.object(Path, "unlink", side_effect=PermissionError("cleanup failed")) as unlink, \
                    patch.object(common.time, "sleep") as sleep:
                with self.assertRaises(PermissionError) as raised:
                    common.write_json(destination, {})
            self.assertIs(raised.exception, error)
            self.assertEqual(unlink.call_count, 1)
            self.assertEqual(sleep.call_count, 19)
            self.assertTrue(any("cleanup failed" in note for note in error.__notes__))
            self.assertEqual(destination.read_text(), "old")
            # The OS denied cleanup; the original exception names the retained
            # sibling. TemporaryDirectory removes it after the mock is restored.
            self.assertEqual(len(list(Path(temporary).glob("*.tmp"))), 1)

    def test_cleanup_retries_with_remaining_budget_without_masking_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "report.json"
            destination.write_text("old")
            error = OSError("publication failed")
            real_unlink = Path.unlink
            attempts = []
            def unlink(pending, **kwargs):
                attempts.append(pending)
                if len(attempts) < 3:
                    raise PermissionError("temporary cleanup sharing violation")
                return real_unlink(pending, **kwargs)
            with patch.object(Path, "replace", side_effect=error), \
                    patch.object(Path, "unlink", unlink), \
                    patch.object(common.time, "sleep") as sleep:
                with self.assertRaises(OSError) as raised:
                    common.write_json(destination, {})
            self.assertIs(raised.exception, error)
            self.assertEqual(len(attempts), 3)
            self.assertEqual(sleep.call_count, 2)
            self.assertEqual(destination.read_text(), "old")
            self.assertEqual(list(Path(temporary).glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
