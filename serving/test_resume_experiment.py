"""Resuming evidence may skip a seed only when the exact benchmark already passed."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from serving.run_experiment import resume_completed_process


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.source = root / "previous.json"
        self.files = self.source.with_suffix("")
        self.files.mkdir()
        self.artifacts = root / "next"
        self.artifacts.mkdir()
        self.previous = dict(candidate="candidate", patch_sha256="patch", family="fa4_q",
            image="image", base_commit="base", comparison_parent={"candidate": "S007"},
            fixture_sha256={"config": "config-hash"}, remaining_sandboxes=0,
            sessions=[dict(index=1, exit_code=0, status="PASS", cases=8)], run_id="old-run",
            harness_sha256={"run_experiment.py": "old-controller", "bench_fa4.py": "same-bench"})
        (self.files / "session-1.json").write_text(json.dumps(dict(status="PASS", seed=1301, family="fa4_q")))
        (self.files / "session-1.log").write_text("preserve log\n")
        (self.files / "session-1.trace.json").write_text('{"traceEvents": []}')
        self.current = copy.deepcopy(self.previous)
        self.current["resume_from"] = str(self.source)
        self.current["harness_sha256"]["run_experiment.py"] = "new-controller"
        self.save()

    def save(self):
        self.source.write_text(json.dumps(self.previous))

    def test_preserves_raw_process_and_binds_provenance(self):
        sessions = resume_completed_process(self.current, self.artifacts)
        self.assertEqual(sessions, self.previous["sessions"])
        for path in self.files.iterdir():
            self.assertEqual(path.read_bytes(), (self.artifacts / path.name).read_bytes())
        provenance = self.current["resumed_evidence"]
        self.assertEqual(provenance["source_report_sha256"], hashlib.sha256(self.source.read_bytes()).hexdigest())
        self.assertEqual(provenance["remaining_seed"], 1302)

    def test_rejects_changed_benchmark_or_artifact(self):
        for change in ({"patch_sha256": "other"}, {"fixture_sha256": {}},
                       {"harness_sha256": {"bench_fa4.py": "other"}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                resume_completed_process(self.current | change, self.artifacts)
        self.assertEqual(list(self.artifacts.iterdir()), [])

    def test_requires_cleanup_and_complete_trace(self):
        self.previous["remaining_sandboxes"] = 1
        self.save()
        with self.assertRaisesRegex(ValueError, "cleanup"):
            resume_completed_process(self.current, self.artifacts)
        self.previous["remaining_sandboxes"] = 0
        self.save()
        (self.files / "session-1.trace.json").unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            resume_completed_process(self.current, self.artifacts)

    def test_never_replaces_existing_evidence(self):
        (self.artifacts / "session-1.json").write_text("sentinel")
        with self.assertRaisesRegex(ValueError, "replace"):
            resume_completed_process(self.current, self.artifacts)
        self.assertEqual((self.artifacts / "session-1.json").read_text(), "sentinel")


if __name__ == "__main__":
    unittest.main()
