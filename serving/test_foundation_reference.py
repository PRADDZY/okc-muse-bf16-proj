"""Catch accidental pristine-stock comparisons when testing S007 descendants."""
import difflib
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from serving import build_candidates as build
from serving.common import ROOT
from serving.foundation_candidates import PARENT, PARENT_SHA256, parent_updates


class FoundationReferenceTests(unittest.TestCase):
    def fixture(self, directory):
        root, staging = directory / "installed", directory / "staging"
        staging.mkdir()
        parent_dir = ROOT / "candidates" / PARENT
        parent_manifest = json.loads((parent_dir / "manifest.json").read_text())
        parent_patch = (parent_dir / "patch.diff").read_bytes()
        updates = dict(parent_updates())
        updates[build.MODEL] += "\n# Foundation reference integration fixture.\n"
        chunks, entries = [], []
        for entry in parent_manifest["files"]:
            path = entry["path"]
            original = build.stock(path) if entry["stock_sha256"] else ""
            if entry["stock_sha256"]:
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(original.encode())
            source = updates[path]
            chunks.append("diff --git a/" + path + " b/" + path + "\n")
            if not entry["stock_sha256"]:
                chunks.append("new file mode 100644\n")
            chunks.extend(difflib.unified_diff(original.splitlines(True), source.splitlines(True),
                          fromfile="a/" + path if original else "/dev/null", tofile="b/" + path))
            entries.append({**entry, "candidate_sha256": hashlib.sha256(source.encode()).hexdigest()})
        data = "".join(chunks).encode()
        manifest = {"name": "fixture", "base": build.BASE, "files": entries,
                    "patch_sha256": hashlib.sha256(data).hexdigest(),
                    "comparison_parent": {"candidate": PARENT, "patch_sha256": PARENT_SHA256}}
        for name, value in (("manifest.json", manifest), ("parent.manifest.json", parent_manifest)):
            (staging / name).write_text(json.dumps(value))
        (staging / "patch.diff").write_bytes(data)
        (staging / "parent.patch.diff").write_bytes(parent_patch)
        fake = SimpleNamespace(__file__=str(root / "python/sglang/__init__.py"))
        spec = importlib.util.spec_from_file_location("foundation_setup_fixture", ROOT / "setup_experiment.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"sglang": fake}):
            spec.loader.exec_module(module)
        module.Path = lambda value: staging if str(value) == "/tmp/okc" else Path(value)
        return root, staging, module, parent_manifest

    def test_parent_is_reconstructed_separately_from_stock_and_candidate(self):
        with tempfile.TemporaryDirectory() as name:
            root, staging, module, manifest = self.fixture(Path(name))
            module.main()
            for entry in manifest["files"]:
                actual = (staging / "reference" / entry["path"]).read_bytes()
                self.assertEqual(hashlib.sha256(actual).hexdigest(), entry["candidate_sha256"])
            self.assertNotEqual((root / build.MODEL).read_bytes(),
                                (staging / "reference" / build.MODEL).read_bytes())
            self.assertEqual((staging / "stock" / build.MODEL).read_bytes(), build.stock(build.MODEL).encode())

    def test_tampered_parent_is_rejected_before_installing_candidate(self):
        with tempfile.TemporaryDirectory() as name:
            root, staging, module, _ = self.fixture(Path(name))
            (staging / "parent.patch.diff").write_bytes(b"incorrect parent")
            with self.assertRaisesRegex(RuntimeError, "parent patch hash"):
                module.main()
            self.assertEqual((root / build.MODEL).read_bytes(), build.stock(build.MODEL).encode())


if __name__ == "__main__":
    unittest.main()
