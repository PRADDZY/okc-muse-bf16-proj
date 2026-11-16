"""Check exported artifacts against their actual pinned source, without a GPU."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from serving.common import ROOT


class CandidateArtifacts(unittest.TestCase):
    def test_every_patch_applies_and_matches_manifest(self):
        for manifest_path in sorted((ROOT / "candidates").glob("*/manifest.json")):
            with self.subTest(candidate=manifest_path.parent.name), tempfile.TemporaryDirectory() as temporary:
                manifest = json.loads(manifest_path.read_text())
                # Reference attestations must describe pinned Linux bytes, not
                # platform-normalized or locally edited checkout contents.
                for reference in manifest.get("benchmark_reference_files", []):
                    blob = subprocess.check_output(["git", "-C", str(ROOT / "sglang"),
                        "show", manifest["base"] + ":" + reference["path"]])
                    self.assertEqual(hashlib.sha256(blob).hexdigest(), reference["stock_sha256"],
                                     reference["path"])
                patch = (manifest_path.parent / "patch.diff").read_bytes()
                self.assertEqual(hashlib.sha256(patch).hexdigest(), manifest["patch_sha256"])
                root = Path(temporary)
                for entry in manifest["files"]:
                    if entry["stock_sha256"]:
                        data = subprocess.check_output(["git", "-C", str(ROOT / "sglang"),
                                                        "show", manifest["base"] + ":" + entry["path"]])
                        self.assertEqual(hashlib.sha256(data).hexdigest(), entry["stock_sha256"])
                        target = root / entry["path"]
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(data)
                # Match Linux application; the developer workstation defaults to CRLF.
                command = ["git", "-c", "core.autocrlf=false", "apply"]
                subprocess.run(command + ["--check", "-"], input=patch, cwd=root, check=True, capture_output=True)
                subprocess.run(command + ["-"], input=patch, cwd=root, check=True, capture_output=True)
                for entry in manifest["files"]:
                    data = (root / entry["path"]).read_bytes()
                    self.assertEqual(hashlib.sha256(data).hexdigest(), entry["candidate_sha256"])
                    if entry["path"].endswith(".py"):
                        compile(data, entry["path"], "exec")


if __name__ == "__main__":
    unittest.main()
