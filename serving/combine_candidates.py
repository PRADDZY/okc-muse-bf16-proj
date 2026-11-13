"""Compose measured local survivors into a new, untested source artifact."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from serving.build_candidates import BASE, SOURCE, export, stock
from serving.common import ROOT, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("parents", nargs="+")
    args = parser.parse_args()
    if (ROOT / "candidates" / args.name).exists():
        raise SystemExit("Choose a new candidate name; preserve existing artifacts")
    parents, files = [], {}
    for parent in args.parents:
        directory = ROOT / "candidates" / parent
        manifest = json.loads((directory / "manifest.json").read_text())
        decision = json.loads((directory / "decision.json").read_text())
        patch = (directory / "patch.diff").read_bytes()
        if decision["decision"] != "LOCAL_SURVIVOR" or manifest["base"] != BASE:
            raise SystemExit("Combine only validated local survivors on the pinned base")
        if hashlib.sha256(patch).hexdigest() != manifest["patch_sha256"] or decision["patch_sha256"] != manifest["patch_sha256"]:
            raise SystemExit("Parent evidence/hash mismatch")
        parents.append((manifest, patch))
        for entry in manifest["files"]:
            files[entry["path"]] = entry["stock_sha256"]
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for path, original_hash in files.items():
            if original_hash:
                data = stock(path).encode()
                assert hashlib.sha256(data).hexdigest() == original_hash
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        for _, patch in parents:
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "-"],
                           input=patch, cwd=root, check=True, capture_output=True)
        updates = {path: (root / path).read_text() for path in files}
        export(args.name, "combined", updates)
    write_json(ROOT / "candidates" / args.name / "parents.json", {
        "parents": [{"name": m["name"], "patch_sha256": m["patch_sha256"]} for m, _ in parents],
        "status": "UNTESTED_COMBINATION", "official_score": None})


if __name__ == "__main__":
    main()
