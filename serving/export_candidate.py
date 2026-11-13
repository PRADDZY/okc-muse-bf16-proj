"""Export a readable source patch and its exact stock-file identities."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from serving.common import ROOT, now, settings, write_json
from serving.validate import validate_patch


def git(source, *args):
    return subprocess.check_output(["git", "-C", str(source), *args])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--family", required=True)
    parser.add_argument("--source", type=Path, default=ROOT / "sglang")
    args = parser.parse_args()
    base = settings()["base_commit"]
    if git(args.source, "rev-parse", "HEAD").decode().strip() != base:
        raise SystemExit("Export requires the pinned base HEAD")
    patch = git(args.source, "diff", "--no-ext-diff", "--no-color", "HEAD", "--", "python/sglang")
    rules = json.loads((ROOT / "snapshots/contract.json").read_text())["contract"]["rules"]
    errors = validate_patch(patch, rules)
    if errors:
        raise SystemExit(errors)
    target = ROOT / "candidates" / args.name
    target.mkdir(parents=True, exist_ok=True)
    (target / "patch.diff").write_bytes(patch)
    (target / "flags").write_text("# No launch overrides.\n", encoding="utf-8")
    paths = git(args.source, "diff", "--name-only", "HEAD", "--", "python/sglang").decode().splitlines()
    files = []
    for path in paths:
        original = subprocess.run(["git", "-C", str(args.source), "show", base + ":" + path], capture_output=True)
        files.append({"path": path,
                      "stock_sha256": hashlib.sha256(original.stdout).hexdigest() if original.returncode == 0 else None,
                      "candidate_sha256": hashlib.sha256((args.source / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()})
    report = {"created_at": now(), "name": args.name, "family": args.family, "base": base,
              "patch_sha256": hashlib.sha256(patch).hexdigest(), "patch_bytes": len(patch),
              "files": files, "official_score": None, "status": "UNTESTED"}
    write_json(target / "manifest.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
