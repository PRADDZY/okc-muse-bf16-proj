"""Build independent candidates on the exact scored S007 source artifact."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from serving import build_candidates as build
from serving.common import ROOT, write_json

PARENT = "S007-map-norm-prefix"
PARENT_SHA256 = "8c365412a0dc25821509619924f4a1f97e2288acb21de53e0b8708b9ddeb82b2"
PARENT_JOB = "dbdc45f15a7f4581"
PARENT_SCORE = 1.0477
REFERENCE_FILES = {
    "fa4_q": ("python/sglang/srt/layers/attention/flashattention_backend.py",
              "python/sglang/kernels/ops/attention/flash_attention_v4.py"),
    "fa4_lse": ("python/sglang/srt/layers/attention/flashattention_backend.py",
                "python/sglang/kernels/ops/attention/flash_attention_v4.py"),
}


@lru_cache(maxsize=1)
def parent_updates():
    directory = ROOT / "candidates" / PARENT
    manifest = json.loads((directory / "manifest.json").read_text())
    patch = (directory / "patch.diff").read_bytes()
    if manifest["base"] != build.BASE or hashlib.sha256(patch).hexdigest() != PARENT_SHA256:
        raise ValueError("Protected S007 source identity mismatch")
    with tempfile.TemporaryDirectory(prefix="okc-s007-source-") as temporary:
        root = Path(temporary)
        for entry in manifest["files"]:
            if entry["stock_sha256"]:
                original = build.stock(entry["path"]).encode()
                if hashlib.sha256(original).hexdigest() != entry["stock_sha256"]:
                    raise ValueError("Pinned parent input mismatch: " + entry["path"])
                path = root / entry["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(original)
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "-"],
                       input=patch, cwd=root, check=True, capture_output=True)
        result = {}
        for entry in manifest["files"]:
            data = (root / entry["path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != entry["candidate_sha256"]:
                raise ValueError("Reconstructed parent output mismatch: " + entry["path"])
            result[entry["path"]] = data.decode()
        return result


@lru_cache(maxsize=None)
def parent_source(path):
    updates = parent_updates()
    if path in updates:
        return updates[path]
    exists = subprocess.run(["git", "-C", str(build.SOURCE), "cat-file", "-e", build.BASE + ":" + path],
                            capture_output=True).returncode == 0
    return build.stock(path) if exists else ""


def export_foundation(name, family, updates):
    """Export a pinned-base patch while binding its comparison to scored S007."""
    target = ROOT / "candidates" / name
    if (target / "decision.json").exists():
        raise ValueError("Preserve decided artifacts; choose a new candidate name")
    parent = dict(parent_updates())
    changed = {path: source for path, source in updates.items()
               if source != parent_source(path)}
    if not changed:
        raise ValueError("No change relative to S007")
    build.export(name, family, {**parent, **changed})
    manifest = json.loads((target / "manifest.json").read_text())
    comparison = {"candidate": PARENT, "patch_sha256": PARENT_SHA256,
                  "official_job": PARENT_JOB, "official_score": PARENT_SCORE}
    manifest["comparison_parent"] = comparison
    manifest["changed_from_parent"] = sorted(changed)
    manifest["benchmark_reference_files"] = [
        {"path": path, "stock_sha256": hashlib.sha256(build.stock(path).encode()).hexdigest()}
        for path in REFERENCE_FILES.get(family, ())]
    write_json(target / "manifest.json", manifest)
    write_json(target / "parents.json", {"comparison_parent": comparison,
               "status": "UNTESTED", "official_score": None})
    (target / "flags").write_bytes((ROOT / "candidates" / PARENT / "flags").read_bytes())

