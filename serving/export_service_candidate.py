"""Export one isolated S007 descendant from a separate pinned SGLang worktree."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from serving.build_candidates import BASE, export
from serving.common import ROOT, write_json


VARIANTS = {
    "ep_tiles": ("S018-ep-tile-correction", [
        "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py",
    ]),
    "prefill_grouped": ("S019-prefill-grouped", [
        "python/sglang/kernels/ops/moe/marlin_prefill.py",
    ]),
    "projection_shard": ("S020-target-projection-shard", [
        "python/sglang/srt/environ.py",
        "python/sglang/srt/models/muse_spark.py",
        "python/sglang/srt/layers/communication/muse_spark_gemm_ag.py",
        "python/sglang/kernels/ops/communication/muse_spark_all_gather.py",
    ]),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--worktree", type=Path, required=True)
    args = parser.parse_args()
    actual = subprocess.check_output(["git", "-C", str(args.worktree), "rev-parse", "HEAD"]).decode().strip()
    if actual != BASE:
        raise ValueError("Worktree is not at the pinned source commit")
    parent_name = "S007-map-norm-prefix"
    parent_dir = ROOT / "candidates" / parent_name
    parent = json.loads((parent_dir / "manifest.json").read_text())
    if hashlib.sha256((parent_dir / "patch.diff").read_bytes()).hexdigest() != parent["patch_sha256"]:
        raise ValueError("Parent patch changed")
    name, allowed = VARIANTS[args.variant]
    target = ROOT / "candidates" / name / "manifest.json"
    previous = json.loads(target.read_text()) if target.exists() else {}
    updates = {}
    for entry in parent["files"]:
        path = entry["path"]
        value = (args.worktree / path).read_text(encoding="utf-8")
        if path not in allowed and hashlib.sha256(value.encode()).hexdigest() != entry["candidate_sha256"]:
            raise ValueError("Unrelated S007 change: " + path)
        updates[path] = value
    for path in allowed:
        updates[path] = (args.worktree / path).read_text(encoding="utf-8")
    export(name, args.variant, updates)
    manifest = json.loads(target.read_text())
    if args.variant == "prefill_grouped":
        regenerated = {"name", "family", "base", "patch_sha256", "patch_bytes", "files", "created_at"}
        manifest.update({key: value for key, value in previous.items() if key not in regenerated})
    manifest["comparison_parent"] = {
        "candidate": parent_name, "patch_sha256": parent["patch_sha256"],
        "official_job": "dbdc45f15a7f4581", "official_score": 1.0477,
    }
    manifest["changed_from_parent"] = allowed
    manifest["promotion_status"] = "BLOCKED_PENDING_EXACT_OUTPUT_AND_ENCLOSING_STAGE_TIMING"
    if args.variant == "projection_shard":
        manifest["activation"] = {
            "default": False,
            "environment": "SGLANG_ENABLE_MUSE_SPARK_PROJECTION_SHARD",
            "multicast_environment": "SGLANG_ENABLE_MUSE_SPARK_PROJECTION_SHARD_MULTICAST",
            "single_gpu_scope": "shard arithmetic and compute only; no collective performance claim",
        }
    write_json(target, manifest)


if __name__ == "__main__":
    main()
