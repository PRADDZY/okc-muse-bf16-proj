"""S031: restore the upstream SWA window-free default, on exact S018."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from serving import build_candidates as build
from serving.common import ROOT, write_json

NAME = "S031-window-free"
FAMILY = "window_free"
PARENT = "S018-ep-tile-correction"
PARENT_SHA = "7207378a7d17ad1e5e6344cb00f9b5082d0f8e903172b5b5da8a5407368dcf60"
HOOK = "python/sglang/srt/arg_groups/muse_spark_hook.py"
REMOVED = "    (envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS, False),\n"
REFERENCES = (
    "python/sglang/srt/environ.py",
    "python/sglang/srt/mem_cache/unified_radix_cache.py",
    "python/sglang/srt/mem_cache/allocator/swa.py",
    "python/sglang/srt/mem_cache/common.py",
    "python/sglang/srt/mem_cache/unified_cache/components/swa.py",
    "python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py",
    "python/sglang/srt/mem_cache/rust_tree_core/adapter.py",
    "python/sglang/srt/mem_cache/hybrid_cache/hybrid_pool_assembler.py",
)


@lru_cache(maxsize=1)
def parent_sources():
    directory = ROOT / "candidates" / PARENT
    manifest = json.loads((directory / "manifest.json").read_text())
    patch = (directory / "patch.diff").read_bytes()
    if manifest["base"] != build.BASE or hashlib.sha256(patch).hexdigest() != PARENT_SHA:
        raise ValueError("Protected S018 source identity mismatch")
    with tempfile.TemporaryDirectory(prefix="okc-s031-parent-") as temporary:
        root = Path(temporary)
        for entry in manifest["files"]:
            if entry["stock_sha256"]:
                data = build.stock(entry["path"]).encode()
                if hashlib.sha256(data).hexdigest() != entry["stock_sha256"]:
                    raise ValueError("S018 base source mismatch")
                target = root / entry["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "-"],
                       input=patch, cwd=root, check=True, capture_output=True)
        result = {}
        for entry in manifest["files"]:
            data = (root / entry["path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != entry["candidate_sha256"]:
                raise ValueError("S018 reconstruction mismatch")
            result[entry["path"]] = data.decode()
        return result


def candidate_source(source):
    return build.replace_once(source, REMOVED, "")


def main():
    target = ROOT / "candidates" / NAME
    if (target / "decision.json").exists():
        raise ValueError("Preserve decided artifacts; choose a new candidate")
    updates = dict(parent_sources())
    updates[HOOK] = candidate_source(build.stock(HOOK))
    build.export(NAME, FAMILY, updates)
    comparison = {"candidate": PARENT, "patch_sha256": PARENT_SHA,
                  "official_check_job": "827ee8fe22654896", "official_score": None}
    manifest = json.loads((target / "manifest.json").read_text())
    target_config = ROOT / "candidates/S027-fa3-scheduler-reuse/target-config-6b5fa7b.raw.json"
    draft_config = ROOT / "snapshots/draft-config-46c90f4.raw.json"
    text_config = json.loads(target_config.read_text())["text_config"]
    draft = json.loads(draft_config.read_text())
    geometry = {"target_layer_types": text_config["layer_types"],
                "target_head_dim": text_config["head_dim"],
                "target_kv_heads_per_tp8_rank": text_config["num_key_value_heads"] // 8,
                "window": text_config["sliding_window"],
                "draft_layers": draft["num_hidden_layers"], "draft_head_dim": draft["head_dim"],
                "draft_kv_heads_per_tp8_rank": draft["num_key_value_heads"] // 8,
                "config_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in (target_config, draft_config)}}
    manifest.update(comparison_parent=comparison, changed_from_parent=[HOOK],
        benchmark_reference_files=[{"path": p, "stock_sha256": hashlib.sha256(build.stock(p).encode()).hexdigest()}
                                   for p in REFERENCES],
        promotion_status="BLOCKED_PENDING_ACTUAL_CACHE_LIFECYCLE_AND_STAGE_TIMING",
        benchmark_geometry=geometry,
        mechanism="Remove only the Muse-specific False override; preserve explicit environment overrides.",
        unchanged_runtime={"page_size": 1, "swa_full_tokens_ratio": 0.8,
                           "unified_memory": False, "hicache_write_policy": "write_through"},
        upstream_reference="https://github.com/sgl-project/sglang/pull/50432")
    write_json(target / "manifest.json", manifest)
    write_json(target / "parents.json", {"comparison_parent": comparison, "status": "UNTESTED", "official_score": None})
    (target / "flags").write_bytes((ROOT / "candidates" / PARENT / "flags").read_bytes())


if __name__ == "__main__":
    main()
