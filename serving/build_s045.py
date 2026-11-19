"""Freeze the Hopper sequence-parallel experiment against exact S041."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

from serving import build_candidates as build
from serving.build_s044 import FLAGS_SHA, S041, S041_SHA
from serving.compose_foundations import load_artifact, read_base_source, sha256
from serving.common import ROOT, write_json
from serving.hopper_prefill_sequence_parallel import BASE_PATHS, candidate_sources
from serving.validate import parse_flags, validate_flags


NAME = "S045c-hopper-sequence-prefill"
FAMILY = "hopper_sequence_prefill"


def plan():
    read_base = lru_cache(None)(read_base_source)
    parent = load_artifact(ROOT / "candidates" / S041, read_base)
    if parent.manifest["patch_sha256"] != S041_SHA or sha256(parent.flags) != FLAGS_SHA:
        raise ValueError("S045 requires the frozen S041 patch and flags")
    inputs = dict(parent.sources)
    for path in BASE_PATHS:
        if path not in inputs:
            text = read_base(path)
            if text is None:
                raise ValueError(f"Missing SGLang base source {path}")
            inputs[path] = text
    updated = candidate_sources(inputs.copy())
    changed = sorted(path for path, value in updated.items() if value != inputs.get(path))
    if not changed:
        raise ValueError("No sequence-parallel source changes")
    for path in changed:
        if path.endswith(".py"):
            compile(updated[path], path, "exec")
    exported = {path: text for path, text in updated.items() if text != read_base(path)}
    flags = parent.flags + b"--enable-layernorm-sp\n"
    contract = json.loads((ROOT / "snapshots/contract.json").read_bytes())["contract"]
    errors = validate_flags(parse_flags(flags.decode()), contract)
    if errors:
        raise ValueError(errors)
    return exported, flags, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True, help="Repository containing the pinned SGLang Git blobs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    build.SOURCE = args.source_dir.resolve(strict=True)
    sources, flags, changed = plan()
    if args.dry_run:
        print(json.dumps({"name": NAME, "changes_from_s041": changed, "flags_sha256": sha256(flags)}))
        return
    target = ROOT / "candidates" / NAME
    if target.exists():
        raise ValueError("Refusing to overwrite a frozen S045 artifact")
    build.export(NAME, FAMILY, sources)
    manifest_file = target / "manifest.json"
    manifest = json.loads(manifest_file.read_bytes())
    (target / "flags").write_bytes(flags)
    manifest.update(source_parent={"candidate": S041, "patch_sha256": S041_SHA},
                    comparison_parent={"candidate": S041, "patch_sha256": S041_SHA},
                    flags_sha256=sha256(flags), changed_from_parent=changed,
                    benchmark_timeout_seconds=600, tp8_validation="NOT_RUN",
                    serving_promotion_eligible=False)
    write_json(manifest_file, manifest)
    frozen = load_artifact(target)
    if frozen.sources != sources or frozen.flags != flags:
        raise ValueError("S045 export did not preserve the calculated source and flags")


if __name__ == "__main__":
    main()
