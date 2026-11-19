"""Freeze the exact scored S037 patch for a projection-only diagnostic."""
import hashlib
import json

from serving.common import ROOT, write_json

NAME = "D042-s037-projection-rows"
PARENT = "S037-grouped-loading-residency"
PATCH_SHA = "e3c19dcffdee69c332ade96ef520555620f261cb44c7ab3583ee4709a3462860"
CONFIG_NAME = "target-config-6b5fa7b.raw.json"
CONFIG_SHA = "439857095414fb030946020aea144b8d3545ce95b704893b341548db2e466567"


def main():
    source = ROOT / "candidates" / PARENT
    target = ROOT / "candidates" / NAME
    original = json.loads((source / "manifest.json").read_bytes())
    patch = (source / "patch.diff").read_bytes()
    flags = (source / "flags").read_bytes()
    config = (ROOT / "candidates" / "S038-hopper-small-pooler" / CONFIG_NAME).read_bytes()
    for data, expected in ((patch, PATCH_SHA), (flags, original["flags_sha256"]), (config, CONFIG_SHA)):
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Frozen source, flags or target configuration changed")
    if original["name"] != PARENT or original["patch_sha256"] != PATCH_SHA:
        raise ValueError("S037 manifest identity changed")
    target.mkdir()
    for name, data in (("patch.diff", patch), ("flags", flags), (CONFIG_NAME, config)):
        (target / name).write_bytes(data)
    manifest = {key: original[key] for key in ("base", "patch_sha256", "patch_bytes", "files", "flags_sha256")}
    manifest.update(name=NAME, family="projection_rows",
        source_artifact={"candidate": PARENT, "patch_sha256": PATCH_SHA},
        diagnostic_only=True, promotion_eligible=False, official_score=None,
        benchmark_timeout_seconds=900)
    write_json(target / "manifest.json", manifest)


if __name__ == "__main__":
    main()
