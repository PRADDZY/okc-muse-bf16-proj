"""Compose explicitly selected, verified deltas over S007; never select survivors.

The default CLI only prints an in-memory composition inventory. --export creates
one full pinned-base artifact with family foundation_composite and records every
constituent hash. No benchmark, GPU, network or official action is performed.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import difflib
from functools import lru_cache
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess

from serving import build_candidates as build
from serving.common import ROOT, write_json
from serving.foundation_candidates import PARENT, PARENT_SHA256, export_foundation


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def valid_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) or name in (".", ".."):
        raise ValueError("Invalid candidate name: " + name)
    return name


def valid_source_path(path: str) -> str:
    value = PurePosixPath(path)
    if (not path.startswith("python/sglang/") or value.is_absolute()
            or ".." in value.parts or "\\" in path or str(value) != path):
        raise ValueError("Invalid source path: " + path)
    return path


def read_base_source(path: str) -> str | None:
    valid_source_path(path)
    result = subprocess.run(["git", "-C", str(build.SOURCE), "show", build.BASE + ":" + path],
                            capture_output=True)
    return result.stdout.decode() if result.returncode == 0 else None


def apply_patch_sources(patch: str, read_base) -> dict[str, str]:
    """Strict in-memory application; reject offsets, fuzz, deletes and renames."""
    if not patch.startswith("diff --git "):
        raise ValueError("Expected a unified source patch")
    outputs = {}
    for section in patch.split("diff --git ")[1:]:
        lines = section.splitlines(keepends=True)
        header = re.fullmatch(r"a/(.+) b/\1\n?", lines[0])
        if header is None:
            raise ValueError("Renamed or malformed diff header")
        path = valid_source_path(header.group(1))
        if path in outputs:
            raise ValueError("Duplicate patch path: " + path)
        original = read_base(path)
        before = original.splitlines(keepends=True) if original is not None else []
        cursor, i, output, saw_hunk = 0, 1, [], False
        if i < len(lines) and lines[i] == "new file mode 100644\n":
            if original is not None:
                raise ValueError("New file already exists: " + path)
            i += 1
        if i < len(lines) and lines[i].startswith("index "):
            i += 1
        old_header = "--- /dev/null\n" if original is None else "--- a/" + path + "\n"
        if lines[i:i + 2] != [old_header, "+++ b/" + path + "\n"]:
            raise ValueError("Unsupported file headers: " + path)
        i += 2
        while i < len(lines):
            match = re.fullmatch(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@[^\n]*\n?", lines[i])
            if match is None:
                raise ValueError("Malformed hunk header: " + path)
            old_start, old_count = int(match[1]), int(match[2] or 1)
            new_start, new_count = int(match[3]), int(match[4] or 1)
            start = old_start - 1 if old_count else old_start
            new_index = new_start - 1 if new_count else new_start
            if start < cursor or start > len(before):
                raise ValueError("Overlapping/out-of-range hunks: " + path)
            output.extend(before[cursor:start])
            cursor = start
            if len(output) != new_index:
                raise ValueError("Incorrect new hunk offset: " + path)
            i += 1
            old_seen = new_seen = 0
            while i < len(lines) and not lines[i].startswith("@@ "):
                line = lines[i]
                if not line or line[0] not in " +-":
                    raise ValueError("Malformed hunk body: " + path)
                kind, content = line[0], line[1:]
                i += 1
                if i < len(lines) and lines[i].startswith("\\ No newline at end of file"):
                    content = content.removesuffix("\n")
                    i += 1
                if kind in " -":
                    if cursor >= len(before) or before[cursor] != content:
                        raise ValueError("Hunk source mismatch: " + path)
                    cursor += 1
                    old_seen += 1
                if kind in " +":
                    output.append(content)
                    new_seen += 1
            if (old_seen, new_seen) != (old_count, new_count):
                raise ValueError("Incorrect hunk counts: " + path)
            saw_hunk = True
        if not saw_hunk:
            raise ValueError("Patch has no source hunk: " + path)
        output.extend(before[cursor:])
        outputs[path] = "".join(output)
    return outputs


@dataclass
class Artifact:
    manifest: dict
    sources: dict[str, str]
    flags: bytes
    manifest_sha256: str


def load_artifact(directory: Path, read_base=read_base_source) -> Artifact:
    manifest_bytes = (directory / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    patch = (directory / "patch.diff").read_bytes()
    if manifest["name"] != directory.name or manifest["base"] != build.BASE:
        raise ValueError("Candidate name/base mismatch: " + directory.name)
    if sha256(patch) != manifest["patch_sha256"] or len(patch) != manifest["patch_bytes"]:
        raise ValueError("Candidate patch hash/size mismatch: " + directory.name)
    sources = apply_patch_sources(patch.decode(), read_base)
    entries = manifest["files"]
    if len({entry["path"] for entry in entries}) != len(entries):
        raise ValueError("Duplicate source manifest entry")
    if set(sources) != {entry["path"] for entry in entries}:
        raise ValueError("Patch/manifest path mismatch: " + directory.name)
    for entry in entries:
        path = entry["path"]
        original = read_base(path)
        original_hash = sha256(original.encode()) if original is not None else None
        if original_hash != entry["stock_sha256"]:
            raise ValueError("Pinned source hash mismatch: " + path)
        if sha256(sources[path].encode()) != entry["candidate_sha256"]:
            raise ValueError("Candidate source hash mismatch: " + path)
    for reference in manifest.get("benchmark_reference_files", ()):
        path = valid_source_path(reference["path"])
        original = read_base(path)
        if original is None or sha256(original.encode()) != reference["stock_sha256"]:
            raise ValueError("Benchmark reference source mismatch: " + path)
    return Artifact(manifest, sources, (directory / "flags").read_bytes(), sha256(manifest_bytes))


@dataclass(frozen=True)
class Edit:
    start: int
    end: int
    replacement: tuple[str, ...]
    owner: str


def edits_from(parent: str, updated: str, owner: str) -> list[Edit]:
    before, after = parent.splitlines(keepends=True), updated.splitlines(keepends=True)
    return [Edit(start, end, tuple(after[a:b]), owner)
            for kind, start, end, a, b in difflib.SequenceMatcher(
                None, before, after, autojunk=False).get_opcodes() if kind != "equal"]


def edits_conflict(left: Edit, right: Edit) -> bool:
    if left.start == left.end:
        return right.start <= left.start <= right.end
    if right.start == right.end:
        return left.start <= right.start <= left.end
    return max(left.start, right.start) < min(left.end, right.end)


def merge_sources(parent: str, variants: list[tuple[str, str]], *, path: str = "<source>") -> str:
    """Merge disjoint parent-relative edits; ambiguous boundaries are conflicts."""
    accepted = []
    for owner, source in variants:
        for edit in edits_from(parent, source, owner):
            duplicate = False
            for previous in accepted:
                if (edit.start, edit.end, edit.replacement) == (
                        previous.start, previous.end, previous.replacement):
                    duplicate = True
                    break
                if edits_conflict(previous, edit):
                    raise ValueError(f"Conflicting parent-relative edits in {path}: "
                                     f"{previous.owner} [{previous.start + 1},{previous.end}] and "
                                     f"{owner} [{edit.start + 1},{edit.end}]")
            if not duplicate:
                accepted.append(edit)
    lines = parent.splitlines(keepends=True)
    result, cursor = [], 0
    for edit in sorted(accepted, key=lambda item: (item.start, item.end)):
        result.extend(lines[cursor:edit.start])
        result.extend(edit.replacement)
        cursor = edit.end
    result.extend(lines[cursor:])
    return "".join(result)


def compose_artifacts(parent: Artifact, constituents: list[Artifact], read_base) -> dict:
    """Return a source plan only; callers choose constituents and whether to export."""
    if not constituents:
        raise ValueError("At least one explicit constituent is required")
    if len({item.manifest["name"] for item in constituents}) != len(constituents):
        raise ValueError("Duplicate constituents")
    variants, inventory, families, references = {}, [], [], {}
    for artifact in constituents:
        manifest = artifact.manifest
        name = manifest["name"]
        if name == parent.manifest["name"]:
            raise ValueError("The comparison parent is implicit, not a constituent")
        if artifact.flags != parent.flags:
            raise ValueError("Constituent launch flags differ from protected parent: " + name)
        comparison = manifest.get("comparison_parent")
        if comparison is not None:
            if (comparison.get("candidate") != parent.manifest["name"]
                    or comparison.get("patch_sha256") != parent.manifest["patch_sha256"]):
                raise ValueError("Wrong comparison parent: " + name)
            paths = set(parent.sources) | set(artifact.sources)
            deltas = {path: artifact.sources.get(path, read_base(path) or "") for path in paths
                      if artifact.sources.get(path, read_base(path) or "")
                      != parent.sources.get(path, read_base(path) or "")}
            if set(deltas) != set(manifest.get("changed_from_parent", ())):
                raise ValueError("Declared parent-relative changes do not match full sources: " + name)
        else:
            # Legacy S008 is valid because S007 did not modify any S008 source file.
            # Refuse legacy artifacts that would undo parent changes in a shared file.
            if any(path in parent.sources and parent.sources[path] != (read_base(path) or "")
                   for path in artifact.sources):
                raise ValueError("Legacy candidate touches parent-modified files; rebase explicitly: " + name)
            deltas = {path: source for path, source in artifact.sources.items()
                      if source != parent.sources.get(path, read_base(path) or "")}
        if not deltas:
            raise ValueError("Constituent has no delta from the parent: " + name)
        for path, source in deltas.items():
            variants.setdefault(path, []).append((name, source))
        required = manifest.get("validation_families", [manifest["family"]])
        if (not isinstance(required, list) or not required
                or any(not isinstance(family, str) or not family
                       or family == "foundation_composite" for family in required)):
            raise ValueError("Missing concrete subsystem validation families: " + name)
        for family in required:
            if family not in families:
                families.append(family)
        for reference in manifest.get("benchmark_reference_files", ()):
            path = reference["path"]
            if path in references and references[path] != reference:
                raise ValueError("Conflicting benchmark reference identity: " + path)
            references[path] = reference
        inventory.append({"candidate": name, "family": manifest["family"],
            "patch_sha256": manifest["patch_sha256"], "manifest_sha256": artifact.manifest_sha256,
            "flags_sha256": sha256(artifact.flags), "changed_from_parent": sorted(deltas),
            "source_sha256": {path: sha256(source.encode()) for path, source in sorted(deltas.items())}})
    updates = {path: merge_sources(parent.sources.get(path, read_base(path) or ""), sources, path=path)
               for path, sources in sorted(variants.items())}
    for path, source in updates.items():
        if path.endswith(".py"):
            compile(source, path, "exec")
    return {"updates": updates, "constituents": inventory, "validation_families": families,
            "benchmark_reference_files": [references[path] for path in sorted(references)]}


def compose_candidates(names: list[str], *, candidates_root: Path | None = None) -> dict:
    directory = candidates_root or ROOT / "candidates"
    read_base = lru_cache(maxsize=None)(read_base_source)
    parent = load_artifact(directory / PARENT, read_base)
    if parent.manifest["patch_sha256"] != PARENT_SHA256:
        raise ValueError("Protected S007 parent hash mismatch")
    artifacts = [load_artifact(directory / valid_name(name), read_base) for name in names]
    return compose_artifacts(parent, artifacts, read_base)


def export_composition(name: str, plan: dict) -> dict:
    target = ROOT / "candidates" / valid_name(name)
    if target.exists():
        raise ValueError("Refusing to overwrite an existing candidate: " + name)
    export_foundation(name, "foundation_composite", plan["updates"])
    manifest = json.loads((target / "manifest.json").read_text())
    composition = {"algorithm": "disjoint_parent_relative_line_edits",
                   "constituents": plan["constituents"]}
    manifest["composition"] = composition
    manifest["validation_families"] = plan["validation_families"]
    manifest["benchmark_reference_files"] = plan["benchmark_reference_files"]
    write_json(target / "manifest.json", manifest)
    parents = json.loads((target / "parents.json").read_text())
    parents["composition"] = composition
    parents["validation_families"] = plan["validation_families"]
    write_json(target / "parents.json", parents)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", nargs="+")
    parser.add_argument("--source", type=Path, default=build.SOURCE)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--name")
    args = parser.parse_args()
    if args.export != bool(args.name):
        parser.error("--export and --name are required together")
    build.SOURCE = args.source
    plan = compose_candidates(args.candidates)
    if args.export:
        result = export_composition(args.name, plan)
    else:
        result = {key: value for key, value in plan.items() if key != "updates"}
        result["composed_source_sha256"] = {path: sha256(source.encode())
                                             for path, source in plan["updates"].items()}
        result["exported"] = False
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
