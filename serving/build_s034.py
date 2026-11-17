"""Export exact S029b plus only S027's previously tested FA3 scheduler reuse.

Source composition only: no GPU, network, official call or parent mutation.
"""
from functools import lru_cache
import json

from serving import build_candidates as build
from serving import compose_foundations as compose
from serving.common import ROOT, write_json

NAME = "S034-grouped-fa3-reuse"
FAMILY = "fa3_scheduler_integration"
PARENT = "S029b-hopper-grouped-deps"
PARENT_SHA = "cb10cc4d8792708319f4c398b5640e55f320b6d02780a7c248473e63272a5193"
COMMON = "S007-map-norm-prefix"
COMMON_SHA = "8c365412a0dc25821509619924f4a1f97e2288acb21de53e0b8708b9ddeb82b2"
ADDITION = "S027-fa3-scheduler-reuse"
ADDITION_SHA = "8e80951b844917ff5292bcbaa39d3bf3ea8c7ab1bcbbdbf9dfaa0696328b7a81"
BACKEND = "python/sglang/srt/layers/attention/flashattention_backend.py"
PARENT_BACKEND_SHA = "a7b8d205742765e12bf0bad48b151007258736e31f6c97a03725cac6ca2c1d17"
CANDIDATE_BACKEND_SHA = "1e8f3ad003ae65441fb7a34ddd2a68c6287c0422746d848e9ce6bbc1740810b9"
CONFIG_NAME = "target-config-6b5fa7b.raw.json"
CONFIG_SHA = "439857095414fb030946020aea144b8d3545ce95b704893b341548db2e466567"


def source_plan(common, parent, addition, read_base):
    """Strict input identity and disjoint overlay; also used by CPU tests."""
    for artifact, name, digest in ((common, COMMON, COMMON_SHA), (parent, PARENT, PARENT_SHA),
                                   (addition, ADDITION, ADDITION_SHA)):
        if artifact.manifest["name"] != name or artifact.manifest["patch_sha256"] != digest:
            raise ValueError("Pinned artifact identity changed: " + name)
    if parent.flags != common.flags or addition.flags != parent.flags:
        raise ValueError("Launch flags differ between composition inputs")
    if len(parent.sources) != 14 or BACKEND in parent.sources:
        raise ValueError("Expected the exact 14-file S029b parent without attention edits")
    plan = compose.compose_artifacts(common, [addition], read_base)
    if set(plan["updates"]) != {BACKEND} or plan["validation_families"] != [FAMILY]:
        raise ValueError("Only the declared S027 attention delta may be added")
    identities = []
    references = {BACKEND} | {entry["path"] for entry in plan["benchmark_reference_files"]}
    for path in sorted(references):
        common_source = common.sources.get(path, read_base(path))
        parent_source = parent.sources.get(path, read_base(path))
        if common_source is None or common_source != parent_source:
            raise ValueError("Existing FA3 harness input changed in S029b: " + path)
        digest = compose.sha256(parent_source.encode())
        if path == BACKEND and digest != PARENT_BACKEND_SHA:
            raise ValueError("FA3 harness requires its exact measured parent backend")
        identities.append({"path": path, "S007_sha256": digest, "S029b_sha256": digest})
    if compose.sha256(plan["updates"][BACKEND].encode()) != CANDIDATE_BACKEND_SHA:
        raise ValueError("S027 attention implementation changed")
    sources = {**parent.sources, **plan["updates"]}
    preserved = {}
    for path, source in parent.sources.items():
        if sources[path] != source:
            raise ValueError("Composition changed inherited grouped source: " + path)
        preserved[path] = compose.sha256(source.encode())
    return {**plan, "sources": sources, "parent": parent, "addition": addition,
            "reference_identity": identities, "preserved_parent_source_sha256": preserved}


def composition_plan():
    read_base = lru_cache(maxsize=None)(compose.read_base_source)
    directory = ROOT / "candidates"
    common, parent, addition = [compose.load_artifact(directory / name, read_base)
                                for name in (COMMON, PARENT, ADDITION)]
    plan = source_plan(common, parent, addition, read_base)
    harness = addition.manifest["harness_sha256"]
    for name, expected in harness.items():
        if compose.sha256((ROOT / name).read_bytes()) != expected:
            raise ValueError("Measured FA3 harness changed: " + name)
    if set(harness) != set(addition.manifest["harness_dependencies"]):
        raise ValueError("FA3 harness dependency inventory disagrees")
    config = (directory / ADDITION / CONFIG_NAME).read_bytes()
    if compose.sha256(config) != CONFIG_SHA:
        raise ValueError("Pinned target configuration changed")
    return {**plan, "harness_sha256": dict(harness), "config": config}


README = """# S034: exact S029b plus FA3 scheduler reuse

Status: SOURCE ONLY / GPU UNTESTED. No gain, full-model correctness or official
result has been established for this exact artifact.

The sole change from S029b-hopper-grouped-deps is the source-identical S027
flashattention_backend.py implementation. All 14 S029b source files and the
launch flags are preserved byte-for-byte. No BF16-finalize, S033 launch-fusion,
cache-allocation or other optimization is included. This does not repair the
observed S029b one-token grouped-MoE latency tradeoff.

S027 previously passed two fresh H200 processes with exact attention outputs/LSE
and 5.35-11.83% improvement in request metadata plus a sequence of 62 independent
attention calls. Those measurements are constituent evidence, not S034 results
or an expected serving/leaderboard speedup. No constituent gains are combined.

The builder reconstructs all three pinned input artifacts, extracts only the
S027 delta against S007, and proves that its backend and native FA3 reference
inputs are unchanged in S029b. The manifest records both parent and constituent
identities, all inherited source hashes, harness hashes and target config hash.

The existing actual-backend harness is applicable without changing its gates:
S029b's backend has the exact parent hash required by that harness, contains no
reuse helper, and shares all native FA3 reference files. Legacy S007 report
labels describe identical subsystem source; the controller's comparison_parent
and benchmark_reference_identity identify exact S029b as the A/B reference.
The harness measures the added attention delta; it does not remeasure MoE.

Run the exact artifact through its registered family (allocates H200; not run
by the builder):

    python -m serving.run_experiment S034-grouped-fa3-reuse --output serving/results/S034-run1.json

Required: two fresh processes/seeds 1301 and 1302; 30 alternating pairs of at
least 20 ms per member; all 22 lifecycle cases and six measured candidate cases;
retain A/A controls, exact outputs/LSE, live scheduling-vector/reset checks,
three capture generations and trace confirmation of 62 to two prepare launches.
Preserve the current numerical and timing policies. No official action is
performed by this builder or authorized by the source-only artifact.

Remaining limitations: the fixture seeds model-runner fields, uses identity
SWA translation, omits KV writes, layer dependencies and TP8 collectives, and
does not bound indefinitely repeated graph recapture ownership. The production
guard/provider must enable in the full runner. Only an official full-model
check can establish combined correctness, memory fit and serving behavior.
"""


def main():
    target = ROOT / "candidates" / NAME
    if target.exists():
        raise ValueError("Refusing to overwrite an existing S034 artifact")
    plan = composition_plan()
    build.export(NAME, FAMILY, plan["sources"])
    manifest = json.loads((target / "manifest.json").read_bytes())
    comparison = {"candidate": PARENT, "patch_sha256": PARENT_SHA}
    composition = {"algorithm": "single_verified_delta_over_exact_grouped_parent",
        "common_ancestor": {"candidate": COMMON, "patch_sha256": COMMON_SHA},
        "constituents": plan["constituents"]}
    manifest.update(comparison_parent=comparison, changed_from_parent=[BACKEND],
        composition=composition, validation_families=[FAMILY],
        benchmark_reference_files=plan["benchmark_reference_files"],
        benchmark_reference_identity=plan["reference_identity"],
        harness_dependencies=sorted(plan["harness_sha256"]), harness_sha256=plan["harness_sha256"],
        model_fixture={"name": CONFIG_NAME, "sha256": CONFIG_SHA},
        benchmark_protocol={**plan["addition"].manifest["benchmark_protocol"], "reference": PARENT},
        inherited_grouped_implementation={**comparison,
            "manifest_sha256": plan["parent"].manifest_sha256,
            "source_sha256": plan["preserved_parent_source_sha256"],
            "numerical_policy": plan["parent"].manifest["numerical_policy"],
            "memory_policy": plan["parent"].manifest["memory_policy"]},
        flags_sha256=compose.sha256(plan["parent"].flags),
        promotion_eligible=False, promotion_status="SOURCE_ONLY_GPU_UNTESTED",
        limitation="Constituent measurements do not validate this composition or full serving")
    write_json(target / "manifest.json", manifest)
    write_json(target / "parents.json", {"comparison_parent": comparison,
        "composition": composition, "status": "UNTESTED"})
    (target / "flags").write_bytes(plan["parent"].flags)
    (target / CONFIG_NAME).write_bytes(plan["config"])
    (target / "README.md").write_text(README, encoding="utf-8", newline="\n")
    reconstructed = compose.load_artifact(target, lru_cache(None)(compose.read_base_source))
    if reconstructed.sources != plan["sources"] or reconstructed.flags != plan["parent"].flags:
        raise ValueError("Exported source/flags do not match the validated composition")
    write_json(target / "source-validation.json", {"candidate": NAME,
        "patch_sha256": manifest["patch_sha256"], "status": "CPU_SOURCE_CONTRACTS_PASS",
        "strict_base_reconstruction": True, "unchanged_parent_source_files": 14,
        "only_changed_from_parent": [BACKEND], "flags_identical_to_parent": True,
        "benchmark_reference_identity_verified": True, "config_fixture_verified": True,
        "gpu_numerical_validation": False, "speed_measured": False, "official_submission": False})


if __name__ == "__main__":
    main()
