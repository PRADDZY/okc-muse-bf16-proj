"""S039: one Muse window-free deletion on verified S034 or an explicit descendant.

Exports only source and fixed launch variants. It never qualifies a candidate,
allocates a GPU, or consumes official quota. Existing artifacts are immutable.
"""
import argparse
from functools import lru_cache
import json
import shlex

from serving import build_candidates as build
from serving import compose_foundations as compose
from serving.build_s031 import HOOK, REFERENCES, REMOVED
from serving.common import ROOT, write_json
from serving.window_free_plan import stage_plan

NAME = "S039-window-free-on-s034"
PARENT = "S034-grouped-fa3-reuse"
PARENT_SHA = "8e56ac729ac956684110f95bd9f97a6c55d02c993cd914018f329f6d5d8f9684"
FAMILY = "window_free"
PROTOCOL_REVISION = 2
HARNESSES = ("bench_window_free_s039.py", "bench_window_free.py", "window_free_plan.py", "bench_moe.py")
EXTRA_REFERENCES = (
    "python/sglang/srt/mem_cache/cache_init_params.py",
    "python/sglang/srt/mem_cache/memory_pool.py",
    "python/sglang/srt/mem_cache/swa_memory_pool.py",
    "python/sglang/srt/mem_cache/pool_host/base.py",
    "python/sglang/srt/mem_cache/pool_host/mha.py",
    "python/sglang/srt/mem_cache/hybrid_cache/hybrid_cache_controller.py",
    "python/sglang/srt/managers/schedule_batch.py",
    "python/sglang/srt/model_executor/pool_configurator.py",
)


def verified_parent(name, expected_sha, read_base, directory=None):
    """Every link must reconstruct, terminate at exact S034, and retain cache code."""
    directory = directory or ROOT / "candidates"
    seen, chain, selected = set(), [], None
    while True:
        compose.valid_name(name)
        if name in seen:
            raise ValueError("Cyclic comparison ancestry")
        seen.add(name)
        artifact = compose.load_artifact(directory / name, read_base)
        if artifact.manifest["patch_sha256"] != expected_sha:
            raise ValueError("Selected parent or ancestry hash mismatch: " + name)
        selected = selected or artifact
        chain.append({"candidate": name, "patch_sha256": expected_sha,
                      "manifest_sha256": artifact.manifest_sha256})
        if name == PARENT:
            if expected_sha != PARENT_SHA:
                raise ValueError("S034 identity mismatch")
            break
        # A memory diagnostic may compare to an older memory floor while its
        # implementation descends from S034. Follow its explicit source parent.
        link = artifact.manifest.get("source_parent") or artifact.manifest.get("comparison_parent", {})
        if not link.get("candidate") or not link.get("patch_sha256"):
            raise ValueError("Parent is not a verified S034 descendant")
        name, expected_sha = link["candidate"], link["patch_sha256"]
    for path in (HOOK, *REFERENCES, *EXTRA_REFERENCES):
        if selected.sources.get(path, read_base(path)) != read_base(path):
            raise ValueError("Parent already changes the tested cache subsystem: " + path)
    return selected, chain


def flags_for(parent_flags, stage):
    tokens = shlex.split(parent_flags.decode(), comments=True)
    if any(t.split("=")[0] in ("--swa-full-tokens-ratio", "--hicache-size") for t in tokens):
        raise ValueError("Parent overrides the cache budgets; explicit re-audit required")
    if stage == "08":
        return parent_flags
    plan = stage_plan(stage)["candidate"]
    return (parent_flags.rstrip() + b"\n" +
            f"--swa-full-tokens-ratio {plan['ratio']}\n--hicache-size {plan['host_gb']}\n".encode())


def export_all(name=NAME, parent_name=PARENT, parent_sha=PARENT_SHA):
    compose.valid_name(name)
    if parent_name != PARENT and name == NAME:
        raise ValueError("A changed parent requires an explicit new --name; preserve S034 artifacts")
    names = {stage: name + ("" if stage == "08" else "-" + stage) for stage in ("08", "04", "02")}
    if any((ROOT / "candidates" / n).exists() for n in names.values()):
        raise ValueError("Refusing to overwrite any existing candidate in this fixed set")
    read_base = lru_cache(None)(compose.read_base_source)
    parent, chain = verified_parent(parent_name, parent_sha, read_base)
    updates = {**parent.sources, HOOK: build.replace_once(read_base(HOOK), REMOVED, "")}
    source_hashes = {p: compose.sha256(s.encode()) for p, s in parent.sources.items()}
    reference_files = [{"path": p, "stock_sha256": compose.sha256(read_base(p).encode())}
                       for p in sorted(set(REFERENCES + EXTRA_REFERENCES))]
    geometry = json.loads((ROOT / "candidates/S031-window-free/manifest.json").read_text())["benchmark_geometry"]
    config_sources = (ROOT / "candidates/S027-fa3-scheduler-reuse/target-config-6b5fa7b.raw.json",
                      ROOT / "snapshots/draft-config-46c90f4.raw.json")
    for path in config_sources:
        if compose.sha256(path.read_bytes()) != geometry["config_sha256"][path.name]:
            raise ValueError("Pinned target/draft geometry hash mismatch")
    harness_hashes = {p: compose.sha256((ROOT / p).read_bytes()) for p in HARNESSES}
    prior = {"candidate": parent_name, "patch_sha256": parent_sha, "flags_sha256": compose.sha256(parent.flags)}
    for stage, candidate_name in names.items():
        plan = stage_plan(stage)
        flags = flags_for(parent.flags, stage)
        build.export(candidate_name, FAMILY, updates)
        target = ROOT / "candidates" / candidate_name
        manifest = json.loads((target / "manifest.json").read_text())
        manifest.update(
            comparison_parent=prior, implementation_parent={"candidate": parent_name, "patch_sha256": parent_sha},
            verified_s034_ancestry=chain, changed_from_parent=[HOOK] if stage == "08" else [],
            flags_changed_from_parent=[] if stage == "08" else ["--swa-full-tokens-ratio", "--hicache-size"],
            preserved_parent_source_sha256=source_hashes, benchmark_reference_files=reference_files,
            benchmark_geometry=geometry, cache_plan=plan, benchmark_entry="bench_window_free_s039.py",
            harness_dependencies=list(HARNESSES), harness_sha256=harness_hashes,
            protocol_revision=PROTOCOL_REVISION,
            flags_sha256=compose.sha256(flags), validation_families=[FAMILY],
            mechanism="Remove only Muse forced-False window-free override; fixed later ratio stages are separate candidates.",
            unchanged_runtime={"page_size": 1, "unified_memory": False, "hicache_write_policy": "write_through",
                               "hicache_io_backend": "kernel", "hicache_mem_layout": "page_first"},
            benchmark_protocol={"fresh_process_seeds": [1301, 1302], "tree_cores": ["python", "rust"],
                "paired_trace_blocks": 7, "order": "alternating AB/BA", "control": "parent_AA for every scenario",
                "correctness": "exact live FULL/SWA/draft raw bytes, host roundtrip, abort/reuse, complete allocator recovery",
                "mechanism_gate": "positive actual freed tokens in both16384-chunk pressure cases on both tree cores; callback count alone is insufficient",
                "production_chunk_tokens": 16384, "small_chunk_controls": "2048 or less, not mechanism evidence",
                "timing": "synchronized CPU+GPU cache lifecycle; model recomputation excluded and counted separately",
                "stage_attempt_budget": 1, "bug_repair_budget": 1,
                "eligibility": "two-process improvement beyond A/A; no foreground-recompute or progress regression; no automatic score promotion"},
            promotion_eligible=False, promotion_status="SOURCE_ONLY_UNTESTED" if stage == "08" else "BLOCKED_PENDING_PRECEDING_STAGE_GAIN",
            upstream_reference="https://github.com/sgl-project/sglang/pull/50432")
        write_json(target / "manifest.json", manifest)
        write_json(target / "parents.json", {"comparison_parent": prior, "implementation_parent": manifest["implementation_parent"],
                                            "status": "UNTESTED", "official_score": None})
        (target / "flags").write_bytes(flags)
        for config in config_sources:
            (target / config.name).write_bytes(config.read_bytes())
        (target / "README.md").write_text(readme(candidate_name, stage, plan), encoding="utf-8", newline="\n")
        rebuilt = compose.load_artifact(target, read_base)
        if rebuilt.sources != updates or rebuilt.flags != flags:
            raise ValueError("Export reconstruction failed")
        write_json(target / "source-validation.json", {"status": "CPU_SOURCE_IDENTITY_PASS", "candidate": candidate_name,
            "patch_sha256": manifest["patch_sha256"], "unchanged_implementation_parent_files": len(parent.sources),
            "only_source_addition": HOOK, "stage": stage, "gpu_tested": False, "official_submitted": False})
        prior = {"candidate": candidate_name, "patch_sha256": manifest["patch_sha256"], "flags_sha256": compose.sha256(flags)}


def readme(name, stage, plan):
    return f"""# {name}

SOURCE ONLY / UNTESTED. Stage {stage}; production ratio {plan['candidate']['ratio']},
target-host {plan['candidate']['host_gb']} decimal GB. Source-identical S034 ancestry
and every inherited file are verified; the only new source edit removes the Muse
override that forces out-of-window SWA freeing off. Explicit environment overrides
remain respected. No KV precision, attention scope, draft KV representation,
write-through policy, page size or model computation changes.

Run only stage08 first. Stage04 requires a qualified08 result; stage02 requires a
qualified04 result. Each stage has one measured attempt plus one explained bug
repair, not a parameter sweep. The ratio variants share source but are distinct
launch configurations and must never inherit another stage's timing result.

The standalone harness uses the real pinned CUDA pools, allocator, Python and
Rust trees, write-through backups and host loads. Local target-host budgets are
20/18/16 decimal GB with device bytes scaled1/8; draft sidecars are additional,
allocated through the production assembler. Window2048 and each KV row's native
bytes stay unchanged. Long-pressure scenarios have at most16 live requests;
the32-fork test uses short windows. This is a scaled pressure test, not evidence
that production32-request scheduling or eight-rank RAM fits. Exact allocation
and transfer counts are recorded; calculated capacity is not measured occupancy.

Two fresh processes, both trees, byte-exact lifecycle checks, complete slot
recovery and seven alternating A/B traces with A/A controls per scenario are
required. Any stale/live byte mismatch, allocation stall, host-load failure or
foreground recomputation increase blocks advancement. A stage-time improvement
must exceed A/A variation in both processes; retaining only more tokens is not a
speed result. Synthetic byte generation/checking is outside timing; transformer
recomputation, production scheduler, attention and collectives are not timed.
Full-model correctness, peak memory, TTFT and actual score require official checks.

Both production-chunk pressure scenarios use16384 tokens, matching S034's
resolved official startup. Each must show positive actually freed SWA tokens on
both tree cores. Merely invoking the callback cannot satisfy the mechanism gate.
The2048-and-smaller chunk traces are explicitly small-chunk controls.

No GPU allocation, benchmark or official submission is performed by this builder.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--parent", default=PARENT)
    parser.add_argument("--parent-sha256")
    args = parser.parse_args()
    if args.parent != PARENT and not args.parent_sha256:
        parser.error("An explicitly selected descendant requires --parent-sha256")
    export_all(args.name, args.parent, args.parent_sha256 or PARENT_SHA)


if __name__ == "__main__":
    main()
