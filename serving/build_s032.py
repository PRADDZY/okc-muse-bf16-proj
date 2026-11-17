"""Compose exact S018 with the source-identical S023/S027 subsystem deltas.

No GPU, network, official check or parent mutation is performed. Existing
artifacts are refused; an exported source composition is not a measured gain.
"""
from functools import lru_cache
import json

from serving import build_candidates as build
from serving import compose_foundations as compose
from serving.common import ROOT, write_json

NAME = "S032-ep-bf16-fa3-reuse"
PARENT = "S018-ep-tile-correction"
PARENT_SHA = "7207378a7d17ad1e5e6344cb00f9b5082d0f8e903172b5b5da8a5407368dcf60"
COMMON = "S007-map-norm-prefix"
COMMON_SHA = "8c365412a0dc25821509619924f4a1f97e2288acb21de53e0b8708b9ddeb82b2"
CONSTITUENTS = {
    "S023-bf16-finalize": "309d989b39b83a6bf5cd52ac236033ed7500a4022ba08b578ed2127b54635f6c",
    "S027-fa3-scheduler-reuse": "8e80951b844917ff5292bcbaa39d3bf3ea8c7ab1bcbbdbf9dfaa0696328b7a81",
}
FINALIZE = "python/sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py"
BACKEND = "python/sglang/srt/layers/attention/flashattention_backend.py"
BF16 = "python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py"
EXPECTED_CHANGES = {FINALIZE, BACKEND}
FAMILIES = ["bf16_finalize", "fa3_scheduler_integration"]
CONFIG_NAME = "target-config-6b5fa7b.raw.json"
CONFIG_SHA = "439857095414fb030946020aea144b8d3545ce95b704893b341548db2e466567"


def composition_plan():
    read_base = lru_cache(maxsize=None)(compose.read_base_source)
    directory = ROOT / "candidates"
    common = compose.load_artifact(directory / COMMON, read_base)
    parent = compose.load_artifact(directory / PARENT, read_base)
    if common.manifest['patch_sha256'] != COMMON_SHA or parent.manifest['patch_sha256'] != PARENT_SHA:
        raise ValueError("Protected composition parent hash changed")
    if parent.flags != common.flags:
        raise ValueError("S018 launch flags differ from the common ancestor")
    constituents = []
    for name, expected in CONSTITUENTS.items():
        artifact = compose.load_artifact(directory / name, read_base)
        if artifact.manifest['patch_sha256'] != expected:
            raise ValueError("Constituent source identity changed: " + name)
        constituents.append(artifact)
    plan = compose.compose_artifacts(common, constituents, read_base)
    if set(plan['updates']) != EXPECTED_CHANGES or plan['validation_families'] != FAMILIES:
        raise ValueError("Composition contains an undeclared subsystem")
    # Rebase is only permitted when these exact input files did not change.
    for path in plan['updates']:
        if common.sources.get(path, read_base(path)) != parent.sources.get(path, read_base(path)):
            raise ValueError("S018 changed the subsystem's input: " + path)
    sources = {**parent.sources, **plan['updates']}
    for path, source in parent.sources.items():
        if path not in EXPECTED_CHANGES and sources[path] != source:
            raise ValueError("Composition changed an inherited S018 source: " + path)
    reference_paths = {BF16, FINALIZE, BACKEND}
    reference_paths.update(entry['path'] for entry in plan['benchmark_reference_files'])
    identities = []
    for path in sorted(reference_paths):
        common_source = common.sources.get(path, read_base(path))
        parent_source = parent.sources.get(path, read_base(path))
        if common_source != parent_source or parent_source is None:
            raise ValueError("Existing harness needs a new reference implementation: " + path)
        identities.append({'path': path, 'S007_sha256': compose.sha256(common_source.encode()),
                           'S018_sha256': compose.sha256(parent_source.encode())})
    harness = {}
    for artifact in constituents:
        for name, expected in artifact.manifest['harness_sha256'].items():
            actual = compose.sha256((ROOT / name).read_bytes())
            if actual != expected or (name in harness and harness[name] != actual):
                raise ValueError("Validated subsystem harness changed: " + name)
            harness[name] = actual
    config = (directory / "S027-fa3-scheduler-reuse" / CONFIG_NAME).read_bytes()
    if compose.sha256(config) != CONFIG_SHA:
        raise ValueError("Pinned target config changed")
    return {**plan, 'sources': sources, 'parent': parent, 'reference_identity': identities,
            'harness_sha256': harness, 'config': config}


README = """# S032: exact S018 plus BF16 finalization and FA3 scheduler reuse

Status: SOURCE ONLY. This exact composed artifact has no H200 or official result.
It is a fallback candidate for an improvement over S018, not a 2x claim.

Only two files differ from S018: the S023 small-batch BF16 finalization change
and the S027 actual-FA3-backend scheduler reuse change. Their source bytes are
identical to those separately tested candidates. All S018 source hashes and
flags are retained; no S025, S026, S029, S030 or S031 change is included.

The builder uses compose_foundations' strict parent-relative composition, proves
the relevant S007 and S018 input files are identical, and overlays only the two
declared files. Parent and constituent patch hashes, individual source hashes,
benchmark hashes and the pinned target-model config are stored in the manifest.

Run BOTH registered validation families against this exact artifact:

    python -m serving.run_experiment S032-ep-bf16-fa3-reuse --benchmark-family bf16_finalize --output serving/results/S032-bf16-run1.json
    python -m serving.run_experiment S032-ep-bf16-fa3-reuse --benchmark-family fa3_scheduler_integration --output serving/results/S032-fa3-run1.json

These commands allocate H200 and are documentation only; this builder does not
execute them. The runner reconstructs exact S018 as --stock-root. Existing
bench_bf16_finalize and bench_fa3_scheduler_integration stay byte-identical to
the validated harnesses. Their textual S007 labels are legacy labels: the
controller comparison_parent and benchmark source hashes identify S018, and
manifest benchmark_reference_identity proves those subsystem inputs are equal.

Each family requires two fresh processes, 30 alternating pairs and >=20 ms per
member. BF16 finalization retains its independent reference tolerance, exact
structural controls and whole-local-expert-stage timing. FA3 retains exact
outputs/LSE, metadata lifecycle checks and timing that includes real request
metadata and 62 attention calls. Retain unchanged and parent/parent controls.
Individual constituent gains do not prove a composed/full-serving gain.

No official check is warranted until the coordinator's correctness and
repeatable complete-stage gain gates are met. Official model quality and the
full ladder remain required; S018 and scored S007 are preserved.
"""


def main():
    target = ROOT / 'candidates' / NAME
    if target.exists():
        raise ValueError("Refusing to overwrite an existing S032 artifact")
    plan = composition_plan()
    build.export(NAME, 'foundation_composite', plan['sources'])
    manifest = json.loads((target / 'manifest.json').read_text())
    comparison = {'candidate': PARENT, 'patch_sha256': PARENT_SHA,
                  'official_job': '827ee8fe22654896', 'official_score': None,
                  'official_kind': 'passing users16 check; no full score'}
    composition = {'algorithm': 'disjoint_parent_relative_line_edits_then_verified_S018_rebase',
                   'common_ancestor': {'candidate': COMMON, 'patch_sha256': COMMON_SHA},
                   'constituents': plan['constituents']}
    manifest.update(comparison_parent=comparison, changed_from_parent=sorted(EXPECTED_CHANGES),
        composition=composition, validation_families=FAMILIES,
        benchmark_reference_files=plan['benchmark_reference_files'],
        benchmark_reference_identity=plan['reference_identity'],
        harness_dependencies=sorted(plan['harness_sha256']), harness_sha256=plan['harness_sha256'],
        model_fixture={'name': CONFIG_NAME, 'sha256': CONFIG_SHA},
        promotion_eligible=False, promotion_status='EXACT_COMPOSITION_GPU_UNTESTED',
        benchmark_protocol={'seeds': [1301, 1302], 'fresh_processes': 2,
                            'paired_blocks': 30, 'minimum_member_ms': 20,
                            'required_families': FAMILIES, 'reference': PARENT},
        limitation='Constituent validation is not exact-composition or full-serving validation')
    write_json(target / 'manifest.json', manifest)
    write_json(target / 'parents.json', {'comparison_parent': comparison,
        'composition': composition, 'validation_families': FAMILIES, 'status': 'UNTESTED'})
    (target / 'flags').write_bytes(plan['parent'].flags)
    (target / CONFIG_NAME).write_bytes(plan['config'])
    (target / 'README.md').write_text(README, encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
