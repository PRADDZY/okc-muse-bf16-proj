"""Freeze a new diagnostic of unchanged S034 source against exact S018."""
import hashlib
import json

from serving.common import ROOT, write_json


NAME = 'D036-s034-ep8-critical'
SOURCE = 'S034-grouped-fa3-reuse'
SOURCE_SHA = '8e56ac729ac956684110f95bd9f97a6c55d02c993cd914018f329f6d5d8f9684'
PARENT = 'S018-ep-tile-correction'
PARENT_SHA = '7207378a7d17ad1e5e6344cb00f9b5082d0f8e903172b5b5da8a5407368dcf60'


def main():
    source, parent, target = (ROOT / 'candidates' / n for n in (SOURCE, PARENT, NAME))
    if target.exists():
        raise ValueError('Refusing to overwrite an existing diagnostic')
    original = json.loads((source / 'manifest.json').read_bytes())
    baseline = json.loads((parent / 'manifest.json').read_bytes())
    for directory, manifest, digest in ((source, original, SOURCE_SHA), (parent, baseline, PARENT_SHA)):
        if manifest['patch_sha256'] != digest or hashlib.sha256((directory / 'patch.diff').read_bytes()).hexdigest() != digest:
            raise ValueError('Frozen source identity mismatch')
    if original['base'] != baseline['base']:
        raise ValueError('Baseline and candidate do not share the pinned base')
    current_sources = {v['path']: v['candidate_sha256'] for v in original['files']}
    common = {v['path']: v['candidate_sha256'] for v in baseline['files']
              if v['path'] != 'python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py'}
    if any(current_sources.get(path) != digest for path, digest in common.items()):
        raise ValueError('Live S018 Marlin/mapping/model reference dependencies changed')
    comparison = {'candidate': PARENT, 'patch_sha256': PARENT_SHA}
    manifest = {key: original[key] for key in ('base', 'patch_sha256', 'patch_bytes', 'files', 'flags_sha256')}
    manifest.update(name=NAME, family='ep8_critical_path', status='DIAGNOSTIC_UNTESTED',
                    source_artifact={'candidate': SOURCE, 'patch_sha256': SOURCE_SHA},
                    comparison_parent=comparison, diagnostic_only=True,
                    reference_dependency_identity=common,
                    promotion_eligible=False, official_score=None, benchmark_timeout_seconds=1200,
                    scope='Eight distinct ownership fixtures run sequentially on one H200; complete local MoE only',
                    exclusions=['EP collective', 'concurrent GPU effects', 'router', 'attention', 'full service'],
                    numerical_policy='Inherited independent operand/FP64 bounds and subnormal probes; each rank and FP32 aggregate relative L2 <=0.01; exact zeros for empty ownership',
                    benchmark_protocol={'fresh_processes': 2, 'paired_blocks': 30, 'minimum_member_ms': 20,
                                        'aggregation': 'Maximum over eight ranks within each arm and pair, before bootstrap',
                                        'routing': 'Same global distinct-top8 inputs/scores/routes on all ranks; synthetic distributions',
                                        'gain_cases': 14, 'same_variant_controls': 2},
                    attempt_budget={'diagnostic_runs': 1, 'identified_harness_repairs': 1,
                                    'stop': 'Report all max-rank outcomes; no kernel or selector tuning from this diagnostic'})
    target.mkdir()
    (target / 'patch.diff').write_bytes((source / 'patch.diff').read_bytes())
    (target / 'flags').write_bytes((source / 'flags').read_bytes())
    write_json(target / 'manifest.json', manifest)
    write_json(target / 'parents.json', {'source_artifact': manifest['source_artifact'], 'comparison_parent': comparison})
    (target / 'README.md').write_text('''# D036: S034 versus S018 across eight expert ownership maps

Diagnostic only. The source patch and flags are byte-identical to submitted
S034; no new optimization is introduced and no official request is authorized
by this diagnostic. S035 remains rejected.

The existing local comparisons observed one EP8 rank at a time without forming
a shared global routing trial. This diagnostic uses eight distinct local weight
fixtures, the same input/scores/distinct top-eight IDs, and all ownership maps.
Each trial compares the maximum of eight parent latencies with the maximum of
eight candidate latencies. It never takes a maximum after median aggregation.

Two H200 processes measure fourteen synthetic route scenarios and two A/A
controls, thirty paired blocks per case, at least20ms per arm and rank. Rank
order and A/B order rotate. All rank timings and route counts are preserved.
The original independent numerical probes remain; every rank and a FP32 sum
must pass the local1% relative-L2 diagnostic budget. This is not an official
full-model numerical tolerance. No rank-local renormalization is introduced.

One device runs the rank fixtures sequentially. There are no EP collectives,
concurrent GPU effects, actual model weights, router, attention or request
service. Synthetic scenario frequencies are not workload frequencies. The
result can reveal a local critical-rank regression, but cannot certify a
serving score or cancel an official numerical failure.

Budget: one diagnostic and at most one identified harness repair; report all
outcomes. No posthoc S035 threshold or other kernel tuning is part of this run.
''', encoding='utf-8')


if __name__ == '__main__':
    main()
