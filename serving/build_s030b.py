"""One bounded S030 tile/packing repair; preserve S030 and exact S018 evidence."""
import json

from serving import build_candidates as build
from serving import build_s030 as previous
from serving import compose_foundations as compose
from serving.common import ROOT, write_json

NAME = 'S030b-parent-aware-route-tiles'
FAMILY = 'route_buckets_adaptive'


def candidate_source(parent):
    source = previous.candidate_source(parent)
    source = build.replace_once(source,
        '        if expert_map is not None and hidden_states.is_cuda',
        '        for block_size_m in _MARLIN_BLOCK_SIZE_M_CANDIDATES:\n'
        '            if num_tokens * topk / routing_num_experts / block_size_m < 0.9:\n'
        '                break\n'
        '        if expert_map is not None and hidden_states.is_cuda')
    return build.replace_once(source,
        'marlin_route_buckets(local_topk_ids, self.num_local_experts)',
        'marlin_route_buckets(local_topk_ids, self.num_local_experts, block_size_m)')


def main():
    target = ROOT / 'candidates' / NAME
    if target.exists():
        raise ValueError('Preserve existing artifact; choose a new candidate name')
    parent = compose.load_artifact(ROOT / 'candidates' / previous.PARENT)
    if parent.manifest['patch_sha256'] != previous.PARENT_SHA:
        raise ValueError('S018 source identity changed')
    sources = dict(parent.sources)
    sources[previous.MUSE] = candidate_source(sources[previous.MUSE])
    sources[previous.HELPER] = (ROOT / 'route_bucket_adaptive_kernel.py').read_text()
    build.export(NAME, FAMILY, sources)
    manifest = json.loads((target / 'manifest.json').read_text())
    dependencies = ['bench_route_buckets_b.py', 'bench_route_buckets.py',
        'route_bucket_adaptive_reference.py', 'route_bucket_reference.py', 'bench_moe.py',
        'bench_workspace.py', 'bench_ep_tiles.py', 'bench_ep_tiles_diagnostic.py',
        'marlin_operand_reference.py', 'paired_timing.py']
    manifest.update(comparison_parent={'candidate': previous.PARENT,
        'patch_sha256': previous.PARENT_SHA, 'official_job': '827ee8fe22654896',
        'official_score': None, 'official_kind': 'passing users16 check; no full score'},
        changed_from_parent=[previous.MUSE, previous.HELPER], promotion_eligible=False,
        repair_of={'candidate': previous.NAME, 'patch_sha256':
            '975ecbd32fb3411b7ee844635146c608e87a320004163eadb3bd0f86f01e529e',
            'evidence': 'results/S030-run1/session-1.json',
            'reason': 'forced 16/32 tiles lose sparse mixed routing and down-tile parent BM48'},
        numerical_policy='unchanged independent FP64 bounds, exact topology/replay, relative L2 <= 0.01',
        benchmark_protocol={'seeds': [1301, 1302], 'fresh_processes': 2,
            'paired_blocks': 30, 'minimum_member_ms': 20, 'timing_cells_per_process': 35,
            'reference': previous.PARENT, 'scope': 'entire histogram/packing/GEMM/activation/finalizer costs'},
        harness_dependencies=dependencies,
        harness_sha256={name: compose.sha256((ROOT / name).read_bytes()) for name in dependencies})
    write_json(target / 'manifest.json', manifest)
    write_json(target / 'parents.json', {'comparison_parent': manifest['comparison_parent'],
        'repair_of': manifest['repair_of'], 'status': 'UNTESTED'})
    (target / 'flags').write_bytes(parent.flags)


if __name__ == '__main__':
    main()
