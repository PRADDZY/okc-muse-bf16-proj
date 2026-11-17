"""Exact S029b/S033 comparison; isolate launch removal from route distribution."""
import argparse
import json
from pathlib import Path
import shutil

import torch
import bench_moe as bench
import bench_grouped_moe as grouped
from bench_workspace import graph_on_warmed_stream, local_ep8_topology, make_fixture

KERNEL = 'python/sglang/kernels/jit/csrc/moe/nvfp4_w4a16_sm90.cuh'
OP = 'python/sglang/kernels/ops/moe/nvfp4_w4a16_sm90.py'


def reference_module(root):
    """Compile the exact parent source; only redirect its loader's file path."""
    from sglang.kernels.jit.utils import load_jit
    scope = {'__name__': 's033_exact_parent', '__file__': str(root / OP)}
    exec(compile((root / OP).read_text(), str(root / OP), 'exec'), scope)
    def load_parent(*args, **kwargs):
        assert kwargs['cuda_files'] == ['moe/nvfp4_w4a16_sm90.cuh']
        kwargs['cuda_files'] = [str(root / KERNEL)]
        return load_jit(*args, **kwargs)
    scope['load_jit'] = load_parent
    return scope['_module']


def exact_core_checks(parent, candidate, report, save):
    from sglang.kernels.ops.moe import nvfp4_w4a16_sm90 as op
    # Both predicates' boundaries, odd expert counts and all route ownerships.
    geometries = ((256, 128, 1, 1, 1), (256, 128, 3, 1, 1), (256, 128, 3, 8, 4),
                  (256, 128, 3, 11, 3), (1024, 256, 3, 8, 4),
                  (1280, 256, 3, 8, 4), (1024, 256, 3, 9, 4),
                  (4096, 4096, 32, 1, 8), (4096, 4096, 32, 9, 1),
                  (4096, 4096, 32, 2, 8), (256, 128, 257, 1, 1),
                  (256, 128, 1024, 1, 1))
    for h, intermediate, e, m, topk in geometries:
        layer = grouped.make_pair_layer(h, intermediate, e)
        experts = layer._s029_experts
        x = torch.randn((m, h), device='cuda', dtype=torch.bfloat16)
        ids = torch.zeros((m, topk), device='cuda', dtype=torch.int32)
        scores = torch.rand((m, topk), device='cuda')
        for weighted in (False, True):
            def call(use_candidate, delay=0):
                op._module = candidate if use_candidate else parent
                return op.nvfp4_w4a16_sm90_moe(x, ids, experts,
                    topk_weights=scores if weighted else None, debug_delay_ns=delay)
            ga, ya = graph_on_warmed_stream(lambda: call(False))
            gb, yb = graph_on_warmed_stream(lambda: call(True))
            for mode in ('mixed', 'local', 'concentrated', 'remote'):
                for iteration in range(4):
                    x.normal_()
                    scores.uniform_()
                    if mode == 'mixed':
                        ids.copy_(torch.randint(-1, e + 1, ids.shape, device='cuda', dtype=torch.int32))
                    elif mode == 'local':
                        ids.copy_(torch.arange(ids.numel(), device='cuda', dtype=torch.int32).reshape_as(ids) % e)
                    else:
                        ids.fill_(0 if mode == 'concentrated' else -1)
                    eager = call(False)
                    ga.replay()
                    gb.replay()
                    torch.cuda.synchronize()
                    assert torch.equal(eager, ya) and torch.equal(ya, yb), (h, m, topk, weighted, mode, iteration)
                    assert torch.isfinite(yb).all()
                report['exact_checks'].append({'hidden': h, 'intermediate': intermediate,
                    'experts': e, 'tokens': m, 'topk': topk, 'weighted': weighted,
                    'routing': mode, 'mutations': 4,
                    'fused': m * topk <= 32 and m * topk * h * 2 <= 65536})
                save()
            # Force downstream startup before the fused gather writes its rows.
            if (h, m, topk, weighted) == (256, 8, 4, False):
                ids.zero_()
                expected = call(False)
                delayed = call(True, 10000)
                torch.cuda.synchronize()
                assert torch.equal(expected, delayed)
                gd, yd = graph_on_warmed_stream(lambda: call(True, 10000))
                for _ in range(8):
                    x.normal_()
                    ids.random_(-1, e)
                    expected = call(False)
                    gd.replay()
                    torch.cuda.synchronize()
                    assert torch.equal(expected, yd)
                report['delayed_handoff_pass'] = True
                del gd, yd
            del ga, gb, ya, yb
        del layer, experts
    op._module = candidate


def kernel_profile(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as profile:
        fn()
        torch.cuda.synchronize()
    return [{'name': event.name, 'duration_us': event.time_range.elapsed_us()}
            for event in profile.events() if event.device_type == torch.autograd.DeviceType.CUDA]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stock-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1301)
    parser.add_argument('--family', default='grouped_front_gather')
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    from sglang.srt.runtime_context import get_context
    from sglang.kernels.ops.moe import nvfp4_w4a16_sm90 as op
    parent, candidate = reference_module(args.stock_root), op._module
    report = {'status': 'RUNNING', 'family': args.family, 'seed': args.seed,
        'device': torch.cuda.get_device_name(), 'reference': 'S029b-hopper-grouped-deps',
        'cases': [], 'exact_checks': [], 'profiles': {}, 'scratch_checks': [],
        'official_score': None, 'leaderboard_delta': 'unmeasured',
        'scope': 'complete local MoE on one EP8 rank; EP collective and serving excluded',
        'ncu_available': shutil.which('ncu') is not None}
    def save():
        args.output.write_text(json.dumps(report, indent=2))
    context = get_context().override_server_args()
    context.install()
    old_graph, old_layer = bench.graph_of, bench.make_layer
    bench.graph_of = graph_on_warmed_stream
    save()
    try:
        assert 'H200' in report['device']
        with local_ep8_topology():
            exact_core_checks(parent, candidate, report, save)
            bench.make_layer = grouped.make_pair_layer
            layer, moe, local_base, router_base = make_fixture(args.stock_root)
            bench.make_layer = old_layer
            def local(x, scores, ids, use_candidate):
                op._module = candidate if use_candidate else parent
                return local_base(x, scores, ids, use_candidate)
            def router(x, use_candidate):
                op._module = candidate if use_candidate else parent
                return router_base(x, use_candidate)

            configs = [(1, 'fixed', count, duplicate) for count in (0, 1, 2, 4, 8)
                       for duplicate in ((False, True) if count >= 2 else (False,))]
            configs += [(m, 'mixed', None, False) for m in (1, 2, 4, 8, 128, 4096)]
            for m, mode, count, duplicate in configs:
                x, scores, ids = bench.make_inputs(m, 'mixed')
                def mutate():
                    x.normal_()
                    _, next_scores, next_ids = bench.make_inputs(m, 'mixed')
                    scores.copy_(next_scores)
                    if mode == 'fixed':
                        next_ids.fill_(0)  # global0 belongs to another EP rank
                        if count:
                            experts = torch.zeros(count, device='cuda', dtype=torch.int32) if duplicate else torch.arange(count, device='cuda', dtype=torch.int32)
                            next_ids[0, :count] = 64 + experts
                    ids.copy_(next_ids)
                mutate()
                name = f'local-m{m}-mixed' if mode == 'mixed' else f'local-m1-live{count}-{"duplicate" if duplicate else "distinct"}'
                assert torch.equal(local(x, scores, ids, False), local(x, scores, ids, True)), name
                a = grouped.scratch_measure(lambda: local(x, scores, ids, False))
                b = grouped.scratch_measure(lambda: local(x, scores, ids, True))
                report['scratch_checks'].append({'name': name, 'parent_peak_bytes': a,
                                                'candidate_peak_bytes': b})
                assert b <= a, (name, a, b)
                case = bench.compare(lambda: local(x, scores, ids, False),
                                     lambda: local(x, scores, ids, True),
                                     30, 20, mutate, validator=torch.equal)
                case.update(name=name, tokens=m, reference=report['reference'],
                    live_routes=count, duplicate_expert=duplicate, correctness_gate='exact mutated graph replay',
                    measurement='complete local MoE including map, plan, gather, both GEMMs and Muse norm/combine')
                report['cases'].append(case)
                save()
                if mode == 'fixed' and count == 2 and not duplicate:
                    for label, use_candidate in (('parent', False), ('candidate', True)):
                        report['profiles'][label] = kernel_profile(lambda: local(x, scores, ids, use_candidate))
                    parent_names = [r['name'] for r in report['profiles']['parent']]
                    candidate_names = [r['name'] for r in report['profiles']['candidate']]
                    assert any('::gather_k(' in n for n in parent_names), parent_names
                    assert any('::front_gather_k(' in n for n in candidate_names), candidate_names
                    assert not any('::gather_k(' in n for n in candidate_names), candidate_names
                    assert len(candidate_names) == len(parent_names) - 1, (parent_names, candidate_names)
                    report['removed_one_launch_verified'] = True
                    save()
                if m == 1 and mode == 'mixed':
                    for side, label in ((False, 'parent-AA'), (True, 'candidate-BB')):
                        control = bench.compare(lambda: local(x, scores, ids, side),
                                                lambda: local(x, scores, ids, side),
                                                30, 20, mutate, validator=torch.equal)
                        control.update(name=label, tokens=1, reference=report['reference'],
                                       promotion_eligible=False, measurement='same-variant control')
                        report['cases'].append(control)
                        save()
            for m in (1, 8, 128):
                x = torch.randn((m, 8192), device='cuda', dtype=torch.bfloat16)
                case = bench.compare(lambda: router(x, False), lambda: router(x, True),
                                     30, 20, lambda: x.normal_(), validator=torch.equal)
                case.update(name=f'router-m{m}', tokens=m, reference=report['reference'],
                            measurement='router/pooler/complete local MoE', correctness_gate='exact mutated graph replay')
                report['cases'].append(case)
                save()
        report['status'] = 'PASS'
    except Exception as error:
        report.update(status='FAIL', error=type(error).__name__ + ': ' + str(error)[-6000:])
        raise
    finally:
        op._module = candidate
        bench.graph_of, bench.make_layer = old_graph, old_layer
        context.restore()
        save()


if __name__ == '__main__':
    main()
