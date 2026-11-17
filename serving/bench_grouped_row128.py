"""Full-K row-tile split versus exact S034; all numerical comparisons exact."""
import argparse
import json
from pathlib import Path

import torch
import bench_moe as bench
import bench_grouped_moe as grouped
from bench_grouped_front_gather import reference_module, kernel_profile
from bench_workspace import graph_on_warmed_stream, local_ep8_topology, make_fixture


def exact_core_checks(parent, candidate, report, save):
    from sglang.kernels.ops.moe import nvfp4_w4a16_sm90 as op
    # Real packed256 half boundaries, full K, all supported consumer widths,
    # both sides of the R64 dispatch boundary and non-warp-aligned expert counts.
    geometries = ((256, 128, 1, 1, 1), (256, 128, 3, 8, 1),
                  (512, 256, 3, 16, 1), (256, 128, 3, 17, 1),
                  (512, 256, 3, 32, 1), (256, 128, 3, 64, 1),
                  (256, 128, 3, 65, 1), (4096, 4096, 32, 1, 8),
                  (4096, 4096, 32, 8, 8), (256, 128, 257, 1, 1),
                  (256, 128, 1024, 1, 1))
    for h, intermediate, e, m, topk in geometries:
        layer = grouped.make_pair_layer(h, intermediate, e)
        x = torch.randn((m, h), device='cuda', dtype=torch.bfloat16)
        ids = torch.zeros((m, topk), device='cuda', dtype=torch.int32)
        scores = torch.rand((m, topk), device='cuda')
        experts = layer._s029_experts
        for weighted in (False, True):
            def call(use_candidate, delay=0, variant='auto'):
                op._module = candidate if use_candidate else parent
                return op.nvfp4_w4a16_sm90_moe(x, ids, experts,
                    topk_weights=scores if weighted else None,
                    debug_delay_ns=delay, variant=variant)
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
                    expected = call(False)
                    ga.replay()
                    gb.replay()
                    torch.cuda.synchronize()
                    assert torch.equal(expected, ya) and torch.equal(ya, yb), (h, m, topk, weighted, mode, iteration)
                    assert torch.isfinite(yb).all()
                report['exact_checks'].append({'hidden': h, 'intermediate': intermediate,
                    'experts': e, 'tokens': m, 'topk': topk, 'weighted': weighted,
                    'routing': mode, 'mutations': 4, 'row128': m * topk <= 64})
                save()
            if (h, m, topk, weighted) in ((256, 17, 1, False), (256, 64, 1, False)):
                gd, yd = graph_on_warmed_stream(lambda: call(True, delay=10000))
                for _ in range(8):
                    x.normal_()
                    ids.random_(-1, e)
                    expected = call(False)
                    gd.replay()
                    torch.cuda.synchronize()
                    assert torch.equal(expected, yd)
                report['delayed_handoffs'].append({'tokens': m, 'replays': 8, 'row_block': 128})
                save()
                del gd, yd
            # The explicit pair override must retain the old256 implementation.
            if (h, m, topk, weighted) == (512, 32, 1, False):
                assert torch.equal(call(False, variant='pair'), call(True, variant='pair'))
                report['explicit_pair_parent_preserved'] = True
            del ga, gb, ya, yb
        del layer, experts
    op._module = candidate


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stock-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1301)
    parser.add_argument('--family', default='grouped_row128')
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    from sglang.srt.runtime_context import get_context
    from sglang.kernels.ops.moe import nvfp4_w4a16_sm90 as op
    original_parent, original_candidate = reference_module(args.stock_root), op._module
    report = {'status': 'RUNNING', 'family': args.family, 'seed': args.seed,
        'device': torch.cuda.get_device_name(), 'reference': 'S034-grouped-fa3-reuse',
        'cases': [], 'exact_checks': [], 'delayed_handoffs': [], 'profiles': {},
        'module_selections': [], 'scratch_checks': [],
        'official_score': None, 'leaderboard_delta': 'unmeasured',
        'scope': 'one EP8 rank; complete local MoE and enclosing router; excludes EP collective/service'}
    def save():
        args.output.write_text(json.dumps(report, indent=2))
    selections = set()
    def parent(debug_delay_ns=0, row_block=256):
        # Parent has no width parameter: its exact source computes256 rows.
        selections.add(('parent', row_block, 256, debug_delay_ns))
        return original_parent(debug_delay_ns)
    def candidate(debug_delay_ns=0, row_block=256):
        module = original_candidate(debug_delay_ns, row_block)
        actual = module.configured_row_block()
        assert actual == row_block
        selections.add(('candidate', row_block, actual, debug_delay_ns))
        return module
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
            configs += [(m, mode, None, False) for m in (1, 8, 9, 128, 4096)
                        for mode in (('mixed', 'concentrated', 'local', 'remote') if m <= 8 else ('mixed',))]
            for m, mode, count, duplicate in configs:
                x, scores, ids = bench.make_inputs(m, 'mixed')
                def mutate():
                    x.normal_()
                    _, next_scores, next_ids = bench.make_inputs(m, 'mixed' if mode == 'fixed' else mode)
                    scores.copy_(next_scores)
                    if mode == 'fixed':
                        next_ids.fill_(0)
                        if count:
                            # Keep route count fixed while changing weight addresses.
                            first = torch.randint(0, 32, (), device='cuda', dtype=torch.int32)
                            experts = first.expand(count) if duplicate else (first + torch.arange(count, device='cuda', dtype=torch.int32)) % 32
                            next_ids[0, :count] = 64 + experts
                    ids.copy_(next_ids)
                mutate()
                name = f'local-m{m}-{mode}' if mode != 'fixed' else f'local-m1-live{count}-{"duplicate" if duplicate else "distinct"}'
                assert torch.equal(local(x, scores, ids, False), local(x, scores, ids, True)), name
                a = grouped.scratch_measure(lambda: local(x, scores, ids, False))
                b = grouped.scratch_measure(lambda: local(x, scores, ids, True))
                report['scratch_checks'].append({'name': name, 'parent_peak_bytes': a, 'candidate_peak_bytes': b})
                assert b <= a, (name, a, b)
                case = bench.compare(lambda: local(x, scores, ids, False),
                                     lambda: local(x, scores, ids, True), 30, 20, mutate, validator=torch.equal)
                case.update(name=name, tokens=m, reference=report['reference'],
                    live_routes=count, duplicate_expert=duplicate, correctness_gate='exact eager and mutated graph output',
                    measurement='complete local MoE including mapping, both GEMMs, activation, Muse norm/combine')
                report['cases'].append(case)
                save()
                if mode == 'fixed' and count == 2 and not duplicate:
                    for label, side in (('parent', False), ('candidate', True)):
                        report['profiles'][label] = kernel_profile(lambda: local(x, scores, ids, side))
                    save()
                if m in (1, 8) and mode == 'mixed':
                    for side, label in ((False, 'parent-AA'), (True, 'candidate-BB')):
                        control = bench.compare(lambda: local(x, scores, ids, side),
                            lambda: local(x, scores, ids, side), 30, 20, mutate, validator=torch.equal)
                        control.update(name=f'{label}-m{m}', tokens=m, reference=report['reference'],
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
            assert ('candidate', 128, 128, 0) in selections
            assert ('candidate', 256, 256, 0) in selections
            assert ('candidate', 128, 128, 10000) in selections
        report['status'] = 'PASS'
    except Exception as error:
        report.update(status='FAIL', error=type(error).__name__ + ': ' + str(error)[-6000:])
        raise
    finally:
        report['module_selections'] = [list(value) for value in sorted(selections)]
        op._module = original_candidate
        bench.graph_of, bench.make_layer = old_graph, old_layer
        context.restore()
        save()


if __name__ == '__main__':
    main()
