"""Paired maxima of eight local EP ranks: exact S034 versus exact S018.

The ranks execute sequentially on one H200 using distinct synthetic weights and
the same global inputs/routes. Their paired maximum is a local-compute diagnostic,
not a distributed measurement: attention, router/projection, communication,
inter-device contention and full serving are excluded.
"""
import argparse
from contextlib import contextmanager
import gc
import hashlib
import json
import math
from pathlib import Path

import torch

import bench_moe as bench
import bench_grouped_moe as grouped
from bench_workspace import LOCAL_EP8_TOPOLOGY, graph_on_warmed_stream, make_fixture
from ep8_critical_path import CASES, make_routes, paired_rank_maxima, rank_route_counts
from paired_timing import timed_pair


RANKS = 8
BLOCKS = 30
MINIMUM_MS = 20


@contextmanager
def rank_context(rank):
    from sglang.srt.runtime_context import get_parallel
    topology = dict(LOCAL_EP8_TOPOLOGY)
    topology.update(tp_rank=rank, attn_tp_rank=rank, moe_ep_rank=rank)
    with get_parallel().override(**topology):
        yield


def build_rank_fixtures(stock_root, seed, report, save):
    """Retain eight distinct weight sets; only each A/B pair shares its weights."""
    fixtures = []
    original = bench.make_layer
    bench.make_layer = grouped.make_pair_layer
    try:
        for rank in range(RANKS):
            torch.manual_seed(seed + 1009 * rank)
            with rank_context(rank):
                layer, moe, local, router = make_fixture(stock_root)
                # make_pair_layer's default map owns rank 2; replace every entry.
                layer._expert_map.fill_(-1)
                layer._expert_map[32 * rank:32 * (rank + 1)] = torch.arange(
                    32, device='cuda', dtype=torch.int32)
                assert layer.global_num_experts == 256 and layer.num_local_experts == 32
                expected = torch.full((256,), -1, device='cuda', dtype=torch.int32)
                expected[32 * rank:32 * (rank + 1)] = torch.arange(
                    32, device='cuda', dtype=torch.int32)
                assert torch.equal(layer._expert_map, expected)
                if fixtures:
                    assert torch.equal(moe.pre_expert_norm.weight, fixtures[0]['moe'].pre_expert_norm.weight)
                    assert torch.equal(layer.post_expert_norm.weight, fixtures[0]['layer'].post_expert_norm.weight)
                packed = layer._s029_experts
                weight_digest = hashlib.sha256(
                    packed.w13.reshape(-1)[:4096].cpu().numpy().tobytes()).hexdigest()
                report['rank_fixtures'].append({
                    'rank': rank, 'global_experts': 256, 'local_experts': 32,
                    'expert_range': [32 * rank, 32 * (rank + 1)],
                    'ownership_map': layer._expert_map.cpu().tolist(),
                    'packed_w13_pointer': packed.w13.data_ptr(),
                    'packed_w2_pointer': packed.w2.data_ptr(),
                    'packed_w13_prefix_sha256': weight_digest,
                    'norm_weights_equal_to_rank0': True,
                })
                fixtures.append({'rank': rank, 'layer': layer, 'moe': moe, 'local': local, 'router': router})
                save()
    finally:
        bench.make_layer = original
    for key in ('packed_w13_pointer', 'packed_w2_pointer', 'packed_w13_prefix_sha256'):
        assert len({row[key] for row in report['rank_fixtures']}) == RANKS, key
    maps = torch.stack([fixture['layer']._expert_map for fixture in fixtures])
    assert torch.equal((maps >= 0).sum(0), torch.ones(256, device='cuda', dtype=torch.int64))
    return fixtures


def local_call(fixture, x, scores, ids, candidate):
    # Bind the actual runtime context during eager execution and graph capture.
    # Replays launch already-captured kernels and require no host rank mutation.
    with rank_context(fixture['rank']):
        return fixture['local'](x, scores, ids, candidate)


def ownership_check(fixtures, ids, expected_counts):
    from sglang.srt.layers.moe.token_dispatcher.standard import _map_topk_ids_to_local_experts
    for rank, fixture in enumerate(fixtures):
        expected = torch.where((ids >= 32 * rank) & (ids < 32 * (rank + 1)), ids - 32 * rank, -1)
        with rank_context(rank):
            actual = _map_topk_ids_to_local_experts(ids, fixture['layer']._expert_map)
        assert torch.equal(actual, expected), ('ownership map', rank)
        assert int((actual >= 0).sum()) == expected_counts[rank], ('route count', rank)


def aggregate_metrics(left, right):
    """Diagnostic fixed-rank FP32 sum; no claim to reproduce NCCL's reduction."""
    expected = torch.stack([value.float() for value in left]).sum(0)
    actual = torch.stack([value.float() for value in right]).sum(0)
    delta = expected.double() - actual.double()
    norm = expected.double().square().sum().sqrt().clamp_min(1e-300)
    metrics = {**bench.difference(expected, actual),
               'relative_l2': float(delta.square().sum().sqrt() / norm),
               'accumulation_dtype': 'float32', 'reduction': 'stack rank0..7 then sum'}
    assert metrics['expected_finite'] and metrics['actual_finite'], metrics
    assert metrics['relative_l2'] <= grouped.MAX_RELATIVE_L2, metrics
    return metrics


def validate_outputs(outputs, counts, eager=None):
    rows = []
    for rank, (stock, candidate) in enumerate(outputs):
        row = {'rank': rank, 'local_routes': counts[rank],
               'cross_arm': grouped.numerical_metrics(stock, candidate)}
        assert grouped.qualified_outputs(stock, candidate), ('cross arm', row)
        if eager is not None:
            row['stock_eager_vs_replay'] = grouped.numerical_metrics(eager[rank][0], stock)
            row['candidate_eager_vs_replay'] = grouped.numerical_metrics(eager[rank][1], candidate)
            assert grouped.qualified_outputs(eager[rank][0], stock), ('parent replay', row)
            assert grouped.qualified_outputs(eager[rank][1], candidate), ('candidate replay', row)
        if counts[rank] == 0:
            row['empty_rank_exact_zero'] = bool(torch.count_nonzero(stock) == 0 and
                                                torch.count_nonzero(candidate) == 0)
            assert row['empty_rank_exact_zero'], ('nonzero empty rank', row)
        rows.append(row)
    return {'ranks': rows, 'aggregate': aggregate_metrics(
        [pair[0] for pair in outputs], [pair[1] for pair in outputs])}


def time_rank_block(graphs, repeats, block, counts, elapsed_ms=bench.elapsed_ms):
    """Do not mutate global inputs until all eight paired measurements finish."""
    shift = block % RANKS
    rank_order = list(range(shift, RANKS)) + list(range(shift))
    if (block // RANKS) % 2:
        rank_order.reverse()
    sample = {'stock': [None] * RANKS, 'candidate': [None] * RANKS,
              'rank_order': rank_order, 'rank_route_counts': list(counts),
              'rank_timing': [None] * RANKS}
    for rank in rank_order:
        stock, candidate = graphs[rank]
        order = (('stock', stock), ('candidate', candidate))
        if (block + rank) % 2:
            order = tuple(reversed(order))
        times, receipt = timed_pair(order, repeats[rank], MINIMUM_MS, elapsed_ms)
        sample['stock'][rank], sample['candidate'][rank] = times['stock'], times['candidate']
        sample['rank_timing'][rank] = {'rank': rank, 'order': [item[0] for item in order], **receipt}
        repeats[rank] = receipt['repeats']
    return sample


def run_case(case, fixtures, seed, report, save, aa=False):
    tokens = case['tokens']
    x = torch.empty((tokens, 4096), device='cuda', dtype=torch.bfloat16)
    scores = torch.empty((tokens, 8), device='cuda', dtype=torch.float32)
    ids = torch.empty((tokens, 8), device='cuda', dtype=torch.int32)
    generator = torch.Generator(device='cuda').manual_seed(seed)
    input_snapshot = []

    def mutate(iteration):
        route_array = make_routes(case, seed, iteration)
        counts = rank_route_counts(route_array)
        x.normal_(generator=generator)
        scores.copy_(torch.softmax(torch.randn(scores.shape, generator=generator, device='cuda'), -1))
        ids.copy_(torch.as_tensor(route_array, device='cuda', dtype=torch.int32))
        input_snapshot[:] = [value.clone() for value in (x, scores, ids)]
        return route_array, counts

    def check_shared_inputs():
        assert all(torch.equal(value, saved) for value, saved in
                   zip((x, scores, ids), input_snapshot)), 'A rank modified the shared global inputs'

    result = {**case, 'name': ('parent-AA-' if aa else '') + case['name'],
              'control': aa, 'promotion_eligible': False, 'reference': 'S018-ep-tile-correction',
              'comparison': 'S018 vs S018' if aa else 'S018 vs S034',
              'measurement': 'paired maximum of eight sequentially measured local MoE ranks',
              'blocks': BLOCKS, 'block_ms_target': MINIMUM_MS,
              'correctness_gate': 'per-rank and diagnostic aggregate relative L2 <= 0.01; empty ranks exactly zero',
              'replay_checks': [], 'raw_rank_samples': []}
    report['cases'].append(result)
    routes, counts = mutate(0)
    ownership_check(fixtures, ids, counts)
    graphs, outputs = [], []
    for fixture in fixtures:
        old, old_out = graph_on_warmed_stream(lambda f=fixture: local_call(f, x, scores, ids, False))
        new, new_out = graph_on_warmed_stream(lambda f=fixture: local_call(f, x, scores, ids, not aa))
        graphs.append((old, new))
        outputs.append((old_out, new_out))
    check_shared_inputs()
    for iteration in range(3):
        routes, counts = mutate(iteration + 1)
        ownership_check(fixtures, ids, counts)
        eager = [(local_call(f, x, scores, ids, False), local_call(f, x, scores, ids, not aa))
                 for f in fixtures]
        for old, new in graphs:
            old.replay()
            new.replay()
        torch.cuda.synchronize()
        check_shared_inputs()
        result['replay_checks'].append({'iteration': iteration, 'routes': routes.tolist(),
            'rank_route_counts': counts, 'shared_inputs_unchanged': True,
            **validate_outputs(outputs, counts, eager)})
        save()
        del eager
    repeats = []
    for old, new in graphs:
        trial = max(min(bench.elapsed_ms(old, 10), bench.elapsed_ms(new, 10)) / 10, 0.001)
        repeats.append(max(1, math.ceil(MINIMUM_MS / trial)))
    result['initial_repeats_per_rank'] = list(repeats)
    for block in range(BLOCKS):
        routes, counts = mutate(block + 4)
        sample = time_rank_block(graphs, repeats, block, counts)
        check_shared_inputs()
        sample.update(block=block, routes=routes.tolist(), shared_inputs_unchanged=True,
                      numerical=validate_outputs(outputs, counts))
        result['raw_rank_samples'].append(sample)
        save()
    result.update(paired_rank_maxima(result['raw_rank_samples']))
    result['local_correctness_pass'] = True
    result['status'] = 'PASS'
    bench.emit({key: value for key, value in result.items()
                if key not in ('raw_rank_samples', 'replay_checks', 'pairs')})
    save()
    del graphs, outputs, old, new, old_out, new_out
    gc.collect()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stock-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1301)
    parser.add_argument('--family', default='ep8_critical_path')
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    from sglang.srt.runtime_context import get_context
    report = {'status': 'RUNNING', 'family': args.family, 'seed': args.seed,
              'candidate': 'S034-grouped-fa3-reuse', 'reference': 'S018',
              'device': torch.cuda.get_device_name(), 'cases': [], 'rank_fixtures': [],
              'numerical_checks': [], 'underflow_checks': [],
              'official_score': None, 'leaderboard_delta': 'unmeasured',
              'serving_promotion_eligible': False,
              'scope': 'one H200, eight sequential local EP ranks; excludes attention, router/projection, collectives and serving',
              'policy': 'inherited FP64 bounds and exact subnormal probes; per-rank and diagnostic aggregate relative L2 <= 0.01',
              'numerical_scope': {
                  'rerun_independent_probes': 'FC1 K=256/4096 with intermediate128; FC2 K=128',
                  'full_fixture': 'H=4096,I=4096; full FC2 K=4096 checked against exact S018 outputs',
                  'inherited_evidence': 'Full-geometry FP64 gate from unchanged S029b grouped source; not rerun here'},
              'limitations': ['Synthetic weights/routes do not estimate workload frequencies.',
                  'Paired maximum excludes communication and inter-device contention.',
                  'Repeated graph timing warms caches; official interlayer weight traffic and its L2 effects are absent.',
                  'Aggregate FP32 sum is a diagnostic, not an NCCL all-reduce reproduction.',
                  'S034 attention reuse is outside this local expert measurement.'],
              '_stock_root': args.stock_root}
    def save():
        args.output.write_text(json.dumps({k: v for k, v in report.items() if not k.startswith('_')}, indent=2))
    context = get_context().override_server_args()
    context.install()
    save()
    try:
        assert 'H200' in report['device']
        with rank_context(2):
            grouped.numerical_probes(report, save)
        fixtures = build_rank_fixtures(args.stock_root, args.seed, report, save)
        for index, case in enumerate(CASES):
            run_case(case, fixtures, args.seed + 10000 + index, report, save)
        controls = [case for case in CASES if
                    (case['tokens'] == 1 and case.get('partition') == [1] * 8) or
                    (case['tokens'] == 8 and case['mode'] == 'uniform')]
        assert len(controls) == 2, 'Require M1 balanced and M8 uniform parent A/A controls'
        for index, case in enumerate(controls):
            run_case(case, fixtures, args.seed + 20000 + index, report, save, aa=True)
        report['status'] = 'PASS'
    except Exception as error:
        report.update(status='FAIL', error=type(error).__name__ + ': ' + str(error)[-6000:])
        raise
    finally:
        context.restore()
        save()


if __name__ == '__main__':
    main()
