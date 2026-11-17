"""S030 complete local EP stage versus exact S018; no serving-score inference."""
import argparse
import ast
import gc
import inspect
import json
from pathlib import Path

import torch
import triton

import bench_moe as bench
from bench_ep_tiles import CanonicalTables
from bench_ep_tiles_diagnostic import dot_reference, numerical_metrics
from bench_workspace import graph_on_warmed_stream, local_ep8_topology, make_fixture
from route_bucket_reference import certify_buckets, route_buckets


TOKENS = (8, 31, 32, 64, 128, 256, 1024, 4096)
MODES = ('mixed', 'concentrated', 'local', 'remote')
MAX_RELATIVE_L2 = 0.01
CORRECTNESS_GATE = ('independent FP64 operand envelopes; exact route ownership and replay; '
                    'whole-stage relative L2 <= 0.01; official validation still required')


def stage_screen(left, right, records=None):
    """Fixed local screening gate, evaluated outside all timed GPU intervals."""
    finite = bool(torch.isfinite(left).all() and torch.isfinite(right).all())
    metrics = numerical_metrics(left, right)
    if records is not None:
        records.append(metrics)
    return finite and metrics['relative_l2'] <= MAX_RELATIVE_L2


def screened_compare(parent, candidate, mutate):
    records = []
    case = bench.compare(parent, candidate, 30, 20, mutate,
        validator=lambda left, right: stage_screen(left, right, records))
    case.update(correctness_gate=CORRECTNESS_GATE, stage_screen_comparisons=records,
                maximum_relative_l2=MAX_RELATIVE_L2)
    return case


def certify_gpu_tables():
    from sglang.kernels.ops.moe.marlin_route_buckets import marlin_route_buckets, _histogram
    checks = 0
    fixtures = [[-1] * 256, list(range(32)) * 8,
                [0] * 16 + [1] * 17 + [2] * 32 + [3] * 33 + [-1] * 30]
    for m in (31, 32, 64, 128, 256, 1024):
        for mode in MODES:
            _, _, ids = bench.make_inputs(m, mode)
            fixtures.append(torch.where((ids >= 64) & (ids < 96), ids - 64, -1).flatten().tolist())
    for flat in fixtures:
        ids = torch.tensor(flat, dtype=torch.int32, device='cuda')
        counts = torch.empty(32, dtype=torch.int32, device='cuda')
        graph, tables = graph_on_warmed_stream(lambda: marlin_route_buckets(ids, 32))
        for iteration in range(3):
            if iteration:
                # Rotation changes the route-to-output mapping, not just counts.
                ids.copy_(ids.roll(1))
            graph.replay()
            _histogram[(1,)](ids, counts, ids.numel(), 32,
                triton.next_power_of_2(max(ids.numel(), 32)), 64, num_warps=4)
            torch.cuda.synchronize()
            actual = {tile: (routes.cpu().tolist(), owners.cpu().tolist(), meta.cpu().tolist())
                      for tile, routes, owners, meta in tables}
            certify_buckets(ids.cpu().tolist(), counts.cpu().tolist(), actual)
            checks += 1
    return checks


def stage_function(source):
    """Clone only for diagnostics; no snapshots are present in timed calls."""
    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as module
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef)
               and n.name == 'MuseSpark1xFp4Experts')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef)
              and n.name == '_marlin_expert_outputs')
    body = []
    for node in fn.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == 'silu_and_mul':
            body.extend(ast.parse('diagnostic_fc1 = cache1.clone()').body)
        if isinstance(node, ast.Return):
            body.append(ast.Assign(targets=[ast.Name('diagnostic_result', ast.Store())], value=node.value))
            body.extend(ast.parse('return diagnostic_fc1, cache2, diagnostic_result[0], diagnostic_result[1]').body)
        else:
            body.append(node)
    fn.body = body
    namespace = dict(module.__dict__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
                 'route_bucket_diagnostic_stages', 'exec'), namespace)
    return namespace[fn.name]


def numerical_stage_checks(layer, functions, report, save):
    for m, mode in ((128, 'mixed'), (128, 'concentrated'), (256, 'local')):
        x, scores, ids = bench.make_inputs(m, mode)
        canonical = CanonicalTables(ids)
        with canonical.install():
            outputs = [fn(layer, x, scores, ids) for fn in functions]
        mapped = torch.where((ids >= 64) & (ids < 96), ids - 64, -1)
        assert all(torch.equal(out[3], mapped) for out in outputs)
        live = mapped.flatten() >= 0
        detail = {'tokens': m, 'routing': mode, 'stages': {}, 'references': {}}
        for index, label in enumerate(('gemm1', 'activation', 'gemm2')):
            values = [out[index].reshape(-1, out[index].shape[-1])[live] for out in outputs]
            assert all(torch.isfinite(value).all() for value in values)
            detail['stages'][label] = numerical_metrics(*values)
        for label, output in zip(('parent', 'candidate'), outputs):
            detail['references'][label] = {
                'gemm1': dot_reference(layer, 'w13', x, output[0], mapped, 8),
                'gemm2': dot_reference(layer, 'w2', output[1], output[2].flatten(0, 1), mapped, 1)}
        report['stage_diagnostics'].append(detail)
        save()
        assert all(check['outside_fp32_envelope'] == 0
                   for variant in detail['references'].values()
                   for stage in variant.values() for check in stage), 'FP64 operand diagnostic failed'


def replay_checks(local, report, save):
    for m in TOKENS:
        for mode in (MODES if m <= 256 else ('mixed', 'local')):
            x, scores, ids = bench.make_inputs(m, mode)
            tables = CanonicalTables(ids)
            with tables.install():
                graphs = [graph_on_warmed_stream(lambda choice=choice: local(x, scores, ids, choice))
                          for choice in (False, False, True, True)]
            for iteration in range(3):
                x.normal_()
                _, next_scores, next_ids = bench.make_inputs(m, mode)
                scores.copy_(next_scores)
                ids.copy_(next_ids)
                tables.refresh(ids)
                for graph, _ in graphs:
                    graph.replay()
                torch.cuda.synchronize()
                a, aa, b, bb = [output for _, output in graphs]
                record = {'tokens': m, 'routing': mode, 'iteration': iteration,
                    'parent_repeat_exact': torch.equal(a, aa),
                    'candidate_repeat_exact': torch.equal(b, bb),
                    'parent_candidate': numerical_metrics(a, b),
                    'unchanged_control': m < 32 or m * 8 > 8192}
                report['canonical_checks'].append(record)
                save()
                assert record['parent_repeat_exact'] and record['candidate_repeat_exact']
                assert stage_screen(a, b), 'whole-stage relative L2 screening failed'
                if record['unchanged_control']:
                    assert torch.equal(a, b), 'fallback changed parent arithmetic'
            del graphs
            gc.collect()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stock-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1301)
    parser.add_argument('--family', default='route_buckets')
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    report = {'status': 'RUNNING', 'family': args.family, 'seed': args.seed,
        'device': torch.cuda.get_device_name(), 'cases': [], 'canonical_checks': [],
        'stage_diagnostics': [], 'official_score': None, 'leaderboard_delta': None,
        'promotion_eligible': False, 'reference': 'S018-ep-tile-correction',
        'correctness_gate': CORRECTNESS_GATE, 'maximum_relative_l2': MAX_RELATIVE_L2,
        'scope': 'single local EP8 rank; unchanged Marlin arithmetic, full-model validation still required',
        'measurement': 'full route histogram/packing plus two FC1 and two FC2 calls, shared SiLU and norm/combine'}
    def save():
        args.output.write_text(json.dumps(report, indent=2))
    save()
    from sglang.srt.runtime_context import get_context
    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as module
    context = get_context().override_server_args()
    context.install()
    old_graph = bench.graph_of
    bench.graph_of = graph_on_warmed_stream
    try:
        assert 'H200' in report['device']
        report['exact_route_cases'] = certify_gpu_tables()
        save()
        layer, _, local, router = make_fixture(args.stock_root)
        functions = [stage_function((args.stock_root / bench.MUSE).read_text()),
                     stage_function(inspect.getsource(module))]
        with local_ep8_topology():
            numerical_stage_checks(layer, functions, report, save)
            replay_checks(local, report, save)
            for m in TOKENS:
                for mode in (('mixed', 'concentrated', 'local', 'remote') if 32 <= m <= 1024 else ('mixed',)):
                    x, scores, ids = bench.make_inputs(m, mode)
                    def mutate():
                        x.normal_()
                        _, new_scores, new_ids = bench.make_inputs(m, mode)
                        scores.copy_(new_scores)
                        ids.copy_(new_ids)
                    case = screened_compare(lambda: local(x, scores, ids, False),
                        lambda: local(x, scores, ids, True), mutate)
                    case.update(name=f'local-m{m}-{mode}', tokens=m, routing=mode,
                        reference='S018', kind='candidate' if 32 <= m <= 1024 else 'unchanged_control',
                        promotion_eligible=32 <= m <= 1024, measurement='complete local expert stage')
                    report['cases'].append(case)
                    save()
                hidden = torch.randn((m, 8192), device='cuda', dtype=torch.bfloat16)
                for control in ((True, False) if m in (32, 128, 256, 4096) else (False,)):
                    case = screened_compare(lambda: router(hidden, False),
                        lambda: router(hidden, not control), lambda: hidden.normal_())
                    case.update(name=f'{"parent-AA-" if control else ""}router-m{m}',
                        tokens=m, reference='S018', promotion_eligible=not control and 32 <= m <= 1024,
                        kind='parent_AA' if control else ('candidate' if 32 <= m <= 1024 else 'unchanged_control'),
                        measurement='router, pooler and complete local expert stage')
                    report['cases'].append(case)
                    save()
        report['status'] = 'PASS'
        report['promotion_eligible'] = True
        report['promotion_scope'] = 'eligible for full-model gate; not certified for official score'
    except Exception as exc:
        report.update(status='FAIL', error=type(exc).__name__ + ': ' + str(exc)[-4000:])
        raise
    finally:
        bench.graph_of = old_graph
        context.restore()
        save()


if __name__ == '__main__':
    main()
