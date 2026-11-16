"""Separate S018 scheduling/roundoff diagnostic; never changes its exact-gate history.

Structural coverage and finite outputs are hard gates. Arithmetic differences are
measured, not silently certified. FP64 dot references reproduce the internal BF16
operands and both stock BF16 global-scale boundaries on selected real-K columns.
Every result remains ineligible for promotion without full-model validation.
"""
import argparse
import ast
import gc
import inspect
import json
from pathlib import Path

import numpy as np
import torch

import bench_moe as bench
from bench_ep_tiles import CanonicalTables, certify_live_alignment
from bench_workspace import graph_on_warmed_stream, local_ep8_topology, make_fixture
from marlin_operand_reference import bf16_to_float32, marlin_fragment_bits


TIMING_TOKENS = (1, 8, 17, 32, 64, 128, 256, 1024, 4096, 16384)
BOUNDARIES = (28, 29, 57, 58, 115, 116, 172, 173, 230, 231, 460, 461, 921, 922, 1382, 1383)


def selected_operand_bits(packed, processed_scales, size_k, size_n, columns):
    """Decode selected N columns, retaining the full real K reduction."""
    n = np.asarray(columns, dtype=np.int64)[:, None]
    k = np.arange(size_k, dtype=np.int64)[None, :]
    if size_k % 16 or size_n % 64 or np.any(n < 0) or np.any(n >= size_n):
        raise ValueError('invalid Marlin geometry/columns')
    tile = (k // 16) * (size_n // 64) + n // 64
    word = tile * 128 + (4 * (n % 8) + (k % 8) // 2) * 4 + (n % 64) // 16
    shift = 4 * (2 * ((n % 16) // 8) + (k % 16) // 8 + 4 * (k % 2))
    codes = ((np.asarray(packed).astype(np.uint32).reshape(-1)[word] >> shift) & 15).astype(np.uint8)
    group = np.arange(size_k // 16)[None, :]
    original = group * size_n + n
    perm = ([i + 8 * j for i in range(8) for j in range(8)] if size_k > 16 else
            [2 * i + j for i in range(4) for j in (0, 1, 8, 9, 16, 17, 24, 25)])
    first = original // len(perm) * len(perm) + np.argsort(perm)[original % len(perm)]
    locations = first // 4 * 4 + np.array([0, 2, 1, 3])[first % 4]
    scales = np.asarray(processed_scales, dtype=np.uint8).reshape(-1)[locations]
    return marlin_fragment_bits(codes, np.repeat(scales, 16, axis=1))


def numerical_metrics(expected, actual):
    expected, actual = expected.contiguous(), actual.contiguous()
    delta = expected.double() - actual.double()
    denominator = expected.double().square().sum().sqrt()
    bits_a = expected.view(torch.int16).to(torch.int32) & 65535
    bits_b = actual.view(torch.int16).to(torch.int32) & 65535
    def ordered(bits):
        magnitude = bits & 32767
        return torch.where((bits & 32768) != 0, 32768 - magnitude, 32768 + magnitude)
    ulps = (ordered(bits_a) - ordered(bits_b)).abs()
    return {**bench.difference(expected, actual),
            'relative_l2': float(delta.square().sum().sqrt() / denominator.clamp_min(1e-300)),
            'rms_error': float(delta.square().mean().sqrt()) if delta.numel() else 0.0,
            'mismatch_fraction': float((expected != actual).float().mean()) if delta.numel() else 0.0,
            'max_bf16_ulps': int(ulps.max()) if ulps.numel() else 0,
            'ulp_histogram': {str(v): int((ulps == v).sum()) for v in (0, 1, 2, 3, 4)},
            'ulp_gt4': int((ulps > 4).sum())}


def stage_function(source):
    """Instrument a copy of the actual method; snapshots never enter timings."""
    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as module
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MuseSpark1xFp4Experts')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_marlin_expert_outputs')
    result = []
    saved = False
    for node in fn.body:
        if isinstance(node, ast.Return):
            result.append(ast.Assign(targets=[ast.Name('diagnostic_result', ast.Store())], value=node.value))
            result.extend(ast.parse('return diagnostic_fc1, cache2, diagnostic_result[0], diagnostic_result[1]').body)
        else:
            result.append(node)
            if (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'cache1' for t in node.targets)
                    and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == 'moe_wna16_marlin_gemm'):
                result.extend(ast.parse('diagnostic_fc1 = cache1.clone()').body)
                saved = True
    if not saved:
        raise ValueError('FC1 snapshot insertion did not match pinned source')
    fn.body = result
    namespace = dict(module.__dict__)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
                 'diagnostic_stages', 'exec'), namespace)
    return namespace[fn.name]


def dot_reference(layer, prefix, inputs, outputs, local_ids, topk):
    """Independent FP64 dot/envelope on selected columns, both BF16 roundings."""
    k = inputs.shape[-1]
    n = outputs.shape[-1]
    columns = np.unique(np.linspace(0, n - 1, 64, dtype=np.int64))
    gamma = (k * 2**-24) / (1 - k * 2**-24)
    checks = []
    for expert in (0, 1, 15, 31):
        rows = torch.nonzero(local_ids.flatten() == expert).flatten()[:4]
        if not rows.numel():
            continue
        weights = getattr(layer, prefix + '_weight')[expert].cpu().numpy()
        scales = getattr(layer, prefix + '_weight_scale')[expert].view(torch.uint8).cpu().numpy()
        bits = selected_operand_bits(weights, scales, k, n, columns)
        b = torch.from_numpy(bf16_to_float32(bits).copy()).cuda().double()
        a = inputs[rows // topk].double()
        exact = a @ b.T
        envelope = gamma * (a.abs() @ b.abs().T)
        scale = getattr(layer, prefix + '_weight_scale_2')[expert].double()
        reference = (exact.bfloat16().double() * scale).bfloat16()
        lo = ((exact - envelope).bfloat16().double() * scale).bfloat16().float()
        hi = ((exact + envelope).bfloat16().double() * scale).bfloat16().float()
        observed = outputs[rows][:, torch.as_tensor(columns, device='cuda')]
        valid = torch.isfinite(observed) & (observed.float() >= lo) & (observed.float() <= hi)
        checks.append({'expert': expert, 'rows': int(rows.numel()), 'columns': len(columns),
                       'k': k, 'outside_fp32_envelope': int((~valid).sum()),
                       'reference_metrics': numerical_metrics(reference, observed)})
    return checks


def stage_diagnostic(layer, functions, m, mode, report, save):
    x, scores, ids = bench.make_inputs(m, mode)
    tables = CanonicalTables(ids)
    with tables.install():
        outputs = [fn(layer, x, scores, ids) for fn in functions]
    mapped = torch.where((ids >= 64) & (ids < 96), ids - 64, -1)
    assert all(torch.equal(v[3], mapped) for v in outputs), 'stage route ownership changed'
    live = mapped.flatten() >= 0
    detail = {'tokens': m, 'routing': mode, 'stages': {}, 'references': {}}
    for index, label in enumerate(('gemm1', 'activation', 'gemm2')):
        a, b = [v[index].reshape(-1, v[index].shape[-1])[live] for v in outputs]
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), label
        if live.any():
            detail['stages'][label] = numerical_metrics(a, b)
    if live.any():
        for label, out in zip(('parent', 'candidate'), outputs):
            detail['references'][label] = {
                'gemm1': dot_reference(layer, 'w13', x, out[0], mapped, 8),
                'gemm2': dot_reference(layer, 'w2', out[1], out[2].flatten(0, 1), mapped, 1)}
    detail['first_differing_stage'] = next((key for key, value in detail['stages'].items()
                                          if not value['exact']), None)
    report['stage_diagnostics'].append(detail)
    save()


def canonical_diagnostic(local, m, mode, report, save):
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
        detail = {'tokens': m, 'routing': mode, 'iteration': iteration,
                  'parent_tile': tables.requested_blocks[0], 'candidate_tile': tables.requested_blocks[-1],
                  'parent_control_exact': torch.equal(a, aa), 'candidate_control_exact': torch.equal(b, bb),
                  'parent_candidate': numerical_metrics(a, b)}
        report['canonical_checks'].append(detail)
        save()
        assert torch.equal(a, aa) and torch.equal(b, bb), 'within-variant canonical nondeterminism'
        assert torch.isfinite(a).all() and torch.isfinite(b).all(), 'nonfinite canonical result'
    del graphs
    gc.collect()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stock-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1301)
    parser.add_argument('--family', default='ep_tiles_diagnostic')
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    report = {'status': 'RUNNING', 'family': args.family, 'seed': args.seed,
              'device': torch.cuda.get_device_name(), 'cases': [], 'canonical_checks': [],
              'stage_diagnostics': [], 'official_score': None, 'promotion_eligible': False,
              'reference': 'S007', 'scope': 'single local EP8 rank; no collective/full-model qualification',
              'policy': 'exact topology and within-variant replay; finite outputs; report arithmetic drift; timing diagnostic only'}
    def save():
        args.output.write_text(json.dumps(report, indent=2))
    save()
    from sglang.srt.runtime_context import get_context
    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as module
    context = get_context().override_server_args()
    context.install()
    original_graph = bench.graph_of
    bench.graph_of = graph_on_warmed_stream
    try:
        assert 'H200' in report['device']
        report['alignment_topology_cases'] = certify_live_alignment()
        layer, moe, local, router = make_fixture(args.stock_root)
        functions = [stage_function((args.stock_root / bench.MUSE).read_text()),
                     stage_function(inspect.getsource(module))]
        with local_ep8_topology():
            for seed in (args.seed, args.seed + 2):
                torch.manual_seed(seed)
                for m in (32, 128, 256):
                    for mode in ('local', 'concentrated'):
                        stage_diagnostic(layer, functions, m, mode, report, save)
            torch.manual_seed(args.seed)
            for m in sorted(set(TIMING_TOKENS + BOUNDARIES)):
                modes = ('mixed', 'remote', 'local', 'concentrated') if m in (1, 8, 32, 128, 256) else ('mixed',)
                for mode in modes:
                    canonical_diagnostic(local, m, mode, report, save)
            for m in TIMING_TOKENS:
                for mode in (('mixed', 'concentrated', 'local') if m <= 1024 else ('mixed', 'local')):
                    x, scores, ids = bench.make_inputs(m, mode)
                    def mutate():
                        x.normal_()
                        _, next_scores, next_ids = bench.make_inputs(m, mode)
                        scores.copy_(next_scores)
                        ids.copy_(next_ids)
                    case = bench.compare(lambda: local(x, scores, ids, False),
                        lambda: local(x, scores, ids, True), 30, 20, mutate, validator=bench.finite_stage)
                    case.update(name=f'local-m{m}-{mode}', tokens=m, routing=mode,
                        measurement='complete local MoE with production alignment', reference='S007',
                        correctness_gate='structural certified; arithmetic diagnostic only', promotion_eligible=False)
                    report['cases'].append(case)
                    save()
                hidden = torch.randn((m, 8192), dtype=torch.bfloat16, device='cuda')
                for control in ((True, False) if m in (8, 128, 256, 4096) else (False,)):
                    case = bench.compare(lambda: router(hidden, False),
                        lambda: router(hidden, not control), 30, 20, lambda: hidden.normal_(), validator=bench.finite_stage)
                    case.update(name=f'{"parent-AA-" if control else ""}router-m{m}', tokens=m,
                        measurement='router, pooler and complete local MoE', reference='S007',
                        kind='parent_AA' if control else 'candidate', promotion_eligible=False,
                        correctness_gate='structural certified; arithmetic diagnostic only')
                    report['cases'].append(case)
                    save()
        report['status'] = 'PASS'
    except Exception as exc:
        report.update(status='FAIL', error=type(exc).__name__ + ': ' + str(exc)[-4000:])
        raise
    finally:
        bench.graph_of = original_graph
        context.restore()
        save()


if __name__ == '__main__':
    main()
