"""Screen full transient-decode FC1 cost against S007 on one H200.

Numerical gates are fixed before execution: exact decoder bits, exact dense and
sparse underflow fixtures, and an independently computed FP32 forward-error
envelope followed by the two stock BF16 roundings. Non-bitwise results remain
ineligible for serving promotion without separate full-model validation.
"""
import argparse
import ast
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import bench_moe as bench
from bench_workspace import graph_on_warmed_stream, local_ep8_topology
from marlin_operand_reference import marlin_operand_bits, bf16_to_float32


def extract_fc1(stock_root):
    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as module
    tree = ast.parse((stock_root / bench.MUSE).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MuseSpark1xFp4Experts')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_marlin_expert_outputs')
    stop = next(i for i, n in enumerate(fn.body) if isinstance(n, ast.Expr)
                and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                and n.value.func.id == 'silu_and_mul')
    fn.body = fn.body[:stop] + [ast.Return(ast.Tuple(
        [ast.Name('cache1', ast.Load()), ast.Name('local_topk_ids', ast.Load())], ast.Load()))]
    # This isolates FC1 without retaining unused FC2 scratch allocation.
    fn.body = [n for n in fn.body if not (isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id in ('cache2', 'cache3') for t in n.targets))]
    module_ast = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    namespace = dict(module.__dict__)
    exec(compile(module_ast, 'S007_fc1_extracted', 'exec'), namespace)
    return namespace[fn.name]


def make_probe_layer(k, n, codes=None, block_scale=1.0, experts=1, heterogeneous=False):
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
    layer = torch.nn.Module()
    layer.global_num_experts = layer.num_local_experts = experts
    layer.hidden_size, layer.intermediate_size_per_partition = k, n // 2
    layer.params_dtype = torch.bfloat16
    layer.moe_runner_config = SimpleNamespace(is_gated=True)
    layer._expert_map = None
    for prefix, rows, cols in (('w13', n, k), ('w2', k, n // 2)):
        packed = torch.randint(0, 256, (experts, rows, cols // 2), dtype=torch.uint8, device='cuda')
        if codes is not None:
            packed.fill_(codes | (codes << 4))
        scales = torch.full((experts, rows, cols // 16), block_scale,
                            dtype=torch.float8_e4m3fn, device='cuda')
        global_scales = torch.ones(experts, device='cuda')
        if heterogeneous:
            # Each window has distinct expert weights, block scales, and global
            # scales. Exchanging two expert windows must change live outputs.
            levels = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
            for expert in range(experts):
                scales[expert].fill_(levels[expert % len(levels)])
                global_scales[expert] = 0.75 + (expert % 5) * 0.25
        setattr(layer, prefix + '_weight', torch.nn.Parameter(packed, requires_grad=False))
        setattr(layer, prefix + '_weight_scale', torch.nn.Parameter(scales, requires_grad=False))
        setattr(layer, prefix + '_weight_scale_2', torch.nn.Parameter(global_scales, requires_grad=False))
    prepare_moe_nvfp4_layer_for_marlin(layer, group_size=16)
    return layer


def decoder_checks():
    from sglang.kernels.ops.moe.marlin_prefill import decode_marlin_bf16
    checks = 0
    for e, n, k in ((1, 64, 16), (2, 128, 256), (3, 320, 128)):
        q = torch.randint(-(2**31), 2**31 - 1, (e, k // 16, n * 2), device='cuda', dtype=torch.int32)
        # Deliberately exercise raw bit fields including values not emitted by
        # normal checkpoint preparation; NaN FP8 interpretation is irrelevant.
        # The K16 fixture previously exercised only bytes0..63, whose decoded
        # operands all round to zero and cannot reveal a scale-index error.
        s = ((torch.arange(e * k // 16 * n, device='cuda') * 37 + 160) % 256)
        s = s.to(torch.uint8).reshape(e, k // 16, n)
        windows = ((0, e), (e - 1, 1)) if e > 1 else ((0, e),)
        for first, count in windows:
            w = torch.empty((count, n, k), device='cuda', dtype=torch.bfloat16)
            decode_marlin_bf16(q, s, w, first)
            for local in range(count):
                expert = first + local
                expected = marlin_operand_bits(q[expert].cpu().numpy(), s[expert].cpu().numpy(), k, n)
                actual = w[local].view(torch.uint16).cpu().numpy()
                assert np.any((expected & 0x7fff) != 0), ('vacuous decoder fixture', e, n, k, expert)
                assert np.array_equal(expected, actual), ('decoder', e, n, k, first, expert)
                checks += 1
    return checks


def compare_outputs(layer, x, ids, scores, old_fn, state):
    old, local_ids = old_fn(layer, x, scores, ids)
    compact, mapping = state(x)
    live = local_ids.reshape(-1) >= 0
    old_live = old[live]
    new_live = compact[mapping[live].long()]
    return old_live, new_live, local_ids


def numerical_checks(old_fn, report, save):
    from sglang.kernels.ops.moe.marlin_prefill import MarlinPrefillFC1
    for sparse in (False, True):
        layer = make_probe_layer(4096, 256, codes=1)
        x = torch.full((8, 4096), 2**-8, dtype=torch.bfloat16, device='cuda')
        if sparse:
            x[:, 1:] = 0
        ids = torch.zeros((8, 1), dtype=torch.int32, device='cuda')
        scores = torch.ones((8, 1), device='cuda')
        state = MarlinPrefillFC1(x, ids, layer.w13_weight, layer.w13_weight_scale, layer.w13_weight_scale_2)
        old, new, _ = compare_outputs(layer, x, ids, scores, old_fn, state)
        detail = {'sparse': sparse, 'parent_values': old.unique().cpu().tolist(),
                  'candidate_values': new.unique().cpu().tolist(), **bench.difference(old, new)}
        report['underflow_checks'].append(detail)
        save()
        assert torch.equal(old, new), ('MMA/WGMMA underflow behavior differs', detail)
        del layer, state


def certify_pair_mapping(flat_ids, mapping, counts, offsets, alignment):
    """Independent host oracle for logical route ownership, including empty segments."""
    flat_ids = np.asarray(flat_ids, dtype=np.int64).reshape(-1)
    mapping = np.asarray(mapping, dtype=np.int64).reshape(-1)
    counts = np.asarray(counts, dtype=np.int64)
    offsets = np.asarray(offsets, dtype=np.int64)
    assert mapping.shape == flat_ids.shape
    assert np.all((flat_ids >= -1) & (flat_ids < counts.size)), 'invalid fixture expert'
    expected_counts = np.bincount(flat_ids[flat_ids >= 0], minlength=counts.size)
    expected_offsets = np.concatenate(([0], np.cumsum((expected_counts + alignment - 1) // alignment * alignment)))
    assert np.array_equal(counts, expected_counts), 'expert counts differ from logical routes'
    assert np.array_equal(offsets, expected_offsets), 'segment padding or offsets are wrong'
    assert np.all(mapping[flat_ids < 0] == -1), 'inactive route lacks -1 sentinel'
    live = flat_ids >= 0
    assert np.unique(mapping[live]).size == int(live.sum()), 'duplicated compact row'
    for expert, count in enumerate(expected_counts):
        rows = np.sort(mapping[flat_ids == expert])
        expected = offsets[expert] + np.arange(count)
        assert np.array_equal(rows, expected), ('route escaped its expert segment', expert)
    return int(live.sum())


def window_numerical_checks(old_fn, report, save):
    """Exercise the real K reduction and every scratch-window offset before timing."""
    from sglang.kernels.ops.moe.marlin_prefill import MarlinPrefillFC1
    k, n, experts, topk, m = 4096, 256, 32, 2, 513
    layer = make_probe_layer(k, n, experts=experts, heterogeneous=True)
    reference_weights = []
    for expert in range(experts):
        bits = marlin_operand_bits(layer.w13_weight[expert].cpu().numpy(),
            layer.w13_weight_scale[expert].view(torch.uint8).cpu().numpy(), k, n)
        reference_weights.append(torch.from_numpy(bf16_to_float32(bits).copy()).to('cuda', torch.float64))
    x = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
    ids = torch.zeros((m, topk), dtype=torch.int32, device='cuda')
    scores = torch.ones((m, topk), device='cuda', dtype=torch.float32)
    patterns = (('all_windows', 0, 32), ('empty_first_window', 8, 32),
                ('empty_last_window', 0, 24), ('empty_first_and_last_windows', 8, 24))
    gamma = (k * 2**-24) / (1 - k * 2**-24)
    for width in (128, 64):
        state = MarlinPrefillFC1(x, ids, layer.w13_weight, layer.w13_weight_scale,
            layer.w13_weight_scale_2, output_width=width, window=8)
        old_graph, old_result = graph_on_warmed_stream(lambda: old_fn(layer, x, scores, ids))
        new_graph, new_result = graph_on_warmed_stream(lambda: state(x))
        for pattern, first, stop in patterns:
            for iteration in range(2):
                host_ids = first + (np.arange(m * topk) * 5 + iteration * 3) % (stop - first)
                host_ids[::13] = -1
                ids.copy_(torch.from_numpy(host_ids.astype(np.int32).reshape(m, topk)).cuda())
                x.normal_()
                scores.copy_(torch.softmax(torch.randn_like(scores), dim=-1))
                old_graph.replay()
                new_graph.replay()
                torch.cuda.synchronize()
                compact, mapping = new_result
                live_count = certify_pair_mapping(host_ids, mapping.cpu().numpy(),
                    state.counts.cpu().numpy(), state.offsets.cpu().numpy(), state.token_width)
                old, returned_ids = old_result
                assert torch.equal(returned_ids, ids), 'parent local IDs changed unexpectedly'
                live = ids.reshape(-1) >= 0
                gathered = compact[mapping[live].long()]
                detail = {'probe': 'windowed_real_k', 'k': k, 'n': n, 'experts': experts,
                          'topk': topk, 'tokens': m, 'output_width': width,
                          'routing': pattern, 'iteration': iteration,
                          'live_routes': live_count, 'mapping_ownership_pass': True,
                          'forward_error_bound_pass': True, 'failed_experts': [],
                          **bench.difference(old[live], gathered)}
                for expert in range(experts):
                    pairs = torch.nonzero(ids.reshape(-1) == expert, as_tuple=False).flatten()
                    if pairs.numel() == 0:
                        continue
                    a = x[pairs // topk].double()
                    weights = reference_weights[expert]
                    exact = a @ weights.T
                    bound = gamma * (a.abs() @ weights.abs().T)
                    gs = layer.w13_weight_scale_2[expert].double()
                    lo = ((exact - bound).bfloat16().double() * gs).bfloat16().float()
                    hi = ((exact + bound).bfloat16().double() * gs).bfloat16().float()
                    for label, values in (('parent', old[pairs]), ('candidate', compact[mapping[pairs].long()])):
                        valid = torch.isfinite(values) & (values.float() >= lo) & (values.float() <= hi)
                        if not bool(valid.all()):
                            detail['forward_error_bound_pass'] = False
                            detail['failed_experts'].append({'expert': expert, 'path': label,
                                                            'outside_bound': int((~valid).sum())})
                report['numerical_checks'].append(detail)
                save()
                assert detail['forward_error_bound_pass'], ('real-K window numerical gate failed', detail)
        del old_graph, new_graph, old_result, new_result, state
        gc.collect()


def small_numerical_checks(old_fn, report, save):
    from sglang.kernels.ops.moe.marlin_prefill import MarlinPrefillFC1
    for scale in (0.015625, 0.0625, 1.0, 16.0):
        layer = make_probe_layer(256, 512, block_scale=scale, experts=2)
        x = torch.randn((129, 256), device='cuda', dtype=torch.bfloat16)
        ids = torch.randint(0, 2, (129, 1), device='cuda', dtype=torch.int32)
        scores = torch.ones((129, 1), device='cuda')
        state = MarlinPrefillFC1(x, ids, layer.w13_weight, layer.w13_weight_scale, layer.w13_weight_scale_2)
        old, new, _ = compare_outputs(layer, x, ids, scores, old_fn, state)
        passed = True
        for expert in range(2):
            rows = ids[:, 0] == expert
            bits = marlin_operand_bits(layer.w13_weight[expert].cpu().numpy(),
                layer.w13_weight_scale[expert].view(torch.uint8).cpu().numpy(), 256, 512)
            weights = torch.from_numpy(bf16_to_float32(bits).copy()).to(device='cuda', dtype=torch.float64)
            a = x[rows].double()
            exact = a @ weights.T
            gamma = (256 * 2**-24) / (1 - 256 * 2**-24)
            bound = gamma * (a.abs() @ weights.abs().T)
            gs = layer.w13_weight_scale_2[expert].double()
            lo = ((exact - bound).bfloat16().double() * gs).bfloat16().float()
            hi = ((exact + bound).bfloat16().double() * gs).bfloat16().float()
            for out in (old[rows], new[rows]):
                passed &= bool(((out.float() >= lo) & (out.float() <= hi)).all())
        detail = {'scale': scale, 'forward_error_bound_pass': passed, **bench.difference(old, new)}
        report['numerical_checks'].append(detail)
        save()
        assert passed, ('FP32 forward error bound exceeded', detail)
        del layer, state


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stock-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1301)
    parser.add_argument('--family', default='prefill_grouped')
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    report = {'status': 'RUNNING', 'family': args.family, 'seed': args.seed,
              'device': torch.cuda.get_device_name(), 'reference': 'S007 FC1',
              'scope': 'single EP-rank FC1 including routing, decode, grouped GEMM and scaling',
              'official_score': None, 'full_model_validation': 'UNTESTED',
              'cases': [], 'underflow_checks': [], 'numerical_checks': []}
    def save():
        args.output.write_text(json.dumps(report, indent=2))
    save()
    from sglang.srt.runtime_context import get_context
    from sglang.kernels.ops.moe.marlin_prefill import MarlinPrefillFC1
    context = get_context().override_server_args()
    context.install()
    previous_graph = bench.graph_of
    bench.graph_of = graph_on_warmed_stream
    try:
        assert 'H200' in report['device']
        report['decoder_exact_cases'] = decoder_checks()
        old_fn = extract_fc1(args.stock_root)
        numerical_checks(old_fn, report, save)
        small_numerical_checks(old_fn, report, save)
        window_numerical_checks(old_fn, report, save)
        report['pre_timing_numerical_gates_pass'] = True
        save()
        gc.collect()
        torch.cuda.empty_cache()
        layer = bench.make_layer()
        with local_ep8_topology():
            for m in (4096, 8192, 16384):
                x, scores, ids = bench.make_inputs(m, 'mixed')
                from sglang.srt.layers.moe.token_dispatcher.standard import _map_topk_ids_to_local_experts
                local_ids = _map_topk_ids_to_local_experts(ids, layer._expert_map)
                parent = lambda: old_fn(layer, x, scores, ids)
                def mutate():
                    x.normal_()
                    ids.copy_(torch.rand((m, 256), device='cuda').topk(8, dim=-1).indices)
                    local_ids.copy_(_map_topk_ids_to_local_experts(ids, layer._expert_map))
                    scores.copy_(torch.softmax(torch.randn_like(scores), dim=-1))
                # Establish the paired timing noise on the exact parent path.
                if m in (4096, 16384):
                    aa = bench.compare(parent, parent, 30, 20, mutate,
                                       validator=lambda a, b: bench.finite_stage(a[0][local_ids.reshape(-1) >= 0], b[0][local_ids.reshape(-1) >= 0]))
                    aa.update(tokens=m, name='parent_AA', kind='parent_AA', promotion_eligible=False)
                    report['cases'].append(aa)
                    save()
                for width in (128, 64):
                    state = MarlinPrefillFC1(x, local_ids, layer.w13_weight,
                        layer.w13_weight_scale, layer.w13_weight_scale_2, output_width=width)
                    old, new, _ = compare_outputs(layer, x, ids, scores, old_fn, state)
                    report['numerical_checks'].append({'tokens': m, 'output_width': width,
                                                      **bench.difference(old, new)})
                    save()
                    assert torch.isfinite(old).all() and torch.isfinite(new).all()
                    candidate = lambda: state(x)
                    def valid(a, b):
                        live = local_ids.reshape(-1) >= 0
                        return bench.finite_stage(a[0][live], b[0][b[1][live].long()])
                    case = bench.compare(parent, candidate, 30, 20, mutate, validator=valid)
                    case.update(tokens=m, name=f'complete_FC1_N{width}', output_width=width, kind='complete_FC1',
                        raw_output_comparison=bench.difference(old, new),
                        persistent_weight_workspace_bytes=state.w.numel() * state.w.element_size(),
                        correctness_gate='independent real-K window/ownership probes and underflow controls; timed full-N outputs finite only',
                        promotion_eligible=False, serving_promotion_eligible=False)
                    report['cases'].append(case)
                    bench.emit({'phase': 'FC1_timing', **{k:v for k,v in case.items() if k not in ('pairs','timing_blocks')}})
                    save()
                    del state
                    gc.collect()
        report['status'] = 'PASS'
    except Exception as exc:
        report.update(status='FAIL', error=type(exc).__name__ + ': ' + str(exc)[-1800:])
        raise
    finally:
        bench.graph_of = previous_graph
        context.restore()
        save()


if __name__ == '__main__':
    main()
