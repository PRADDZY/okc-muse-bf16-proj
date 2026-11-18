"""Compare the complete grouped Hopper MoE against its exact source parent.

Both layouts are retained only in this A/B fixture. Production replaces the
checkpoint layout once. Independent Marlin operand decoding, FP64 dot bounds,
activation boundaries, mutated graph replay and full-stage timing are separate
gates. Only an official check can qualify full-model numerical behavior.
"""
import argparse
import gc
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import bench_moe as bench
from bench_workspace import graph_on_warmed_stream, local_ep8_topology, make_fixture
from bench_ep_tiles_diagnostic import numerical_metrics, selected_operand_bits
from marlin_operand_reference import bf16_to_float32


TOKENS = (1, 8, 17, 32, 64, 128, 256, 753, 1024, 4096, 16384)
MAX_RELATIVE_L2 = 0.01  # Declared before measurements; not full-model tolerance.


def make_pair_layer(hidden=4096, intermediate=4096, experts=32, codes=None,
                    block_scale=None):
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
    from sglang.kernels.ops.quantization.nvfp4_sm90_repack import pack_marlin_nvfp4_sm90_experts
    layer = torch.nn.Module()
    layer.global_num_experts = 256 if experts == 32 else experts
    layer.num_local_experts = experts
    layer.hidden_size = hidden
    layer.intermediate_size_per_partition = intermediate
    layer.params_dtype = torch.bfloat16
    layer.moe_runner_config = SimpleNamespace(is_gated=True)
    layer._expert_map = None
    if experts == 32:
        layer._expert_map = torch.full((256,), -1, dtype=torch.int32, device='cuda')
        layer._expert_map[64:96] = torch.arange(32, device='cuda', dtype=torch.int32)
    raw = []
    for prefix, n, k in (('w13', 2 * intermediate, hidden), ('w2', hidden, intermediate)):
        weights = torch.randint(0, 256, (experts, n, k // 2), device='cuda', dtype=torch.uint8)
        if codes is not None:
            weights.fill_(codes | (codes << 4))
        scales = torch.full((experts, n, k // 16), 0.0625 if block_scale is None else block_scale,
                            device='cuda', dtype=torch.float8_e4m3fn)
        globals_ = torch.ones(experts, device='cuda')
        if codes is None:
            # Distinct experts, K groups and output columns expose layout mixups.
            levels = torch.tensor([0.015625, 0.03125, 0.0625, 0.125], device='cuda')
            indices = (torch.arange(n, device='cuda')[:, None]
                       + torch.arange(k // 16, device='cuda')[None, :]) % 4
            for e in range(experts):
                scales[e].copy_(levels[(indices + e) % 4].to(scales.dtype))
                globals_[e] = 0.75 + (e % 5) * 0.125
        raw.extend((weights, scales, globals_))
        for suffix, value in (('_weight', weights), ('_weight_scale', scales),
                              ('_weight_scale_2', globals_)):
            setattr(layer, prefix + suffix, torch.nn.Parameter(value, requires_grad=False))
    grouped = pack_marlin_nvfp4_sm90_experts(*raw)
    prepare_moe_nvfp4_layer_for_marlin(layer, group_size=16)
    layer._s029_experts = grouped
    layer._s029_use_grouped = True
    return layer


def diagnostic_run(x, ids, experts):
    """Read real production intermediates; this instrumentation is never timed."""
    from sglang.kernels.ops.moe.nvfp4_w4a16_sm90 import _module
    from sglang.kernels.ops.quantization.nvfp4_sm90_repack import kperm_index
    t, h = x.shape
    r, e, i = ids.numel(), experts.gs13.numel(), experts.intermediate
    meta = torch.empty(9 * e + 68 + r // 128, device='cuda', dtype=torch.int32)
    order = torch.empty(r, device='cuda', dtype=torch.int64)
    gathered = torch.full((r, h), float('nan'), device='cuda', dtype=torch.bfloat16)
    inter = torch.full((r, i), float('nan'), device='cuda', dtype=torch.bfloat16)
    output = torch.full((r, h), float('nan'), device='cuda', dtype=torch.bfloat16)
    _module().run(x, ids, experts.w13, experts.w2, experts.gs13, experts.gs2,
                  meta, order, gathered, inter, output, None, None, 1.0, 0, 0, 0)
    torch.cuda.synchronize()
    counts = meta[:e].long()
    live = (ids.flatten() >= 0) & (ids.flatten() < e)
    expected_counts = torch.bincount(ids.flatten()[live].long(), minlength=e)
    assert torch.equal(counts, expected_counts), 'grouped expert histogram mismatch'
    count = int(counts.sum())
    routes = order[:count]
    assert torch.equal(routes.sort().values, torch.nonzero(live).flatten()), 'lost or duplicated routes'
    assert torch.equal(ids.flatten()[routes].long(),
                       torch.repeat_interleave(torch.arange(e, device='cuda'), counts)), 'wrong expert ownership'
    assert torch.equal(gathered[:count], x[routes // ids.shape[1]][:, kperm_index(h, x.device)]), 'gather layout'
    natural = torch.zeros_like(inter)
    natural[routes[:, None], kperm_index(i, x.device)[None, :]] = inter[:count]
    assert torch.isfinite(natural).all() and torch.isfinite(output).all(), 'unwritten/nonfinite output'
    assert torch.count_nonzero(output[~live]) == 0, 'nonlocal outputs are not zero'
    return natural, output


def operand_matrix(layer, prefix, expert, columns):
    q = getattr(layer, prefix + '_weight')[expert].cpu().numpy()
    s = getattr(layer, prefix + '_weight_scale')[expert].view(torch.uint8).cpu().numpy()
    k = layer.hidden_size if prefix == 'w13' else layer.intermediate_size_per_partition
    n = 2 * layer.intermediate_size_per_partition if prefix == 'w13' else layer.hidden_size
    bits = selected_operand_bits(q, s, k, n, columns)
    return torch.from_numpy(bf16_to_float32(bits).copy()).to(device='cuda', dtype=torch.float64)


def rounded_dot_bounds(a, b, scale):
    k = a.shape[-1]
    gamma = (k * 2**-24) / (1 - k * 2**-24)
    exact = a.double() @ b.T
    error = gamma * (a.double().abs() @ b.abs().T)
    # Match both separate BF16 rounding boundaries of the original kernel.
    low = ((exact - error).bfloat16().double() * scale).bfloat16().double()
    high = ((exact + error).bfloat16().double() * scale).bfloat16().double()
    return torch.minimum(low, high), torch.maximum(low, high)


def activation_bounds(low, high):
    gl, ul = low.chunk(2, dim=-1)
    gh, uh = high.chunk(2, dim=-1)
    silu = lambda v: v / (1 + torch.exp(-v))
    a, b = silu(gl), silu(gh)
    sl, sh = torch.minimum(a, b), torch.maximum(a, b)
    # SiLU has one stationary point, its global minimum.
    turning = -1.2784645427610738
    minimum = silu(torch.tensor(turning, device=gl.device, dtype=torch.float64))
    sl = torch.where((gl <= turning) & (gh >= turning), minimum, sl)
    # Fixed FP32 fast-exp/divide error budget before the one BF16 conversion.
    fp32_error = 16 * 2**-24 * torch.maximum(gl.abs(), gh.abs()).clamp_min(1)
    sl, sh = sl - fp32_error, sh + fp32_error
    products = torch.stack((sl * ul, sl * uh, sh * ul, sh * uh))
    return products.amin(0).bfloat16().double(), products.amax(0).bfloat16().double()


def oracle_check(layer, x, ids, report, save, name):
    inter, output = diagnostic_run(x, ids, layer._s029_experts)
    detail = {'name': name, 'hidden': layer.hidden_size,
              'intermediate': layer.intermediate_size_per_partition, 'experts': []}
    for e in range(layer.num_local_experts):
        routes = torch.nonzero(ids.flatten() == e).flatten()[:4]
        if not routes.numel():
            continue
        b1 = operand_matrix(layer, 'w13', e, np.arange(2 * layer.intermediate_size_per_partition))
        lo, hi = rounded_dot_bounds(x[routes // ids.shape[1]], b1, layer.w13_weight_scale_2[e].double())
        lo, hi = activation_bounds(lo, hi)
        observed = inter[routes].double()
        bad1 = int(((observed < lo) | (observed > hi) | ~torch.isfinite(observed)).sum())
        columns = np.unique(np.linspace(0, layer.hidden_size - 1, 64, dtype=np.int64))
        b2 = operand_matrix(layer, 'w2', e, columns)
        lo2, hi2 = rounded_dot_bounds(observed, b2, layer.w2_weight_scale_2[e].double())
        result = output[routes][:, torch.as_tensor(columns, device='cuda')].double()
        bad2 = int(((result < lo2) | (result > hi2) | ~torch.isfinite(result)).sum())
        detail['experts'].append({'expert': e, 'checked_rows': len(routes),
                                  'activation_outside_bound': bad1, 'fc2_outside_bound': bad2})
        report['numerical_checks'].append(detail)
        save()
        assert bad1 == 0 and bad2 == 0, detail
        report['numerical_checks'].pop()
    report['numerical_checks'].append(detail)
    save()
    return output


def numerical_probes(report, save):
    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as module
    for h, i, e in ((256, 128, 3), (4096, 128, 3)):
        layer = make_pair_layer(h, i, e)
        for m in (1, 17, 65):
            x = torch.randn((m, h), device='cuda', dtype=torch.bfloat16)
            ids = (torch.arange(m * 2, device='cuda').reshape(m, 2) % (e + 1) - 1).int()
            oracle_check(layer, x, ids, report, save, 'heterogeneous-real-k')
        del layer
        gc.collect()
    # Sparse and dense subnormal-operand fixtures were the S019 failure mode.
    parent = bench.original_function(report['_stock_root'] / bench.MUSE,
        '_marlin_expert_outputs', module.__dict__, 'MuseSpark1xFp4Experts')
    layer = make_pair_layer(4096, 128, 1, codes=1, block_scale=1.0)
    for sparse in (False, True):
        x = torch.full((17, 4096), 2**-8, device='cuda', dtype=torch.bfloat16)
        if sparse:
            x[:, 1:] = 0
        ids = torch.zeros((17, 1), device='cuda', dtype=torch.int32)
        scores = torch.ones((17, 1), device='cuda')
        actual = oracle_check(layer, x, ids, report, save, 'sparse' if sparse else 'dense')
        expected, _ = parent(layer, x, scores, ids)
        metrics = numerical_metrics(expected.reshape_as(actual), actual)
        report['underflow_checks'].append({'sparse': sparse, **metrics})
        save()
        assert metrics['exact'], 'subnormal arithmetic differs from comparison parent'


@torch.inference_mode()
def zero_store_mask_checks(layer, report, save):
    """Prove poisoned remote rows stay unread in eager and changed-route graph paths."""
    from sglang.kernels.ops.moe.nvfp4_w4a16_sm90 import nvfp4_w4a16_sm90_moe
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
        fused_post_expert_norm_weighted_sum,
    )

    hidden = layer.hidden_size
    topk = 8
    experts = layer.num_local_experts

    def routes(tokens, mode):
        ordinal = torch.arange(tokens * topk, device='cuda', dtype=torch.int32).reshape(tokens, topk)
        local = ordinal % experts
        if mode == 'all_local':
            return local
        if mode == 'all_remote':
            return torch.full_like(local, -1)
        if mode == 'balanced':
            return torch.where(ordinal % topk < topk // 2, local, -1)
        if mode == 'skewed':
            return torch.where(ordinal % topk == 0, torch.zeros_like(local), -1)
        raise ValueError(mode)

    def finalize(rows, scores, ids):
        return fused_post_expert_norm_weighted_sum(
            rows.view(ids.shape[0], topk, hidden),
            scores,
            norm_weight=layer._post_expert_norm_weight,
            eps=layer._post_expert_norm_eps,
            weight_first=layer._post_expert_norm_weight_first,
            slot_expert_ids=ids,
        )

    cases = []
    for tokens in (1, 17, 128):
        x = torch.randn((tokens, hidden), device='cuda', dtype=torch.bfloat16)
        scores = torch.rand((tokens, topk), device='cuda', dtype=torch.float32)
        for mode in ('all_local', 'balanced', 'skewed', 'all_remote'):
            ids = routes(tokens, mode)
            expected_rows = nvfp4_w4a16_sm90_moe(x, ids, layer._s029_experts)
            poisoned = torch.full_like(expected_rows, float('nan'))
            actual_rows = nvfp4_w4a16_sm90_moe(
                x, ids, layer._s029_experts, out=poisoned,
                skip_nonlocal_zero_stores=True,
            )
            torch.cuda.synchronize()
            live = ids.flatten() >= 0
            assert torch.count_nonzero(expected_rows[~live]) == 0, (
                tokens, mode, 'default path stopped zeroing remote rows')
            assert torch.isfinite(actual_rows[live]).all(), (tokens, mode, 'live row')
            assert torch.isnan(actual_rows[~live]).all(), (tokens, mode, 'remote row was written')
            expected = finalize(expected_rows, scores, ids)
            actual = finalize(actual_rows, scores, ids)
            assert torch.isfinite(actual).all() and torch.equal(expected, actual), (
                tokens, mode, 'masked output differs')
            cases.append({'tokens': tokens, 'routes': mode,
                          'live_rows': int(live.sum()), 'remote_rows_poisoned': int((~live).sum()),
                          'masked_output_bitwise_equal': True})
            save()

    tokens = 17
    x = torch.randn((tokens, hidden), device='cuda', dtype=torch.bfloat16)
    scores = torch.rand((tokens, topk), device='cuda', dtype=torch.float32)
    ids = routes(tokens, 'balanced')
    poisoned = torch.full((tokens * topk, hidden), float('nan'), device='cuda', dtype=torch.bfloat16)
    graph, actual = graph_on_warmed_stream(
        lambda: finalize(
            nvfp4_w4a16_sm90_moe(
                x, ids, layer._s029_experts, out=poisoned,
                skip_nonlocal_zero_stores=True,
            ),
            scores,
            ids,
        )
    )
    for mode in ('all_remote', 'all_local', 'skewed', 'balanced'):
        ids.copy_(routes(tokens, mode))
        graph.replay()
        torch.cuda.synchronize()
        expected = finalize(nvfp4_w4a16_sm90_moe(x, ids, layer._s029_experts), scores, ids)
        assert torch.isfinite(actual).all() and torch.equal(expected, actual), (
            mode, 'changed-route graph replay read an inactive row')
    del graph
    report['zero_store_mask_contract'] = {
        'eager_cases': cases,
        'changed_route_graph_modes': ['all_remote', 'all_local', 'skewed', 'balanced'],
        'remote_rows_are_undefined_only_in_opt_in_mode': True,
        'default_remote_zero_contract_unchanged': True,
        'masked_finalizer_bitwise_equal': True,
    }
    save()


def qualified_outputs(left, right):
    metrics = numerical_metrics(left, right)
    return metrics['expected_finite'] and metrics['actual_finite'] and metrics['relative_l2'] <= MAX_RELATIVE_L2


def scratch_measure(fn):
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    value = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    del value
    return peak


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stock-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=1301)
    parser.add_argument('--family', default='hopper_grouped_moe')
    args = parser.parse_args()
    parent_manifest = args.stock_root.parent / 'parent.manifest.json'
    reference = json.loads(parent_manifest.read_bytes())['name'] if parent_manifest.is_file() else 'S018'
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    report = {'status': 'RUNNING', 'family': args.family, 'seed': args.seed,
        'reference': reference, 'device': torch.cuda.get_device_name(), 'cases': [],
        'numerical_checks': [], 'underflow_checks': [], 'replay_checks': [],
        'scratch_checks': [],
        'official_score': None, 'leaderboard_delta': 'unmeasured',
        'serving_promotion_eligible': False,
        'policy': 'independent FP64 stage bounds; exact subnormal probes; full-stage relative L2 <= 0.01; official gate still required',
        'scope': 'one EP8 rank, complete local MoE; excludes EP collective and full serving',
        '_stock_root': args.stock_root}
    def save():
        args.output.write_text(json.dumps({k: v for k, v in report.items() if not k.startswith('_')}, indent=2))
    from sglang.srt.runtime_context import get_context
    context = get_context().override_server_args()
    context.install()
    old_graph, old_layer = bench.graph_of, bench.make_layer
    bench.graph_of = graph_on_warmed_stream
    save()
    try:
        assert 'H200' in report['device']
        with local_ep8_topology():
            numerical_probes(report, save)
            from validate_grouped_loading import fallback_checks, loading_cycle
            report['loading'] = []
            report['fallbacks'] = []
            fallback_checks(report, save)
            loading_cycle(256, 128, 3, report, save)
            loading_cycle(4096, 4096, 32, report, save)
            # Zero scale and no-local-route cases must still execute the kernel.
            from sglang.kernels.ops.moe.nvfp4_w4a16_sm90 import nvfp4_w4a16_sm90_moe
            zero = make_pair_layer(256, 128, 3, codes=1, block_scale=0.0)
            xx = torch.randn((17, 256), device='cuda', dtype=torch.bfloat16)
            for route in (0, -1):
                ii = torch.full((17, 2), route, device='cuda', dtype=torch.int32)
                yy = nvfp4_w4a16_sm90_moe(xx, ii, zero._s029_experts)
                assert torch.isfinite(yy).all() and torch.count_nonzero(yy) == 0
            report['zero_scale_and_empty_local_pass'] = True
            del zero, xx, ii, yy
            bench.make_layer = make_pair_layer
            layer, moe, local, router = make_fixture(args.stock_root)
            bench.make_layer = old_layer
            from sglang.kernels.ops.moe.nvfp4_w4a16_sm90 import nvfp4_w4a16_sm90_moe
            if 'skip_nonlocal_zero_stores' in inspect.signature(nvfp4_w4a16_sm90_moe).parameters:
                zero_store_mask_checks(layer, report, save)
                cached_norm_weight = layer._post_expert_norm_weight
                layer._post_expert_norm_weight = None
                try:
                    x, scores, ids = bench.make_inputs(17, 'mixed')
                    with bench.identical_routes():
                        fallback_parent = local(x, scores, ids, False)
                        fallback_candidate = local(x, scores, ids, True)
                    assert torch.equal(fallback_parent, fallback_candidate), (
                        'identity-finalizer path changed when fused norm was unavailable')
                    report['zero_store_identity_fallback_exact'] = True
                    save()
                finally:
                    layer._post_expert_norm_weight = cached_norm_weight
            packed = layer._s029_experts
            report['replacement_weight_bytes'] = sum(v.numel() * v.element_size()
                for v in (packed.w13, packed.w2, packed.gs13, packed.gs2))
            report['marlin_weight_bytes'] = sum(getattr(layer, p + s).numel() * getattr(layer, p + s).element_size()
                for p in ('w13', 'w2') for s in ('_weight', '_weight_scale', '_weight_scale_2'))
            # Real hidden/intermediate dimensions: oracle all FC1 columns for
            # selected live rows, then independent FC2 columns.
            x, scores, ids = bench.make_inputs(8, 'mixed')
            local_ids = torch.where((ids >= 64) & (ids < 96), ids - 64, -1)
            oracle_check(layer, x, local_ids, report, save, 'full-muse-geometry')
            for m in TOKENS:
                modes = ('mixed', 'local', 'concentrated', 'remote') if m <= 256 else ('mixed', 'local')
                for mode in modes:
                    x, scores, ids = bench.make_inputs(m, mode)
                    def mutate():
                        x.normal_()
                        _, new_scores, new_ids = bench.make_inputs(m, mode)
                        scores.copy_(new_scores)
                        ids.copy_(new_ids)
                    a, b = local(x, scores, ids, False), local(x, scores, ids, True)
                    metrics = numerical_metrics(a, b)
                    report['replay_checks'].append({'tokens': m, 'routing': mode, **metrics})
                    save()
                    assert qualified_outputs(a, b), ('complete stage drift', m, mode, metrics)
                    if mode == 'mixed':
                        parent_peak = scratch_measure(lambda: local(x, scores, ids, False))
                        candidate_peak = scratch_measure(lambda: local(x, scores, ids, True))
                        memory = {'tokens': m, 'parent_peak_bytes': parent_peak,
                                  'candidate_peak_bytes': candidate_peak,
                                  'extra_peak_bytes': candidate_peak - parent_peak}
                        report['scratch_checks'].append(memory)
                        save()
                        assert candidate_peak - parent_peak <= 2 * 1024**3, memory
                    case = bench.compare(lambda: local(x, scores, ids, False),
                        lambda: local(x, scores, ids, True), 30, 20, mutate, validator=qualified_outputs)
                    case.update(name=f'local-m{m}-{mode}', tokens=m, routing=mode,
                        measurement='complete local MoE, live mapping/grouping, both GEMMs, activation and Muse norm/combine',
                        promotion_eligible=(mode == 'mixed' and m >= 128),
                        reference=reference, correctness_gate='independent stage bounds + exact subnormal + mutated replay relative L2 <= 0.01')
                    report['cases'].append(case)
                    save()
                    if mode == 'mixed' and m in (1, 128, 4096):
                        for side in (False, True):
                            control = bench.compare(lambda: local(x, scores, ids, side),
                                lambda: local(x, scores, ids, side), 30, 20, mutate,
                                validator=qualified_outputs)
                            control.update(name=f'{"candidate-BB" if side else "parent-AA"}-m{m}',
                                tokens=m, reference=reference, promotion_eligible=False,
                                correctness_gate='within-variant mutated replay relative L2 <= 0.01',
                                measurement='same-variant timing control')
                            report['cases'].append(control)
                            save()
                if m in (8, 128, 256, 4096, 16384):
                    hidden = torch.randn((m, 8192), device='cuda', dtype=torch.bfloat16)
                    case = bench.compare(lambda: router(hidden, False), lambda: router(hidden, True),
                        30, 20, lambda: hidden.normal_(), validator=qualified_outputs)
                    case.update(name=f'router-m{m}', tokens=m, reference=reference,
                        promotion_eligible=(m >= 128),
                        measurement='router, pooler, complete local MoE',
                        correctness_gate='independent stage bounds + exact subnormal + mutated replay relative L2 <= 0.01')
                    report['cases'].append(case)
                    save()
            report['status'] = 'PASS'
            report['serving_promotion_eligible'] = True  # Eligible for check, never an official score.
    except Exception as exc:
        report.update(status='FAIL', error=type(exc).__name__ + ': ' + str(exc)[-6000:])
        raise
    finally:
        bench.graph_of, bench.make_layer = old_graph, old_layer
        context.restore()
        save()


if __name__ == '__main__':
    main()
