"""S030b uses S030's unchanged 35 timing cells and stronger all-tile route checks."""
import torch

import bench_route_buckets as campaign
from bench_workspace import graph_on_warmed_stream
from route_bucket_adaptive_reference import certify_buckets


original_numerical_stage_checks = campaign.numerical_stage_checks


def extended_numerical_stage_checks(layer, functions, report, save):
    original_numerical_stage_checks(layer, functions, report, save)
    for m, mode in ((1024, 'mixed'), (1024, 'local')):
        x, scores, ids = campaign.bench.make_inputs(m, mode)
        canonical = campaign.CanonicalTables(ids)
        with canonical.install():
            outputs = [fn(layer, x, scores, ids) for fn in functions]
        mapped = torch.where((ids >= 64) & (ids < 96), ids - 64, -1)
        assert all(torch.equal(out[3], mapped) for out in outputs)
        live = mapped.flatten() >= 0
        detail = {'tokens': m, 'routing': mode, 'stages': {}, 'references': {}}
        for index, label in enumerate(('gemm1', 'activation', 'gemm2')):
            values = [out[index].reshape(-1, out[index].shape[-1])[live] for out in outputs]
            assert all(torch.isfinite(value).all() for value in values)
            detail['stages'][label] = campaign.numerical_metrics(*values)
        for label, output in zip(('parent', 'candidate'), outputs):
            detail['references'][label] = {
                'gemm1': campaign.dot_reference(layer, 'w13', x, output[0], mapped, 8),
                'gemm2': campaign.dot_reference(layer, 'w2', output[1], output[2].flatten(0, 1), mapped, 1)}
        report['stage_diagnostics'].append(detail)
        save()
        assert all(check['outside_fp32_envelope'] == 0
                   for variant in detail['references'].values()
                   for stage in variant.values() for check in stage), 'FP64 operand diagnostic failed'


def certify_adaptive_tables():
    from sglang.kernels.ops.moe.marlin_route_buckets import marlin_route_buckets
    fixtures = [[-1] * 256, list(range(32)) * 8,
                [0] * 8 + [1] * 9 + [2] * 16 + [3] * 17 + [4] * 32 + [5] * 33 + [-1] * 13,
                [0] * 8192, [0] * 8191 + [-1]]
    for m in (31, 32, 64, 128, 256, 1024):
        for mode in campaign.MODES:
            _, _, ids = campaign.bench.make_inputs(m, mode)
            fixtures.append(torch.where((ids >= 64) & (ids < 96), ids - 64, -1).flatten().tolist())
    checks = 0
    for parent_tile in (8, 16, 32, 48, 64):
        for flat in fixtures:
            ids = torch.tensor(flat, dtype=torch.int32, device='cuda')
            graph, tables = graph_on_warmed_stream(lambda: marlin_route_buckets(ids, 32, parent_tile))
            for iteration in range(3):
                if iteration:
                    ids.copy_(ids.roll(1))
                graph.replay()
                torch.cuda.synchronize()
                actual = {tile: (routes.cpu().tolist(), owners.cpu().tolist(), meta.cpu().tolist())
                          for tile, routes, owners, meta in tables}
                current = ids.cpu().tolist()
                counts = [current.count(expert) for expert in range(32)]
                certify_buckets(current, counts, actual, parent_tile)
                checks += 1
    return checks


if __name__ == '__main__':
    # Only route certification changes. Numeric oracles, 1% whole-stage bound,
    # graph replay, fallback controls and the entire timing matrix stay intact.
    campaign.certify_gpu_tables = certify_adaptive_tables
    campaign.numerical_stage_checks = extended_numerical_stage_checks
    campaign.main()
