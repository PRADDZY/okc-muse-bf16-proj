"""Cold-weight diagnostic of the exact S037 grouped Hopper experts on one H200."""
import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import shutil
import statistics

import torch

import bench_grouped_moe as grouped
import bench_moe
from bench_ep8_critical_path import build_rank_fixtures, rank_context
from bench_workspace import graph_on_warmed_stream
from ep8_critical_path import make_routes, rank_route_counts


LAYERS = 2
TRIALS = 12
FLUSH_BYTES = 128 * 1024**2
CASES = [(8, "router"), (32, "router"), (128, "router"), (256, "router"),
         (256, "skew"), (4096, "router"), (16384, "router"), (16384, "skew")]


def cold_replay_us(graph, flush):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    flush.add_(1)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return 1000 * start.elapsed_time(end)


def kernel_times(graph, flush):
    flush.add_(1)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as profile:
        graph.replay()
        torch.cuda.synchronize()
    durations = defaultdict(float)
    for event in profile.events():
        if str(event.device_type).endswith("CUDA"):
            durations[event.name] += event.time_range.elapsed_us()
    return dict(sorted(durations.items(), key=lambda pair: -pair[1]))


def build_layers(stock_root, seed, report, save):
    layers = []
    for layer_index in range(LAYERS):
        receipts = {"rank_fixtures": []}
        fixtures = build_rank_fixtures(stock_root, seed + 10000 * layer_index, receipts, lambda: None)
        first = fixtures[0]["moe"]
        for fixture in fixtures[1:]:
            moe = fixture["moe"]
            moe.pre_expert_proj.weight.copy_(first.pre_expert_proj.weight)
            moe.gate.weight.copy_(first.gate.weight)
        layers.append(fixtures)
        report["layers"].append(receipts["rank_fixtures"])
        save()
    assert len({row["packed_w13_prefix_sha256"] for layer in report["layers"] for row in layer}) == LAYERS * 8
    return layers


def run_case(tokens, mode, layers, seed, flush, report, save):
    x = torch.empty((tokens, 8192 if mode == "router" else 4096),
                    dtype=torch.bfloat16, device="cuda")
    scores = torch.empty((tokens, 8), dtype=torch.float32, device="cuda")
    ids = torch.empty_like(scores, dtype=torch.int32)
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def mutate(trial):
        x.normal_(generator=generator)
        if mode == "router":
            return None
        routes = make_routes({"tokens": tokens, "mode": mode}, seed, trial)
        ids.copy_(torch.as_tensor(routes, device="cuda"))
        scores.copy_(torch.softmax(torch.randn(scores.shape, device="cuda", generator=generator), dim=-1))
        return rank_route_counts(routes)

    def rank_forward(rank):
        with rank_context(rank):
            if mode == "router":
                return tuple(layer[rank]["router"](x, True) for layer in layers)
            return tuple(layer[rank]["local"](x, scores, ids, True) for layer in layers)

    row = {"tokens": tokens, "mode": mode, "source": "exact S037",
           "samples": [], "replay_checks": []}
    report["cases"].append(row)
    mutate(0)
    pairs = [graph_on_warmed_stream(lambda rank=rank: rank_forward(rank)) for rank in range(8)]
    for trial in range(TRIALS):
        counts = mutate(trial + 1)
        timings = [None] * 8
        for offset in range(8):
            rank = (offset + trial) % 8
            graph, outputs = pairs[rank]
            timings[rank] = cold_replay_us(graph, flush) / LAYERS
            if trial in (0, TRIALS - 1):
                eager = rank_forward(rank)
                checks = [grouped.numerical_metrics(expected, actual)
                          for expected, actual in zip(eager, outputs)]
                row["replay_checks"].append({"trial": trial, "rank": rank, "layers": checks})
                assert all(grouped.qualified_outputs(a, b) for a, b in zip(eager, outputs)), (tokens, rank)
        critical = max(range(8), key=timings.__getitem__)
        row["samples"].append({"per_rank_us_per_layer": timings, "maximum_us_per_layer": timings[critical],
                               "critical_rank": critical, "routes_per_rank": counts})
    row["median_us_per_layer"] = statistics.median(s["maximum_us_per_layer"] for s in row["samples"])
    rank = max(range(8), key=lambda r: statistics.median(s["per_rank_us_per_layer"][r] for s in row["samples"]))
    row["profiled_rank"] = rank
    save()
    try:
        row["gpu_kernel_us_for_two_layers"] = kernel_times(pairs[rank][0], flush)
    except Exception as exc:
        row["trace_error"] = f"{type(exc).__name__}: {exc}"
    if tokens in (32, 256, 16384):
        from sglang.kernels.ops.moe import nvfp4_w4a16_sm90 as ops
        from profile_grouped_wait import sample_waits

        original = ops.nvfp4_w4a16_sm90_moe
        calls = []

        def record_call(hidden, local_ids, experts, *args, **kwargs):
            calls.append((hidden, local_ids, experts))
            return original(hidden, local_ids, experts, *args, **kwargs)

        ops.nvfp4_w4a16_sm90_moe = record_call
        try:
            rank_forward(rank)
            assert len(calls) == LAYERS, "Expected the scheduled Hopper grouped path in each layer"
        finally:
            ops.nvfp4_w4a16_sm90_moe = original
        row["producer_waits_by_layer"] = [sample_waits(*args) for args in calls]
    bench_moe.emit({"tokens": tokens, "mode": mode, "median_critical_rank_us_per_layer": row["median_us_per_layer"]})
    save()
    del pairs
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    device = torch.cuda.get_device_name()
    report = {"status": "RUNNING", "seed": args.seed, "device": device, "family": args.family,
              "cases": [], "layers": [], "official_score": None, "serving_promotion_eligible": False,
              "flush_bytes": FLUSH_BYTES, "ncu_available": bool(shutil.which("ncu")),
              "scope": "synthetic MoE weights, sequential logical EP8 ranks, two distinct layers, no collectives"}

    def save():
        args.output.write_text(json.dumps(report, indent=2))

    from sglang.srt.runtime_context import get_context
    context = get_context().override_server_args()
    context.install()
    try:
        assert "H200" in device, device
        layers = build_layers(args.stock_root, args.seed, report, save)
        flush = torch.zeros(FLUSH_BYTES // 4, device="cuda", dtype=torch.int32)
        for i, (tokens, mode) in enumerate(CASES):
            run_case(tokens, mode, layers, args.seed + i, flush, report, save)
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        context.restore()
        save()


if __name__ == "__main__":
    main()
