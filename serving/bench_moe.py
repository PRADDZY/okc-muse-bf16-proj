"""Compare stock and patched Muse local Marlin stages on the pinned H200 image.

This synthetic component test does not estimate a serving leaderboard score.
The stock implementations are read from the original source saved before patching.
"""
import argparse
import ast
from contextlib import contextmanager, nullcontext
import importlib
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import time
from types import SimpleNamespace

import torch
from paired_timing import timed_pair


STANDARD = "python/sglang/srt/layers/moe/token_dispatcher/standard.py"
MUSE = "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py"


def original_function(path, name, namespace, class_name=None):
    tree = ast.parse(path.read_text())
    body = tree.body
    if class_name:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == class_name).body
    node = next(n for n in body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name)
    scope = dict(namespace)
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, str(path), "exec"), scope)
    return scope[name]


def emit(record):
    print(json.dumps(record), flush=True)


def difference(expected, actual):
    delta = (expected.float() - actual.float()).abs()
    return {"exact": torch.equal(expected, actual),
            "expected_finite": bool(torch.isfinite(expected).all()),
            "actual_finite": bool(torch.isfinite(actual).all()),
            "unequal_elements": int((expected != actual).sum()),
            "max_abs": float(delta.max()), "mean_abs": float(delta.mean())}


def bootstrap(values):
    rng = random.Random(913)
    samples = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(2000))
    return [samples[49], samples[1949]]


CAPTURE_CONTEXT = nullcontext
SYNC_TRIAL = lambda trial: trial


def same_output(left, right):
    if isinstance(left, (tuple, list)):
        return all(same_output(a, b) for a, b in zip(left, right))
    return left is right if left is None else torch.equal(left, right)


def graph_of(fn):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with CAPTURE_CONTEXT():
        with torch.cuda.graph(graph):
            output = fn()
    return graph, output


def elapsed_ms(graph, count):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(count):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


@contextmanager
def identical_routes():
    """Correctness-only control for stock's nondeterministic route scatter order.

    Never used for timing. Independently validated route topology may have multiple
    valid within-expert orders, which can change Marlin's FP32 reduction partition.
    Feeding both paths the same table isolates the changed arithmetic/dispatch.
    """
    from sglang.srt.layers.moe import fused_moe_triton as routing
    original = routing.moe_align_block_size
    saved = None
    saved_ids = None
    saved_block = None
    def align(ids, block, experts, *args, **kwargs):
        nonlocal saved, saved_ids, saved_block
        if saved is None:
            kwargs["return_inactive_prefix_count"] = True
            saved = original(ids, block, experts, *args, **kwargs)
            saved_ids, saved_block = ids.clone(), block
        else:
            assert block == saved_block and torch.equal(ids, saved_ids)
        return saved
    routing.moe_align_block_size = align
    try:
        yield
    finally:
        routing.moe_align_block_size = original


def finite_stage(left, right):
    # Timings preserve live sorting. Exact arithmetic is checked separately using
    # identical valid route tables; live output differences are always reported.
    return bool(torch.isfinite(left).all() and torch.isfinite(right).all())


def compare(stock, candidate, blocks, block_ms, mutate, validator=same_output):
    old, old_out = graph_of(stock)
    new, new_out = graph_of(candidate)
    correctness = []
    for _ in range(3):
        mutate()
        old.replay()
        new.replay()
        torch.cuda.synchronize()
        if isinstance(old_out, torch.Tensor):
            correctness.append(difference(old_out, new_out))
        if not validator(old_out, new_out):
            raise AssertionError("Captured output mismatch after input mutation")
    trial = max(min(elapsed_ms(old, 10) / 10, elapsed_ms(new, 10) / 10), 0.001)
    repeats = max(1, math.ceil(block_ms / SYNC_TRIAL(trial)))
    pairs, timing_blocks = [], []
    for i in range(blocks):
        mutate()
        order = (("stock", old), ("candidate", new)) if i % 2 == 0 else (("candidate", new), ("stock", old))
        times, timing = timed_pair(order, repeats, block_ms, elapsed_ms, SYNC_TRIAL)
        pairs.append(times)
        timing_blocks.append(timing)
    gains = [100 * (p["stock"] / p["candidate"] - 1) for p in pairs]
    return {"stock_us": statistics.median(p["stock"] for p in pairs),
            "candidate_us": statistics.median(p["candidate"] for p in pairs),
            "speedup_percent": statistics.median(gains), "paired_bootstrap_95_percent": bootstrap(gains),
            "pairs": pairs, "initial_repeats_per_block": repeats, "blocks": blocks,
            "timing_blocks": timing_blocks, "block_ms_target": block_ms,
            "local_correctness_pass": True, "correctness_comparisons": correctness,
            "correctness_gate": "exact" if validator is same_output else "finite live outputs; separate exact fixed-route checks"}


def mapping_correctness(stock, candidate):
    count = 0
    for dtype in (torch.int32, torch.int64):
        for map_dtype in (torch.int32, torch.int64):
            for shape in ((0, 8), (8, 0), (1, 1), (7, 3), (33, 8), (257, 9)):
                for strided in (False, True):
                    ids = torch.randint(-5, 256, (shape[0], shape[1] * (2 if strided else 1)), device="cuda", dtype=dtype)
                    if strided:
                        ids = ids[:, ::2]
                    mapping = torch.full((512,), -1, device="cuda", dtype=map_dtype)[::2]
                    mapping[64:96] = torch.arange(32, device="cuda", dtype=map_dtype)
                    expected, actual = stock(ids, mapping), candidate(ids, mapping)
                    assert actual.dtype == expected.dtype and torch.equal(actual, expected)
                    count += 1
    for shape in ((19,), (2, 3, 4)):
        ids = torch.randint(-2, 256, shape)
        mapping = torch.arange(256, dtype=torch.int32)
        assert torch.equal(candidate(ids, mapping), stock(ids, mapping))
        count += 1
    return count


def make_layer(size=4096):
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
    layer = torch.nn.Module()
    layer.global_num_experts = 256
    layer.num_local_experts = 32
    layer.hidden_size = size
    layer.intermediate_size_per_partition = size
    layer.params_dtype = torch.bfloat16
    layer.moe_runner_config = SimpleNamespace(is_gated=True)
    layer._expert_map = torch.full((256,), -1, dtype=torch.int32, device="cuda")
    layer._expert_map[64:96] = torch.arange(32, dtype=torch.int32, device="cuda")
    for prefix, n, k in (("w13", 2 * size, size), ("w2", size, size)):
        packed = torch.randint(0, 256, (32, n, k // 2), dtype=torch.uint8, device="cuda")
        scales = torch.full((32, n, k // 16), 0.0625, dtype=torch.float8_e4m3fn, device="cuda")
        setattr(layer, prefix + "_weight", torch.nn.Parameter(packed, requires_grad=False))
        setattr(layer, prefix + "_weight_scale", torch.nn.Parameter(scales, requires_grad=False))
        setattr(layer, prefix + "_weight_scale_2", torch.nn.Parameter(torch.ones(32, device="cuda"), requires_grad=False))
    prepare_moe_nvfp4_layer_for_marlin(layer, group_size=16)
    return layer


def make_inputs(m, mode, size=4096):
    x = torch.randn((m, size), dtype=torch.bfloat16, device="cuda")
    scores = torch.softmax(torch.randn((m, 8), dtype=torch.float32, device="cuda"), -1)
    if mode == "local":
        ids = torch.rand((m, 32), device="cuda").topk(8, dim=1).indices + 64
    elif mode == "remote":
        ids = torch.rand((m, 64), device="cuda").topk(8, dim=1).indices
    elif mode == "concentrated":
        ids = torch.rand((m, 64), device="cuda").topk(8, dim=1).indices
        ids[:, :4] = torch.arange(64, 68, device="cuda")
    else:
        ids = torch.rand((m, 256), device="cuda").topk(8, dim=1).indices
    return x, scores, ids.to(torch.int32)


def alignment_correctness():
    """Certify the actual producer's tables against independent CPU routing counts."""
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    checked = 0
    for experts in (32, 256):
        for block in (8, 16, 32, 64):
            for m in (0, 1, 7, 17, 129, 1024):
                for mode in ("mixed", "remote", "local"):
                    _, _, global_ids = make_inputs(m, mode)
                    ids = torch.where((global_ids >= 64) & (global_ids < 96), global_ids - 64, -1)
                    tokens, blocks, metadata = moe_align_block_size(ids, block, experts, return_inactive_prefix_count=True)
                    assert metadata.dtype == torch.int32 and metadata.numel() == 2 and metadata.data_ptr() % 8 == 0
                    padded, inactive = metadata.cpu().tolist()
                    flat = ids.cpu().flatten()
                    counts = torch.bincount(flat.long() + 1, minlength=experts + 1)
                    padded_counts = (counts + block - 1) // block
                    assert padded == int(padded_counts.sum()) * block
                    assert inactive == int(padded_counts[0])
                    used_blocks = blocks[:padded // block].cpu()
                    reference_blocks = torch.repeat_interleave(torch.arange(-1, experts), padded_counts)
                    assert torch.equal(used_blocks, reference_blocks)
                    used_tokens = tokens[:padded].cpu().long()
                    live = used_tokens < flat.numel()
                    assert torch.equal(used_tokens[live].sort().values, torch.arange(flat.numel()))
                    expanded = used_blocks.repeat_interleave(block)
                    assert torch.equal(flat[used_tokens[live]], expanded[live])
                    checked += 1
    return checked


def mapping_profile(stock, candidate, ids, mapping):
    return profile_calls(lambda: stock(ids, mapping), lambda: candidate(ids, mapping))


def profile_calls(stock, candidate):
    counts = {}
    for name, fn in (("stock", stock), ("candidate", candidate)):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        events = [e.name for e in prof.events() if str(e.device_type).endswith("CUDA")]
        counts[name] = {"cuda_activities": len(events), "names": events}
    return counts


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", choices=("mapping", "alignment", "prefix"), required=True)
    parser.add_argument("--seed", type=int, default=1301)
    parser.add_argument("--blocks", type=int, default=30)
    parser.add_argument("--block-ms", type=float, default=20)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    standard = importlib.import_module("sglang.srt.layers.moe.token_dispatcher.standard")
    muse = importlib.import_module("sglang.srt.layers.muse_spark.muse_spark_fp4_moe")
    stock_map = original_function(args.stock_root / STANDARD, "_map_topk_ids_to_local_experts", standard.__dict__)
    candidate_map = standard._map_topk_ids_to_local_experts
    stock_experts = original_function(args.stock_root / MUSE, "_marlin_expert_outputs", muse.__dict__, "MuseSpark1xFp4Experts")
    candidate_experts = muse.MuseSpark1xFp4Experts._marlin_expert_outputs
    report = {"status": "RUNNING", "family": args.family, "seed": args.seed, "official_score": None,
              "scope": "synthetic local EP rank, not end-to-end serving", "cases": [],
              "device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda}
    def save():
        args.output.write_text(json.dumps(report, indent=2))
    save()
    try:
        assert "H200" in report["device"]
        report["mapping_correctness_cases"] = mapping_correctness(stock_map, candidate_map)
        emit({"phase": "mapping_correctness", "cases": report["mapping_correctness_cases"]})
        if args.family in ("alignment", "prefix"):
            report["alignment_correctness_cases"] = alignment_correctness()
            emit({"phase": "alignment_correctness", "cases": report["alignment_correctness_cases"]})
            save()
        if args.family == "mapping":
            ids = torch.randint(-1, 256, (128, 8), dtype=torch.int32, device="cuda")
            mapping = torch.arange(256, dtype=torch.int32, device="cuda")
            report["mapping_profile"] = mapping_profile(stock_map, candidate_map, ids, mapping)
            emit({"phase": "mapping_profile", "result": report["mapping_profile"]})
            report["helper"] = compare(lambda: stock_map(ids, mapping), lambda: candidate_map(ids, mapping),
                                       args.blocks, args.block_ms, lambda: ids.random_(-1, 256))
            save()
        emit({"phase": "weight_preparation"})
        layer = make_layer()
        norm_weight = torch.ones(4096, device="cuda", dtype=torch.bfloat16)
        def stage(x, scores, ids, candidate):
            standard._map_topk_ids_to_local_experts = candidate_map if candidate else stock_map
            normal = torch.nn.functional.rms_norm(x, (4096,), norm_weight, 1e-5)
            outputs, local_ids = (candidate_experts if candidate else stock_experts)(layer, normal, scores, ids)
            return muse.fused_post_expert_norm_weighted_sum(
                outputs, scores, norm_weight=norm_weight, eps=1e-8, weight_first=True, slot_expert_ids=local_ids)
        emit({"phase": "local_moe_correctness"})
        report["numerical_checks"] = []
        for m in (1, 7, 32, 129):
            for mode in ("mixed", "local", "remote", "concentrated"):
                x, scores, ids = make_inputs(m, mode)
                expected = stage(x, scores, ids, False)
                actual = stage(x, scores, ids, True)
                repeat = stage(x, scores, ids, False)
                report["numerical_checks"].append({"tokens": m, "routing": mode,
                    "stock_candidate": difference(expected, actual), "stock_stock": difference(expected, repeat)})
                save()
                with identical_routes():
                    fixed_stock = stage(x, scores, ids, False)
                    fixed_candidate = stage(x, scores, ids, True)
                fixed_equal = torch.equal(fixed_stock, fixed_candidate)
                report["numerical_checks"][-1]["identical_route_tables_exact"] = fixed_equal
                if not (finite_stage(expected, actual) and fixed_equal):
                    repeated = stage(x, scores, ids, False)
                    repeated_again = stage(x, scores, ids, False)
                    report["correctness_failure"] = {
                        "tokens": m, "routing": mode,
                        "stock_candidate": difference(expected, actual),
                        "stock_stock": difference(expected, repeated),
                        "stock_stock_again": difference(repeated, repeated_again),
                        "mapping_equal": torch.equal(stock_map(ids, layer._expert_map), candidate_map(ids, layer._expert_map)),
                        "duplicate_routes": bool((ids.sort(dim=-1).values.diff(dim=-1) == 0).any())}
                    save()
                    emit(report["correctness_failure"])
                    raise AssertionError((m, mode))
        report["local_moe_correctness_cases"] = 16
        report["fixed_route_exact_cases"] = 16
        report["stage_profile"] = profile_calls(lambda: stage(x, scores, ids, False),
                                                 lambda: stage(x, scores, ids, True))
        save()
        for m in (1, 4, 8, 16, 17, 32, 64, 128, 256, 511, 1024, 4096, 16384):
            x, scores, ids = make_inputs(m, "mixed")
            def mutate():
                x.normal_()
                ids.copy_(torch.rand((m, 256), device="cuda").topk(8, dim=-1).indices)
            case = compare(lambda: stage(x, scores, ids, False), lambda: stage(x, scores, ids, True),
                           args.blocks, args.block_ms, mutate, validator=finite_stage)
            case.update(tokens=m, routing="mixed", measurement="CUDA graph local MoE stage")
            report["cases"].append(case)
            emit({"phase": "timed_case", **{k: v for k, v in case.items() if k != "pairs"}})
            save()
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=type(exc).__name__ + ": " + str(exc)[-4000:])
        raise
    finally:
        standard._map_topk_ids_to_local_experts = candidate_map
        save()
    emit({"phase": "finished", "status": report["status"]})


if __name__ == "__main__":
    main()
