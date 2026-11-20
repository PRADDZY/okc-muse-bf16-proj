"""Measure eight-row Hopper verification on synthetic Muse FP8 cache pages."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import statistics

import torch
import sgl_kernel.flash_attn as native
from sglang.kernels.ops.attention.flash_attention_v3 import _load_fa3_kernels
from sglang.srt.layers.attention import flashattention_backend

from bench_fa3_scheduler import Geometry, Sequence, GRAPH_CONTEXT_CAPACITY, WINDOW, load_config


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = fn()
    torch.cuda.current_stream().wait_stream(stream)
    return graph, outputs


def elapsed(graph, repeats):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / repeats


def cell(batch, context, kind, splits, compact, scale, pairs, layers=4, pack=None):
    geom = Geometry(batch, 8, context, max_context=GRAPH_CONTEXT_CAPACITY)
    seq = Sequence(torch, native, native.flash_attn_with_kvcache, geom, [kind] * layers, scale)
    window = seq.windows[0]
    table = seq.tables[window]
    positions = torch.arange(WINDOW + geom.query, device="cuda", dtype=torch.int32)

    def run(split_count, trim, group_heads):
        lengths, pages = seq.lengths, table
        if trim:
            start = (lengths - positions.numel()).clamp_min(0)
            indices = start[:, None] + positions
            pages = table.gather(1, indices.long())
            lengths = lengths - start
        args = replace(geom, splits=split_count).preparation(
            window, torch.float8_e4m3fn, lengths, seq.cu_q)
        args["max_seqlen_k"] = pages.shape[1]
        args["pack_gqa"] = group_heads
        metadata = native.get_scheduler_metadata(**args)
        return tuple(native.flash_attn_with_kvcache(
            q=q, k_cache=k, v_cache=v, cache_seqlens=lengths, page_table=pages,
            cu_seqlens_q=seq.cu_q, cu_seqlens_k_new=seq.cu_k_new, max_seqlen_q=geom.query,
            softmax_scale=scale, causal=True, window_size=window, num_splits=split_count,
            scheduler_metadata=metadata, pack_gqa=group_heads)
            for q, (k, v) in zip(seq.queries, seq.caches))

    baseline, reference = capture(lambda: run(0, False, None))
    alternative, candidate = capture(lambda: run(splits, compact, pack))
    max_abs, relative, exact = 0., 0., True
    for _ in range(3):
        seq.mutate()
        baseline.replay()
        alternative.replay()
        torch.cuda.synchronize()
        for old, new in zip(reference, candidate):
            old, new = old.float(), new.float()
            if not (old.isfinite().all() and new.isfinite().all()):
                raise ValueError("Nonfinite verification output")
            diff = new - old
            exact &= torch.equal(old, new)
            max_abs = max(max_abs, diff.abs().max().item())
            relative = max(relative, (diff.norm() / old.norm().clamp_min(1e-12)).item())
    # Return to live, unequal contexts after the padded correctness case.
    seq.mutate()
    repeats = max(3, min(800, int(12000 / max(1., min(elapsed(baseline, 5), elapsed(alternative, 5))))))
    parent_times, candidate_times, noise = [], [], []
    for i in range(pairs):
        if i % 2:
            b, a = elapsed(alternative, repeats), elapsed(baseline, repeats)
        else:
            a, b = elapsed(baseline, repeats), elapsed(alternative, repeats)
        parent_times.append(a)
        candidate_times.append(b)
        noise.append(elapsed(baseline, repeats) / a)
    ratio = [a / b for a, b in zip(parent_times, candidate_times)]
    return dict(batch=batch, context=context, kind=kind, layers=layers, splits=splits, pack=pack,
                compact=compact, pairs=pairs, repeats=repeats, max_abs=max_abs,
                max_relative_l2=relative, byte_equal=exact, speedup=statistics.median(ratio),
                baseline_us=statistics.median(parent_times), candidate_us=statistics.median(candidate_times),
                paired_speedups=ratio, aa_speedups=noise)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-depth", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    assert "H200" in torch.cuda.get_device_name()
    assert _load_fa3_kernels()["flash_attn_with_kvcache"] is native.flash_attn_with_kvcache
    manifest = json.loads(Path("/tmp/okc/manifest.json").read_bytes())
    source = next(f for f in manifest["files"] if f["path"].endswith("/flashattention_backend.py"))
    backend_hash = hashlib.sha256(Path(flashattention_backend.__file__).read_bytes()).hexdigest()
    assert backend_hash == source["candidate_sha256"]
    config, _ = load_config()
    scale = 64 ** -0.5 * config["qk_scale_factor"]
    report = dict(gpu=torch.cuda.get_device_name(), seed=args.seed, source=backend_hash,
                  parent=manifest["patch_sha256"], cells=[], status="running")
    shapes = ((1, 8192), (16, 8192), (32, 8192), (4, 8192), (1, 32768), (16, 32768), (32, 32768))
    cases = [(k, s, c, 4, None) for k, s, c in (("full_attention", 1, False), ("full_attention", 4, False),
                                     ("full_attention", 8, False), ("sliding_attention", 1, False),
                                     ("sliding_attention", 0, True))]
    if args.model_depth:
        cases = [("sliding_attention", 0, True, 46, None),
                 ("full_attention", 0, False, 16, False), ("sliding_attention", 0, False, 46, False)]
    for batch, context in shapes:
        for kind, split, compact, layers, pack in cases:
            result = cell(batch, context, kind, split, compact, scale, pairs=7, layers=layers, pack=pack)
            report["cells"].append(result)
            args.output.write_text(json.dumps(report, indent=2))
            print(batch, context, kind, split, compact, round(result["speedup"], 3),
                  round(result["max_relative_l2"], 6), flush=True)
    report["status"] = "complete"
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
