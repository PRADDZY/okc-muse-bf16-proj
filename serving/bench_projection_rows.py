"""Compare S037 full BF16 projections with contiguous token-row partitions."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

from bench_pooler_hopper import capture_on_stream, precision_record


FAMILY = "projection_rows"
PATCH_SHA = "e3c19dcffdee69c332ade96ef520555620f261cb44c7ab3583ee4709a3462860"
MODEL_SHA = "53a80e0ffdd6ca87c26d8ac358c679628606016b17f59fb7bad77bb304cd2612"
CONFIG = "target-config-6b5fa7b.raw.json"
CONFIG_SHA = "439857095414fb030946020aea144b8d3545ce95b704893b341548db2e466567"
LAYERS, RANKS = 62, 8
TOKENS = (8, 32, 128, 256, 4093, 16384)
BLOCKS, MINIMUM_MS = 30, 20


def layout(tokens):
    per_rank = math.ceil(tokens / RANKS)
    return per_rank, per_rank * RANKS - tokens


def receive_bytes(projection, rows, n, k):
    # Same BF16 collective type on both arms. For unpool, replace all-reduce
    # of width K with reduce-scatter of K and all-gather of width N.
    new_receive = (RANKS - 1) * (rows // RANKS) * n * 2
    if projection == "unpooler":
        new_receive += (RANKS - 1) * (rows // RANKS) * k * 2
        new_receive -= 2 * (RANKS - 1) * (rows // RANKS) * k * 2
    return new_receive


def following_outputs(label, config, expected, candidate, generator):
    import torch
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xNormPreservingResidualConnection, MuseSpark1xRMSNorm,
        MuseSpark1xRMSNormWithInputScale,
    )
    from sglang.kernels.ops.layernorm.muse_spark_norm_residual import FusedPostNormResidualPreNorm

    width = expected.shape[1]
    pre = MuseSpark1xRMSNorm(width, eps=config["rms_norm_eps"],
        zero_centered_gamma=True).cuda().bfloat16()
    pre.weight.copy_(torch.randn(width, device="cuda", generator=generator) * 0.03)
    pre.precompute_effective_weight()
    if label == "pooler":
        return {"pre_expert_norm": (pre(expected), pre(candidate))}

    post = MuseSpark1xRMSNormWithInputScale(width, eps=config["post_norm_eps"],
        is_post_norm=True, zero_centered_gamma=True,
        post_norm_gain_center_type="one").cuda().bfloat16()
    post.weight.copy_(torch.randn(width, device="cuda", generator=generator) * 0.03)
    post.precompute_effective_weight()
    residual = MuseSpark1xNormPreservingResidualConnection(
        width, temperature=config["residual_gate_temperature"],
    ).cuda()
    residual.gate.copy_(torch.randn_like(residual.gate))
    residual.precompute_coefficients()
    boundary = FusedPostNormResidualPreNorm(post, residual, pre, post_norm_is_input_scale=True,
        use_residual_gate=True)
    stream = torch.randn(expected.shape, device=expected.device, dtype=torch.float32, generator=generator)
    old_next, old_stream, _ = boundary(stream, expected, branch_dtype=torch.bfloat16)
    new_next, new_stream, _ = boundary(stream, candidate, branch_dtype=torch.bfloat16)
    return {"ffn_boundary_output": (old_next, new_next), "ffn_residual_stream": (old_stream, new_stream)}


def validate(label, config, x, weight, dispatch, generator):
    import torch
    import bench_moe as bench

    tokens = x.shape[0]
    rows, pad = layout(tokens)
    # This buffer is shared by all captured replays. The pad rows are excluded
    # from comparisons, and every rank still executes the same GEMM shape.
    padded = torch.zeros((tokens + pad, x.shape[1]), device=x.device, dtype=x.dtype)
    padded[:tokens].copy_(x)
    shards = padded.split(rows)

    def parent():
        return dispatch(padded[:tokens], weight, None)

    def row_partition():
        return torch.cat([dispatch(shard, weight, None) for shard in shards])[:tokens]

    parent_graph, parent_out = capture_on_stream(parent)
    row_graph, row_out = capture_on_stream(row_partition)
    rounds = []
    for _ in range(3):
        padded[:tokens].normal_(generator=generator)
        parent_graph.replay()
        row_graph.replay()
        eager_exact = torch.equal(parent_out, parent()) and torch.equal(row_out, row_partition())
        comparisons = {"projection": bench.difference(parent_out, row_out)}
        for name, outputs in following_outputs(label, config, parent_out, row_out, generator).items():
            comparisons[name] = bench.difference(*outputs)
        if not eager_exact or not all(metrics["expected_finite"] and metrics["actual_finite"]
                                      for metrics in comparisons.values()):
            raise RuntimeError("Eager/graph replay discrepancy or nonfinite result")
        rounds.append(comparisons)
    return {"rounds": rounds, "exact": all(metrics["exact"] for r in rounds for metrics in r.values())}


def timed_sequences(old, new):
    import bench_moe as bench
    from paired_timing import timed_pair

    old_graph, _ = capture_on_stream(old)
    new_graph, _ = capture_on_stream(new)
    old_pair, new_pair = ("parent", old_graph), ("shard", new_graph)
    initial = min(bench.elapsed_ms(old_graph, 3), bench.elapsed_ms(new_graph, 3)) / 3
    repeats = math.ceil(MINIMUM_MS / max(initial, 0.001))
    pairs, blocks = [], []
    for index in range(BLOCKS):
        order = (old_pair, new_pair) if index % 2 == 0 else (new_pair, old_pair)
        pair, block = timed_pair(order, repeats, MINIMUM_MS, bench.elapsed_ms)
        pairs.append(pair)
        blocks.append(block)
    saved = [p["parent"] - p["shard"] for p in pairs]
    return {"parent_sequence_us": statistics.median(p["parent"] for p in pairs),
            "shard_sequence_us": statistics.median(p["shard"] for p in pairs),
            "saved_sequence_us": statistics.median(saved), "saved_sequence_ci_us": bench.bootstrap(saved),
            "pairs": pairs, "timing_blocks": blocks}


def timing_case(label, tokens, k, n, weights, dispatch, generator):
    import torch

    rows, pad = layout(tokens)
    x = torch.randn((tokens + pad, k), generator=generator, device="cuda", dtype=torch.bfloat16)
    x[tokens:].zero_()
    full, local = x[:tokens], x[:rows]

    def sequence(operand):
        # Retain only the final output. Distinct kernels still run on all 62
        # layer weights while recycling projection scratch through the graph.
        for weight in weights:
            output = dispatch(operand, weight, None)
        return output

    parent = lambda: sequence(full)
    shard = lambda: sequence(local)
    result = timed_sequences(parent, shard)
    aa = timed_sequences(parent, parent)
    lower = result["saved_sequence_ci_us"][0]
    noise = max(abs(value) for value in aa["saved_sequence_ci_us"])
    result.update(projection=label, tokens=tokens, padded_tokens=pad, rows_per_rank=rows,
        distinct_layer_weights=len(weights), extra_ring_receive_bytes_per_layer=receive_bytes(label, tokens + pad, n, k),
        saved_us_per_layer=result["saved_sequence_us"] / len(weights),
        extra_collective_break_even_us_per_layer=max(0.0, lower - noise) / len(weights),
        parent_aa=aa)
    return result


def main():
    import torch
    import sglang
    from sglang.srt.layers.quantization import unquant
    from sglang.srt.runtime_context import get_context, get_exec

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--family", choices=(FAMILY,), default=FAMILY)
    args = parser.parse_args()

    def save():
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report = {"family": FAMILY, "seed": args.seed, "status": "RUNNING", "cases": [],
              "reference": "S037", "patch_sha256": PATCH_SHA, "official_score": None,
              "device": torch.cuda.get_device_name(), "collective_validation": "NOT_RUN",
              "scope": "one H200, synthetic BF16 weights and rows, isolated projections",
              "serving_promotion_eligible": False}
    save()
    try:
        if torch.cuda.device_count() != 1 or "H200" not in report["device"]:
            raise RuntimeError("This diagnostic requires one H200")
        root = Path(sglang.__file__).resolve().parents[2]
        model = root / "python/sglang/srt/models/muse_spark.py"
        for path, digest in ((model, MODEL_SHA), (args.stock_root.parent / "patch.diff", PATCH_SHA),
                             (args.stock_root.parent / CONFIG, CONFIG_SHA)):
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError("Source attestation failed for " + str(path))
        report["source_hashes_verified"] = True
        config = json.loads((args.stock_root.parent / CONFIG).read_bytes())["text_config"]
        if (config["num_hidden_layers"], config["hidden_size"], config["moe_hidden_size"]) != (LAYERS, 8192, 4096):
            raise ValueError("Unexpected Muse projection geometry")
        generator = torch.Generator(device="cuda").manual_seed(args.seed)
        with torch.inference_mode(), get_context().override_server_args():
            unquant.initialize_bf16_gemm_config()
            report["precision"] = precision_record(unquant, get_exec)
            if report["precision"]["requested_bf16_backend"] != "auto":
                raise RuntimeError("Expected S037 default BF16 dispatcher")
            dispatch = unquant.bf16_gemm_dispatch
            for label, n, k in (("pooler", 4096, 8192), ("unpooler", 8192, 4096)):
                weights = [torch.randn((n, k), generator=generator, device="cuda", dtype=torch.bfloat16) * 0.02
                           for _ in range(LAYERS)]
                if len({weight.data_ptr() for weight in weights}) != LAYERS:
                    raise AssertionError("Each layer must own distinct weights")
                for tokens in TOKENS:
                    # At eight tokens S037 can already use column sharding for
                    # unpool. Do not model that path as a replicated GEMM.
                    if label == "unpooler" and tokens <= 8:
                        continue
                    x = torch.randn((tokens, k), generator=generator, device="cuda", dtype=torch.bfloat16)
                    checks = validate(label, config, x, weights[0], dispatch, generator)
                    result = timing_case(label, tokens, k, n, weights, dispatch, generator)
                    result["correctness"] = checks
                    report["cases"].append(result)
                    save()
                    print(label, tokens, checks["exact"], result["saved_us_per_layer"], flush=True)
                del weights
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=repr(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
