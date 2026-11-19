"""Check the Hopper prefill path with eight logical EP ranks on one H200."""
import argparse
import gc
import json
from pathlib import Path
import statistics
from types import SimpleNamespace
from unittest.mock import patch

import torch

from bench_ep8_critical_path import build_rank_fixtures, rank_context
from bench_moe import bootstrap, difference, elapsed_ms, original_function
from bench_workspace import graph_on_warmed_stream
from paired_timing import timed_pair


RANKS = 8
TIMING_PAIRS = 30
MINIMUM_BLOCK_MS = 20


def reference_prepare(fixture, hidden, pool_override=None):
    """Intercept the real S041 float router and normalized input at its expert call."""
    forward = fixture["s041_forward"]
    overrides = {} if pool_override is None else {"bf16_gemm_dispatch": pool_override}
    with patch.dict(forward.__globals__, overrides), patch.object(fixture["layer"], "_forward_marlin") as expert_call:
        expert_call.return_value = hidden
        forward(fixture["moe"], hidden)
    inputs, scores, ids, *_ = expert_call.call_args.args
    norm = expert_call.call_args.kwargs.get("pre_expert_norm")
    pooled = inputs if norm is None else norm(inputs)
    return pooled, scores.float(), ids.int()


def candidate_prepare(fixture, local, full):
    return fixture["moe"]._prepare_prefill_sp_routes(local, router_input=full)


def grouped_output(fixture, pooled, scores, ids):
    experts = fixture["layer"]
    return experts._forward_marlin(pooled, scores, ids, experts.post_expert_norm, pre_expert_norm=None)


def agree(left, right):
    record = difference(left, right)
    if not record["expected_finite"] or not record["actual_finite"]:
        raise AssertionError("Non-finite result")
    return record


def simulate(prepared, fixtures, gpu_module):
    pooled, scores, ids = prepared
    total = torch.zeros_like(pooled, dtype=torch.float32)
    for rank, fixture in enumerate(fixtures):
        with rank_context(rank):
            total.add_(gpu_module(fixture, pooled, scores, ids).float())
    return total.bfloat16()


class LogicalGroup:
    """Exercise the implemented collective calls using known global tensors."""
    world_size = RANKS
    ca_comm = None

    def __init__(self, rank, inputs, reduced):
        self.rank_in_group = rank
        self.inputs = iter(inputs)
        self.reduced = reduced
        self.gather_calls = []
        self.reduce_calls = []

    def all_gather_into_tensor(self, output, local):
        full = next(self.inputs)
        expected = full.chunk(RANKS)[self.rank_in_group]
        self.gather_calls.append(agree(expected, local))
        output.copy_(full)

    def reduce_scatter_tensor(self, output, local_experts):
        assert local_experts.shape == self.reduced.shape
        assert torch.isfinite(local_experts).all()
        output.copy_(self.reduced.chunk(RANKS)[self.rank_in_group])
        self.reduce_calls.append(tuple(local_experts.shape))


def exercise_hopper_expert_forward(fixture, shard, inputs, reduced, rank):
    from sglang.srt.layers import layernorm_sp
    from sglang.srt.models import muse_spark

    group = LogicalGroup(rank, inputs, reduced)
    parallel = SimpleNamespace(tp_group=group)
    with rank_context(rank), patch.object(layernorm_sp, "get_parallel", return_value=parallel), \
            patch.object(muse_spark, "get_parallel", return_value=parallel), \
            patch.object(layernorm_sp, "sp_num_tokens", return_value=reduced.shape[0]):
        actual = fixture["moe"]._forward_hopper_sp_experts(shard)
    assert len(group.gather_calls) == 2 and len(group.reduce_calls) == 1
    return {f"gather_{index}": value for index, value in enumerate(group.gather_calls)} | {
        "reduce_scatter_output": agree(reduced.chunk(RANKS)[rank], actual),
    }


def replay_cases(hidden, fixtures, post_weight, dispatch):
    rows = hidden.shape[0] // RANKS
    first = fixtures[0]
    local = list(hidden.split(rows))
    with rank_context(0):
        parent = reference_prepare(first, hidden)
    candidate = []
    for rank, (fixture, shard) in enumerate(zip(fixtures, local)):
        with rank_context(rank):
            candidate.append(candidate_prepare(fixture, shard, hidden))
    pooled = torch.cat([part[0] for part in candidate])
    comparisons = {"pooler_and_norm": agree(parent[0], pooled)}
    for rank, (_, scores, ids) in enumerate(candidate):
        comparisons[f"rank{rank}_route_scores"] = agree(parent[1], scores)
        comparisons[f"rank{rank}_route_ids"] = agree(parent[2], ids)
    parent_ep = simulate(parent, fixtures, grouped_output)
    candidate_ep = simulate((pooled, candidate[0][1], candidate[0][2]), fixtures, grouped_output)
    comparisons["ep_output"] = agree(parent_ep, candidate_ep)
    for rank in (0, RANKS - 1):
        actual = exercise_hopper_expert_forward(fixtures[rank], local[rank], [hidden, pooled], candidate_ep, rank)
        comparisons.update({f"rank{rank}_{label}": record for label, record in actual.items()})
    old = dispatch(parent_ep, post_weight, None)
    new = torch.cat([dispatch(part, post_weight, None) for part in candidate_ep.split(rows)])
    comparisons["unpooler"] = agree(old, new)
    return comparisons, parent_ep


def timing_case(hidden, reduced, fixture, post_weight, dispatch):
    local = hidden[:hidden.shape[0] // RANKS]
    reduced_local = reduced[:local.shape[0]]
    pool_weight = fixture["moe"].pre_expert_proj.weight
    pooled_global = dispatch(hidden, pool_weight, None)

    def baseline():
        return reference_prepare(fixture, hidden), dispatch(reduced, post_weight, None)

    def s044():
        # D042/S044: both projections are local, while routing and pre-expert
        # norm still run on full rows. Stand in only for the pooler collective.
        def sharded_pool(_full, weight, bias):
            assert weight is pool_weight
            dispatch(local, weight, bias)
            return pooled_global

        return reference_prepare(fixture, hidden, sharded_pool), dispatch(reduced_local, post_weight, None)

    def candidate():
        return candidate_prepare(fixture, local, hidden), dispatch(reduced_local, post_weight, None)

    with rank_context(0):
        left, left_out = graph_on_warmed_stream(baseline)
        middle, _ = graph_on_warmed_stream(s044)
        right, right_out = graph_on_warmed_stream(candidate)
    left.replay()
    right.replay()
    graph_outputs = {
        "pooler_and_norm": agree(left_out[0][0][:local.shape[0]], right_out[0][0]),
        "route_scores": agree(left_out[0][1], right_out[0][1]),
        "route_ids": agree(left_out[0][2], right_out[0][2]),
        "unpooler": agree(left_out[1][:local.shape[0]], right_out[1]),
    }
    if not all(check["exact"] for check in graph_outputs.values()):
        raise AssertionError("Captured outputs differed across the original and row-local prep")
    records, blocks = [], []
    repeats = 12
    for pair in range(TIMING_PAIRS):
        arms = (("stock", left), ("s044_compute", middle), ("candidate", right))
        if pair % 2:
            arms = arms[::-1]
        sample, block = timed_pair(arms, repeats, MINIMUM_BLOCK_MS, elapsed_ms)
        repeats = block["repeats"]
        records.append(sample)
        blocks.append(block)
    saved = [pair["stock"] - pair["candidate"] for pair in records]
    saved_vs_s044 = [pair["s044_compute"] - pair["candidate"] for pair in records]
    improvements = [100 * (pair["stock"] / pair["candidate"] - 1) for pair in records]
    return {
        "pairs": records, "blocks": TIMING_PAIRS, "timing_blocks": blocks, "graph_outputs": graph_outputs,
        **{arm + "_us": statistics.median(p[arm] for p in records) for arm in records[0]},
        "speedup_percent": statistics.median(improvements),
        "paired_bootstrap_95_percent": bootstrap(improvements),
        "saved_us": statistics.median(saved), "saved_ci_us": bootstrap(saved),
        "saved_vs_s044_us": statistics.median(saved_vs_s044),
        "saved_vs_s044_ci_us": bootstrap(saved_vs_s044),
    }


@torch.inference_mode()
def main():
    from sglang.srt.layers.quantization import unquant
    from sglang.srt.models import muse_spark
    from sglang.srt.runtime_context import get_context

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--family", required=True)
    args = parser.parse_args()
    report = {"status": "RUNNING", "family": args.family, "seed": args.seed,
              "device": torch.cuda.get_device_name(), "rank_fixtures": [], "cases": [],
              "serving_promotion_eligible": False, "official_score": None,
              "scope": "S041 model prep and S045 row-local prep. Synthetic collectives; no TP8 serving."}

    def save():
        args.output.write_text(json.dumps(report, indent=2))

    save()
    try:
        assert torch.cuda.device_count() == 1 and "H200" in report["device"]
        torch.manual_seed(args.seed)
        generator = torch.Generator(device="cuda").manual_seed(args.seed)
        with get_context().override_server_args():
            unquant.initialize_bf16_gemm_config()
            dispatch = unquant.bf16_gemm_dispatch
            fixtures = build_rank_fixtures(args.stock_root, args.seed, report, save)
            model_path = args.stock_root / "python/sglang/srt/models/muse_spark.py"
            reference = original_function(model_path, "_forward_experts", vars(muse_spark), "MuseSpark1xMoE")
            for fixture in fixtures:
                fixture["s041_forward"] = reference
            first = fixtures[0]["moe"]
            for fixture in fixtures[1:]:
                fixture["moe"].gate.weight.copy_(first.gate.weight)
                fixture["moe"].pre_expert_proj.weight.copy_(first.pre_expert_proj.weight)
            post_weight = torch.randn((8192, 4096), generator=generator,
                                      device="cuda", dtype=torch.bfloat16) * 0.02
            for tokens in (4096, 16384):
                hidden = torch.randn((tokens, 8192), generator=generator,
                                     device="cuda", dtype=torch.bfloat16)
                row = {"tokens": tokens, "shape": [tokens, 8192], "replays": []}
                report["cases"].append(row)
                for _ in range(2):
                    hidden.normal_(generator=generator)
                    comparisons, reduced = replay_cases(hidden, fixtures, post_weight, dispatch)
                    row["replays"].append(comparisons)
                    save()
                    if not all(record["exact"] for record in comparisons.values()):
                        raise AssertionError(f"Prefill equivalence gate failed at {tokens} rows")
                row.update(timing_case(hidden, reduced, fixtures[0], post_weight, dispatch))
                row["name"] = "row_local_projection_and_norm"
                row["correctness_gate"] = "sampled exact BF16/FP32 route-prep and local expert outputs with synthetic collectives"
                row["promotion_eligible"] = row["saved_vs_s044_ci_us"][0] > 0
                save()
                print(tokens, row["saved_us"], row["saved_vs_s044_us"], flush=True)
                del hidden, reduced
                gc.collect()
                torch.cuda.empty_cache()
        report["status"] = "PASS"
        report["serving_promotion_eligible"] = all(row["promotion_eligible"] for row in report["cases"])
    except Exception as exc:
        report.update(status="FAIL", error=repr(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
