"""S007 versus S023: complete local BF16 experts on a simulated EP8 H200 rank.

Synthetic weights represent the geometry of the two unquantized target layers.
This is not an eight-rank service test and cannot estimate a serving score.
Run twice in fresh processes (seeds 1301, 1302) through run_experiment.py.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys

import torch
import bench_moe as bench
from bench_workspace import graph_on_warmed_stream, local_ep8_topology, LOCAL_EP8_TOPOLOGY

FINALIZE = "python/sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py"
BF16 = "python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py"
TOKENS = (1, 4, 8, 16, 31, 32, 33, 64)
MODES = ("mixed", "skew", "local", "inactive")
LAYERS = (0, 61)
RTOL, ATOL = 0.02, 0.02
POLICY = {
    "source": "297e54fd:test/registered/kernels/ops/moe/test_muse_spark_routing.py",
    "test": "test_post_expert_finalize_triton", "rtol": RTOL, "atol": ATOL,
    "reference": "FP32 independent norm and weighted sum; FP64 is diagnostic",
    "unchanged_controls": "bitwise >=32, explicit IDs, round_product, batch invariance",
    "official_agreement": "not established by this component tolerance"}


def route_rows(tokens, mode, seed):
    """Distinct global IDs per token; inactive means valid remote experts."""
    if tokens < 0 or mode not in MODES:
        raise ValueError("Invalid routing case")
    rng = random.Random(seed)
    remote = list(range(64)) + list(range(96, 256))
    return [rng.sample(range(256), 8) if mode == "mixed" else
            list(range(64, 72)) if mode == "skew" else
            rng.sample(range(64, 96), 8) if mode == "local" else
            rng.sample(remote, 8) for _ in range(tokens)]


def reference_finalize(x, scores, weight=None, eps=1e-8, weight_first=True,
                       apply_norm=True, slot_expert_ids=None, round_product=False,
                       dtype=torch.float32):
    """Independent formulation of the pinned test's reference, with FP64 option."""
    f, s = x.to(dtype), scores.to(dtype)
    if slot_expert_ids is not None:
        live = slot_expert_ids >= 0
        f = torch.where(live.unsqueeze(-1), f, torch.zeros_like(f))
        s = torch.where(live, s, torch.zeros_like(s))
    if apply_norm:
        if weight is not None and weight_first:
            f = f * weight.to(dtype)
        f = f * torch.rsqrt((f * f).mean(-1, keepdim=True) + eps)
        if weight is not None and not weight_first:
            f = f * weight.to(dtype)
    product = f * s.unsqueeze(-1)
    if round_product:
        product = product.to(x.dtype).to(dtype)
    return product.sum(dim=1)


def error_metrics(actual, reference):
    delta = (actual.double() - reference.double()).abs()
    ref_norm = torch.linalg.vector_norm(reference.double())
    # ULP distance to the correctly rounded FP64 result, including signed zero.
    rounded = reference.to(torch.bfloat16)
    def ordered(value):
        bits = value.contiguous().view(torch.int16).to(torch.int32)
        return torch.where(bits < 0, -32768 - bits, bits)
    ulps = (ordered(actual) - ordered(rounded)).abs()
    return {"max_abs": float(delta.max()), "mean_abs": float(delta.mean()),
            "relative_l2": float(torch.linalg.vector_norm(delta) / ref_norm.clamp_min(1e-300)),
            "max_bf16_ulps_from_rounded_reference": int(ulps.max()),
            "unequal_to_rounded_reference": int((actual != rounded).sum())}


def structural_output(output, x):
    assert output.shape == (x.shape[0], x.shape[-1])
    assert output.dtype == x.dtype and output.device == x.device
    assert bool(torch.isfinite(output).all())


def numerical_check(parent, candidate, x, scores, **kwargs):
    expected = reference_finalize(x, scores, **kwargs)
    oracle = reference_finalize(x, scores, dtype=torch.float64, **kwargs)
    for actual in (parent, candidate):
        structural_output(actual, x)
        torch.testing.assert_close(actual.float(), expected, rtol=RTOL, atol=ATOL)
    return {"parent_candidate": bench.difference(parent, candidate),
            "parent_fp64": error_metrics(parent, oracle),
            "candidate_fp64": error_metrics(candidate, oracle)}


def load_parent(path):
    spec = importlib.util.spec_from_file_location("okc_parent_bf16_finalize", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.fused_post_expert_norm_weighted_sum


def make_fixture(stock_root, layer_index):
    from sglang.srt.layers.muse_spark import muse_spark_bf16_moe as mod
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale
    parent_finalize = load_parent(stock_root / FINALIZE)
    candidate_finalize = mod.fused_post_expert_norm_weighted_sum
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"):
            layer = mod.MuseSpark1xBf16Experts(num_experts=256, num_local_experts=32,
                local_expert_offset=64, expert_hidden_size=4096, intermediate_size=4096, top_k=8)
            norm = MuseSpark1xRMSNormWithInputScale(4096, eps=1e-8)
    finally:
        torch.set_default_dtype(old_dtype)
    layer.gate_up_proj.normal_(std=4096 ** -0.5)
    layer.down_proj.normal_(std=4096 ** -0.5)
    norm.weight.normal_(mean=1.0, std=0.1)
    norm.precompute_effective_weight()
    layer.prepare_trtllm_weights(norm)
    assert layer.use_triton and not layer.use_trtllm, "Must exercise Hopper Triton BF16 path"
    assert layer._triton_runner_config.no_combine
    assert layer.gate_up_proj.shape == (32, 8192, 4096)
    assert layer.down_proj.shape == (32, 4096, 4096)
    assert layer.gate_up_proj.dtype == layer.down_proj.dtype == torch.bfloat16
    layer._finalize_norm_params(norm)  # same production cache, populated before capture
    namespace = dict(mod.__dict__, fused_post_expert_norm_weighted_sum=parent_finalize)
    parent = bench.original_function(stock_root / BF16, "_forward_triton", namespace,
                                     "MuseSpark1xBf16Experts")
    # Identity finalize exposes the *unchanged* production GEMM output for the oracle.
    raw_namespace = dict(mod.__dict__, fused_post_expert_norm_weighted_sum=lambda x, *a, **kw: x)
    raw = bench.original_function(stock_root / BF16, "_forward_triton", raw_namespace,
                                  "MuseSpark1xBf16Experts")
    return (layer, norm, lambda x, s, ids: parent(layer, x, s, ids, norm),
            lambda x, s, ids: layer(x, s, ids, norm),
            lambda x, s, ids: raw(layer, x, s, ids, norm), parent_finalize, candidate_finalize)


def make_inputs(tokens, mode, seed):
    x = torch.randn(tokens, 4096, device="cuda", dtype=torch.bfloat16)
    scores = torch.softmax(torch.randn(tokens, 8, device="cuda"), dim=-1)
    ids = torch.tensor(route_rows(tokens, mode, seed), device="cuda", dtype=torch.int32)
    return x, scores, ids


def full_block_check(fixture, x, scores, ids, mode):
    layer, norm, parent, candidate, raw, parent_finalize, candidate_finalize = fixture
    snapshots = [value.clone() for value in (x, scores, ids)]
    expert = raw(x, scores, ids)
    assert expert.shape == (x.shape[0], 8, 4096) and expert.dtype == torch.bfloat16
    assert torch.equal(expert, raw(x, scores, ids)), "Unchanged GEMM stage is not repeatable"
    remote = (ids < 64) | (ids >= 96)
    assert not bool(torch.count_nonzero(expert[remote])), "Inactive expert outputs must be zero"
    weight, eps, first = layer._finalize_norm_params(norm)
    kwargs = dict(weight=weight, eps=eps, weight_first=first)
    expected, actual = parent(x, scores, ids), candidate(x, scores, ids)
    metrics = numerical_check(expected, actual, expert, scores, **kwargs)
    stage_parent = parent_finalize(expert, scores, norm_weight=weight, eps=eps, weight_first=first)
    stage_candidate = candidate_finalize(expert, scores, norm_weight=weight, eps=eps, weight_first=first)
    assert torch.equal(expected, stage_parent) and torch.equal(actual, stage_candidate)
    if x.shape[0] >= 32:
        assert torch.equal(expected, actual), "Unchanged >=32 path differs"
    if mode == "inactive":
        assert not bool(torch.count_nonzero(actual))
    for value, saved in zip((x, scores, ids), snapshots):
        assert torch.equal(value, saved), "Input was mutated"
    metrics.update(expert_output_exact=True, inputs_unchanged=True,
                   local_route_count=int((~remote).sum()), remote_route_count=int(remote.sum()))
    return metrics


def finalize_contracts(parent, candidate):
    """Check paths whose branch is unchanged, plus every-prefix batch invariance."""
    results = []
    x = torch.randn(64, 8, 4096, dtype=torch.bfloat16, device="cuda")
    scores = torch.softmax(torch.randn(64, 8, device="cuda"), dim=-1)
    weight = torch.randn(4096, device="cuda", dtype=torch.bfloat16) * 0.1 + 1
    for apply_norm, first, weighted in ((True, True, True), (True, False, True),
                                       (True, True, False), (False, True, False)):
        w = weight if weighted else None
        full = candidate(x, scores, w, weight_first=first, apply_norm=apply_norm)
        for m in TOKENS:
            a = parent(x[:m], scores[:m], w, weight_first=first, apply_norm=apply_norm)
            b = candidate(x[:m], scores[:m], w, weight_first=first, apply_norm=apply_norm)
            assert torch.equal(b, full[:m]), "Candidate is batch dependent"
            if m >= 32:
                assert torch.equal(a, b)
            numerical_check(a, b, x[:m], scores[:m], weight=w,
                            weight_first=first, apply_norm=apply_norm)
            results.append({"tokens": m, "apply_norm": apply_norm, "weight_first": first,
                            "weighted": weighted, "batch_invariant_exact": True})
    for m in (1, 31, 32):
        ids = torch.zeros(m, 8, device="cuda", dtype=torch.int32)
        ids[:, -2:] = -1
        poisoned = x[:m].clone()
        poisoned[:, -2:] = float("nan")
        poisoned_scores = scores[:m].clone()
        poisoned_scores[:, -2:] = float("inf")
        for rounding in (False, True):
            kwargs = dict(slot_expert_ids=ids, round_product=rounding)
            a = parent(poisoned, poisoned_scores, weight, **kwargs)
            b = candidate(poisoned, poisoned_scores, weight, **kwargs)
            assert torch.equal(a, b) and bool(torch.isfinite(b).all())
        # round_product alone already forced the Triton branch in S007.
        a = parent(x[:m], scores[:m], weight, round_product=True)
        b = candidate(x[:m], scores[:m], weight, round_product=True)
        assert torch.equal(a, b)
    empty = candidate(x[:0], scores[:0], weight)
    assert empty.shape == (0, 4096) and empty.dtype == x.dtype
    return results


def live_close(parent, candidate):
    return bool(torch.isfinite(parent).all() and torch.isfinite(candidate).all()
                and torch.allclose(parent, candidate, rtol=RTOL, atol=ATOL))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1301)
    parser.add_argument("--family", default="bf16_finalize")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    report = {"status": "RUNNING", "family": args.family, "seed": args.seed, "cases": [],
              "checks": [], "reference": "exact S007", "device": torch.cuda.get_device_name(),
              "official_score": None, "topology": LOCAL_EP8_TOPOLOGY, "numerical_policy": POLICY,
              "scope": "complete local BF16 experts and finalize; no router, projections or collectives",
              "affected_target_layers": list(LAYERS), "weights": "synthetic independent fixtures",
              "parent_source_sha256": {p: hashlib.sha256((args.stock_root / p).read_bytes()).hexdigest()
                                       for p in (BF16, FINALIZE)},
              "protocol": {"fresh_process_seeds": [1301, 1302], "blocks": 30, "minimum_member_ms": 20,
                           "tokens": TOKENS, "routing": MODES}}
    def save():
        args.output.write_text(json.dumps(report, indent=2))
    save()
    from sglang.srt.runtime_context import get_context
    original_graph = bench.graph_of
    bench.graph_of = graph_on_warmed_stream
    try:
        assert "H200" in report["device"]
        with get_context().override_server_args(), local_ep8_topology():
            for layer_index in LAYERS:
                torch.manual_seed(args.seed + layer_index)
                fixture = make_fixture(args.stock_root, layer_index)
                report.setdefault("finalize_contracts", {})[str(layer_index)] = finalize_contracts(*fixture[-2:])
                save()
                for m in TOKENS:
                    for mode in MODES:
                        x, scores, ids = make_inputs(m, mode, args.seed + layer_index + m)
                        check = full_block_check(fixture, x, scores, ids, mode)
                        check.update(layer=layer_index, tokens=m, routing=mode)
                        report["checks"].append(check)
                        _, _, parent, candidate, *_ = fixture
                        mutation = 0
                        def mutate():
                            nonlocal mutation
                            mutation += 1
                            xx, ss, ii = make_inputs(m, mode, args.seed + layer_index + m + mutation)
                            x.copy_(xx)
                            scores.copy_(ss)
                            ids.copy_(ii)
                        case = bench.compare(lambda: parent(x, scores, ids), lambda: candidate(x, scores, ids),
                                             30, 20, mutate, validator=live_close)
                        case.update(name=f"bf16-layer{layer_index}-m{m}-{mode}", layer=layer_index,
                                    tokens=m, routing=mode, reference="S007",
                                    correctness_gate="pinned FP32 reference tolerance plus exact structural controls",
                                    numerical_policy=POLICY, measurement="CUDA graph complete local BF16 expert block",
                                    promotion_eligible=True, service_validation_required=True)
                        report["cases"].append(case)
                        # Validate the final timed input too, outside the timing interval.
                        full_block_check(fixture, x, scores, ids, mode)
                        if mode == "mixed" and m in (1, 8, 31, 32):
                            control = bench.compare(lambda: parent(x, scores, ids), lambda: parent(x, scores, ids),
                                                    30, 20, mutate)
                            control.update(name=f"parent-AA-layer{layer_index}-m{m}", tokens=m,
                                           layer=layer_index, kind="parent_AA", reference="S007",
                                           promotion_eligible=False)
                            report["cases"].append(control)
                        save()
                del fixture
            report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=type(exc).__name__ + ": " + str(exc)[-4000:])
        raise
    finally:
        bench.graph_of = original_graph
        save()


if __name__ == "__main__":
    main()
