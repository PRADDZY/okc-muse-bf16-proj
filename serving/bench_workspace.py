"""Exact-S007 comparisons of Marlin scratch reuse and complete local MoE stages."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from types import MethodType

import torch
import bench_moe as bench

MODEL = "python/sglang/srt/models/muse_spark.py"
TOKENS = (1, 4, 8, 16, 17, 32, 64, 128, 256, 1024, 4096, 16384)

# Metadata for the local fixture owning experts [64, 96): rank 2 of EP8.
# No process groups are created, and the fixture never enters a collective.
LOCAL_EP8_TOPOLOGY = {
    "tp_size": 8, "ep_size": 8,
    "attn_tp_size": 8, "attn_dp_size": 1, "attn_cp_size": 1,
    "moe_ep_size": 8, "moe_dp_size": 1, "moe_tp_size": 1,
    "tp_rank": 2, "attn_tp_rank": 2, "attn_dp_rank": 0, "attn_cp_rank": 0,
    "moe_ep_rank": 2, "moe_dp_rank": 0, "moe_tp_rank": 0,
}


@contextmanager
def local_ep8_topology():
    from sglang.srt.runtime_context import get_parallel
    with get_parallel().override(**LOCAL_EP8_TOPOLOGY):
        yield


def make_fixture(stock_root):
    from sglang.srt.models import muse_spark as model
    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as experts_module
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNorm, MuseSpark1xRMSNormWithInputScale,
    )

    layer = bench.make_layer()
    layer.__class__ = experts_module.MuseSpark1xFp4Experts
    layer.use_marlin = True
    layer.post_expert_norm = MuseSpark1xRMSNormWithInputScale(4096, eps=1e-8).cuda().bfloat16()
    layer.post_expert_norm.weight.fill_(1)
    object.__setattr__(layer, "_post_expert_norm", layer.post_expert_norm)
    layer._post_expert_norm_weight = layer.post_expert_norm.weight.detach()
    layer._post_expert_norm_eps = 1e-8
    layer._post_expert_norm_weight_first = True
    parent_experts = bench.original_function(stock_root / bench.MUSE,
        "_marlin_expert_outputs", experts_module.__dict__, "MuseSpark1xFp4Experts")
    candidate_experts = experts_module.MuseSpark1xFp4Experts._marlin_expert_outputs
    parent_forward = bench.original_function(stock_root / MODEL, "_forward_experts",
        model.__dict__, "MuseSpark1xMoE")
    candidate_forward = model.MuseSpark1xMoE._forward_experts

    moe = model.MuseSpark1xMoE.__new__(model.MuseSpark1xMoE)
    torch.nn.Module.__init__(moe)
    moe.experts = layer
    moe.pre_expert_proj = torch.nn.Linear(8192, 4096, bias=False, device="cuda", dtype=torch.bfloat16)
    moe.pre_expert_proj.weight.requires_grad_(False)
    moe.pre_expert_norm = MuseSpark1xRMSNorm(4096, eps=1e-5).cuda().bfloat16()
    moe.pre_expert_norm.weight.fill_(1)
    moe.router_in_fp32 = True
    with torch.inference_mode(False):
        moe.gate = model.MuseSpark1xRouter(8192, 256, dtype=torch.float32).cuda()
    moe.gate.weight.normal_(std=0.01)
    moe.top_k, moe.route_scale, moe.route_eps = 8, 1.0, 1e-15
    moe.router_multiplier = 0.17677669529663687
    moe.nvfp4_checkpoint = True
    # _forward_experts reads tp_group before rejecting the SM103 fused
    # projection. Keep this local wrapper at 1 to avoid an unbuilt group;
    # SM90 then executes exactly the same replicated BF16 projection.
    moe.tp_size, moe.expert_hidden_size, moe.layer_idx = 1, 4096, 0
    moe.side_stream = torch.cuda.Stream()

    def local(x, scores, ids, candidate):
        layer._marlin_expert_outputs = MethodType(candidate_experts if candidate else parent_experts, layer)
        return layer._forward_marlin(x, scores, ids, layer.post_expert_norm,
                                     pre_expert_norm=moe.pre_expert_norm)

    def router(x, candidate):
        layer._marlin_expert_outputs = MethodType(candidate_experts if candidate else parent_experts, layer)
        return (candidate_forward if candidate else parent_forward)(moe, x)

    return layer, moe, local, router


def graph_on_warmed_stream(fn):
    """Match the serving runner: warm and capture on the same explicit stream."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with bench.CAPTURE_CONTEXT():
        with torch.cuda.graph(graph, stream=stream):
            output = fn()
    torch.cuda.current_stream().wait_stream(stream)
    return graph, output


def check_workspace(layer, local):
    from sglang.srt.runtime_context import get_disagg, get_exec
    checks = 0
    for m in (1, 7, 17, 129, 1024):
        for mode in ("mixed", "remote", "local", "concentrated"):
            x, scores, ids = bench.make_inputs(m, mode)
            with bench.identical_routes():
                expected = local(x, scores, ids, False)
                actual = local(x, scores, ids, True)
            assert torch.equal(expected, actual), (m, mode)
            for _, workspace in layer._marlin_workspace_cache.values():
                assert torch.count_nonzero(workspace).item() == 0, "Marlin failed to reset locks"
            checks += 1

    # Distinct execution streams must never own the same lock array.
    x, scores, ids = bench.make_inputs(17, "concentrated")
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    pointers = []
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            pointers.append(layer._marlin_workspace(x.device).data_ptr())
    assert len(set(pointers)) == 2
    with bench.identical_routes():
        expected = local(x, scores, ids, False)
        torch.cuda.synchronize()
        outputs = []
        for stream in streams:
            with torch.cuda.stream(stream):
                outputs.append(local(x, scores, ids, True))
        torch.cuda.synchronize()
    assert all(torch.equal(expected, output) for output in outputs)

    # All supported overlapping-runner configurations take the private fallback.
    for context in (get_exec().overlap.override(enable_two_batch_overlap=True),
                    get_exec().overlap.override(enable_single_batch_overlap=True),
                    get_disagg().override(enable_pdmux=True)):
        with context:
            first, second = layer._marlin_workspace(x.device), layer._marlin_workspace(x.device)
            assert first.data_ptr() != second.data_ptr()
    layer._marlin_workspace_reuse = False
    first, second = layer._marlin_workspace(x.device), layer._marlin_workspace(x.device)
    assert first.data_ptr() != second.data_ptr()
    layer._marlin_workspace_reuse = True

    # Cold capture keeps scratch private; it must not publish a replay-owned array.
    cold_stream = torch.cuda.Stream()
    before = set(layer._marlin_workspace_cache)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=cold_stream):
        cold = layer._marlin_workspace(x.device)
    assert set(layer._marlin_workspace_cache) == before
    graph.replay()
    torch.cuda.synchronize()
    assert torch.count_nonzero(cold).item() == 0
    return checks


def alternating_graph_check(local, layer=None, report=None):
    """Reuse graph workspaces across changing shapes and live routing values."""
    pairs = []
    for m in (1, 17, 129):
        x, scores, ids = bench.make_inputs(m, "mixed")
        # Frozen tables isolate arithmetic; timing below keeps natural alignment.
        with frozen_alignment() as table:
            old, old_out = graph_on_warmed_stream(lambda: local(x, scores, ids, False))
            control, control_out = graph_on_warmed_stream(lambda: local(x, scores, ids, False))
            new, new_out = graph_on_warmed_stream(lambda: local(x, scores, ids, True))
        # CUDA graphs retain addresses, not ownership of external input tensors.
        # Keep all three inputs alive: dropping scores lets later allocations
        # recycle storage still read by the captured post-norm weighted sum.
        pairs.append(((x, scores, ids), old, control, new, old_out, control_out,
                      new_out, table, scores.clone()))
    diagnostics = []
    if report is not None:
        report["alternating_graph_checks"] = diagnostics
    for iteration in range(12):
        inputs, old, control, new, old_out, control_out, new_out, table, saved_scores = pairs[iteration % len(pairs)]
        x, scores, ids = inputs
        x.normal_()
        mode = ("mixed", "remote", "local", "concentrated")[iteration % 4]
        _, _, next_ids = bench.make_inputs(x.shape[0], mode)
        ids.copy_(next_ids)
        mapped = torch.where((ids >= 64) & (ids < 96), ids - 64, -1)
        from sglang.srt.layers.moe import fused_moe_triton as routing
        refreshed = routing.moe_align_block_size(mapped, table[1], 256, return_inactive_prefix_count=True)
        for destination, source in zip(table[0], refreshed):
            destination.copy_(source)
        workspaces = [item[1] for item in getattr(layer, "_marlin_workspace_cache", {}).values()]
        locks_before = [int(torch.count_nonzero(workspace)) for workspace in workspaces]
        old.replay()
        control.replay()
        new.replay()
        torch.cuda.synchronize()
        locks_after = [int(torch.count_nonzero(workspace)) for workspace in workspaces]
        detail = {"iteration": iteration, "tokens": x.shape[0], "routing": mode,
                  "parent_control": bench.difference(old_out, control_out),
                  "parent_candidate": bench.difference(old_out, new_out),
                  "scores_unchanged": torch.equal(scores, saved_scores),
                  "locks_nonzero_before": locks_before, "locks_nonzero_after": locks_after,
                  "both_nan_elements": int((torch.isnan(old_out) & torch.isnan(new_out)).sum()),
                  "parent_candidate_equal_nan": bool(torch.all((old_out == new_out) |
                                                               (torch.isnan(old_out) & torch.isnan(new_out))))}
        diagnostics.append(detail)
        bench.emit({"phase": "alternating_graph_check", **detail})
        assert detail["scores_unchanged"], ("external scores modified", detail)
        assert not any(locks_before + locks_after), ("workspace locks not reset", detail)
        assert torch.equal(old_out, control_out), ("parent replay is not exact", detail)
        assert bench.finite_stage(old_out, new_out), ("nonfinite stage output", detail)
        assert torch.equal(old_out, new_out), ("candidate replay differs", detail)
    return 12


@contextmanager
def frozen_alignment():
    """Hold identical real tables alive across captures without a host GPU read."""
    from sglang.srt.layers.moe import fused_moe_triton as routing
    original = routing.moe_align_block_size
    table = [None, None]
    def align(ids, block, experts, *args, **kwargs):
        if table[0] is None:
            table[:] = [original(ids, block, experts, *args, **kwargs), block]
        assert table[1] == block
        return table[0]
    routing.moe_align_block_size = align
    try:
        yield table
    finally:
        routing.moe_align_block_size = original


def run_stages(report, save, local, router):
    with local_ep8_topology():
        for m in TOKENS:
            x, scores, ids = bench.make_inputs(m, "mixed")
            with bench.identical_routes():
                expected, actual = local(x, scores, ids, False), local(x, scores, ids, True)
            assert torch.equal(expected, actual), ("local", m)
            def mutate_local():
                x.normal_()
                ids.copy_(torch.rand((m, 256), device="cuda").topk(8, dim=-1).indices)
            case = bench.compare(lambda: local(x, scores, ids, False), lambda: local(x, scores, ids, True),
                                 30, 20, mutate_local, validator=bench.finite_stage)
            case.update(name=f"local-m{m}", tokens=m, measurement="CUDA graph full local MoE stage", reference="S007")
            report["cases"].append(case)
            save()
            hidden = torch.randn((m, 8192), dtype=torch.bfloat16, device="cuda")
            with bench.identical_routes():
                expected, actual = router(hidden, False), router(hidden, True)
            assert torch.equal(expected, actual), ("router", m)
            case = bench.compare(lambda: router(hidden, False), lambda: router(hidden, True),
                                 30, 20, lambda: hidden.normal_(), validator=bench.finite_stage)
            case.update(name=f"router-m{m}", tokens=m, measurement="CUDA graph router plus full local MoE stage", reference="S007")
            report["cases"].append(case)
            bench.emit({k: v for k, v in case.items() if k not in ("pairs", "timing_blocks")})
            save()
        return hidden


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1301)
    parser.add_argument("--family", default="marlin_workspace")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    report = {"status": "RUNNING", "family": args.family, "seed": args.seed, "cases": [],
              "reference": "exact S007", "official_score": None, "device": torch.cuda.get_device_name(),
              "scope": "synthetic local EP rank plus router; no inter-rank collectives"}
    def save():
        args.output.write_text(json.dumps(report, indent=2))
    save()
    original_graph_of = bench.graph_of
    bench.graph_of = graph_on_warmed_stream
    from sglang.srt.runtime_context import get_context
    config_context = get_context().override_server_args()
    config_context.install()
    try:
        with local_ep8_topology():
            pass
        assert "H200" in report["device"]
        layer, moe, local, router = make_fixture(args.stock_root)
        empty = torch.empty((0, 8192), dtype=torch.bfloat16, device="cuda")
        assert torch.equal(router(empty, False), router(empty, True))
        report["lock_reset_exact_cases"] = check_workspace(layer, local)
        report["alternating_graph_exact_cases"] = alternating_graph_check(local, layer, report)
        hidden = run_stages(report, save, local, router)
        with local_ep8_topology():
            for label, candidate in (("parent", False), ("candidate", True)):
                graph, _ = graph_on_warmed_stream(lambda: router(hidden, candidate))
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                        torch.profiler.ProfilerActivity.CUDA]) as prof:
                    graph.replay()
                    torch.cuda.synchronize()
                trace = args.output.with_suffix(".trace.json") if candidate else args.output.with_suffix(".parent.trace.json")
                prof.export_chrome_trace(str(trace))
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=type(exc).__name__ + ": " + str(exc)[-4000:])
        raise
    finally:
        bench.graph_of = original_graph_of
        config_context.restore()
        save()


if __name__ == "__main__":
    main()
