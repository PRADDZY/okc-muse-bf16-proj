"""Validate indexed activation and measure enclosing stages against exact S007."""
import argparse
import json
from pathlib import Path

import torch
import bench_moe as bench
from bench_workspace import (
    alternating_graph_check, graph_on_warmed_stream, local_ep8_topology, make_fixture, run_stages,
)


def helper_inputs(m, block, mode):
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    _, _, global_ids = bench.make_inputs(m, mode)
    ids = torch.where((global_ids >= 64) & (global_ids < 96), global_ids - 64, -1).flatten()
    routes = m * 8
    x = torch.randn((routes, 8192), dtype=torch.bfloat16, device="cuda")
    special = torch.tensor((-0.0, 0.0, -float("inf"), float("inf"), float("nan"),
                            -90.0, 90.0, 1e-38), dtype=torch.bfloat16, device="cuda")
    x[:, :8] = special
    x[:, 4096:4104] = 1
    x[ids < 0] = float("nan")
    tables = moe_align_block_size(ids.view(m, 8), block, 256, return_inactive_prefix_count=True)
    return x, ids, tables


def helper_correctness():
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.activation.marlin_indexed_silu import marlin_indexed_silu_and_mul
    checked = 0
    for block in (8, 16, 32, 48, 64):
        for m in (1, 7, 17, 129):
            for mode in ("mixed", "local", "remote", "concentrated"):
                x, ids, tables = helper_inputs(m, block, mode)
                before = x.view(torch.int16).clone()
                parent = torch.full((m * 8, 4096), float("nan"), dtype=torch.bfloat16, device="cuda")
                actual = parent.clone()
                silu_and_mul(x, parent, expert_ids=ids)
                marlin_indexed_silu_and_mul(x, actual, tables[0], tables[2], block)
                assert torch.equal(parent.view(torch.int16), actual.view(torch.int16)), (m, block, mode)
                assert torch.equal(x.view(torch.int16), before), "activation mutated input"
                assert torch.isnan(actual[ids < 0]).all(), "inactive poison overwritten"
                # Both output buffers remain caller-owned and can be replayed.
                old, old_out = graph_on_warmed_stream(lambda: silu_and_mul(x, parent, expert_ids=ids))
                new, _ = graph_on_warmed_stream(lambda: marlin_indexed_silu_and_mul(x, actual, tables[0], tables[2], block))
                old.replay()
                new.replay()
                torch.cuda.synchronize()
                assert torch.equal(old_out.view(torch.int16), actual.view(torch.int16))
                checked += 1
    # Empty activation itself is supported; do not invoke an empty routing path.
    x = torch.empty((0, 8192), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((0, 4096), dtype=torch.bfloat16, device="cuda")
    marlin_indexed_silu_and_mul(x, out, torch.empty(0, dtype=torch.int32, device="cuda"),
                               torch.zeros(2, dtype=torch.int32, device="cuda"), 8)
    return checked + 1


def helper_timings(report, save):
    from sglang.kernels.ops.activation.activation import silu_and_mul
    from sglang.kernels.ops.activation.marlin_indexed_silu import marlin_indexed_silu_and_mul
    for m in (1, 16, 128, 1024, 16384):
        block = next((b for b in (8, 16, 32, 48, 64) if m * 8 / 32 / b < .9), 64)
        x, ids, tables = helper_inputs(m, block, "mixed")
        parent = torch.full((m * 8, 4096), float("nan"), dtype=torch.bfloat16, device="cuda")
        actual = parent.clone()
        def candidate():
            marlin_indexed_silu_and_mul(x, actual, tables[0], tables[2], block)
            return actual.view(torch.int16)
        case = bench.compare(lambda: silu_and_mul(x, parent, expert_ids=ids).view(torch.int16), candidate,
                             30, 20, lambda: x.normal_())
        case.update(name=f"helper-m{m}", tokens=m, measurement="indexed SiLU helper only",
                    promotion_eligible=False, reference="S007", block_size=block)
        report["cases"].append(case)
        save()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1301)
    parser.add_argument("--family", default="indexed_silu")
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
        report["activation_bitwise_cases"] = helper_correctness()
        helper_timings(report, save)
        layer, moe, local, router = make_fixture(args.stock_root)
        report["alternating_graph_exact_cases"] = alternating_graph_check(local, layer, report)
        for m in (1, 7, 17, 129):
            for mode in ("mixed", "remote", "local", "concentrated"):
                x, scores, ids = bench.make_inputs(m, mode)
                with bench.identical_routes():
                    expected, actual = local(x, scores, ids, False), local(x, scores, ids, True)
                assert torch.equal(expected, actual), (m, mode)
        report["fixed_route_stage_exact_cases"] = 16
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
