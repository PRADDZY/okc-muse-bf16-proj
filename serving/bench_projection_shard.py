"""Measure full-K projection shards; collective validation requires real TP ranks.

One GPU screens arithmetic and shard compute only. With torchrun, the same file
measures complete pooler+norm and all-reduce+unpooler+FFN-boundary stages, including
generic all-gather and layout conversion. It never extrapolates a serving score.
"""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import torch
import torch.distributed as dist
import bench_moe as bench
from bench_workspace import graph_on_warmed_stream


MODEL = "python/sglang/srt/models/muse_spark.py"
TOKENS = (128, 256, 512, 1024, 4096, 16384, 1, 8, 17, 129, 513)


def make_norm(width, input_scale=False):
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNorm, MuseSpark1xRMSNormWithInputScale,
    )
    cls = MuseSpark1xRMSNormWithInputScale if input_scale else MuseSpark1xRMSNorm
    norm = cls(width, eps=1e-5).cuda().bfloat16()
    norm.weight.fill_(1)
    norm.weight.requires_grad_(False)
    return norm


def single_gpu_screen(report, save, shards):
    from sglang.srt.layers.communication.muse_spark_gemm_ag import gemm_local
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
    for label, n, k in (("pooler", 4096, 8192), ("unpooler", 8192, 4096)):
        weight = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) * 0.01
        norm = make_norm(n, input_scale=label == "unpooler")
        n_local = n // shards
        for m in TOKENS:
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            for iteration in range(3):
                x.normal_()
                expected = bf16_gemm_dispatch(x, weight, None)
                pieces = [gemm_local(SimpleNamespace(world_size=shards, rank=rank), x, weight)
                          for rank in range(shards)]
                actual = torch.cat(pieces, dim=-1)
                detail = {"projection": label, "tokens": m, "iteration": iteration,
                          "full_projection": bench.difference(expected, actual),
                          "projection_then_norm": bench.difference(norm(expected), norm(actual))}
                report["correctness_checks"].append(detail)
                save()
                assert torch.isfinite(expected).all() and torch.isfinite(actual).all(), detail
                assert torch.equal(expected, actual), ("full-K output sharding is not exact", detail)
                assert torch.equal(norm(expected), norm(actual)), detail
                del pieces, expected, actual
            comm = SimpleNamespace(world_size=shards, rank=0)
            case = bench.compare(lambda: bf16_gemm_dispatch(x, weight, None)[:, :n_local],
                lambda: gemm_local(comm, x, weight), 30, 20, lambda: x.normal_())
            case.update(name=f"{label}-m{m}-compute-only", tokens=m, projection=label,
                n=n, k=k, emulated_shard_count=shards,
                measurement="full projection versus one output shard; communication excluded",
                promotion_eligible=False, serving_delta=None,
                cache_regime="repeated single-layer CUDA graph; shard may remain in L2",
                limitation="single GPU cannot measure all-gather, TP integration, or enclosing-stage speedup")
            report["cases"].append(case)
            save()


def make_boundary(width):
    from sglang.kernels.ops.layernorm.muse_spark_norm_residual import FusedPostNormResidualPreNorm
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xNormPreservingResidualConnection
    residual = MuseSpark1xNormPreservingResidualConnection(width).cuda()
    residual.gate.fill_(0)
    residual.precompute_coefficients()
    return FusedPostNormResidualPreNorm(make_norm(width, input_scale=True), residual,
        make_norm(width), post_norm_is_input_scale=True, use_residual_gate=True)


def distributed_screen(args, report, save, group):
    from sglang.srt.models import muse_spark as model
    from sglang.srt.layers.communication.muse_spark_gemm_ag import (
        gemm_sharded, projection_shard_supported, reserve_projection_workspace,
    )
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
    from sglang.srt.runtime_context import get_parallel
    rank, world = group.rank_in_group, group.world_size
    if args.multicast:
        if world not in (4, 8):
            raise ValueError("Hopper multicast extension must be screened on 4 or 8 ranks")
        reserve_projection_workspace(group.ca_comm, 8192)
        from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
        assert isinstance(group.ca_comm, CustomAllReduceV2) and group.ca_comm.has_multicast
        assert group.ca_comm.max_push_size >= 512 * 8192 * 2
    original_elapsed = bench.elapsed_ms
    original_capture = bench.CAPTURE_CONTEXT
    def max_rank_elapsed(graph, count):
        elapsed = torch.tensor(original_elapsed(graph, count), dtype=torch.float64, device="cuda")
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        return elapsed.item()
    def every_rank_exact(expected, actual):
        ok = torch.tensor(int(bench.same_output(expected, actual)), dtype=torch.int32, device="cuda")
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        return bool(ok.item())
    bench.elapsed_ms = max_rank_elapsed
    bench.CAPTURE_CONTEXT = group.graph_capture
    parent_reduce = bench.original_function(args.stock_root / MODEL, "_reduce_and_unpool",
        model.__dict__, "MuseSpark1xMoE")
    candidate_reduce = model.MuseSpark1xMoE._reduce_and_unpool
    try:
        with get_parallel().override(tp_size=world, tp_rank=rank, tp_group=group):
            for label, n, k in (("pooler", 4096, 8192), ("unpooler", 8192, 4096)):
                weight = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") * 0.01
                dist.broadcast(weight, 0)
                norm = make_norm(n)
                moe = model.MuseSpark1xMoE.__new__(model.MuseSpark1xMoE)
                torch.nn.Module.__init__(moe)
                moe.tp_size, moe.moe_tp_size = world, 1
                moe.unpool_gather_boundary = None
                moe.post_expert_proj = torch.nn.Linear(k, n, bias=False, device="cuda", dtype=torch.bfloat16)
                moe.post_expert_proj.weight = torch.nn.Parameter(weight, requires_grad=False)
                boundary = make_boundary(n)
                for m in TOKENS:
                    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                    residual = torch.randn((m, n), device="cuda", dtype=torch.float32)
                    def mutate():
                        x.normal_()
                        residual.normal_()
                        # Pooler inputs and the residual stream are TP replicated.
                        # Unpool inputs are rank-local expert contributions.
                        if label == "pooler":
                            dist.broadcast(x, 0)
                        else:
                            x.add_(rank / 10.0)
                        dist.broadcast(residual, 0)
                    mutate()
                    assert projection_shard_supported(group, x, weight)
                    if label == "pooler":
                        old = lambda: norm(bf16_gemm_dispatch(x, weight, None))
                        new = lambda: norm(gemm_sharded(group, x, weight))
                        measurement = "projection + real all-gather/layout conversion + expert pre-norm"
                    else:
                        # Clone restores caller-owned expert contributions each replay;
                        # the two arms include the same clone and TP all-reduce.
                        old = lambda: boundary(residual, parent_reduce(moe, x.clone()))
                        new = lambda: boundary(residual, candidate_reduce(moe, x.clone()))
                        measurement = "TP all-reduce + unpooler + FFN post-norm/residual/pre-norm boundary"
                    expected, actual = old(), new()
                    detail = {"projection": label, "tokens": m,
                              "all_rank_exact": every_rank_exact(expected, actual)}
                    report["correctness_checks"].append(detail)
                    save()
                    assert detail["all_rank_exact"], detail
                    torch.cuda.reset_peak_memory_stats()
                    case = bench.compare(old, new, 30, 20, mutate, validator=every_rank_exact)
                    case.update(name=f"{label}-m{m}-tp{world}", tokens=m, projection=label,
                        measurement=measurement, reference="S007", numerical_gate="exact on every rank",
                        latency_aggregation="maximum elapsed time across ranks, for each timing sample",
                        cache_regime="repeated single-layer CUDA graph; not a full-model cache trace",
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        promotion_eligible=False, tp8_component_validation=world == 8,
                        official_score=None)
                    report["cases"].append(case)
                    save()
    finally:
        bench.elapsed_ms = original_elapsed
        bench.CAPTURE_CONTEXT = original_capture


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1301)
    parser.add_argument("--family", default="projection_shard")
    parser.add_argument("--shards", type=int, default=8, choices=(2, 4, 8))
    parser.add_argument("--multicast", action="store_true")
    args = parser.parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    os.environ["SGLANG_ENABLE_MUSE_SPARK_PROJECTION_SHARD"] = "1"
    os.environ["SGLANG_ENABLE_MUSE_SPARK_PROJECTION_SHARD_MULTICAST"] = "1" if args.multicast else "0"
    report = {"status": "RUNNING", "family": args.family, "seed": args.seed, "cases": [],
              "correctness_checks": [], "reference": "exact S007", "official_score": None,
              "device": torch.cuda.get_device_name(), "tp_size": world,
              "scope": "single-GPU arithmetic/compute screen" if world == 1 else "synthetic complete TP projection stages",
              "collective_validation": "NOT_RUN" if world == 1 else "RUNNING",
              "multicast_enabled": args.multicast, "activation_default": False}
    def save():
        if rank == 0:
            args.output.write_text(json.dumps(report, indent=2))
    save()
    from sglang.srt.runtime_context import get_context
    context = get_context().override_server_args()
    context.install()
    original_graph = bench.graph_of
    bench.graph_of = graph_on_warmed_stream
    try:
        assert "H200" in report["device"]
        if world == 1:
            if args.multicast:
                raise ValueError("multicast requires real TP ranks")
            single_gpu_screen(report, save, args.shards)
        else:
            from sglang.srt.distributed.parallel_state import GroupCoordinator
            dist.init_process_group("nccl", timeout=timedelta(minutes=5))
            group = GroupCoordinator([list(range(world))], int(os.environ["LOCAL_RANK"]), "nccl",
                use_pynccl=True, use_mscclpp=False, use_custom_allreduce=args.multicast,
                use_torch_symm_mem_all_reduce=False, use_hpu_communicator=False,
                use_xpu_communicator=False, group_name="serving-projection-test")
            if rank == 0:
                report["topology"] = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True)
            distributed_screen(args, report, save, group)
            report["collective_validation"] = "PASS"
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=type(exc).__name__ + ": " + str(exc)[-4000:])
        if world > 1:
            report["collective_validation"] = "FAIL"
        raise
    finally:
        bench.graph_of = original_graph
        context.restore()
        save()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
