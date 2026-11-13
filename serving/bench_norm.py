"""Exercise the real Muse router, projection, norm and Marlin expert methods."""
import argparse
import json
from pathlib import Path
from types import MethodType

import torch
import bench_moe as bench


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--family")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    from sglang.srt.models import muse_spark as model
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm, MuseSpark1xRMSNormWithInputScale
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.layers.moe.token_dispatcher import standard
    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as experts_module

    report = {"status": "RUNNING", "family": args.family, "seed": args.seed, "cases": [],
              "official_score": None, "device": torch.cuda.get_device_name(),
              "scope": "local router/projection/norm/EP-rank expert stage; no inter-rank reduction"}
    def save():
        args.output.write_text(json.dumps(report, indent=2))
    save()
    try:
        assert "H200" in report["device"]
        layer = bench.make_layer()
        layer.__class__ = MuseSpark1xFp4Experts
        layer.use_marlin = True
        layer.post_expert_norm = MuseSpark1xRMSNormWithInputScale(4096, eps=1e-8).cuda().bfloat16()
        layer.post_expert_norm.weight.fill_(1)
        object.__setattr__(layer, "_post_expert_norm", layer.post_expert_norm)
        layer._post_expert_norm_weight = layer.post_expert_norm.weight.detach()
        layer._post_expert_norm_eps = 1e-8
        layer._post_expert_norm_weight_first = True

        moe = model.MuseSpark1xMoE.__new__(model.MuseSpark1xMoE)
        torch.nn.Module.__init__(moe)
        moe.experts = layer
        moe.pre_expert_proj = torch.nn.Linear(8192, 4096, bias=False, device="cuda", dtype=torch.bfloat16)
        moe.pre_expert_proj.weight.requires_grad_(False)
        moe.pre_expert_norm = MuseSpark1xRMSNorm(4096, eps=1e-5).cuda().bfloat16()
        moe.pre_expert_norm.weight.fill_(1)
        moe.router_in_fp32 = True
        # Model loading constructs normal Parameters before inference starts;
        # the stock split-router cache explicitly reads their version counter.
        with torch.inference_mode(False):
            moe.gate = model.MuseSpark1xRouter(8192, 256, dtype=torch.float32).cuda()
        moe.gate.weight.normal_(std=0.01)
        moe.top_k, moe.route_scale, moe.route_eps = 8, 1.0, 1e-15
        moe.router_multiplier = 0.17677669529663687
        moe.nvfp4_checkpoint = True
        # H200 uses the replicated projection regardless of TP width.
        moe.tp_size, moe.expert_hidden_size, moe.layer_idx = 1, 4096, 0
        moe.side_stream = torch.cuda.Stream()
        stock = bench.original_function(args.stock_root / "python/sglang/srt/models/muse_spark.py",
                                        "_forward_experts", model.__dict__, "MuseSpark1xMoE")
        candidate = model.MuseSpark1xMoE._forward_experts
        stock_map = bench.original_function(args.stock_root / bench.STANDARD,
                                            "_map_topk_ids_to_local_experts", standard.__dict__)
        candidate_map = standard._map_topk_ids_to_local_experts
        stock_experts = bench.original_function(args.stock_root / bench.MUSE, "_marlin_expert_outputs",
                                                experts_module.__dict__, "MuseSpark1xFp4Experts")
        candidate_experts = MuseSpark1xFp4Experts._marlin_expert_outputs
        report["mapping_correctness_cases"] = bench.mapping_correctness(stock_map, candidate_map)
        def stage(x, use_candidate):
            # A combined candidate must also compare its helper/Marlin changes
            # with stock, not accidentally leave those changes active on both sides.
            standard._map_topk_ids_to_local_experts = candidate_map if use_candidate else stock_map
            layer._marlin_expert_outputs = MethodType(candidate_experts if use_candidate else stock_experts, layer)
            return (candidate if use_candidate else stock)(moe, x)
        # Router split threshold reads only the topology, not collectives in this local stage.
        with get_parallel().override(tp_size=8):
            for m in (1, 4, 8, 16, 32, 64, 128, 256, 1024, 4096, 16384):
                x = torch.randn((m, 8192), dtype=torch.bfloat16, device="cuda")
                before = x.clone()
                with bench.identical_routes():
                    old, new = stage(x, False), stage(x, True)
                assert torch.equal(x, before), "Router input was mutated"
                assert torch.equal(old, new) and bench.finite_stage(old, new), m
                case = bench.compare(lambda: stage(x, False), lambda: stage(x, True),
                                     30, 20, lambda: x.normal_(), validator=bench.finite_stage)
                case.update(tokens=m, measurement="CUDA graph router plus full local MoE stage")
                report["cases"].append(case)
                bench.emit({k: v for k, v in case.items() if k != "pairs"})
                save()
            # Keep timing and the profiler separate. Export actual CUDA stream evidence.
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                stage(x, True)
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(args.output.with_suffix(".trace.json")))
        report["fixed_route_exact_cases"] = len(report["cases"])
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=type(exc).__name__ + ": " + str(exc)[-2000:])
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
