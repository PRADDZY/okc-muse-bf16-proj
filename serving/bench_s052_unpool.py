"""Exercise S052's installed row partition on one H200; time only GEMM."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import argparse
import hashlib
import json
import statistics

import torch
import sglang
from sglang.srt.layers.quantization import unquant
from sglang.srt.models import muse_spark as model
from sglang.srt.runtime_context import get_context
from bench_verify_splitkv import capture, elapsed


class ReplayGroup:
    world_size = 8

    def reduce_scatter_tensor(self, local, output):
        local.copy_(output.chunk(self.world_size)[self.rank])

    def all_gather_into_tensor(self, output, local):
        # Retain each actual rank's projection, then assemble all ranks outside
        # this callback. Never use the simulated collective for GPU timings.
        self.parts.append(local)
        output.chunk(self.world_size)[self.rank].copy_(local)


@torch.inference_mode()
def measure(seed):
    torch.manual_seed(seed)
    assert torch.cuda.device_count() == 1 and "H200" in torch.cuda.get_device_name()
    root = Path(sglang.__file__).resolve().parents[2]
    manifest = json.loads(Path("/tmp/okc/S052.manifest.json").read_bytes())
    for record in manifest["files"]:
        assert hashlib.sha256((root / record["path"]).read_bytes()).hexdigest() == record["candidate_sha256"]
    result = dict(seed=seed, patch_sha256=manifest["patch_sha256"], device=torch.cuda.get_device_name(),
                  tested_source_files=len(manifest["files"]), scope="single-H200 local projection per rank; emulated collectives", cases=[])
    weight = torch.randn(8192, 4096, device="cuda", dtype=torch.bfloat16).mul_(0.015625)
    layer = SimpleNamespace(tp_size=8, ep_size=8, moe_tp_size=1, post_expert_proj=SimpleNamespace(weight=weight))
    group = ReplayGroup()
    method = model.MuseSpark1xMoE._try_prefill_unpool_reduce_scatter
    with get_context().override_server_args(), patch.object(model, "get_parallel", return_value=SimpleNamespace(tp_group=group)), patch.object(model, "get_forward", return_value=SimpleNamespace(sp_active=False)):
        unquant.initialize_bf16_gemm_config()
        dispatch = unquant.bf16_gemm_dispatch
        for rows in (8, 256, 4095, 4097):
            assert method(layer, torch.empty(rows, 4096, device="cuda", dtype=torch.bfloat16)) is None
        for rows in (4096, 8192, 16384):
            operands = torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16)
            expected = dispatch(operands, weight, None)
            group.parts = []
            for rank in range(8):
                group.rank = rank
                assembled_rank = method(layer, operands)
                assert assembled_rank.shape == expected.shape
            observed = torch.cat(group.parts)
            delta = observed.float() - expected.float()
            rel = (delta.norm() / expected.float().norm()).item()
            assert observed.isfinite().all() and rel < 0.005
            old, old_output = capture(lambda: dispatch(operands, weight, None))
            shard = operands.chunk(8)[0]
            new, new_output = capture(lambda: dispatch(shard, weight, None))
            times = []
            for i in range(9):
                if i % 2:
                    b, a = elapsed(new, 24), elapsed(old, 24)
                else:
                    a, b = elapsed(old, 24), elapsed(new, 24)
                times.append((a,b))
            result["cases"].append(dict(rows=rows, relative_l2=rel, max_abs=delta.abs().max().item(),
                full_gemm_us=statistics.median(x for x,y in times), rank_gemm_us=statistics.median(y for x,y in times),
                paired_us=times))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    reports = [measure(seed) for seed in (5211, 5212)]
    args.output.write_text(json.dumps(reports, indent=2))
