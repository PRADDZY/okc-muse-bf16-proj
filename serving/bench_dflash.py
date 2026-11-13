"""Paired stock/candidate DFlash candidate_topk on two real H200 ranks."""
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


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--family")
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    torch.set_num_threads(4)
    from sglang.srt.models import dflash
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    group = GroupCoordinator([list(range(2))], rank, "nccl", use_pynccl=True,
                             use_mscclpp=False, use_custom_allreduce=False,
                             use_torch_symm_mem_all_reduce=False, use_hpu_communicator=False,
                             use_xpu_communicator=False, group_name="serving-candidate-test")
    report = {"status": "RUNNING", "family": "dflash", "seed": args.seed, "cases": [],
              "official_score": None, "device": torch.cuda.get_device_name(), "tp_size": 2,
              "scope": "two-rank candidate_topk including LM head; official TP8 remains untested"}
    if rank == 0:
        report["topology"] = subprocess.check_output(["nvidia-smi", "topo", "-m"], text=True)
    def save():
        if rank == 0:
            args.output.write_text(json.dumps(report, indent=2))
    def sync_trial(value):
        trial = torch.tensor(value, device="cuda", dtype=torch.float64)
        dist.all_reduce(trial, op=dist.ReduceOp.MIN)
        return trial.item()
    bench.CAPTURE_CONTEXT, bench.SYNC_TRIAL = group.graph_capture, sync_trial
    save()
    try:
        assert torch.cuda.device_count() == 2 and "H200" in report["device"]
        stock = bench.original_function(args.stock_root / "python/sglang/srt/models/dflash.py",
                                        "candidate_topk", dflash.__dict__)
        candidate = dflash.candidate_topk
        torch.manual_seed(args.seed + rank)
        head = torch.nn.Module()
        vocab, width = 202048, 8192
        shard = vocab // 2
        head.weight = torch.nn.Parameter(torch.randn((shard, width), device="cuda", dtype=torch.bfloat16) * 0.01,
                                         requires_grad=False)
        head.org_vocab_size = vocab
        head.shard_indices = SimpleNamespace(num_org_elements=shard, org_vocab_start_index=rank * shard)
        with get_parallel().override(tp_size=2, tp_rank=rank, tp_group=group):
            checks = 0
            for m in (1, 7, 32):
                for ties in (False, True):
                    torch.manual_seed(args.seed)
                    x = torch.randn((m, width), device="cuda", dtype=torch.bfloat16)
                    if ties:
                        x.zero_()
                    for k in (1, 16, 17):
                        for partition in (False, True):
                            old = stock(x, head, k, with_partition=partition)
                            new = candidate(x, head, k, with_partition=partition)
                            assert bench.same_output(old, new), (m, k, ties, partition)
                            checks += 1
            # Exercise exact-ID bound and the int64 fallback without allocating a huge head.
            for vocab_bound in (2**24, 2**24 + 8):
                head.org_vocab_size = vocab_bound
                head.shard_indices.org_vocab_start_index = vocab_bound - shard if rank else 0
                assert bench.same_output(stock(x, head, 16), candidate(x, head, 16))
                checks += 1
            head.org_vocab_size = vocab
            head.shard_indices.org_vocab_start_index = rank * shard
            report["correctness_cases"] = checks
            for m in (1, 4, 8, 16, 32, 64, 128, 256):
                torch.manual_seed(args.seed)
                x = torch.randn((m, width), device="cuda", dtype=torch.bfloat16)
                case = bench.compare(lambda: stock(x, head, 16), lambda: candidate(x, head, 16),
                                     30, 20, lambda: x.normal_())
                case.update(tokens=m, measurement="CUDA graph complete candidate_topk TP2")
                report["cases"].append(case)
                if rank == 0:
                    bench.emit({k: v for k, v in case.items() if k != "pairs"})
                save()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                candidate(x, head, 16)
                torch.cuda.synchronize()
            if rank == 0:
                prof.export_chrome_trace(str(args.output.with_suffix(".trace.json")))
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=type(exc).__name__ + ": " + str(exc)[-2000:])
        raise
    finally:
        save()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
