"""Run inside an existing pinned-image sandbox. No model downloads or network installs."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def distributed_worker():
    import torch
    import torch.distributed as dist
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    value = torch.tensor([rank], device="cuda", dtype=torch.float32)
    dist.all_reduce(value)
    assert value.item() == 28.0, "NCCL all-reduce mismatch"
    value = torch.tensor([rank], device="cuda", dtype=torch.int64)
    outputs = [torch.empty_like(value) for _ in range(8)]
    dist.all_gather(outputs, value)
    assert [int(x.item()) for x in outputs] == list(range(8)), "NCCL all-gather mismatch"
    dist.destroy_process_group()


def probe(component=False):
    checks = []
    def add(name, status, detail, required=True):
        checks.append({"name": name, "status": status, "detail": detail, "required": required})
    try:
        import torch
        devices = [{"name": torch.cuda.get_device_name(i), "bytes": torch.cuda.get_device_properties(i).total_memory,
                    "capability": list(torch.cuda.get_device_capability(i))} for i in range(torch.cuda.device_count())]
        count = 1 if component else 8
        valid = len(devices) == count and all("H200" in x["name"] and x["bytes"] >= 130_000_000_000 for x in devices)
        add("gpu.devices", "PASS" if valid else "FAIL", devices)
        add("runtime.torch", "PASS", {"torch": torch.__version__, "cuda": torch.version.cuda})
        peers = [[True if i == j else torch.cuda.can_device_access_peer(i, j)
                  for j in range(len(devices))] for i in range(len(devices))]
        add("gpu.peer_access", "PASS" if valid and all(all(row) for row in peers) else "FAIL", peers)
        topo = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True, timeout=30)
        rows = [line.split() for line in topo.stdout.splitlines() if line.startswith("GPU") and line.split()[0][3:].isdigit()]
        connected = len(rows) == 8 and all(len(row) >= 9 and all(j == i or row[j+1].startswith("NV")
                         for j in range(8)) for i, row in enumerate(rows))
        add("gpu.nvlink_topology", "UNTESTED" if component else "PASS" if topo.returncode == 0 and connected else "FAIL",
            topo.stdout, required=not component)
        available = None
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
        limit_path = Path("/sys/fs/cgroup/memory.max")
        if limit_path.exists() and limit_path.read_text().strip().isdigit():
            limit = int(limit_path.read_text().strip())
            used = int(Path("/sys/fs/cgroup/memory.current").read_text().strip())
            available = min(available, limit - used)
        needed = 8 * 1024**3 if component else 8 * 160_000_000_000 + 40 * 1024**3
        add("host.memory", "PASS" if available is not None and available >= needed else "FAIL",
            {"available_bytes": available, "minimum_before_load": needed})
        free = shutil.disk_usage("/tmp").free
        add("host.disk", "PASS" if free >= (20 if component else 700) * 1024**3 else "FAIL", {"free_bytes": free})
        versions = {}
        for name in ("sglang", "triton", "flashinfer"):
            module = __import__(name)
            versions[name] = str(getattr(module, "__version__", "unknown"))
        add("runtime.imports", "PASS", versions)
        add("runtime.sglang_version", "PASS" if versions["sglang"] == "0.5.23" else "FAIL", versions["sglang"])
        if valid and connected and not component:
            nccl = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8",
                                   __file__, "--worker"], capture_output=True, text=True, timeout=180)
            add("gpu.nccl", "PASS" if nccl.returncode == 0 else "FAIL", {"exit_code": nccl.returncode,
                "stderr_tail": nccl.stderr[-2000:] if nccl.returncode else "all_reduce and all_gather passed"})
        else:
            add("gpu.nccl", "UNTESTED", "Requires the separate eight-H200 test", required=not component)
        if valid:
            from torch.utils.cpp_extension import load_inline
            source = '''#include <torch/extension.h>
__global__ void fill(float* x) { x[threadIdx.x] = float(threadIdx.x); }
void smoke(torch::Tensor x) { fill<<<1,32>>>(x.data_ptr<float>()); }
'''
            module = load_inline(name="okc_serving_preflight", cpp_sources="void smoke(torch::Tensor x);",
                                 cuda_sources=source, functions=["smoke"], verbose=False)
            value = torch.zeros(32, device="cuda")
            module.smoke(value)
            torch.cuda.synchronize()
            assert torch.equal(value, torch.arange(32, device="cuda", dtype=torch.float32))
            add("runtime.native_build", "PASS", "CUDA source compilation and execution passed")
        else:
            add("runtime.native_build", "UNTESTED", "H200 device gate failed")
    except Exception as exc:
        add("gpu.probe_execution", "FAIL", type(exc).__name__)
    add("stock.model_startup", "UNTESTED", "Separate full-model smoke run required", required=not component)
    add("stock.repeatability", "UNTESTED", "Two stock runs across 1/4/16/32 users required", required=not component)
    return {"checks": checks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--component", action="store_true")
    args = parser.parse_args()
    if args.worker:
        distributed_worker()
    else:
        print("OKC_PREFLIGHT_JSON=" + json.dumps(probe(component=args.component)))
