"""Namespaced Daytona adapter for the pinned Nathen Fernandes v18 source.

The upstream source remains byte-for-byte preserved under
third_party/nathen_v18/submission.py. Co-loading it with the scored kernel
interposes generic routertail CUDA symbols, so this adapter namespaces that
extension's translation unit and exported Python binding only.
"""

from importlib import import_module
import hashlib

import torch
from torch.utils.cpp_extension import load_inline


_upstream = import_module("third_party.nathen_v18.submission")


def _namespaced_routertail_prepare(weights):
    w = weights.get("router")
    if (w is None or tuple(w.shape) != (256, 8192)
            or w.dtype != torch.float32 or not w.is_cuda
            or torch.cuda.get_device_capability(w.device) != (9, 0)):
        return {"enabled": False}

    namespace = "nathen_v18_routertail"
    cpp = f"""#include <stdint.h>
#include <pybind11/pybind11.h>
namespace {namespace} {{
int routertail_small(int64_t,int64_t,int64_t,int,int,int,int64_t,int);
}}
int nathen_v18_routertail_small(int64_t w,int64_t x,int64_t out,int m,int s,int wk,int64_t stream,int query) {{
  return {namespace}::routertail_small(w,x,out,m,s,wk,stream,query);
}}
"""
    cuda_lines = _upstream.rt__CUDA.splitlines()
    preamble = []
    while cuda_lines and (
            not cuda_lines[0].strip() or cuda_lines[0].lstrip().startswith("#")):
        preamble.append(cuda_lines.pop(0))
    cuda = "\n".join(preamble) + f"\nnamespace {namespace} {{\n"
    cuda += "\n".join(cuda_lines) + "\n}\n"
    name = "routertail_nathen_v18_" + hashlib.sha256(cuda.encode()).hexdigest()[:12]
    ext = load_inline(
        name,
        cpp,
        cuda_sources=cuda,
        functions=["nathen_v18_routertail_small"],
        extra_cuda_cflags=["-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a"],
        no_implicit_headers=True,
        with_pytorch_error_handling=False,
    )
    return {
        "enabled": True,
        "ext": ext,
        "weight": w.contiguous(),
        "packed": _upstream.rt__pack(w),
    }


def _namespaced_routertail_run(x, state):
    if (not state.get("enabled") or x.ndim != 2 or x.shape[1] != 8192
            or not 2 <= len(x) <= 32 or x.dtype != torch.bfloat16
            or not x.is_cuda or x.device != state["weight"].device
            or not x.is_contiguous() or x.data_ptr() % 16):
        return None
    out = torch.empty((len(x), 256), device=x.device, dtype=torch.float32)
    rc = state["ext"].nathen_v18_routertail_small(
        state["packed"].data_ptr(), x.data_ptr(), out.data_ptr(), len(x), 16, 8,
        torch.cuda.current_stream(x.device).cuda_stream, 0,
    )
    if rc:
        raise RuntimeError(f"namespaced routertail launch failed: {rc}")
    return out


_upstream.rt_prepare_routertail_candidates = _namespaced_routertail_prepare
_upstream.rt_run_routertail_candidate = _namespaced_routertail_run

# Expose the original module surface to the benchmark while keeping the source
# functions' globals bound to the upstream module that now has the patched hooks.
globals().update({k: v for k, v in vars(_upstream).items() if not k.startswith("__")})

