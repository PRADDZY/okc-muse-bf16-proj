# okc: problem=muse_bf16_proj
"""Compare FlashInfer's SM90 low-latency GEMM on BF16 M=1/8 shapes.

The incumbent remains the parent fallback for all other shapes and for the
FP32 router. The extension is in prepare()'s untimed phase, as required by OKC.
"""

_tinygemm_parent_prepare = prepare
_tinygemm_parent_kernel = kernel_fn


def prepare(weights):
    state = _tinygemm_parent_prepare(weights)
    from flashinfer.gemm import tinygemm_bf16
    state["okc_tinygemm_bf16"] = tinygemm_bf16
    return state


def kernel_fn(data, state):
    x = data["x"]
    cfg = data["config"]
    layer = cfg["layer"]
    m = x.shape[0]
    if m in (1, 8) and layer != "router":
        weight = state["raw"][layer][:cfg["n"]]
        out = torch.empty((m, cfg["n"]), dtype=torch.bfloat16, device=x.device)
        state["okc_tinygemm_bf16"](x, weight, out)
        return out
    return _tinygemm_parent_kernel(data, state)
