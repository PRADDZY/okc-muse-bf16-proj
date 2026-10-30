# okc: problem=muse_bf16_proj
"""Start from SGLang's tuned H200 implementation before adding specialized paths."""

from typing import TypedDict

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl


class Weights(TypedDict):
    qkv_gate: torch.Tensor
    o: torch.Tensor
    pooler: torch.Tensor
    unpooler: torch.Tensor
    router: torch.Tensor


class Config(TypedDict):
    m: int
    n: int
    k: int
    layer: str


class Inputs(TypedDict):
    x: torch.Tensor
    config: Config


ROUTER_FP32_MAX_TOKENS = 8


@triton.jit
def _small_batch_gemv(
    x_ptr,
    w_ptr,
    y_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    sx0: tl.constexpr,
    sx1: tl.constexpr,
    sw0: tl.constexpr,
    sw1: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BN,), dtype=tl.float32)
    for block in range(tl.cdiv(K, BK)):
        k = block * BK + rk
        xv = tl.load(
            x_ptr + row * sx0 + k * sx1,
            mask=k < K,
            other=0,
        ).to(tl.float32)
        wv = tl.load(
            w_ptr + col[:, None] * sw0 + k[None, :] * sw1,
            mask=(col[:, None] < N) & (k[None, :] < K),
            other=0,
        ).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    tl.store(y_ptr + row * N + col, acc, mask=col < N)


@triton.jit
def _single_token_gemv(
    x_ptr,
    w_ptr,
    y_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    SX: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    BK: tl.constexpr,
):
    col = tl.program_id(0)
    k = tl.arange(0, BK)
    x = tl.load(x_ptr + k * SX, mask=k < K, other=0).to(tl.float32)
    w = tl.load(w_ptr + col * SW0 + k * SW1, mask=k < K, other=0).to(tl.float32)
    value = tl.sum(x * w, axis=0)
    tl.store(y_ptr + col, value)


@triton.jit
def _small_router(
    x_ptr,
    w_ptr,
    y_ptr,
    M: tl.constexpr,
    K: tl.constexpr,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    BK: tl.constexpr,
):
    expert = tl.program_id(0)
    k = tl.arange(0, BK)
    w = tl.load(w_ptr + expert * K + k, mask=k < K, other=0).to(tl.float32)
    for row in range(M):
        x = tl.load(x_ptr + row * SX0 + k * SX1, mask=k < K, other=0).to(tl.float32)
        value = tl.sum(w * x, axis=0)
        tl.store(y_ptr + row * 256 + expert, value)


@triton.jit
def _bf16_matmul(
    x_ptr,
    w_ptr,
    y_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for block in range(tl.cdiv(K, BK)):
        k = block * BK + rk
        a = tl.load(
            x_ptr + rows[:, None] * SX0 + k[None, :] * SX1,
            mask=(rows[:, None] < M) & (k[None, :] < K),
            other=0,
        )
        b = tl.load(
            w_ptr + cols[:, None] * SW0 + k[None, :] * SW1,
            mask=(cols[:, None] < N) & (k[None, :] < K),
            other=0,
        )
        acc += tl.dot(a, tl.trans(b))
    tl.store(
        y_ptr + rows[:, None] * N + cols[None, :],
        acc,
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )


def _matmul(x: torch.Tensor, w: torch.Tensor, n: int) -> torch.Tensor:
    m, k = x.shape
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    bm, bn = (16, 16) if m <= 32 else (32, 64)
    _bf16_matmul[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
        x,
        w,
        out,
        m,
        n,
        k,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        BM=bm,
        BN=bn,
        BK=128,
        num_warps=4,
        num_stages=3,
    )
    return out


def _gemv(x: torch.Tensor, w: torch.Tensor, n: int) -> torch.Tensor:
    m, k = x.shape
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    _small_batch_gemv[(m, triton.cdiv(n, 4))](
        x,
        w,
        out,
        m,
        n,
        k,
        x.stride(0),
        x.stride(1),
        w.stride(0),
        w.stride(1),
        BN=4,
        BK=512,
        num_warps=4,
    )
    return out


def _single_gemv(x: torch.Tensor, w: torch.Tensor, n: int) -> torch.Tensor:
    k = x.shape[1]
    out = torch.empty((1, n), device=x.device, dtype=torch.bfloat16)
    _single_token_gemv[(n,)](
        x,
        w,
        out,
        n,
        k,
        x.stride(1),
        w.stride(0),
        w.stride(1),
        BK=triton.next_power_of_2(k),
        num_warps=4,
    )
    return out


def prepare(weights: Weights):
    state = {name: w.contiguous() for name, w in weights.items()}
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        state[name + "_t"] = state[name].transpose(0, 1).contiguous()
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    state["router_hi_t"] = hi.t().contiguous()
    state["router_lo_t"] = lo.t().contiguous()
    return state


def kernel_fn(data: Inputs, state):
    x, layer = data["x"], data["config"]["layer"]
    if layer == "router" and x.shape[0] <= ROUTER_FP32_MAX_TOKENS:
        out = torch.empty((x.shape[0], 256), device=x.device, dtype=torch.float32)
        _small_router[(256,)](
            x,
            state["router"],
            out,
            x.shape[0],
            x.shape[1],
            x.stride(0),
            x.stride(1),
            BK=triton.next_power_of_2(x.shape[1]),
            num_warps=4,
        )
        return out
    if layer != "router":
        if x.shape[0] == 1:
            return _single_gemv(x, state[layer], data["config"]["n"])
        return torch.mm(x, state[layer + "_t"][:, : data["config"]["n"]])
    if x.shape[0] <= ROUTER_FP32_MAX_TOKENS:
        return F.linear(x.float(), state["router"])
    acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
    acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
    return acc
