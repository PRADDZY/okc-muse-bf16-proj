"""Stable two-tile routing tables for bounded expert-parallel Marlin batches.

This source is exported under sglang/kernels/ops/moe. It retains original route
indices, so separate GEMM calls write disjoint rows of one shared output tensor.
No host read of expert counts or data-dependent graph dispatch is required.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _histogram(Ids, Counts, ROUTES: tl.constexpr, EXPERTS: tl.constexpr,
               BLOCK: tl.constexpr, BINS: tl.constexpr):
    row = tl.arange(0, BLOCK)
    owner = tl.load(Ids + row, row < ROUTES, other=-1)
    owner = tl.where((owner >= 0) & (owner < EXPERTS), owner, EXPERTS)
    counts = tl.histogram(owner, BINS)
    expert = tl.arange(0, BINS)
    tl.store(Counts + expert, counts, expert < EXPERTS)


@triton.jit
def _pack(Ids, Counts, Routes16, Experts16, Meta16, Routes32, Experts32,
          Meta32, ROUTES: tl.constexpr, EXPERTS: tl.constexpr,
          BLOCK: tl.constexpr, EXPERT_BLOCK: tl.constexpr):
    expert = tl.program_id(0)
    e = tl.arange(0, EXPERT_BLOCK)
    counts = tl.load(Counts + e, e < EXPERTS, other=0)
    small = (counts > 0) & (counts <= 16)
    n16 = tl.where(small, 16, 0)
    n32 = tl.where(counts > 16, tl.cdiv(counts, 32) * 32, 0)
    start16 = tl.sum(tl.where(e < expert, n16, 0), 0)
    start32 = tl.sum(tl.where(e < expert, n32, 0), 0)
    count = tl.load(Counts + expert)
    row = tl.arange(0, BLOCK)
    owner = tl.load(Ids + row, row < ROUTES, other=-1)
    live = (row < ROUTES) & (owner == expert)
    rank = tl.cumsum(live.to(tl.int32), 0) - 1
    if count > 0 and count <= 16:
        tl.store(Routes16 + start16 + rank, row, live)
        tl.store(Routes16 + start16 + row, ROUTES, (row >= count) & (row < 16))
        tl.store(Experts16 + start16 // 16, expert)
    elif count > 16:
        padded = tl.cdiv(count, 32) * 32
        tl.store(Routes32 + start32 + rank, row, live)
        tl.store(Routes32 + start32 + row, ROUTES, (row >= count) & (row < padded))
        tl.store(Experts32 + start32 // 32 + row, expert, row < padded // 32)
    if expert == 0:
        tl.store(Meta16, tl.sum(n16, 0))
        tl.store(Meta16 + 1, 0)
        tl.store(Meta32, tl.sum(n32, 0))
        tl.store(Meta32 + 1, 0)


def marlin_route_buckets(local_ids, num_local_experts):
    """Return (tile, sorted routes, block experts, extent pair) for both tiles.

    Invalid/inactive routes are omitted; the caller's finalizer must mask them.
    Every valid local route occurs exactly once, at its original output index.
    """
    routes = local_ids.numel()
    if (not local_ids.is_cuda or local_ids.dtype != torch.int32
            or not local_ids.is_contiguous() or not 1 <= num_local_experts <= 64
            or not 1 <= routes <= 8192):
        raise ValueError("unsupported Marlin route-bucket geometry")
    counts = torch.empty(num_local_experts, device=local_ids.device, dtype=torch.int32)
    tables = []
    for tile in (16, 32):
        capacity = triton.cdiv(routes + num_local_experts * (tile - 1), tile) * tile
        sorted_routes = torch.empty(capacity, device=local_ids.device, dtype=torch.int32)
        block_experts = torch.empty(capacity // tile, device=local_ids.device, dtype=torch.int32)
        metadata = torch.empty(2, device=local_ids.device, dtype=torch.int32)
        tables.append((tile, sorted_routes, block_experts, metadata))
    block = triton.next_power_of_2(max(routes, 32))
    _histogram[(1,)](local_ids, counts, routes, num_local_experts,
                     block, triton.next_power_of_2(num_local_experts + 1), num_warps=4)
    _pack[(num_local_experts,)](local_ids, counts, *tables[0][1:], *tables[1][1:],
        routes, num_local_experts, block, triton.next_power_of_2(num_local_experts),
        num_warps=4)
    return tables
