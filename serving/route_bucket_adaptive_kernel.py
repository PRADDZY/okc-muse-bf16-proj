"""Parent-aware Marlin tiles packed in one GPU launch, without host count reads."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(Ids, RoutesSmall, ExpertsSmall, MetaSmall, RoutesLarge, ExpertsLarge,
          MetaLarge, ROUTES: tl.constexpr, EXPERTS: tl.constexpr,
          SMALL: tl.constexpr, LARGE: tl.constexpr, BLOCK: tl.constexpr,
          BINS: tl.constexpr, PAD_BLOCK: tl.constexpr):
    expert = tl.program_id(0)
    row = tl.arange(0, BLOCK)
    owner = tl.load(Ids + row, row < ROUTES, other=-1)
    valid = (row < ROUTES) & (owner >= 0) & (owner < EXPERTS)
    bins = tl.where(valid, owner, EXPERTS)
    counts = tl.histogram(bins, BINS)
    e = tl.arange(0, BINS)
    nsmall = tl.where((e < EXPERTS) & (counts > 0) & (counts <= 16),
                      tl.cdiv(counts, SMALL) * SMALL, 0)
    nlarge = tl.where((e < EXPERTS) & (counts > 16),
                      tl.cdiv(counts, LARGE) * LARGE, 0)
    startsmall = tl.sum(tl.where(e < expert, nsmall, 0), 0)
    startlarge = tl.sum(tl.where(e < expert, nlarge, 0), 0)
    live = valid & (owner == expert)
    count = tl.sum(live.to(tl.int32), 0)
    rank = tl.cumsum(live.to(tl.int32), 0) - 1
    pad = tl.arange(0, PAD_BLOCK)
    if count > 0 and count <= 16:
        padded = tl.cdiv(count, SMALL) * SMALL
        tl.store(RoutesSmall + startsmall + rank, row, live)
        tl.store(RoutesSmall + startsmall + count + pad, ROUTES, pad < padded - count)
        tl.store(ExpertsSmall + startsmall // SMALL + row, expert, row < padded // SMALL)
    elif count > 16:
        padded = tl.cdiv(count, LARGE) * LARGE
        tl.store(RoutesLarge + startlarge + rank, row, live)
        # Separate padding lanes cover non-power-of-two tiles, including 48.
        tl.store(RoutesLarge + startlarge + count + pad, ROUTES, pad < padded - count)
        tl.store(ExpertsLarge + startlarge // LARGE + row, expert, row < padded // LARGE)
    if expert == 0:
        tl.store(MetaSmall, tl.sum(nsmall, 0))
        tl.store(MetaSmall + 1, 0)
        tl.store(MetaLarge, tl.sum(nlarge, 0))
        tl.store(MetaLarge + 1, 0)


def marlin_route_buckets(local_ids, num_local_experts, parent_tile):
    """Use parent-compatible tiles; actual counts choose <=16 or >16 bucket.

    Every program reads the route vector once and forms its own histogram;
    work is O(experts * routes), with no experts-by-routes-by-experts tensor.
    Separate GEMM calls retain disjoint original output slots.
    """
    routes = local_ids.numel()
    if (not local_ids.is_cuda or local_ids.dtype != torch.int32
            or not local_ids.is_contiguous() or not 1 <= num_local_experts <= 64
            or not 1 <= routes <= 8192 or parent_tile not in (8, 16, 32, 48, 64)):
        raise ValueError('unsupported Marlin route-bucket geometry')
    small, large = min(parent_tile, 16), max(parent_tile, 32)
    tables = []
    for tile in (small, large):
        capacity = triton.cdiv(routes + num_local_experts * (tile - 1), tile) * tile
        sorted_routes = torch.empty(capacity, device=local_ids.device, dtype=torch.int32)
        block_experts = torch.empty(capacity // tile, device=local_ids.device, dtype=torch.int32)
        metadata = torch.empty(2, device=local_ids.device, dtype=torch.int32)
        tables.append((tile, sorted_routes, block_experts, metadata))
    _pack[(num_local_experts,)](local_ids, *tables[0][1:], *tables[1][1:],
        routes, num_local_experts, small, large, triton.next_power_of_2(max(routes, 32)),
        triton.next_power_of_2(num_local_experts + 1), triton.next_power_of_2(large), num_warps=4)
    return tables
