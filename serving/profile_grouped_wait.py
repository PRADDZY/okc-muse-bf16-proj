"""Sample the S037 FC1-to-FC2 wait from a separate diagnostic build.

The clocks cover each CTA's TMA producer warp and measure GPU cycles. Timing
and memory-traffic comparisons use the original build because counters and
clock reads can change the instrumented kernel's behavior.
"""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory


STAT_FIELDS = (
    "fc2_tiles",
    "blocked_fc2_tiles",
    "wait_cycles",
    "max_tile_wait_cycles",
    "producer_cycles",
)
VARIANTS = {"auto": 0, "single": 1, "pair": 2}
HEADER = "moe/nvfp4_w4a16_sm90.cuh"
PROFILE_NAMESPACE = "nvfp4_w4a16_wait_profile"


def _replace(source, before, after, count=1):
    if source.count(before) != count:
        raise ValueError(f"Expected {count} anchors for {before!r} in the S037 header")
    return source.replace(before, after)


def instrument_source(source):
    """Keep the original data paths and add clocks to both producer warp loops."""
    source = _replace(
        source,
        "namespace sglang::nvfp4_w4a16_sm90 {",
        f"namespace sglang::{PROFILE_NAMESPACE} {{",
    )
    source = _replace(
        source, "    const Shape S) {", "    const Shape S, uint64_t* stats) {", count=2
    )
    source = _replace(
        source,
        "      uint32_t gch = 0;",
        "      const uint64_t producer_begin = lane == 0 ? clock64() : 0;\n"
        "      uint64_t wait_cycles = 0, max_wait_cycles = 0;\n"
        "      unsigned fc2_tiles = 0, blocked_tiles = 0;\n"
        "      uint32_t gch = 0;",
        count=2,
    )
    for index in ("jt", "o.jt"):
        acquire = f"ld_acquire(&cnt1[{index}])"
        source = _replace(
            source,
            f"          while ({acquire} < S.RB1)\n            __nanosleep(128);",
            "          const uint64_t wait_begin = lane == 0 ? clock64() : 0;\n"
            f"          int ready = {acquire};\n"
            "          const bool blocked = ready < S.RB1;\n"
            "          while (ready < S.RB1) {\n"
            "            __nanosleep(128);\n"
            f"            ready = {acquire};\n"
            "          }\n"
            "          if (lane == 0) {\n"
            "            ++fc2_tiles;\n"
            "            if (blocked) {\n"
            "              ++blocked_tiles;\n"
            "              const uint64_t elapsed = clock64() - wait_begin;\n"
            "              wait_cycles += elapsed;\n"
            "              if (elapsed > max_wait_cycles) max_wait_cycles = elapsed;\n"
            "            }\n"
            "          }",
        )
    stats_write = (
        "      if (lane == 0) {\n"
        "        uint64_t* row = stats + 5 * blockIdx.x;\n"
        "        row[0] = fc2_tiles;\n"
        "        row[1] = blocked_tiles;\n"
        "        row[2] = wait_cycles;\n"
        "        row[3] = max_wait_cycles;\n"
        "        row[4] = clock64() - producer_begin;\n"
        "      }\n"
    )
    for copier in (
        "    } else {  // copy-out warps (copy_out); the first of them is also the scheduler\n",
        "    } else {\n      const int ct = tid - (NC + 32);\n",
    ):
        source = _replace(source, copier, stats_write + copier)
    source = _replace(
        source,
        "    int64_t ctas) {\n  using namespace host;",
        "    int64_t ctas, tvm::ffi::TensorView wait_stats) {\n  using namespace host;",
    )
    source = _replace(
        source,
        "  if (pair) {\n    runtime::set_max_dynamic_smem_per_device<pair_k>",
        "  auto* stats = static_cast<uint64_t*>(wait_stats.data_ptr());\n"
        "  RuntimeCheck(wait_stats.size(0) == grid && wait_stats.size(1) == 5,\n"
        "               \"wait statistics tensor size mismatch\");\n"
        "  if (pair) {\n    runtime::set_max_dynamic_smem_per_device<pair_k>",
    )
    return _replace(
        source, "(const int64_t*)ord, S);", "(const int64_t*)ord, S, stats);", count=2
    )


@lru_cache(maxsize=1)
def _profile_module():
    import sglang.kernels.jit
    from sglang.kernels.jit.utils import load_jit
    from sglang.kernels.jit.utils.wgmma_rs_hazard import CHECK_VERSION, require_no_rs_wgmma_hazard

    header = Path(sglang.kernels.jit.__file__).resolve().parent / "csrc" / HEADER
    source = instrument_source(header.read_text(encoding="utf-8"))
    tag = sha256(source.encode()).hexdigest()[:16]
    with TemporaryDirectory(prefix="okc-s037-waits-") as directory:
        instrumented = Path(directory) / "nvfp4_w4a16_wait_profile.cuh"
        instrumented.write_text(source, encoding="utf-8")
        return load_jit(
            "nvfp4_w4a16_wait_profile", tag, f"rs-check-{CHECK_VERSION}",
            cuda_files=[str(instrumented)],
            cuda_wrappers=[("run", f"{PROFILE_NAMESPACE}::run")],
            post_build=require_no_rs_wgmma_hazard,
        )


def sample_waits(x, ids, experts, *, variant="auto", ctas=0):
    """Synchronously sample each CTA and require exact agreement with S037."""
    import torch
    from sglang.kernels.ops.moe.nvfp4_w4a16_sm90 import nvfp4_w4a16_sm90_moe

    tokens, hidden = x.shape
    routes = ids.numel()
    if (
        not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous()
        or ids.ndim != 2 or ids.shape[0] != tokens or ids.dtype != torch.int32
        or x.device != ids.device or not ids.is_contiguous() or not routes
    ):
        raise ValueError("Expected nonempty contiguous BF16 inputs and int32 route IDs on CUDA")
    intermediate = experts.intermediate
    num_experts = experts.gs13.numel()
    sm_count = torch.cuda.get_device_properties(x.device).multi_processor_count
    grid = min(ctas, sm_count) if ctas > 0 else sm_count
    pair = variant == "pair" or (
        variant == "auto" and routes >= 16384
        and intermediate % 256 == 0 and hidden % 512 == 0
    )
    if pair:
        grid &= ~1
    device = x.device
    output = torch.empty((routes, hidden), dtype=torch.bfloat16, device=device)
    stats = torch.empty((grid, len(STAT_FIELDS)), dtype=torch.int64, device=device)
    with torch.cuda.device(device):
        _profile_module().run(
            x, ids, experts.w13, experts.w2, experts.gs13, experts.gs2,
            torch.empty(9 * num_experts + 68 + routes // 128, dtype=torch.int32, device=device),
            torch.empty(routes, dtype=torch.int64, device=device),
            torch.empty_like(output),
            torch.empty((routes, intermediate), dtype=torch.bfloat16, device=device),
            output, None, None, 1.0, VARIANTS[variant], ctas, stats,
        )
        reference = nvfp4_w4a16_sm90_moe(x, ids, experts, variant=variant, ctas=ctas)
        if not torch.equal(output, reference):
            raise RuntimeError("Wait-profile outputs differ from the uninstrumented operator")

    rows = [dict(zip(STAT_FIELDS, values)) for values in stats.tolist()]
    total_cycles = sum(row["producer_cycles"] for row in rows)
    if any(
        not 0 <= row["max_tile_wait_cycles"] <= row["wait_cycles"] <= row["producer_cycles"]
        or not 0 <= row["blocked_fc2_tiles"] <= row["fc2_tiles"]
        or row["producer_cycles"] <= 0
        for row in rows
    ):
        raise RuntimeError("Inconsistent NVFP4 producer timing counters")
    return {
        "kernel": "pair" if pair else "single",
        "exact_output": True,
        "wait_fraction": sum(row["wait_cycles"] for row in rows) / total_cycles,
        "ctas": rows,
    }
