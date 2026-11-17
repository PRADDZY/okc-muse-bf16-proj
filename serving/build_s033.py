"""S029b descendant: one CTA plans and gathers a bounded small route set."""
from functools import lru_cache
import json

from serving import build_candidates as build
from serving import compose_foundations as compose
from serving.common import ROOT, write_json

NAME = "S033-small-front-gather"
PARENT = "S029b-hopper-grouped-deps"
PARENT_SHA = "cb10cc4d8792708319f4c398b5640e55f320b6d02780a7c248473e63272a5193"
KERNEL = "python/sglang/kernels/jit/csrc/moe/nvfp4_w4a16_sm90.cuh"
OP = "python/sglang/kernels/ops/moe/nvfp4_w4a16_sm90.py"
STAGED = ROOT / "private/s033-source"


def kernel_source(source):
    # Reuse the exact planner and row copy bodies in both launch paths.
    start = source.index("__global__ void __launch_bounds__(1024) front_small_k(")
    end = source.index("// The routed rows of x", start)
    front = source[start:end]
    helper = front.replace("__global__ void __launch_bounds__(1024) front_small_k(",
                           "__device__ __forceinline__ void front_small(", 1)
    helper = helper.replace("    int meta_words) {\n  extern __shared__ int sh[];",
                            "    int meta_words, int* sh) {", 1)
    wrapper = '''__global__ void __launch_bounds__(1024) front_small_k(
    const int* ids, int R, int E, int rb1, int rb2,
    int64_t* order, int* meta, int meta_words) {
  extern __shared__ int sh[];
  front_small(ids, R, E, rb1, rb2, order, meta, meta_words, sh);
}
'''
    source = source[:start] + helper + wrapper + source[end:]
    start = source.index("__global__ void __launch_bounds__(256) gather_k(")
    body = source.index("  const int n = meta[m_start(E)", start)
    end = source.index("// out[t] = scale", body)
    original = source[start:end]
    helper = original[:original.index("  GDC_WAIT();")].replace(
        "__global__ void __launch_bounds__(256) gather_k(",
        "__device__ __forceinline__ void gather_rows(", 1) + source[body:end]
    wrapper = original[:original.index("  const int n = meta[m_start(E)")]
    wrapper += "  gather_rows(x, order, meta, E, R, a, y, H, topk);\n}\n\n"
    fused = '''// A small byte-bounded copy can share the route planner's CTA.
// The barrier publishes scatter's order/meta stores before any row is read.
__global__ void __launch_bounds__(1024) front_gather_k(
    const int* ids, int R, int E, int rb1, int rb2,
    int64_t* order, int* meta, int meta_words,
    const uint32_t* x, uint4* a, uint4* y, int H, int topk) {
  extern __shared__ int sh[];
  front_small(ids, R, E, rb1, rb2, order, meta, meta_words, sh);
  __syncthreads();
  if constexpr (NVFP4_MOE_DEBUG_DELAY_NS > 0) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    debug_delay();
  }
  gather_rows(x, order, meta, E, R, a, y, H, topk);
}

'''
    source = source[:start] + helper + wrapper + fused + source[end:]
    source = build.replace_once(source,
        "inline constexpr int64_t kSmallRoutes = 1024;",
        "inline constexpr int64_t kSmallRoutes = 1024;\n"
        "// Bound serial CTA work by both route count and total BF16 row bytes.\n"
        "inline constexpr int64_t kFrontGatherMaxRoutes = 32;\n"
        "inline constexpr int64_t kFrontGatherMaxBytes = 64 * 1024;")
    debug_start = source.index("  if constexpr (NVFP4_MOE_DEBUG_DELAY_NS > 0) {  // test builds: rows read")
    debug_end = source.index("  LaunchKernel((int)std::min<int64_t>(2048, r), 256, dev)", debug_start)
    debug = source[debug_start:debug_end]
    source = source[:debug_start] + source[debug_end:]
    source = build.replace_once(source,
        "  if (r <= kSmallRoutes) {\n",
        debug + '''  const bool fuse_front_gather = r <= kFrontGatherMaxRoutes && r * h * 2 <= kFrontGatherMaxBytes;
  if (fuse_front_gather) {
    // Keep the ordinary upstream dependency: mapped ids must already be ready.
    LaunchKernel(1, std::max(pb, 256), dev, plan_smem)(
        front_gather_k, ids, Ri, Ei, RB1, RB2, ord, m, (int)meta.size(0),
        static_cast<const uint32_t*>(x.data_ptr()), static_cast<uint4*>(a.data_ptr()),
        out.has_value() ? nullptr : static_cast<uint4*>(y.data_ptr()), (int)h, (int)topk);
  } else if (r <= kSmallRoutes) {
''')
    source = build.replace_once(source,
        "  LaunchKernel((int)std::min<int64_t>(2048, r), 256, dev)\n",
        "  if (!fuse_front_gather) LaunchKernel((int)std::min<int64_t>(2048, r), 256, dev)\n")
    return source


def plan():
    parent = compose.load_artifact(ROOT / "candidates" / PARENT,
                                  lru_cache(maxsize=None)(compose.read_base_source))
    if parent.manifest['patch_sha256'] != PARENT_SHA:
        raise ValueError("S029b source identity changed")
    sources = dict(parent.sources)
    sources[KERNEL] = kernel_source(sources[KERNEL])
    sources[OP] = build.replace_once(sources[OP],
        '"nvfp4_w4a16_sm90_marlin_v1_deps1",',
        '"nvfp4_w4a16_sm90_marlin_v1_small_front_gather",')
    return parent, sources


def main():
    target = ROOT / 'candidates' / NAME
    if target.exists():
        raise ValueError("Preserve existing S033 artifact")
    parent, sources = plan()
    for relative, source in sources.items():
        path = STAGED / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding='utf-8', newline='\n')
    build.export(NAME, 'grouped_front_gather', sources)
    manifest = json.loads((target / 'manifest.json').read_text())
    manifest.update(comparison_parent={'candidate': PARENT, 'patch_sha256': PARENT_SHA},
        changed_from_parent=[KERNEL, OP], promotion_eligible=False,
        mechanism='Fuse existing route planner and exact row gather in one CTA for <=32 routes and <=64KiB rows',
        numerical_policy='Bitwise unchanged gather and GEMM arithmetic; exact parent comparison required',
        attempt_budget={'measured_candidates': 1, 'identified_bug_repairs': 1,
                        'stop': 'Reject if M1 gains do not repeat or any material active-stage regression appears'},
        benchmark_protocol={'fresh_processes': 2, 'paired_blocks': 30, 'minimum_member_ms': 20,
                            'scope': 'complete local MoE + enclosing router; not full serving'})
    write_json(target / 'manifest.json', manifest)
    (target / 'flags').write_bytes(parent.flags)
    (target / 'README.md').write_text('''# S033: byte-bounded route-plan/gather fusion

Source-only descendant of exact S029b. One ordinary upstream-dependent CTA
plans routes, synchronizes after scatter, then performs the original row copy
and remote-output zeroing. It removes the separate gather launch only for
at most 32 routes and 64 KiB total BF16 row bytes. The persistent GEMM keeps
its existing downstream dependency wait. Larger calls retain both kernels.

No GEMM arithmetic, packing, reduction, expert map, finalizer, weights or launch
flags change. All inputs remain live on every replay. The byte bound is generic
and fixed before timing; no workload identity or host route-count read is used.

Validate exact graph/eager results against S029b for local, mixed, concentrated
and remote routing; cross both route/byte boundaries and mutated replays;
profile the removed launch. One candidate, with one identified-bug repair at
most. Require repeatable M1 gain and unchanged larger complete stages. No
official score or submission is authorized by source tests alone.
''', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
