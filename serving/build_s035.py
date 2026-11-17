"""S034 descendant: full-K 128-row MoE tiles for small route sets.

One readable CUDA header is compiled at 256 rows (the inherited path) or 128
rows. Both variants consume the same packed 256-row checkpoint representation.
The builder performs no GPU, network, official request or parent mutation.
"""
from functools import lru_cache
import json

from serving import build_candidates as build
from serving import compose_foundations as compose
from serving.common import ROOT, write_json

NAME = "S035-small-row128"
FAMILY = "grouped_row128"
PARENT = "S034-grouped-fa3-reuse"
PARENT_SHA = "8e56ac729ac956684110f95bd9f97a6c55d02c993cd914018f329f6d5d8f9684"
KERNEL = "python/sglang/kernels/jit/csrc/moe/nvfp4_w4a16_sm90.cuh"
OP = "python/sglang/kernels/ops/moe/nvfp4_w4a16_sm90.py"
STAGED = ROOT / "private/s035-source"


def kernel_source(source):
    source = build.replace_once(source,
        "constexpr int NW = 8, UNIT2 = 576;       // consumer warps; bytes per 16-row x 64-k weight unit\n"
        "constexpr int WB2 = NW * 2 * UNIT2;      // weight bytes per 64-k chunk of a 256-row tile (9216)\n"
        "constexpr int WROWS = WB2 / 512;         // the same in 512B rows of the weight tensor maps (18)",
        """// Only task ownership changes. The packed representation always uses 256-row
// blocks, and every output retains the complete original K accumulation order.
#ifndef NVFP4_MOE_OUTPUT_ROWS
#define NVFP4_MOE_OUTPUT_ROWS 256
#endif
constexpr int OUTPUT_ROWS = NVFP4_MOE_OUTPUT_ROWS;
static_assert(OUTPUT_ROWS == 128 || OUTPUT_ROWS == 256);
constexpr int PACKED_ROWS = 256, ROW_SPLIT = PACKED_ROWS / OUTPUT_ROWS;
constexpr int NW = OUTPUT_ROWS / 32, UNIT2 = 576;
constexpr int WB2 = NW * 2 * UNIT2;
constexpr int WROWS = WB2 / 512;
constexpr int PACKED_WROWS = 16 * UNIT2 / 512;  // 18 physical rows per K chunk
// Keep the original stage allocation and register caps in both variants.
// This change makes no claim of two resident CTAs per SM.
inline int64_t configured_row_block() { return OUTPUT_ROWS; }""")
    source = build.replace_once(source,
        "  int RB1, RB2;  // 256-row blocks per expert: GEMM1 (2 I / 256), GEMM2 (H / 256)",
        "  int RB1, RB2;  // logical OUTPUT_ROWS blocks; packed weights remain 256-row blocks")
    source = build.replace_once(source,
        "// gate and up rows, writes its 128 intermediate columns and then releases the row block to GEMM2's TMA reads (cnt1);\n"
        "// GEMM2 writes each token's 256 output columns to its route's row.",
        "// gate and up rows, writes OUTPUT_ROWS / 2 intermediate columns and releases the row block to GEMM2 (cnt1);\n"
        "// GEMM2 writes each token's OUTPUT_ROWS output columns to its route's row.")
    source = build.replace_once(source,
        "// (warp / 4) * 64 + (warp % 4) * 16 (+ 8), up the same + 128 (block 1 holds the up rows of block 0's gate rows); GEMM2",
        "// (warp / 4) * 64 + (warp % 4) * 16 (+ 8), up the same + OUTPUT_ROWS / 2; GEMM2")
    source = build.replace_once(source,
        "// ---- the persistent GEMM kernel. Warp roles: 8 consumer warps (two warpgroups) decode and multiply; warp NW is the",
        "// ---- persistent GEMM: NW consumer warps (one or two warpgroups) decode and multiply; warp NW is the")

    # The complete consumer arithmetic is retained. One 4-warp group owns a
    # packed half: 64 gate + 64 up rows for FC1, or 128 output rows for FC2.
    source = build.replace_once(source,
        "for (int i = ct; i < nv * 16; i += 96) {\n"
        "      const int tok = i >> 4, c8 = (i & 15) * 8;",
        "for (int i = ct; i < nv * (OUTPUT_ROWS / 16); i += 96) {\n"
        "      const int tok = i / (OUTPUT_ROWS / 16), c8 = (i % (OUTPUT_ROWS / 16)) * 8;")
    source = build.replace_once(source,
        "obuf + tok * ST + 128 + c8", "obuf + tok * ST + OUTPUT_ROWS / 2 + c8")
    source = build.replace_once(source,
        "(row0 + tok) * S.I + rb * 128 + c8",
        "(row0 + tok) * S.I + rb * (OUTPUT_ROWS / 2) + c8")
    source = build.replace_once(source,
        "for (int i = ct; i < nv * 32; i += 96) {\n"
        "      const int tok = i >> 5, c8 = (i & 31) * 8;",
        "for (int i = ct; i < nv * (OUTPUT_ROWS / 8); i += 96) {\n"
        "      const int tok = i / (OUTPUT_ROWS / 8), c8 = (i % (OUTPUT_ROWS / 8)) * 8;")
    source = build.replace_once(source,
        "(size_t)zs[tok] * S.H + rb * 256 + c8",
        "(size_t)zs[tok] * S.H + rb * OUTPUT_ROWS + c8")
    source = build.replace_once(source,
        "(mode == 1 ? 128 * b + (warp / 4) * 64 : 64 * b + (warp / 4) * 128)",
        "(mode == 1 ? (OUTPUT_ROWS / 2) * b + (warp / 4) * 64 : 64 * b + (warp / 4) * 128)")

    # Logical rb128 selects one contiguous 9-row half from every physical
    # 18-row K chunk. Consecutive K chunks still have the original 18-row stride.
    source = build.replace_once(source,
        "const int wr0 = ((e * RBm + rb) * C) * WROWS;",
        "const int wr0 = ((e * RBm + rb) / ROW_SPLIT * C) * PACKED_WROWS\n"
        "                       + (rb % ROW_SPLIT) * WROWS;")
    start = source.index("__global__ void __launch_bounds__((NW + 4) * 32, 1) grouped_k(")
    end = source.index("// grouped_k on clusters of two CTAs", start)
    grouped = source[start:end]
    for offset in ("(c + j)", "(c + s)", "c"):
        grouped = build.replace_once(grouped,
            f"wr0 + {offset} * WROWS", f"wr0 + {offset} * PACKED_WROWS")
    source = source[:start] + grouped + source[end:]

    # The inherited pair kernel remains byte-identical in the 256-row build.
    # It is absent from the 128-row build, where no cluster path is permitted.
    pair_start = source.index("// grouped_k on clusters of two CTAs")
    pair_end = source.index("// ---- route list kernels ----", pair_start)
    source = (source[:pair_start] + "#if NVFP4_MOE_OUTPUT_ROWS == 256\n"
              + source[pair_start:pair_end] + "#endif\n\n" + source[pair_end:])
    source = build.replace_once(source,
        "const int RB1 = (int)(2 * i / 256), RB2 = (int)(h / 256), C1 = (int)(h / 64), C2 = (int)(i / 64);\n"
        "  TensorMatcher({e, RB1, C1, 16, 576})",
        "const int RB1 = (int)(2 * i / OUTPUT_ROWS), RB2 = (int)(h / OUTPUT_ROWS);\n"
        "  const int C1 = (int)(h / 64), C2 = (int)(i / 64);\n"
        "  TensorMatcher({e, RB1 / ROW_SPLIT, C1, 16, 576})")
    source = build.replace_once(source,
        "TensorMatcher({e, RB2, C2, 16, 576})",
        "TensorMatcher({e, RB2 / ROW_SPLIT, C2, 16, 576})")
    source = build.replace_once(source,
        "const bool pair_ok = RB1 % 2 == 0 && RB2 % 2 == 0;",
        "const bool pair_ok = OUTPUT_ROWS == 256 && RB1 % 2 == 0 && RB2 % 2 == 0;")
    source = build.replace_once(source,
        'RuntimeCheck(!pair || pair_ok, "nvfp4_w4a16_sm90: CTA pairs need an even number of 256-row blocks in both GEMMs");',
        'RuntimeCheck(!pair || pair_ok, "nvfp4_w4a16_sm90: CTA pairs need the 256-row variant and even row-block counts");')
    source = build.replace_once(source,
        "  if (pair) {\n    runtime::set_max_dynamic_smem_per_device<pair_k>",
        "#if NVFP4_MOE_OUTPUT_ROWS == 256\n"
        "  if (pair) {\n    runtime::set_max_dynamic_smem_per_device<pair_k>")
    source = build.replace_once(source,
        "  } else {  // programmatic dependent launch: the prologue overlaps the gather's tail\n",
        "  } else\n#endif\n"
        "  {  // programmatic dependent launch: the prologue overlaps the gather's tail\n")
    return source


def op_source(source):
    source = build.replace_once(source,
        "def _module(debug_delay_ns: int = 0) -> Module:",
        "def _module(debug_delay_ns: int = 0, row_block: int = 256) -> Module:")
    source = build.replace_once(source,
        '    return load_jit(\n        "nvfp4_w4a16_sm90_marlin_v1_deps1",\n        str(debug_delay_ns),',
        '    if row_block not in (128, 256):\n'
        '        raise ValueError("row_block must be 128 or 256")\n'
        '    flags = [f"-DNVFP4_MOE_OUTPUT_ROWS={row_block}"]\n'
        '    if debug_delay_ns:\n'
        '        flags.append(f"-DNVFP4_MOE_DEBUG_DELAY_NS={debug_delay_ns}")\n'
        '    return load_jit(\n        "nvfp4_w4a16_sm90_marlin_v1_row128",\n'
        '        str(debug_delay_ns),\n        str(row_block),')
    source = build.replace_once(source,
        '        cuda_wrappers=[("run", "nvfp4_w4a16_sm90::run")],\n'
        '        extra_cuda_cflags=[f"-DNVFP4_MOE_DEBUG_DELAY_NS={debug_delay_ns}"]\n'
        '        if debug_delay_ns\n        else [],',
        '        cuda_wrappers=[("run", "nvfp4_w4a16_sm90::run"),\n'
        '                       ("configured_row_block", "nvfp4_w4a16_sm90::configured_row_block")],\n'
        '        extra_cuda_cflags=flags,')
    source = build.replace_once(source,
        "\ndef nvfp4_w4a16_sm90_moe(\n",
        "\ndef _row_block_for_routes(routes: int, variant: str) -> int:\n"
        "    # Fixed, shape-general small-call boundary; never inspect route values\n"
        "    # on the host. Explicit cluster requests retain the 256-row kernel.\n"
        "    return 128 if routes <= 64 and variant != \"pair\" else 256\n\n\n"
        "def nvfp4_w4a16_sm90_moe(\n")
    source = build.replace_once(source,
        "    _module(debug_delay_ns).run(\n",
        "    _module(debug_delay_ns, _row_block_for_routes(R, variant)).run(\n")
    return source


def plan():
    parent = compose.load_artifact(ROOT / "candidates" / PARENT,
                                  lru_cache(maxsize=None)(compose.read_base_source))
    if parent.manifest["patch_sha256"] != PARENT_SHA:
        raise ValueError("Pinned S034 identity changed")
    sources = dict(parent.sources)
    sources[KERNEL] = kernel_source(sources[KERNEL])
    sources[OP] = op_source(sources[OP])
    return parent, sources


README = """# S035: 128-row grouped MoE tasks for small calls

Source-only descendant of exact S034; no measured improvement yet. A single
readable CUDA header is compiled at 128 or 256 output rows. Calls with at most
64 routes use 128 rows; larger calls and explicit CTA-pair requests use 256.
The fixed boundary is not changed after observing the experiment's results.

Each 128-row task loads one contiguous half of the existing packed 256-row
weight block. K chunks retain their physical 18-row stride; the TMA box loads
nine rows. Four consumer warps retain two 16-row units each, the complete K
loop, exact decode, BF16 scale boundaries and FP32 SiLU/product arithmetic.
FC1 writes 64 intermediate columns; FC2 writes 128 output columns. Task and
FC1 completion counts double, while intermediate/output layouts stay intact.

No weights are duplicated or repacked. Workspace allocations, route planning
algorithm, gather, post-expert norm/combine, FA3 reuse and flags remain intact.
The same 220160-byte dynamic shared allocation and register caps are retained;
this candidate does not claim two resident CTAs per SM. The 256-row pair path
is unchanged. S033 launch fusion and BF16-finalize changes are excluded.

Required gates: exact eager/mutated graph parent comparisons, both widths,
route boundaries64/65, fixed local counts0/1/2/4/8 and duplicate experts,
M1/M8 mixed/local/concentrated/remote, unchanged larger controls, delayed
handoff stress, compiled row-width query and the existing SASS hazard check.
Measure complete local MoE and enclosing router in two fresh processes with
30 paired blocks of at least20ms. One candidate and at most one identified
bug repair: reject on material M8 regression, without a threshold sweep.
No full-serving or leaderboard gain follows from component measurements.
"""


def main():
    target = ROOT / "candidates" / NAME
    if target.exists():
        raise ValueError("Preserve existing S035 artifact")
    parent, sources = plan()
    for relative, source in sources.items():
        if relative.endswith(".py"):
            compile(source, relative, "exec")
        destination = STAGED / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(source, encoding="utf-8", newline="\n")
    build.export(NAME, FAMILY, sources)
    manifest = json.loads((target / "manifest.json").read_bytes())
    comparison = {"candidate": PARENT, "patch_sha256": PARENT_SHA}
    manifest.update(comparison_parent=comparison,
        changed_from_parent=[KERNEL, OP], promotion_eligible=False,
        promotion_status="SOURCE_ONLY_GPU_UNTESTED",
        benchmark_timeout_seconds=600,
        mechanism="128-output-row full-K tasks for <=64 routes; unchanged packed256 weights",
        numerical_policy="Exact parent equality required; identical per-output K loop and rounding boundaries",
        memory_policy="Same packed256 weights, allocations and220160B dynamic shared memory; no new weight copy",
        attempt_budget={"measured_candidates": 1, "identified_bug_repairs": 1,
            "stop": "Reject material M8 regression or unreproduced gain; no posthoc dispatch sweep"},
        benchmark_protocol={"reference": PARENT, "fresh_processes": 2,
            "paired_blocks": 30, "minimum_member_ms": 20,
            "scope": "complete local MoE plus enclosing router; not full serving"},
        preserved_parent_source_sha256={p: compose.sha256(s.encode()) for p, s in parent.sources.items()
                                       if p not in (KERNEL, OP)},
        flags_sha256=compose.sha256(parent.flags),
        dispatch={"maximum_routes_for_128": 64, "explicit_pair_rows": 256,
                  "data_dependent_host_read": False})
    write_json(target / "manifest.json", manifest)
    write_json(target / "parents.json", {"comparison_parent": comparison, "status": "UNTESTED"})
    (target / "flags").write_bytes(parent.flags)
    (target / "README.md").write_text(README, encoding="utf-8", newline="\n")
    reconstructed = compose.load_artifact(target, lru_cache(None)(compose.read_base_source))
    if reconstructed.sources != sources or reconstructed.flags != parent.flags:
        raise ValueError("Exported S035 differs from validated source/flags")
    write_json(target / "source-validation.json", {"candidate": NAME,
        "patch_sha256": manifest["patch_sha256"], "status": "CPU_RECONSTRUCTION_PASS",
        "strict_base_reconstruction": True, "python_sources_compile": True,
        "only_changed_from_parent": [KERNEL, OP], "flags_identical_to_parent": True,
        "gpu_numerical_validation": False, "speed_measured": False, "official_submission": False})


if __name__ == "__main__":
    main()
