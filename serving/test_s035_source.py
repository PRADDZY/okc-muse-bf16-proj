"""Independent CPU layout/dispatch contracts for the S035 output-row split.

These checks execute the exported Python and enumerate the packed address and
fragment maps. They do not establish CUDA compilation, numerical equality, or
performance; those remain the paired H200 harness's gates.
"""
from __future__ import annotations

import ast
from functools import cache
import re
from types import SimpleNamespace
import unittest

from serving import build_s035 as build


def cpp_eval(expression, **values):
    """Evaluate a source integer expression, including parenthesized ?: arms."""
    expression = " ".join(re.sub(r"\((?:int|int64_t|size_t)\)", "", expression).split())

    def convert(text):
        text = text.strip()
        # Convert nested parentheses first, so ternaries at this level are easy.
        result, i = "", 0
        while i < len(text):
            if text[i] != "(":
                result += text[i]
                i += 1
                continue
            depth, j = 1, i + 1
            while depth:
                depth += (text[j] == "(") - (text[j] == ")")
                j += 1
            result += "(" + convert(text[i + 1:j - 1]) + ")"
            i = j
        depth = 0
        question = None
        nesting = 0
        for i, char in enumerate(result):
            depth += (char == "(") - (char == ")")
            if depth:
                continue
            if char == "?":
                if question is None:
                    question = i
                nesting += 1
            elif char == ":" and question is not None:
                nesting -= 1
                if nesting == 0:
                    return (f"({convert(result[question + 1:i])} if "
                            f"{convert(result[:question])} else {convert(result[i + 1:])})")
        return re.sub(r"(?<!/)/(?!/)", "//", result)

    return eval(convert(expression), {"__builtins__": {}}, values)


def assignment(source, name):
    match = re.search(r"\b" + re.escape(name) + r"\s*=\s*([^;]+);", source)
    if match is None:
        raise AssertionError(f"missing emitted assignment for {name}")
    return match.group(1).strip()


class FakeTensor:
    def __init__(self, shape, dtype="bf16", device="cuda:fake"):
        self.shape = (shape,) if isinstance(shape, int) else tuple(shape)
        self.dtype, self.device = dtype, device


def execute_op(source):
    """Run actual production function ASTs without importing Torch/CUDA."""
    loads, calls = [], []

    def load_jit(*identity, **options):
        flags = options.get("extra_cuda_cflags", [])
        widths = [int(flag.split("=", 1)[1]) for flag in flags
                  if flag.startswith("-DNVFP4_MOE_OUTPUT_ROWS=")]
        width = widths[0] if widths else 256
        module = SimpleNamespace(configured_row_block=lambda: width)
        module.run = lambda *args: calls.append((module, args))
        module.width = width
        loads.append((identity, options, module))
        return module

    torch = SimpleNamespace(Tensor=FakeTensor, int32="int32", int64="int64", bfloat16="bf16",
                            empty=lambda shape, dtype, device: FakeTensor(shape, dtype, device))
    scope = {"torch": torch, "cache_once": cache, "load_jit": load_jit,
             "CHECK_VERSION": "cpu-test", "require_no_rs_wgmma_hazard": object()}
    tree = ast.parse(source)
    nodes = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)]
    nodes.extend(node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.Assign, ast.AnnAssign)))
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
                 "S035 exported production Python", "exec"), scope)
    return scope, loads, calls


class SourceContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent, cls.sources = build.plan()
        cls.original = cls.parent.sources[build.KERNEL]
        cls.kernel = cls.sources[build.KERNEL]
        cls.op = cls.sources[build.OP]

    def test_only_kernel_and_dispatch_change_and_arithmetic_stays_identical(self):
        changed = {path for path in self.sources if self.sources[path] != self.parent.sources[path]}
        self.assertEqual(changed, {build.KERNEL, build.OP})
        for start, end in (("__device__ __forceinline__ void decode4", "// MMA width of a tile"),
                           ("      if constexpr (W < 32) {", "      } else if constexpr (W == 64) {")):
            body = self.original[self.original.index(start):self.original.index(end, self.original.index(start))]
            self.assertIn(body, self.kernel)
        consumer_start = self.original.index('  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");')
        consumer_end = self.original.index("// grouped_k on clusters of two CTAs", consumer_start)
        self.assertIn(self.original[consumer_start:consumer_end].rstrip(), self.kernel)
        pair_start = self.original.index("__global__ void __launch_bounds__((NW + 4) * 32, 1) pair_k(")
        pair_end = self.original.index("// ---- route list kernels ----", pair_start)
        self.assertIn(self.original[pair_start:pair_end].rstrip(), self.kernel)
        for arithmetic in (
            "__hmul2(__floats2bfloat162_rn(a, b), sc)",
            "const float sl = __fdividef(gv, 1.f + __expf(-gv));",
            "o[x] = __float2bfloat16(sl * __bfloat162float(up[x]));",
            "mma16816(&acc[b][4 * n], a0, a1, a2, a3, bf[n][2 * kk], bf[n][2 * kk + 1]);",
        ):
            self.assertEqual(self.original.count(arithmetic), self.kernel.count(arithmetic))
        self.assertNotIn("cudaMemcpy", self.kernel)

    def test_packed_half_addresses_cover_original_without_repacking(self):
        # Independent byte-layout oracle: [expert, physical-row256, K64, unit16, byte576].
        # A logical row128 tile must read half of every physical chunk, not half of the expert.
        grouped = self.kernel[self.kernel.index("__global__ void __launch_bounds__((NW + 4) * 32, 1) grouped_k("):
                              self.kernel.index("// grouped_k on clusters of two CTAs")]
        wr0_expr = assignment(grouped, "wr0")
        self.assertIn("wr0 + (c + j) * PACKED_WROWS", grouped)
        self.assertIn("wr0 + (c + s) * PACKED_WROWS", grouped)
        self.assertIn("wr0 + c * PACKED_WROWS", grouped)
        self.assertNotIn("* WROWS", grouped[grouped.index("if (mode == 2)"):])
        self.assertEqual(cpp_eval(assignment(self.kernel, "PACKED_WROWS"), UNIT2=576), 18)
        for physical_rows in (1, 2, 16, 32):
            for chunks in (2, 4, 64):
                for expert in (0, 1, 31):
                    parent_bytes, child_bytes = set(), set()
                    for physical_rb in range(physical_rows):
                        for chunk in range(chunks):
                            for unit in range(16):
                                parent_bytes.add((((expert * physical_rows + physical_rb) * chunks + chunk)
                                                  * 16 + unit) * 576)
                    for logical_rb in range(physical_rows * 2):
                        source_start = cpp_eval(wr0_expr, e=expert, RBm=physical_rows * 2,
                                                rb=logical_rb, ROW_SPLIT=2, C=chunks,
                                                PACKED_WROWS=18, WROWS=9)
                        for chunk in range(chunks):
                            base = (((expert * physical_rows + logical_rb // 2) * chunks + chunk)
                                    * 18 + logical_rb % 2 * 9) * 512
                            self.assertEqual((source_start + chunk * 18) * 512, base)
                            for unit in range(8):
                                child_bytes.add(base + unit * 576)
                    self.assertEqual(parent_bytes, child_bytes)
                    self.assertEqual(len(child_bytes), physical_rows * chunks * 16)
                    for rb in range(physical_rows):
                        source_start = cpp_eval(wr0_expr, e=expert, RBm=physical_rows,
                                                rb=rb, ROW_SPLIT=1, C=chunks,
                                                PACKED_WROWS=18, WROWS=18)
                        self.assertEqual(source_start, (expert * physical_rows + rb) * chunks * 18)

    def test_each_child_fragment_keeps_parent_operand_and_full_k_order(self):
        consumer = self.kernel[self.kernel.index("    auto tile ="):]
        ubase_expr = assignment(consumer, "ubase")
        # Every 16-row unit's per-lane codes, scales, k16 order and accumulator stay together.
        for half in (0, 1):
            for warp in range(4):
                for b in (0, 1):
                    unit = cpp_eval(ubase_expr, warp=warp) + 4 * b
                    parent_warp = warp + 4 * half
                    parent_unit = (0 if parent_warp < 4 else 8) + parent_warp % 4 + 4 * b
                    self.assertEqual(8 * half + unit, parent_unit)
                    for lane in range(32):
                        # Same code uint4 and scale uint16 addresses in the corresponding packed half.
                        self.assertEqual(8 * half * 576 + unit * 576 + lane * 16,
                                         parent_unit * 576 + lane * 16)
                        self.assertEqual(8 * half * 576 + unit * 576 + 512 + lane * 2,
                                         parent_unit * 576 + 512 + lane * 2)
        # Full K is retained, including the same c/j/kk sequence and no split-K reduction.
        for sequence in ("for (int c = 0; c < C; c += 2, gch++)", "for (int j = 0; j < 2; j++)",
                         "for (int kk = 0; kk < 4; kk++)"):
            self.assertEqual(self.original.count(sequence), self.kernel.count(sequence))

    def test_geometry_and_resource_bounds_are_fixed(self):
        self.assertIn("static_assert(OUTPUT_ROWS == 128 || OUTPUT_ROWS == 256)", self.kernel)
        self.assertIn("#define NVFP4_MOE_OUTPUT_ROWS 256", self.kernel)
        self.assertIn("#if NVFP4_MOE_OUTPUT_ROWS == 256", self.kernel)
        self.assertIn("const bool pair_ok = OUTPUT_ROWS == 256", self.kernel)
        self.assertIn("TensorMatcher({e, RB1 / ROW_SPLIT, C1, 16, 576})", self.kernel)
        self.assertIn("TensorMatcher({e, RB2 / ROW_SPLIT, C2, 16, 576})", self.kernel)
        for rows in (128, 256):
            split = cpp_eval(assignment(self.kernel, "ROW_SPLIT"), PACKED_ROWS=256, OUTPUT_ROWS=rows)
            consumers = cpp_eval(assignment(self.kernel, "NW").split(",")[0], OUTPUT_ROWS=rows)
            weight_bytes = cpp_eval(assignment(self.kernel, "WB2"), NW=consumers, UNIT2=576)
            box_rows = cpp_eval(assignment(self.kernel, "WROWS"), WB2=weight_bytes)
            self.assertEqual((split, consumers, box_rows),
                             (2, 4, 9) if rows == 128 else (1, 8, 18))
        for name in ("MX_SB", "MX_NS", "MX_PAIR", "XOFF", "ST", "EBYTES", "SMEM", "TOKMAX"):
            self.assertEqual(assignment(self.kernel, name), assignment(self.original, name))
        self.assertEqual(cpp_eval(assignment(self.kernel, "SMEM"), MX_NS=4, MX_SB=37888, EBYTES=128 * 264 * 2),
                         220160)
        for caps in ("setmaxnreg.dec.sync.aligned.u32 40", "setmaxnreg.inc.sync.aligned.u32 232"):
            self.assertEqual(self.kernel.count(caps), self.original.count(caps))

    def test_fc1_gate_up_and_fc2_output_cover_exactly_once(self):
        stage = self.kernel[self.kernel.index("stage_tile(const float"):]
        cb_expr = assignment(stage, "cb")
        for rows in (128, 256):
            for mode in (1, 2):
                staged = set()
                for warp in range(rows // 32):
                    for b in (0, 1):
                        for i4 in (0, 1):
                            col = cpp_eval(cb_expr, mode=mode, b=b, warp=warp, i4=i4,
                                           OUTPUT_ROWS=rows, NW=rows // 32)
                            for offset in range(8):
                                self.assertNotIn(col + offset, staged)
                                staged.add(col + offset)
                self.assertEqual(staged, set(range(rows)))
                if mode == 1:
                    for warp in range(rows // 32):
                        gate = cpp_eval(cb_expr, mode=1, b=0, warp=warp, i4=0,
                                        OUTPUT_ROWS=rows, NW=rows // 32)
                        up = cpp_eval(cb_expr, mode=1, b=1, warp=warp, i4=0,
                                      OUTPUT_ROWS=rows, NW=rows // 32)
                        self.assertEqual(up - gate, rows // 2)
        # Parent's second group becomes the next logical tile, preserving intermediate K permutation.
        for physical_rb in range(32):
            for half in (0, 1):
                for column in range(64):
                    self.assertEqual((2 * physical_rb + half) * 64 + column,
                                     physical_rb * 128 + half * 64 + column)

    def test_completion_protocol_preserves_publication_before_gemm2(self):
        copy = self.kernel[self.kernel.index("__device__ __forceinline__ void copy_out("):
                           self.kernel.index("// Epilogue of tile")]
        self.assertLess(copy.index('fence.proxy.async.global;'), copy.index("__threadfence();"))
        self.assertLess(copy.index("__threadfence();"), copy.index("atomicAdd(&cnt1[jt], 1)"))
        self.assertIn("while (ld_acquire(&cnt1[jt]) < S.RB1)", self.kernel)
        self.assertIn("block_excl_scan(pn * rb1, sw, tot1)", self.kernel)
        self.assertIn("block_excl_scan(pn * rb2, sw, tot2)", self.kernel)
        run = self.kernel[self.kernel.index("inline void\nrun("):]
        rb1 = assignment(run, "RB1").split(",")[0]
        rb2 = assignment(run, "RB2").split(",")[0]
        for live in (0, 1, 2, 4, 8):
            for intermediate, hidden in ((128, 256), (256, 512), (4096, 4096)):
                for expression, width in ((rb1, 2 * intermediate), (rb2, hidden)):
                    small = cpp_eval(expression, i=intermediate, h=hidden, OUTPUT_ROWS=128)
                    parent = cpp_eval(expression, i=intermediate, h=hidden, OUTPUT_ROWS=256)
                    self.assertEqual(live * small, 2 * live * parent)
                    self.assertEqual(small, width // 128)

    def test_actual_copy_indices_cover_each_route_column_once(self):
        copy = self.kernel[self.kernel.index("__device__ __forceinline__ void copy_out("):
                           self.kernel.index("// Epilogue of tile")]
        fc1 = copy[copy.index("  if (mode == 1) {"):copy.index("  } else {", copy.index("  if (mode == 1) {"))]
        fc2 = copy[copy.index("  } else {", copy.index("  if (mode == 1) {")):]
        for mode, body, output in ((1, fc1, "out1"), (2, fc2, "out2")):
            limit = re.search(r"for \(int i = ct; i < (.*?); i \+= 96\)", body).group(1)
            tok_expr = assignment(body, "tok").split(",")[0]
            col_expr = assignment(body, "c8")
            output_expr = re.search(output + r" \+ (.*?)\) =", body).group(1)
            for rows in (128, 256):
                for nv in (1, 8, 16, 32, 64):
                    row0, rb, stride = 3, 5, 4096
                    destinations = [100 + token * 2 for token in range(nv)]
                    seen = set()
                    extent = rows // 2 if mode == 1 else rows
                    end = cpp_eval(limit, nv=nv, OUTPUT_ROWS=rows)
                    for ct in range(96):
                        for i in range(ct, end, 96):
                            tok = cpp_eval(tok_expr, i=i, OUTPUT_ROWS=rows)
                            c8 = cpp_eval(col_expr, i=i, OUTPUT_ROWS=rows)
                            addr = cpp_eval(output_expr, row0=row0, tok=tok, rb=rb, c8=c8,
                                            OUTPUT_ROWS=rows, S=SimpleNamespace(I=stride, H=stride),
                                            zs=destinations)
                            for offset in range(8):
                                self.assertNotIn(addr + offset, seen)
                                seen.add(addr + offset)
                    expected = {((row0 + token) if mode == 1 else destinations[token]) * stride + rb * extent + col
                                for token in range(nv) for col in range(extent)}
                    self.assertEqual(seen, expected)

    def test_real_python_dispatch_boundaries_cache_identity_and_output_ownership(self):
        scope, loads, calls = execute_op(self.op)
        run = scope["nvfp4_w4a16_sm90_moe"]
        experts = SimpleNamespace(gs13=FakeTensor((32,), "float32"), gs2=FakeTensor((32,), "float32"),
                                  w13=FakeTensor((32, 32, 64, 16, 576), "uint8"),
                                  w2=FakeTensor((32, 16, 64, 16, 576), "uint8"), intermediate=4096)
        cases = ((0, "auto", 0, 128), (1, "auto", 0, 128), (64, "auto", 0, 128),
                 (65, "auto", 0, 256), (1, "single", 0, 128), (1, "pair", 0, 256),
                 (64, "auto", 10000, 128), (65, "auto", 10000, 256))
        for routes, variant, debug, expected in cases:
            tokens, topk = (0, 8) if routes == 0 else (1, routes)
            x, ids = FakeTensor((tokens, 4096)), FakeTensor((tokens, topk), "int32")
            out = FakeTensor((routes, 4096))
            actual = run(x, ids, experts, out=out, variant=variant, debug_delay_ns=debug)
            self.assertIs(actual, out)
            module, args = calls[-1]
            self.assertEqual(module.configured_row_block(), expected)
            self.assertIs(args[0], x)
            self.assertIs(args[1], ids)
            self.assertIs(args[2], experts.w13)
            self.assertIs(args[3], experts.w2)
            self.assertIs(args[10], out)
            self.assertEqual(args[8].shape, (routes, 4096))
            self.assertEqual(args[9].shape, (routes, 4096))
            self.assertEqual(args[-2], {"auto": 0, "single": 1, "pair": 2}[variant])
        # Debug and row geometry must both affect JIT identity; repeated same keys reuse the same module.
        self.assertEqual(len(loads), 4)
        self.assertEqual(len({identity for identity, _, _ in loads}), 4)
        for identity, options, module in loads:
            self.assertIn(f"-DNVFP4_MOE_OUTPUT_ROWS={module.width}", options["extra_cuda_cflags"])
            self.assertIs(options["post_build"], scope["require_no_rs_wgmma_hazard"])
            self.assertIn(("configured_row_block", "nvfp4_w4a16_sm90::configured_row_block"),
                          options["cuda_wrappers"])
        for invalid in (0, 64, 512):
            with self.assertRaises(ValueError):
                scope["_module"](0, invalid)
        self.assertEqual(len(loads), 4)
        out, scores = FakeTensor((1, 4096)), FakeTensor((1, 8), "float32")
        self.assertIs(run(FakeTensor((1, 4096)), FakeTensor((1, 8), "int32"), experts,
                          topk_weights=scores, out=out), out)
        self.assertIs(calls[-1][1][11], scores)
        self.assertIs(calls[-1][1][12], out)


if __name__ == "__main__":
    unittest.main()
