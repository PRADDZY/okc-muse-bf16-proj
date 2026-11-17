"""Build the isolated S018 descendant: Hopper grouped MoE with Marlin numerics.

Fetches only pinned upstream source through authenticated gh when not cached.
The exported patch is the reproducible artifact; no source checkout is modified.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from serving import build_candidates as build
from serving.common import ROOT, write_json

NAME = "S029-hopper-grouped-moe"
PARENT = "S018-ep-tile-correction"
HEAD = "2d4eeef6a4b9692dd2c24ccc379bce31ac56cc86"
CORE_HEAD = "81502f72823876ef01c1f273d7061e1705361735"
UPSTREAM = ROOT / "private/s029-upstream"
STAGED = ROOT / "private/s029-source"
KERNEL = "python/sglang/kernels/jit/csrc/moe/nvfp4_w4a16_sm90.cuh"
PACK = "python/sglang/kernels/ops/quantization/nvfp4_sm90_repack.py"
OP = "python/sglang/kernels/ops/moe/nvfp4_w4a16_sm90.py"
HAZARD = "python/sglang/kernels/jit/utils/wgmma_rs_hazard.py"
LOADER = "python/sglang/kernels/jit/utils/compile/loader.py"
QUANT = "python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py"
MUSE = build.MUSE
UPSTREAM_SHA = {
    KERNEL: "92219b6456049529db50af189887b7a17132b3ce53a4375bf87912ea0f19f572",
    PACK: "779757b0209a52c5a4fb95b966f680ca2e1593b42792db442398ea30bf874055",
    OP: "1d474602eed9d4b49db041a8b15abe6916b55aa21bc497360e5995f329d5a672",
    HAZARD: "a5e79a69642de8a77f10edd1f7666184da1ace0f5761123d36a98c63db013d19",
}


def upstream(path):
    cached = UPSTREAM / path
    if not cached.exists():
        data = subprocess.check_output([
            "gh", "api", f"repos/sgl-project/sglang/contents/{path}?ref={HEAD}",
            "-H", "Accept: application/vnd.github.raw+json"])
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(data)
    data = cached.read_bytes()
    if hashlib.sha256(data).hexdigest() != UPSTREAM_SHA[path]:
        raise ValueError("Pinned upstream source mismatch: " + path)
    return data.decode()


def parent_updates():
    directory = ROOT / "candidates" / PARENT
    manifest = json.loads((directory / "manifest.json").read_text())
    patch = (directory / "patch.diff").read_bytes()
    if manifest["base"] != build.BASE or hashlib.sha256(patch).hexdigest() != manifest["patch_sha256"]:
        raise ValueError("S018 source identity mismatch")
    with tempfile.TemporaryDirectory(prefix="okc-s029-parent-") as temp:
        root = Path(temp)
        for item in manifest["files"]:
            if item["stock_sha256"]:
                data = build.stock(item["path"]).encode()
                assert hashlib.sha256(data).hexdigest() == item["stock_sha256"]
                target = root / item["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "-"],
                       input=patch, cwd=root, check=True, capture_output=True)
        result = {}
        for item in manifest["files"]:
            data = (root / item["path"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == item["candidate_sha256"]
            result[item["path"]] = data.decode()
    return result, manifest


def kernel_source(text):
    # Codes already decode to exactly the raw Marlin BF16 bit pattern.
    text = build.replace_once(text,
        "  return prmt(v, 0, sel) * 16u + 0x5A805A80u;",
        "  // S029: bytes are Marlin's processed scales, not E4M3 values.\n"
        "  const uint32_t p = prmt(v, 0, sel);\n"
        "  return ((p & 0x00800080u) << 7) | ((p & 0x007F007Fu) << 4);")
    text = build.replace_once(text,
        "const float sl = __bfloat162float(__float2bfloat16(__fdividef(gv, 1.f + __expf(-gv))));",
        "const float sl = __fdividef(gv, 1.f + __expf(-gv));")
    text = build.replace_once(text,
        "  const float sc = gscale * 9.223372036854775808e18f;",
        "  // Match Marlin: round the accumulator, then multiply in BF16.\n"
        "  const __nv_bfloat162 sc = __float2bfloat162_rn(gscale);\n"
        "  auto scaled = [&](float a, float b) {\n"
        "    __nv_bfloat162 v = __hmul2(__floats2bfloat162_rn(a, b), sc);\n"
        "    return *reinterpret_cast<uint32_t*>(&v);\n"
        "  };")
    for a, b in (("4 * j", "4 * j + 1"), ("4 * j + 2", "4 * j + 3"),
                 ("4 * j + 4", "4 * j + 5"), ("4 * j + 6", "4 * j + 7")):
        text = build.replace_once(text, f"pkbf(acc[b][{a}] * sc, acc[b][{b}] * sc)",
                                  f"scaled(acc[b][{a}], acc[b][{b}])")
    text = text.replace("// scales are folded exactly at pack time (up / gate into GEMM2's scale).",
        "// S029 uses the gate scale for both halves, matching pinned Muse Marlin.")
    text = text.replace("// (named barrier 3, from tile 1 on), scale the accumulators by the global scale times 2^63 (decode4's exponent offset)",
        "// (named barrier 3, from tile 1 on), round accumulators to BF16, then multiply by the processed BF16 global scale")
    start = text.index("// Exact decode with no table:")
    end = text.index("__device__ __forceinline__ void decode4", start)
    text = text[:start] + """// S029 uses the pinned Marlin operand encoding: raw BF16 weight bits are
// (code & 7) << 6 | (code & 8) << 12. Multiplication by sc_bf16's processed
// scale must remain native BF16, including subnormal operands and results.
// Keep the upstream bit packing and one-IMAD pair-3 decoder unchanged.
""" + text[end:]
    start = text.index("// Two block scales (bytes 0, 1 of v)")
    end = text.index("__device__ __forceinline__ uint32_t sc_bf16", start)
    text = text[:start] + "// Two processed Marlin bytes become two BF16 bit fields; no exponent rebasing.\n" + text[end:]
    return text


def pack_source(text):
    start, end = text.index('"""'), text.index('"""', 3) + 3
    text = text[:start] + '''"""S029 single-copy grouped layout, preserving pinned Muse Marlin arithmetic.

Input shapes match upstream ModelOpt checkpoint weights. Only physical layout
changes: packed scales carry the exact processed Marlin bytes, and the globals
are BF16(checkpoint_global) * 2**119 represented losslessly in float32.
The gate global is shared by both FC1 halves, exactly as pinned Muse Marlin.
This intentionally does not implement upstream's gate/up scale folding.
"""''' + text[end:]
    start = text.index("def _scale_code(")
    end = text.index("\ndef _decode4_layout", start)
    text = text[:start] + '''def _scale_code(v: torch.Tensor) -> torch.Tensor:
    """Logical E4M3 bytes -> logical Marlin processed scale bytes.

    Layout permutation is separate. The FP16 multiply and bit operation match
    nvfp4_marlin_process_scales; the input E4M3 values are exact in FP16/BF16.
    """
    half = v.contiguous().view(torch.float8_e4m3fn).to(torch.float16) * 128
    bits = half.view(torch.int16).to(torch.int32) & 0xFFFF
    return (((bits << 1) >> 8) & 255).to(torch.uint8)

''' + text[end:]
    text = text.replace("# float32 [E]: the gate global scale (GEMM1 epilogue)",
                        "# float32 [E]: exact BF16 processed gate global")
    text = text.replace("# float32 [E]: w2's global scale times up / gate (GEMM2 epilogue)",
                        "# float32 [E]: exact BF16 processed down global")
    text = text.replace("def repack_modelopt_nvfp4_moe_for_sm90(", "def pack_marlin_nvfp4_sm90_experts(")
    text = build.replace_once(text,
        "    # A block whose scale is 0 is zero whatever its codes. Zero them so the scale code 0 (read as 2^-9) is exact.\n"
        "    codes = codes.masked_fill((sf == 0).repeat_interleave(16, dim=-1), 0)\n",
        "    # A zero processed scale multiplies the original code, preserving\n"
        "    # Marlin's signed zero operands as well as its nonzero values.\n")
    text = build.replace_once(text, "    gate, up = gs[:, 0], gs[:, -1]", "    gate = gs[:, 0]")
    start = text.index("    # An expert whose gate scale is 0")
    end = text.index("    return out", start)
    text = text[:start] + '''    # Keep the same rounding boundary as the pinned Marlin loader. The output
    # floats are only containers for values already rounded to BF16.
    out.gs13.copy_((gate.to(torch.bfloat16) * (2.0**119)).float())
    out.gs2.copy_((g2.to(torch.bfloat16) * (2.0**119)).float())
''' + text[end:]
    return text


def loader_source(text):
    text = build.replace_once(text, "from typing import TYPE_CHECKING, List, Tuple",
                              "from typing import TYPE_CHECKING, Callable, List, Tuple")
    text = build.replace_once(text, "    header_only: bool = True,\n",
        "    header_only: bool = True,\n    post_build: Callable[[pathlib.Path], None] | None = None,\n")
    text = build.replace_once(text,
        "            library = ninja.build(spec=spec, build_dir=staging, build_file=build_file)\n",
        "            library = ninja.build(spec=spec, build_dir=staging, build_file=build_file)\n"
        "            if post_build is not None:\n                post_build(library)\n")
    return text


QUANT_METHODS = '''    def _process_weights_for_grouped_sm90(self, layer):
        from sglang.kernels.ops.quantization.nvfp4_sm90_repack import (
            pack_marlin_nvfp4_sm90_experts,
        )

        names = (
            "gate_up_proj", "gate_up_proj_weight_scale",
            "down_proj", "down_proj_weight_scale",
        )
        existing = getattr(layer, "_s029_experts", None)
        inputs = [getattr(layer, name).data for name in names]
        if existing is not None:
            # Reload writes checkpoint views into the packed buffers. Clone
            # this layer only before replacing its bytes; graph pointers stay.
            inputs = [value.clone() for value in inputs]
        else:
            layer._s029_checkpoint_layout = {
                name: (value.shape, value.dtype) for name, value in zip(names, inputs)
            }
        w13, s13, w2, s2 = inputs
        layer._s029_experts = pack_marlin_nvfp4_sm90_experts(
            w13, s13, layer.gate_up_proj_weight_scale_2.data,
            w2, s2, layer.down_proj_weight_scale_2.data, out=existing,
        )
        # Keep loader names, but release all four old weight/scale allocations.
        # No Marlin packed copy is ever created for a converted layer.
        for name in names:
            param = getattr(layer, name)
            param.data = param.data.new_empty(0)

    def restore_weights_before_loading(self, layer):
        experts = getattr(layer, "_s029_experts", None)
        if experts is None:
            return
        flat = {"gate": experts.w13.view(-1), "down": experts.w2.view(-1)}
        offset = {"gate": 0, "down": 0}
        for name, (shape, dtype) in layer._s029_checkpoint_layout.items():
            key = "gate" if name.startswith("gate") else "down"
            count = shape.numel() * dtype.itemsize
            view = flat[key][offset[key]:offset[key] + count]
            getattr(layer, name).data = view.view(dtype).view(shape)
            offset[key] += count
        assert offset == {key: value.numel() for key, value in flat.items()}

'''


def quant_source(text):
    text = build.replace_once(text, "    def process_weights_after_loading(self, layer):\n",
                              QUANT_METHODS + "    def process_weights_after_loading(self, layer):\n")
    text = build.replace_once(text, "        backend = getattr(self, \"_moe_runner_backend\", None)\n",
        "        if getattr(layer, \"_s029_use_grouped\", False):\n"
        "            return self._process_weights_for_grouped_sm90(layer)\n"
        "        backend = getattr(self, \"_moe_runner_backend\", None)\n")
    return text


def muse_source(text):
    text = build.replace_once(text, "        self.use_marlin = self.moe_runner_backend.is_marlin()\n",
        "        self.use_marlin = self.moe_runner_backend.is_marlin()\n"
        "        # Decide once before loading. Converted weights never fall back\n"
        "        # into Marlin; unsupported hardware/shapes retain its layout.\n"
        "        self._s029_use_grouped = (\n"
        "            self.use_marlin and capability == (9, 0)\n"
        "            and self.params_dtype == torch.bfloat16\n"
        "            and hidden_size % 256 == 0 and intermediate_size % 128 == 0\n"
        "            and quant_config.group_size == 16\n"
        "            and 0 < num_local_experts <= 1024\n"
        "        )\n")
    text = build.replace_once(text, '        """Project local routes; finalization skips undefined inactive slots."""\n',
        '''        """Project local routes; finalization skips undefined inactive slots."""
        if getattr(self, "_s029_use_grouped", False):
            from sglang.kernels.ops.moe.nvfp4_w4a16_sm90 import nvfp4_w4a16_sm90_moe
            from sglang.srt.layers.moe.token_dispatcher.standard import (
                _map_topk_ids_to_local_experts,
            )

            if hidden_states.dtype != torch.bfloat16:
                raise ValueError("Converted grouped experts require BF16 activations")
            ids = topk_ids.to(torch.int32)
            if self._expert_map is not None:
                ids = _map_topk_ids_to_local_experts(ids, self._expert_map)
            ids = ids.contiguous()
            output = nvfp4_w4a16_sm90_moe(
                hidden_states.contiguous(), ids, self._s029_experts,
                topk_weights=None,
            )
            return output.view(hidden_states.shape[0], ids.shape[1], -1), ids
''')
    return text


def main():
    target = ROOT / "candidates" / NAME
    if (target / "decision.json").exists():
        raise ValueError("Do not rebuild decided experiments")
    parent, parent_manifest = parent_updates()
    get = lambda path: parent.get(path) or build.stock(path)
    updates = {
        **parent,
        KERNEL: kernel_source(upstream(KERNEL)),
        PACK: pack_source(upstream(PACK)),
        OP: upstream(OP).replace('"nvfp4_w4a16_sm90",', '"nvfp4_w4a16_sm90_marlin_v1",'),
        HAZARD: upstream(HAZARD),
        LOADER: loader_source(get(LOADER)),
        QUANT: quant_source(get(QUANT)),
        MUSE: muse_source(get(MUSE)),
    }
    for path, source in updates.items():
        destination = STAGED / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.encode())
        if path.endswith(".py"):
            compile(source, path, "exec")
    build.export(NAME, "hopper_grouped_moe", updates)
    manifest = json.loads((target / "manifest.json").read_text())
    manifest.update(
        comparison_parent={"candidate": PARENT, "patch_sha256": parent_manifest["patch_sha256"]},
        promotion_status="UNTESTED_NUMERICAL_GATE_REQUIRED",
        promotion_eligible=False,
        upstream={"repository": "sgl-project/sglang", "integration_head": HEAD,
                  "kernel_head": CORE_HEAD, "source_sha256": UPSTREAM_SHA,
                  "dependencies": ["PR50799 post-build RS-WGMMA SASS hazard checker"]},
        changed_from_parent=sorted(path for path in updates if updates[path] != parent.get(path, "")),
        numerical_policy="Marlin operands, BF16 accumulator/global boundary, single-round FP32 SiLU; FP32 MMA sum may differ",
        memory_policy="one replacement packed copy; one layer conversion/reload temporaries; peak unmeasured",
        permitted_repairs=1,
    )
    write_json(target / "manifest.json", manifest)
    (target / "flags").write_bytes((ROOT / "candidates" / PARENT / "flags").read_bytes())
    write_json(target / "parents.json", {"comparison_parent": manifest["comparison_parent"], "status": "UNTESTED"})


if __name__ == "__main__":
    main()
