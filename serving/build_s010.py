"""Build the isolated BF16 DFlash materialize-to-cache candidate."""
import argparse
from pathlib import Path

from serving import build_candidates as build

KERNEL = "python/sglang/kernels/ops/speculative/fused_kv_materialize.py"
WORKER = "python/sglang/srt/speculative/dflash_worker_v2.py"


def updates():
    kernel = build.stock(KERNEL)
    kernel = build.replace_once(kernel, "    BLOCK_HD: tl.constexpr,\n", """    BLOCK_HD: tl.constexpr,
    write_loc_ptr=None,
    commit_lens_ptr=None,
    DIRECT_STORE: tl.constexpr = False,
    PREFIX_WIDTH: tl.constexpr = 0,
    LOC_ROW_STRIDE: tl.constexpr = 0,
    LOC_COL_STRIDE: tl.constexpr = 0,
    COMMIT_STRIDE: tl.constexpr = 0,
    CACHE_CAPACITY: tl.constexpr = 0,
""")
    begin = kernel.index("    k_write = (\n")
    end = kernel.index("\n    offs = tl.arange", begin)
    stock_writes = kernel[begin:end]
    kernel = kernel[:begin] + """    if DIRECT_STORE:
        if PREFIX_WIDTH:
            request_id = ctx_id // PREFIX_WIDTH
            column = ctx_id % PREFIX_WIDTH
            committed = tl.load(commit_lens_ptr + request_id * COMMIT_STRIDE).to(tl.int32)
            if column >= committed:
                return
            slot = tl.load(
                write_loc_ptr + request_id * LOC_ROW_STRIDE + column * LOC_COL_STRIDE
            ).to(tl.int64)
        else:
            slot = tl.load(write_loc_ptr + ctx_id * LOC_ROW_STRIDE).to(tl.int64)
            # The ordinary JIT setter always asserts bounds and skips slot 0.
            in_bounds = (slot >= 0) & (slot < CACHE_CAPACITY)
            tl.device_assert(in_bounds, "DFLASH ordinary cache slot out of bounds")
            if (~in_bounds) | (slot == 0):
                return
        # These are existing pool pointer tables, indexed by local layer.
        # Prefix writes retain committed slot zero; locations are physical.
        k_pool = tl.load(k_out_ptr + layer_id).to(tl.pointer_type(kv_ptr.dtype.element_ty))
        v_pool = tl.load(v_out_ptr + layer_id).to(tl.pointer_type(kv_ptr.dtype.element_ty))
        k_write = k_pool + slot * k_out_stride_ctx + head_id * k_out_stride_head
        v_write = v_pool + slot * v_out_stride_ctx + head_id * v_out_stride_head
    else:
""" + "\n".join("    " + line for line in stock_writes.splitlines()) + "\n" + kernel[end:]
    kernel = build.replace_once(kernel,
        "        write_layer_kv: Callable[[int, torch.Tensor, torch.Tensor], None],\n",
        "        write_layer_kv: Callable[[int, torch.Tensor, torch.Tensor], None],\n"
        "        direct_store: Optional[tuple] = None,\n")
    kernel = build.replace_once(kernel,
        "        tmp_k = self._k_workspace[:, :total_ctx]\n", """        if direct_store is not None:
            k_ptrs, v_ptrs, write_loc, commit_lens, capacity = direct_store
            prefix_width = write_loc.shape[1] if write_loc.ndim == 2 else 0
            _fused_norm_rope_kernel_stacked[
                (total_ctx, self.num_kv_heads, self.n_layers)
            ](
                proj_out, self.k_norm_weights, self.eps_values, cos_sin_cache,
                positions, k_ptrs, v_ptrs, proj_out.stride(0), proj_out.stride(1),
                self.k_norm_weights.stride(0), cos_sin_cache.stride(0),
                0, self.kv_size, self.head_dim, 0, self.kv_size, self.head_dim,
                total_ctx, self.n_layers, self.num_kv_heads, self.head_dim,
                self.kv_size, self.rotary_dim, self.rotary_dim // 2,
                triton.next_power_of_2(self.head_dim),
                write_loc_ptr=write_loc, commit_lens_ptr=commit_lens,
                DIRECT_STORE=True, PREFIX_WIDTH=prefix_width,
                LOC_ROW_STRIDE=write_loc.stride(0),
                LOC_COL_STRIDE=write_loc.stride(1) if prefix_width else 0,
                COMMIT_STRIDE=commit_lens.stride(0) if prefix_width else 0,
                CACHE_CAPACITY=capacity,
                # Keep the ordinary setter's device assertion enabled even
                # when TRITON_DEBUG and async diagnostics are disabled.
                debug=not bool(prefix_width),
            )
            return
        tmp_k = self._k_workspace[:, :total_ctx]
""")
    worker = build.stock(WORKER)
    worker = build.replace_once(worker,
        "from sglang.srt.mem_cache.kv_loc_plan import KVLocPlan",
        "from sglang.srt.mem_cache import memory_pool\n"
        "from sglang.srt.mem_cache.kv_loc_plan import KVLocPlan")
    worker = build.replace_once(worker,
        "from sglang.srt.mem_cache.memory_pool import KVWriteLoc",
        "from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MHATokenToKVPool")
    worker = build.replace_once(worker,
        "from sglang.srt.utils import async_h2d, is_cuda, is_hip, is_npu, is_xpu",
        "from sglang.srt.utils import async_h2d, is_cuda, is_hip, is_npu, is_xpu\n"
        "from sglang.srt.utils.async_probe import maybe_detect_oob")
    before = "    def _append_target_hidden_fused(\n"
    guard = '''    def _direct_draft_kv_store(self, ctx_hidden, cache_loc, cache_loc_2d, commit_lens):
        """Admit only the plain BF16 physical NHD write contract."""
        pool = self.draft_model_runner.token_to_kv_pool
        helper = self._fused_kv_helper
        if (
            type(pool) is not MHATokenToKVPool
            or pool.dtype != torch.bfloat16
            or pool.store_dtype != torch.bfloat16
            or pool.kv_cache_layout != "nhd"
            or pool.use_hnd
            or pool.is_quantized_kv_cache
            or helper.flat_kv_weight_t.dtype != torch.bfloat16
            or helper.rotary_dim <= 0
            or helper.rotary_dim > helper.head_dim
            or helper.rotary_dim % 2 != 0
            or tuple(helper.k_norm_weights.shape) != (helper.n_layers, helper.head_dim)
            or tuple(helper.eps_values.shape) != (helper.n_layers,)
            or pool.head_num != helper.num_kv_heads
            or pool.head_dim != helper.head_dim
            or pool.v_head_dim != helper.head_dim
            or len(pool.k_buffer) != helper.n_layers
            or len(pool.v_buffer) != helper.n_layers
            or len(self.draft_model.layers) != helper.n_layers
        ):
            return None
        # Do not use attention read getters here: those synchronize HiCache.
        # The existing setters likewise write the raw buffers without a read wait.
        device = helper.flat_kv_weight_t.device
        if device.type != "cuda":
            return None
        for table in (pool.k_data_ptrs, pool.v_data_ptrs):
            if (table is None or table.device != device or table.dtype != torch.uint64
                    or table.ndim != 1 or table.numel() != helper.n_layers
                    or not table.is_contiguous()):
                return None
        for index, layer in enumerate(self.draft_model.layers):
            attn = layer.self_attn.attn
            if attn.layer_id != pool.start_layer + index:
                return None
            for scale in (attn.k_scale, attn.v_scale):
                if scale is not None and not (isinstance(scale, (int, float)) and scale == 1):
                    return None
            for buf in (pool.k_buffer[index], pool.v_buffer[index]):
                if (buf.dtype != torch.bfloat16 or buf.device != device
                        or buf.ndim != 3 or not buf.is_contiguous()
                        or tuple(buf.shape[1:]) != (helper.num_kv_heads, helper.head_dim)):
                    return None
        loc = cache_loc_2d if cache_loc_2d is not None else cache_loc
        if loc.device != device or loc.dtype not in (torch.int32, torch.int64):
            return None
        if loc.numel() != ctx_hidden.shape[0]:
            return None
        if cache_loc_2d is not None:
            if (loc.ndim != 2 or loc.shape[1] == 0 or commit_lens is None
                    or commit_lens.ndim != 1 or commit_lens.shape[0] != loc.shape[0]
                    or commit_lens.device != device
                    or commit_lens.dtype not in (torch.int32, torch.int64)):
                return None
        elif loc.ndim != 1:
            return None
        if cache_loc_2d is None:
            row_bytes = helper.num_kv_heads * helper.head_dim * 2
            if not memory_pool.can_use_store_cache(row_bytes, row_bytes):
                # The naive fallback writes slot zero instead of skipping it.
                return None
        return (pool.k_data_ptrs, pool.v_data_ptrs, loc,
                commit_lens if cache_loc_2d is not None else None,
                pool.size + pool.page_size)

'''
    worker = build.replace_once(worker, before, guard + before)
    worker = build.replace_once(worker,
        "        self._fused_kv_helper.materialize(\n", """        direct_store = self._direct_draft_kv_store(
            ctx_hidden, ctx_cache_loc, ctx_cache_loc_2d, commit_lens
        )
        if direct_store is not None and ctx_cache_loc_2d is None:
            # Preserve the setter's optional asynchronous bounds diagnostic.
            maybe_detect_oob(
                ctx_cache_loc, 0, token_to_kv_pool.size + token_to_kv_pool.page_size,
                "set_kv_buffer (MHA)",
            )
        self._fused_kv_helper.materialize(
""")
    worker = build.replace_once(worker,
        "            write_layer_kv=_write_layer_kv,\n",
        "            write_layer_kv=_write_layer_kv,\n"
        "            direct_store=direct_store,\n")
    return {KERNEL: kernel, WORKER: worker}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Read-only pinned SGLang git checkout")
    args = parser.parse_args()
    build.SOURCE = args.source
    build.export("S010-draft-kv-store", "draft_kv", updates())


if __name__ == "__main__":
    main()
