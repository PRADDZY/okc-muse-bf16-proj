"""Build the opt-in Muse FA3 FP8 cache-store fusion against pinned stock."""
import argparse
from pathlib import Path

from serving import build_candidates as base

QK = "python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py"
FA = "python/sglang/srt/layers/attention/flashattention_backend.py"


def updates():
    replace = base.replace_once
    qk = base.stock(QK)
    helper = '''@triton.jit
def _torch_fp8_e4m3fn(x):
    # Match pinned Torch 2.14.1 CUDA13: round-to-nearest-even, finite/Inf
    # saturation, canonical positive NaN. The CPU header preserves NaN sign,
    # but CUDA Copy.cu uses __nv_cvt_bfloat16raw_to_fp8 on Hopper.
    bits = x.to(tl.float32).to(tl.uint32, bitcast=True)
    finite = tl.minimum(tl.maximum(x, -448.0), 448.0)
    encoded = finite.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    nan = (bits & 0x7FFFFFFF) > 0x7F800000
    encoded = tl.where(nan, 0x7F, encoded).to(tl.uint8)
    return encoded.to(tl.float8e4nv, bitcast=True)


'''
    qk = replace(qk, "@triton.jit\ndef _qk_rms_norm_fwd_kernel(",
                 helper + "@triton.jit\ndef _qk_rms_norm_fwd_kernel(")
    qk = replace(qk, "    FP8_KV_STORE: tl.constexpr,\n",
                 "    FP8_KV_STORE: tl.constexpr,\n    TORCH_FP8_CAST: tl.constexpr = False,\n")
    qk = replace(qk, """        if FP8_KV_STORE:
            x = tl.minimum(tl.maximum(x, -FP8_MAX), FP8_MAX)
        loc = tl.load(CACHE_LOC + token, mask=row_mask, other=0).to(tl.int64)
        # Slot zero is reserved for CUDA-graph padding.
        kv_mask = mask & (loc != 0)[:, None]""", """        if TORCH_FP8_CAST:
            cache_x = _torch_fp8_e4m3fn(x)
        else:
            if FP8_KV_STORE:
                x = tl.minimum(tl.maximum(x, -FP8_MAX), FP8_MAX)
            cache_x = x
        loc = tl.load(CACHE_LOC + token, mask=row_mask, other=0).to(tl.int64)
        if TORCH_FP8_CAST:
            tl.device_assert(
                ~row_mask | ((loc >= 0) & (loc < kv_capacity)),
                "KV cache slot out of bounds",
            )
        # Slot zero is reserved for CUDA-graph padding.
        kv_mask = mask & (loc != 0)[:, None]
        if TORCH_FP8_CAST:
            kv_mask = kv_mask & (loc > 0)[:, None] & (loc < kv_capacity)[:, None]""")
    qk = replace(qk, "K_CACHE + kv_dst[:, None] + cols[None, :], x,", "K_CACHE + kv_dst[:, None] + cols[None, :], cache_x,")
    qk = replace(qk, "V_CACHE + kv_dst[:, None] + cols[None, :], x,", "V_CACHE + kv_dst[:, None] + cols[None, :], cache_x,")
    qk = replace(qk, "    tl.store(Q_OUT + q_dst[:, None] + cols[None, :], x, mask=mask & is_q[:, None])",
                 "    q_value = _torch_fp8_e4m3fn(x) if TORCH_FP8_CAST else x\n"
                 "    tl.store(Q_OUT + q_dst[:, None] + cols[None, :], q_value, mask=mask & is_q[:, None])")
    signature = "        kv_store: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,\n"
    assert qk.count(signature) == 7
    qk = qk.replace(signature, signature + "        torch_fp8_cast: bool = False,\n")
    qk = qk.replace("self._store_kv(qkv, normed, kv_store)", "self._store_kv(qkv, normed, kv_store, torch_fp8_cast)")
    qk = replace(qk, "    def _store_kv(self, qkv, normed: list, kv_store) -> None:",
                 "    def _store_kv(self, qkv, normed: list, kv_store, torch_fp8_cast=False) -> None:")
    qk = replace(qk, "            if fp8:\n                value = value.float().clamp", "            if fp8 and not torch_fp8_cast:\n                value = value.float().clamp")
    qk = replace(qk, "return self.forward_native(qkv, positions, cos_sin_cache, kv_store)",
                 "return self.forward_native(qkv, positions, cos_sin_cache, kv_store, torch_fp8_cast)")
    qk = replace(qk, "        if backend is KernelBackend.HELION:\n", """        if torch_fp8_cast and not (
            backend is KernelBackend.TRITON
            and qkv.dtype == torch.bfloat16
            and kv_store is not None
            and kv_store[0].dtype == torch.float8_e4m3fn
        ):
            return False
        if backend is KernelBackend.HELION:
""")
    qk = replace(qk, "return self._forward_triton(qkv, positions, cos_sin_cache, kv_store)",
                 "return self._forward_triton(qkv, positions, cos_sin_cache, kv_store, torch_fp8_cast)")
    qk = replace(qk, "        block_m, num_warps = _triton_config(n_rows)", """        # Preserve stock's QK normalization reduction layout at every threshold.
        config_rows = tokens * (self._num_q_heads + self._num_kv_heads)
        block_m, num_warps = _triton_config(config_rows if torch_fp8_cast else n_rows)
        if torch_fp8_cast:
            assert fp8_kv and qkv.dtype == torch.bfloat16
""")
    qk = replace(qk, "            FP8_KV_STORE=fp8_kv,\n", "            FP8_KV_STORE=fp8_kv,\n            TORCH_FP8_CAST=torch_fp8_cast,\n")
    qk = replace(qk, '        pdl = {"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}',
                 '        pdl = {"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}\n'
                 '        if torch_fp8_cast:\n            pdl["debug"] = True  # Keep the stock cache writer bounds assertion.\n')
    qk = replace(qk, "            helion_supported(qkv)\n", "            not torch_fp8_cast\n            and helion_supported(qkv)\n")

    fa = base.stock(FA)
    fa = replace(fa, "from sglang.kernels.ops.attention.utils import assert_buffer_fits",
                 "from sglang.kernels.ops.attention.utils import assert_buffer_fits\n"
                 "from sglang.kernels.ops.kvcache.kvcache import can_use_store_cache")
    fa = replace(fa, "from sglang.srt.mem_cache.memory_pool import KVWriteLoc",
                 "from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MHATokenToKVPool")
    fa = replace(fa, "    def get_fused_kv_write_buffers(self, layer, forward_batch):\n        if (\n            self.kv_cache_dtype != torch.bfloat16",
                 """    def get_fused_kv_write_buffers(self, layer, forward_batch, *, allow_fp8=False):
        fp8 = allow_fp8 and self.kv_cache_dtype == torch.float8_e4m3fn
        if fp8 and (
            self.fa_impl_ver != 3
            or self.kv_cache_dtype_str == "auto"
            or self.kv_cache_is_mxfp8
            or layer.k_scale is not None
            or layer.v_scale is not None
            or layer.head_dim > 256
            or layer.v_head_dim != layer.head_dim
        ):
            return None
        if fp8:
            # Special pool subclasses can expose dequantized views while their
            # setters update different storage. Admit only the plain NHD writer.
            pool = self.token_to_kv_pool
            if type(pool) is SWAKVPool:
                mapping = pool.layers_mapping.get(layer.layer_id)
                if mapping is None:
                    return None
                is_swa = mapping[1]
                if is_swa != (self.use_sliding_window_kv_pool and layer.sliding_window_size >= 0):
                    return None
                pool = pool.swa_kv_pool if is_swa else pool.full_kv_pool
            elif self.use_sliding_window_kv_pool:
                return None
            if (
                type(pool) is not MHATokenToKVPool
                or pool.is_quantized_kv_cache
                or pool.kv_cache_layout != "nhd"
            ):
                return None
        if (
            (self.kv_cache_dtype != torch.bfloat16 and not fp8)""")
    fa = replace(fa, "            if buffer.shape[1:] != shape or buffer.stride()[-2:] != (shape[-1], 1):\n                return None\n        return (*buffers, locations)",
                 """            if buffer.shape[1:] != shape or buffer.stride()[-2:] != (shape[-1], 1):
                return None
            if fp8 and (not buffer.is_contiguous() or buffer.dtype != self.kv_cache_dtype):
                return None
        if fp8 and (
            locations.ndim != 1
            or locations.dtype not in (torch.int32, torch.int64)
            or locations.device != buffers[0].device
            or buffers[0].device != buffers[1].device
            or buffers[0].shape[0] != buffers[1].shape[0]
        ):
            return None
        if fp8:
            # The stock naive-indexing fallback writes padding slot zero.
            # Only replace its JIT writer, which skips zero and asserts bounds.
            k_bytes = layer.tp_k_head_num * layer.head_dim * buffers[0].element_size()
            v_bytes = layer.tp_v_head_num * layer.v_head_dim * buffers[1].element_size()
            if not buffers[0].is_cuda or not can_use_store_cache(k_bytes, v_bytes):
                return None
        return (*buffers, locations)""")

    model = base.stock(base.MODEL)
    model = replace(model, "from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend",
                    "from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend\n"
                    "from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend")
    model = replace(model, "        self, forward_batch: ForwardBatch\n    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:",
                    "        self, forward_batch: ForwardBatch, qkv: Optional[torch.Tensor] = None\n"
                    "    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:")
    model = replace(model, "        pool = get_token_to_kv_pool()\n        if not (\n            isinstance(backend, TRTLLMHAAttnBackend)",
                    """        pool = get_token_to_kv_pool()
        if isinstance(backend, FlashAttentionBackend):
            if not (
                backend.fa_impl_ver == 3
                and torch.__version__.split("+")[0] == "2.14.1"
                and qkv is not None
                and qkv.dtype == torch.bfloat16
                and qkv.is_cuda
                and qkv.dim() == 2
                and qkv.stride(-1) == 1
                and self.head_dim == 64
                and backend.kv_cache_dtype == torch.float8_e4m3fn
                and pool.dtype == torch.float8_e4m3fn
                and (
                    forward_batch.forward_mode.is_decode()
                    or forward_batch.forward_mode.is_target_verify()
                )
            ):
                return None
            buffers = backend.get_fused_kv_write_buffers(
                self.attn, forward_batch, allow_fp8=True
            )
            if (
                buffers is None
                or buffers[2].numel() < qkv.shape[0]
                or buffers[0].device != qkv.device
            ):
                return None
            k_cache, v_cache, cache_loc = buffers
            return k_cache.view(k_cache.shape[0], -1), v_cache.view(v_cache.shape[0], -1), cache_loc
        if not (
            isinstance(backend, TRTLLMHAAttnBackend)""")
    model = replace(model, "            self._fused_kv_store(forward_batch)\n", "            self._fused_kv_store(forward_batch, qkv)\n")
    model = replace(model, "        if fuse_rope:\n            q, k = self._fused_qk_norm(",
                    "        torch_fp8_cast = kv_store is not None and isinstance(get_attn_backend(), FlashAttentionBackend)\n"
                    "        if fuse_rope:\n            q, k = self._fused_qk_norm(")
    model = replace(model, "                qkv, positions, self.rotary_emb.cos_sin_cache, kv_store=kv_store\n",
                    "                qkv, positions, self.rotary_emb.cos_sin_cache, kv_store=kv_store,\n"
                    "                torch_fp8_cast=torch_fp8_cast,\n")
    model = replace(model, "            q, k = self._fused_qk_norm(qkv, kv_store=kv_store)",
                    "            q, k = self._fused_qk_norm(qkv, kv_store=kv_store, torch_fp8_cast=torch_fp8_cast)")
    return {QK: qk, FA: fa, base.MODEL: model}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    base.SOURCE = args.source.resolve()
    base.export("S009-fa3-kv-store", "fa3", updates())


if __name__ == "__main__":
    main()
