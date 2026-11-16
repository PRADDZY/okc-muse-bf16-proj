"""S027: reuse native FA3 verify scheduling within one model forward."""
import hashlib
import json

from serving import build_candidates as build
from serving.common import ROOT, write_json
from serving.foundation_candidates import export_foundation, parent_source

NAME = "S027-fa3-scheduler-reuse"
FAMILY = "fa3_scheduler_integration"
BACKEND = "python/sglang/srt/layers/attention/flashattention_backend.py"
PARENT_BACKEND_SHA = "a7b8d205742765e12bf0bad48b151007258736e31f6c97a03725cac6ca2c1d17"
CONFIG_NAME = "target-config-6b5fa7b.raw.json"
CONFIG_SHA = "439857095414fb030946020aea144b8d3545ce95b704893b341548db2e466567"
REFERENCES = (
    "python/sglang/kernels/ops/attention/flash_attention_v3.py",
    "python/sglang/kernels/aot/python/sgl_kernel/flash_attn.py",
    "python/sglang/kernels/aot/CMakeLists.txt",
)

HELPERS = '''    def _reset_fa3_verify_scheduler_cache(self, forward_batch: ForwardBatch):
        if not self._fa3_verify_reuse_enabled:
            return
        if not forward_batch.forward_mode.is_target_verify():
            return
        cache = {}
        self.forward_metadata.fa3_verify_scheduler_cache = cache
        if torch.cuda.is_current_stream_capturing():
            # A bucket can be recaptured while an older graph still exists.
            # Keep captured tensors alive until this backend is destroyed;
            # transient warmup/eager caches are not retained here.
            self._fa3_verify_graph_caches.append(cache)

    def _get_verify_scheduler_metadata(
        self, forward_batch, q, key_cache, value_cache, page_table,
        cache_seqlens, cu_seqlens_q, max_seqlen_q, window_size, causal, softcap,
    ):
        if (
            not self._fa3_verify_reuse_enabled
            or not forward_batch.forward_mode.is_target_verify()
            or self.topk > 1
            or not causal
            or softcap != 0
            or getattr(forward_batch.spec_info, "ragged_verify_layout", None) is not None
        ):
            return None
        if (
            q.ndim != 3 or key_cache.ndim != 4 or value_cache.ndim != 4
            or q.dtype != torch.float8_e4m3fn
            or key_cache.dtype != q.dtype or value_cache.dtype != q.dtype
            or q.device != key_cache.device or q.device != value_cache.device
            or not q.is_cuda
            or key_cache.shape[:3] != value_cache.shape[:3]
            or q.shape[-1] != key_cache.shape[-1]
            or key_cache.stride(-1) != 1 or value_cache.stride(-1) != 1
            or page_table is None or cache_seqlens is None or cu_seqlens_q is None
        ):
            return None
        batch_size = cache_seqlens.numel()
        if (
            batch_size == 0 or max_seqlen_q <= 0
            or q.shape[0] != batch_size * max_seqlen_q
            or cache_seqlens.ndim != 1 or cu_seqlens_q.ndim != 1
            or cu_seqlens_q.numel() != batch_size + 1
            or page_table.ndim != 2 or page_table.shape[0] != batch_size
            or page_table.dtype != torch.int32
            or cache_seqlens.dtype != torch.int32 or cu_seqlens_q.dtype != torch.int32
            or page_table.device != q.device or cache_seqlens.device != q.device
            or cu_seqlens_q.device != q.device
            or not cache_seqlens.is_contiguous() or not cu_seqlens_q.is_contiguous()
            or page_table.stride(-1) != 1
        ):
            return None
        if self._fa3_verify_native_provider is None:
            from sglang.kernels.ops.attention.flash_attention_v3 import _load_fa3_kernels

            self._fa3_verify_native_provider = (
                _load_fa3_kernels()["flash_attn_with_kvcache"]
                is self.flash_attn_with_kvcache
            )
        if not self._fa3_verify_native_provider:
            return None
        page_size = key_cache.shape[1]
        # Native paged attention uses the physical table width, including the
        # static graph capacity, rather than max(live sequence lengths).
        max_seqlen_k = page_table.shape[1] * page_size
        key = (
            q.device, q.dtype, batch_size, q.shape[0], max_seqlen_q,
            max_seqlen_k, page_size, q.shape[1], key_cache.shape[2],
            q.shape[2], value_cache.shape[3], tuple(window_size), causal,
            self.num_splits, id(cache_seqlens), id(cu_seqlens_q),
        )
        cache = self.forward_metadata.fa3_verify_scheduler_cache
        if cache is None:
            cache = {}
            self.forward_metadata.fa3_verify_scheduler_cache = cache
        if key not in cache:
            # k_new is absent. mha_fwd ignores the wrapper's new-K prefix in
            # that case, but the scheduler helper would consume it regardless.
            cache[key] = self._get_scheduler_metadata(
                batch_size=batch_size, max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k, num_heads=q.shape[1],
                num_heads_k=key_cache.shape[2], headdim=q.shape[2],
                headdim_v=value_cache.shape[3], cache_seqlens=cache_seqlens,
                qkv_dtype=q.dtype, cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=None, cu_seqlens_k_new=None, seqused_q=None,
                leftpad_k=None, page_size=page_size, max_seqlen_k_new=0,
                causal=causal, window_size=window_size, attention_chunk=0,
                has_softcap=False, num_splits=self.num_splits,
                pack_gqa=None, sm_margin=0,
            )
        # f89bc resets its mutable end semaphore after every supplied-metadata
        # call (in combine or a separate zero kernel). Layers execute serially.
        return cache[key]

'''


def candidate_source(source):
    if hashlib.sha256(source.encode()).hexdigest() != PARENT_BACKEND_SHA:
        raise ValueError("S027 requires exact S007 attention backend source")
    source = build.replace_once(source, "    get_exec,\n", "    get_disagg,\n    get_exec,\n")
    source = build.replace_once(source, "    scheduler_metadata: torch.Tensor = None\n",
        "    scheduler_metadata: torch.Tensor = None\n"
        "    # Per-forward FA3 target-verify schedules, separate from decode.\n"
        "    fa3_verify_scheduler_cache: Optional[dict] = None\n")
    source = build.replace_once(source,
        "    _kv_shard_pool: Optional[PageInterleaveKVPoolMixin] = None\n",
        "    _kv_shard_pool: Optional[PageInterleaveKVPoolMixin] = None\n"
        "    _fa3_verify_reuse_enabled: bool = False\n")
    before = '''        self._disable_scheduler_metadata_precompute = (
            _should_disable_scheduler_metadata_precompute()
        )
'''
    source = build.replace_once(source, before, before + '''        self._fa3_verify_reuse_enabled = (
            self.fa_impl_ver == 3 and device_capability[0] == 9
            and not self.is_draft_runner and not self.use_mla
            and not self._disable_scheduler_metadata_precompute
            and self._kv_shard_pool is None
            and not get_exec().overlap.enable_two_batch_overlap
            and not get_exec().graph.enable_torch_compile
            and not get_disagg().enable_pdmux
        )
        self._fa3_verify_native_provider = None
        self._fa3_verify_graph_caches = []
''')
    source = build.replace_once(source, "    def _compute_scheduler_metadata(\n",
                                HELPERS + "    def _compute_scheduler_metadata(\n")
    source = build.replace_once(source,
        "    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:\n"
        "        if self._capture_unified_verify_metadata(forward_batch):\n",
        "    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:\n"
        "        # Every warmup and actual capture enters here. Reset before the\n"
        "        # first layer so scheduler preparation is recorded in the graph.\n"
        "        if getattr(self, \"_fa3_verify_reuse_enabled\", False):\n"
        "            self._reset_fa3_verify_scheduler_cache(forward_batch)\n"
        "        if self._capture_unified_verify_metadata(forward_batch):\n")
    before = '''            else:
                result = flash_attn_with_kvcache(
                    q=q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
                    k_cache=key_cache,
                    v_cache=value_cache,
                    page_table=page_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k_new=cu_seqlens_k if not use_local_attn else None,
'''
    after = '''            else:
                q_attn = q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim)
                scheduler_metadata = None
                if (
                    getattr(self, "_fa3_verify_reuse_enabled", False)
                    and forward_batch.forward_mode.is_target_verify()
                    and not (
                        use_local_attn or use_cascade_attn or layer.is_cross_attention
                        or metadata.swa_spec_metadata is not None
                        or sinks is not None or score_mod is not None or rel_bias is not None
                    )
                ):
                    scheduler_metadata = self._get_verify_scheduler_metadata(
                        forward_batch, q_attn, key_cache, value_cache, page_table,
                        cache_seqlens, cu_seqlens_q, max_seqlen_q,
                        window_size, causal, layer.logit_cap,
                    )
                result = flash_attn_with_kvcache(
                    q=q_attn,
                    k_cache=key_cache,
                    v_cache=value_cache,
                    page_table=page_table,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_q=cu_seqlens_q,
                    scheduler_metadata=scheduler_metadata,
                    cu_seqlens_k_new=cu_seqlens_k if not use_local_attn else None,
'''
    return build.replace_once(source, before, after)


def main():
    export_foundation(NAME, FAMILY, {BACKEND: candidate_source(parent_source(BACKEND))})
    target = ROOT / "candidates" / NAME
    manifest = json.loads((target / "manifest.json").read_text())
    manifest["benchmark_reference_files"] = [
        {"path": path, "stock_sha256": hashlib.sha256(build.stock(path).encode()).hexdigest()}
        for path in REFERENCES]
    manifest["diagnostic_predecessor"] = {
        "candidate": "S024-fa3-scheduler", "status": "TWO_PROCESS_COMPONENT_PASS",
        "controller": "results/S024-run1.json",
        "controller_sha256": hashlib.sha256((ROOT / "results/S024-run1.json").read_bytes()).hexdigest(),
        "limitation": "synthetic attention sequence; actual backend integration untested"}
    manifest["benchmark_protocol"] = {
        "seeds": [1301, 1302], "fresh_processes": 2, "paired_blocks": 30,
        "minimum_member_ms": 20, "graph_context_capacity": 131072,
        "lifecycle_cases": 22, "geometry_cases": 18, "fallback_cases": 4,
        "candidate_capture_generations_per_eligible_lifecycle_case": 3,
        "timing_cases": 8, "candidate_timing_cases": 6, "parent_AA_batches": [1, 32],
        "timing_scope": "CUDA event interval includes real out-of-graph request metadata and model graph replay",
        "correctness": "exact attention outputs/LSE, live schedules and reset checks",
        "scope": "actual backend metadata and attention calls; no full transformer or TP8"}
    manifest["promotion_status"] = "INTEGRATION_UNTESTED"
    manifest["harness_dependencies"] = ["bench_fa3_scheduler_integration.py",
        "bench_fa3_scheduler.py", "bench_moe.py", "paired_timing.py"]
    manifest["harness_sha256"] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                  for name in manifest["harness_dependencies"]}
    config = (ROOT / "candidates/S024-fa3-scheduler" / CONFIG_NAME).read_bytes()
    assert hashlib.sha256(config).hexdigest() == CONFIG_SHA
    (target / CONFIG_NAME).write_bytes(config)
    manifest["model_fixture"] = {"name": CONFIG_NAME, "sha256": CONFIG_SHA}
    write_json(target / "manifest.json", manifest)


if __name__ == "__main__":
    main()
