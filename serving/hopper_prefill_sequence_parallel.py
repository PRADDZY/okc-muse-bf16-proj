"""Build the Hopper Muse prefill LayerNorm sequence-parallel source changes."""

SP_PATH = "python/sglang/srt/layers/layernorm_sp.py"
HOOK_PATH = "python/sglang/srt/arg_groups/layernorm_sp_hook.py"
CONTEXT_PATH = "python/sglang/srt/runtime_context.py"
MODEL_PATH = "python/sglang/srt/models/muse_spark.py"
PREFILL_GRAPH_PATH = "python/sglang/srt/model_executor/runner/prefill_cuda_graph_runner.py"
BASE_PATHS = (SP_PATH, HOOK_PATH, CONTEXT_PATH, MODEL_PATH, PREFILL_GRAPH_PATH)


def _replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected a unique pinned SGLang source anchor for {old!r}")
    return source.replace(old, new)


def _context(source):
    return _replace(source, '''    enabled: bool = False


class Flags(_FlagGroupBase):''', '''    enabled: bool = False
    hopper_marlin: bool = False


class Flags(_FlagGroupBase):''')


def _hook(source):
    source = _replace(source, '''    architectures = model_config_of(server_args).hf_config.architectures
    validate_layernorm_sp(''', '''    architectures = model_config_of(server_args).hf_config.architectures
    from sglang.srt.layers.layernorm_sp import supports_muse_hopper_marlin_sp

    hopper_marlin = bool(
        architectures
        and supports_muse_hopper_marlin_sp(
            architectures[0], cfg.tp_size, cfg.ep_size, cfg.quantization,
            cfg.moe_runner_backend, cfg.moe_a2a_backend, use_megamoe,
        )
    )
    validate_layernorm_sp(''')
    source = _replace(source, '''        enable_megamoe_for_layernorm_sp=use_megamoe,
    )
    if architectures''', '''        enable_megamoe_for_layernorm_sp=use_megamoe,
        hopper_marlin=hopper_marlin,
    )
    if hopper_marlin:
        return
    if architectures''')
    source = _replace(source, '''    enable_megamoe_for_layernorm_sp: bool = False,
) -> None:''', '''    enable_megamoe_for_layernorm_sp: bool = False,
    hopper_marlin: bool = False,
) -> None:''')
    source = _replace(source, '''        elif moe_a2a_backend != "flashinfer":''',
                      '''        elif not hopper_marlin and moe_a2a_backend != "flashinfer":''')
    return _replace(source, '''        if moe_runner_backend != "flashinfer_trtllm":''',
                    '''        if not hopper_marlin and moe_runner_backend != "flashinfer_trtllm":''')


def _sp(source):
    source = _replace(source, '''from sglang.srt.runtime_context import (
    get_flags,''', '''from sglang.srt.runtime_context import (
    get_exec,
    get_flags,''')
    source = _replace(source, '''def initialize_layernorm_sp(*, model_config) -> None:''', '''def supports_muse_hopper_marlin_sp(
    architecture, tp_size, ep_size, quantization, moe_runner, moe_a2a, use_megamoe,
) -> bool:
    from sglang.srt.utils.common import get_device_capability, is_cuda

    return (
        is_muse_spark_architecture(architecture)
        and (tp_size, ep_size) == (8, 8)
        and quantization == "modelopt_fp4"
        and moe_runner == "marlin"
        and moe_a2a == "none"
        and not use_megamoe
        and is_cuda()
        and get_device_capability() == (9, 0)
    )


def initialize_layernorm_sp(*, model_config) -> None:''')
    source = _replace(source, '''    get_flags().sp.enabled = bool(
        get_parallel().enable_layernorm_sp
        and architectures
        and architectures[0] in SP_SUPPORTED_ARCHITECTURES
    )''', '''    parallel = get_parallel()
    flags = get_flags().sp
    flags.enabled = bool(
        parallel.enable_layernorm_sp
        and architectures
        and architectures[0] in SP_SUPPORTED_ARCHITECTURES
    )
    flags.hopper_marlin = False
    if not flags.enabled or not is_muse_spark_architecture(architectures[0]):
        return
    execution = get_exec()
    if execution.moe.moe_runner_backend != "marlin":
        return
    from sglang.srt.environ import envs

    flags.hopper_marlin = bool(
        supports_muse_hopper_marlin_sp(
            architectures[0], parallel.tp_size, parallel.moe_ep_size,
            model_config.quantization, execution.moe.moe_runner_backend,
            execution.moe.moe_a2a_backend, parallel.enable_megamoe_for_layernorm_sp,
        )
        and model_config.dtype == torch.bfloat16
        and parallel.attn_tp_size == parallel.tp_size
        and parallel.attn_cp_size == 1
        and not parallel.dcp_enabled
        and not execution.comm.enable_quant_communications
        and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
    )
    flags.enabled = flags.hopper_marlin''')
    source = _replace(source, '''def runs_sp(forward_mode) -> bool:''', '''def hopper_marlin_sp_enabled() -> bool:
    return get_flags().sp.hopper_marlin


def runs_sp(forward_mode, *, num_tokens=None, dtype=None) -> bool:''')
    source = _replace(source, '''    return layernorm_sp_enabled() and forward_mode == ForwardMode.EXTEND''', '''    if not layernorm_sp_enabled() or forward_mode != ForwardMode.EXTEND:
        return False
    if not hopper_marlin_sp_enabled():
        return True
    return (
        dtype == torch.bfloat16
        and num_tokens is not None
        and num_tokens >= 4096
        and num_tokens % get_parallel().tp_size == 0
    )


def outputs_run_sp(forward_mode, num_tokens, hidden_states) -> bool:
    if not runs_sp(forward_mode, num_tokens=num_tokens, dtype=hidden_states.dtype):
        return False
    if not hopper_marlin_sp_enabled():
        return True
    # On graph replay the forward flag can be stale. A fallback returns the
    # complete token axis, while the sharded path leaves only this rank's rows.
    return hidden_states.shape[0] == num_tokens // get_parallel().tp_size''')
    source = _replace(source, '''    if not runs_sp(forward_mode) or input_ids is None:
        return hidden_states, hidden_states_before_norm
    num_tokens = input_ids.shape[0]''', '''    if input_ids is None:
        return hidden_states, hidden_states_before_norm
    num_tokens = input_ids.shape[0]
    if not outputs_run_sp(forward_mode, num_tokens, hidden_states):
        return hidden_states, hidden_states_before_norm''')
    return _replace(source, '''    if (
        not (_HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False))''', '''    if hopper_marlin_sp_enabled():
        return False
    if (
        not (_HAS_TORCH_SYMM_MEM_FUSED or getattr(linear, "_sp_use_cutlass", False))''')


def _model(source):
    source = _replace(source, '''    ) -> torch.Tensor:
        ar_workspace = self.finalize_ar_workspace''', '''    ) -> torch.Tensor:
        if layernorm_sp.hopper_marlin_sp_enabled() and get_forward().sp_active:
            output = self._forward_hopper_sp_experts(hidden_states)
            return self._reduce_and_unpool(output)
        ar_workspace = self.finalize_ar_workspace''')
    source = _replace(source, '''    def _forward_sp_experts(
        self,''', '''    def _prepare_prefill_sp_routes(
        self, hidden_states: torch.Tensor, router_input: Optional[torch.Tensor] = None
    ):
        # Keep the replicated BF16 hi/lo router GEMM at the original shape.
        # Even tiny FP32 changes from sharding its rows can change a top-k ID.
        main_stream = torch.cuda.current_stream(hidden_states.device)
        if router_input is None:
            router_input = layernorm_sp.sp_exit_gather(
                hidden_states, num_tokens=layernorm_sp.sp_num_tokens()
            )
        side_stream = self._side_stream()
        side_stream.wait_stream(main_stream)
        with torch.cuda.stream(side_stream):
            router_logits = self.gate.forward_split2(router_input)
            topk_scores, topk_ids, _ = self._routing_op()(
                None, router_logits, self.top_k, True, want_packed=True
            )

        expert_input = hidden_states
        if self.pre_expert_proj is not None:
            expert_input = bf16_gemm_dispatch(
                expert_input, self.pre_expert_proj.weight, None
            )
        if self.pre_expert_norm is not None:
            expert_input = self.pre_expert_norm(expert_input)
        main_stream.wait_stream(side_stream)
        if not torch.cuda.is_current_stream_capturing():
            topk_scores.record_stream(main_stream)
            topk_ids.record_stream(main_stream)
        return expert_input, topk_scores, topk_ids

    def _forward_hopper_sp_experts(self, hidden_states: torch.Tensor) -> torch.Tensor:
        expert_input, topk_scores, topk_ids = self._prepare_prefill_sp_routes(hidden_states)
        num_tokens = layernorm_sp.sp_num_tokens()
        # The router already produced full-sequence scores and IDs. The
        # expert inputs are still row-sharded after local pooling and norm.
        expert_input = layernorm_sp.sp_exit_gather(expert_input, num_tokens=num_tokens)
        if (capturer := get_global_experts_capturer()) is not None:
            capturer.capture(layer_id=self.layer_idx, topk_indices=topk_ids)
        combined = self.experts(
            expert_input, topk_scores, topk_ids, self.experts.post_expert_norm
        )
        # Sum the same BF16 expert results on the row owners before the
        # replicated unpooler weights are applied to their own token slices.
        shard = combined.new_empty((hidden_states.shape[0], combined.shape[-1]))
        get_parallel().tp_group.reduce_scatter_tensor(shard, combined.contiguous())
        return shard

    def _forward_sp_experts(
        self,''')
    source = _replace(source, '''        if layernorm_sp.layernorm_sp_enabled():
            # Scope CUTLASS''', '''        if layernorm_sp.layernorm_sp_enabled() and not layernorm_sp.hopper_marlin_sp_enabled():
            # Scope CUTLASS''')
    source = _replace(source, '''        sp_active = layernorm_sp.runs_sp(forward_batch.forward_mode)
        get_forward().set("sp_active", sp_active)''', '''        sp_active = layernorm_sp.runs_sp(
            forward_batch.forward_mode, num_tokens=hidden_states.shape[0], dtype=hidden_states.dtype
        )
        get_forward().set("sp_active", sp_active)''')
    source = _replace(source, '''        if aux_hidden_states is not None and layernorm_sp.runs_sp(
            forward_batch.forward_mode
        ):
            # DFLASH''', '''        num_tokens = input_ids.shape[0] if input_ids is not None else input_embeds.shape[0]
        sp_output = layernorm_sp.outputs_run_sp(forward_batch.forward_mode, num_tokens, hidden_states)
        if aux_hidden_states is not None and sp_output:
            # DFLASH''')
    source = _replace(source, '''            num_tokens = (
                input_ids.shape[0] if input_ids is not None else input_embeds.shape[0]
            )
            # Pack while''', '''            # Pack while''')
    return _replace(source, '''            and layernorm_sp.runs_sp(forward_batch.forward_mode)
        ):
            hidden_states = layernorm_sp.sp_exit_gather(''', '''            and sp_output
        ):
            hidden_states = layernorm_sp.sp_exit_gather(''')


def _prefill_graph(source):
    return _replace(source, '''        if getattr(self, "enable_cp_bcg_capture", False):
            if not is_cp_active(forward_batch):''', '''        from sglang.srt.layers import layernorm_sp

        if layernorm_sp.hopper_marlin_sp_enabled():
            # Prefill captures use EXTEND and replay pads to a static bucket.
            # Match the live forward's path before admitting a captured body;
            # mixed or uneven token batches use the original eager path when
            # the chosen bucket was captured with sharded row ownership.
            mode = forward_batch.forward_mode
            if any(
                getattr(forward_batch, field, None) == ForwardMode.MIXED
                for field in ("global_forward_mode", "_original_forward_mode")
            ):
                mode = ForwardMode.MIXED
            num_tokens = len(forward_batch.input_ids)
            bucket_tokens = self._pad_to_bucket(num_tokens, self.capture_num_tokens)
            eager_sp = layernorm_sp.runs_sp(
                mode, num_tokens=num_tokens, dtype=torch.bfloat16
            )
            captured_sp = layernorm_sp.runs_sp(
                ForwardMode.EXTEND, num_tokens=bucket_tokens, dtype=torch.bfloat16
            )
            if eager_sp != captured_sp:
                return False
            # The full-graph eager tail receives raw token counts, unlike
            # breakable replay's static tail. Its local shard must have the
            # same slice boundaries as the replayed transformer output.
            if captured_sp and self._is_full_backend and num_tokens != bucket_tokens:
                return False
        if getattr(self, "enable_cp_bcg_capture", False):
            if not is_cp_active(forward_batch):''')


def candidate_sources(sources):
    """Apply the prefill changes atop exact S041 sources and the pinned base."""
    result = dict(sources)
    for path, transform in (
        (SP_PATH, _sp), (HOOK_PATH, _hook), (CONTEXT_PATH, _context), (MODEL_PATH, _model),
        (PREFILL_GRAPH_PATH, _prefill_graph),
    ):
        result[path] = transform(result[path])
    return result
