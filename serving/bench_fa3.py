"""Byte-exact gates and real FA3 timing for the isolated S009 candidate.

This is a single-rank attention-stage experiment, not a serving score estimate.
The reference imports the unpatched source, uses real stock pool writers, and
calls the same installed FA3 implementation as the candidate.
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton
import triton.language as tl

import bench_moe as bench
from sglang.kernels.ops.attention import muse_spark_qk_norm_rope_store as fused
from sglang.kernels.ops.attention.flash_attention_v3 import flash_attn_with_kvcache
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardMode


QK_PATH = "python/sglang/kernels/ops/attention/muse_spark_qk_norm_rope_store.py"
QH, KH, D, PAGE = 16, 2, 64, 128
FP8 = torch.float8_e4m3fn
cast_fp8 = fused._torch_fp8_e4m3fn


@triton.jit
def cast_probe(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offsets, offsets < N, other=0).to(tl.float32)
    tl.store(Y + offsets, cast_fp8(x), offsets < N)


def raw_equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def load_stock(root):
    path = root / QK_PATH
    spec = importlib.util.spec_from_file_location("s009_unpatched_qk", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    assert not hasattr(module, "_torch_fp8_e4m3fn"), "Reference must be unpatched stock"
    return module


def cast_gate(record):
    values = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    expected = values.to(FP8)
    actual = torch.empty_like(expected)
    cast_probe[(triton.cdiv(values.numel(), 256),)](values, actual, values.numel(), 256)
    torch.cuda.synchronize()
    mismatches = (expected.view(torch.uint8) != actual.view(torch.uint8)).nonzero().flatten()
    indices = mismatches.tolist()
    expected_bytes = expected.view(torch.uint8).cpu().tolist()
    actual_bytes = actual.view(torch.uint8).cpu().tolist()
    def hex_row(index):
        return {"input_bf16": f"0x{index:04x}", "expected_fp8": f"0x{expected_bytes[index]:02x}",
                "actual_fp8": f"0x{actual_bytes[index]:02x}"}
    result = {"patterns": 65536, "exact": not indices,
              "reference": "CUDA torch.Tensor.to(float8_e4m3fn)",
              "mismatch_count": len(indices), "mismatches": [hex_row(i) for i in indices],
              "nan_samples": [hex_row(i) for i in (0x7F81, 0x7FC0, 0x7FFF, 0xFF81, 0xFFC0, 0xFFFF)],
              "includes": "signed zero, subnormals, halfway ties, overflow, infinities, all signed NaN payloads"}
    # Save every mismatching input/expected/actual byte before raising; the
    # failure report must survive an early gate failure without timing output.
    record(result)
    bench.emit({"cast_mismatch_count": len(indices), "first_mismatches": result["mismatches"][:16],
                "nan_samples": result["nan_samples"]})
    assert not indices, f"BF16-to-FP8 bit mismatches ({len(indices)}): {result['mismatches'][:16]}"
    return result


def default_policy_gate(stock):
    """The existing TRT/BF16 direct-store policy must remain byte-identical."""
    count = 0
    for tokens in (7, 57):
        fixture = AttentionCase(stock, query=tokens)
        locations = torch.arange(tokens, device="cuda", dtype=torch.int64)
        for dtype in (torch.bfloat16, FP8):
            for rope in (False, True):
                stores = [tuple(torch.zeros((tokens + 1, KH * D), device="cuda", dtype=torch.uint8)
                                .view(dtype) if dtype == FP8 else
                                torch.zeros((tokens + 1, KH * D), device="cuda", dtype=dtype)
                                for _ in range(2)) + (locations,) for _ in range(2)]
                args = (fixture.qkv, fixture.positions if rope else None, fixture.cos_sin if rope else None)
                old = fixture.old_op._forward_triton(*args, kv_store=stores[0])
                new = fixture.new_op._forward_triton(*args, kv_store=stores[1])
                assert all(raw_equal(a, b) for a, b in zip(old, new))
                assert all(raw_equal(a, b) for a, b in zip(stores[0][:2], stores[1][:2]))
                count += 1
    return count


class AttentionCase:
    def __init__(self, stock, batch=1, query=8, context=128, swa=False, rope=True, padding=False):
        self.batch, self.query, self.context = batch, query, context
        self.tokens, self.swa, self.rope = batch * query, swa, rope
        self.layer_id = int(swa)
        self.length = context + query
        self.pages = math.ceil(self.length / PAGE)
        self.capacity = (batch * self.pages + 2) * PAGE
        self.layer = SimpleNamespace(layer_id=self.layer_id, tp_q_head_num=QH,
            tp_k_head_num=KH, tp_v_head_num=KH, head_dim=D, v_head_dim=D,
            sliding_window_size=2048 if swa else -1, is_cross_attention=False,
            k_scale=None, v_scale=None)
        self.tables = [torch.randperm(batch * self.pages, device="cuda", dtype=torch.int64)
                       .add_(1).reshape(batch, self.pages).to(torch.int32) for _ in range(2)]
        token = torch.arange(self.tokens, device="cuda", dtype=torch.int64)
        seq, pos = token // query, context + token % query
        self.locations = [table[seq, pos // PAGE].long() * PAGE + pos % PAGE for table in self.tables]
        if padding:
            for loc in self.locations:
                loc[-1] = 0
        self.positions = pos.clone()
        # Long-position coverage without allocating a full model or checkpoint.
        self.positions.add_(32768)
        angles = torch.arange(32768 + self.length, device="cuda", dtype=torch.float32)[:, None]
        angles = angles * torch.exp(-math.log(10000) * torch.arange(0, D, 2, device="cuda") / D)
        self.cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1).contiguous()
        # Include the real O-gate projection tail: the consumed QKV slices are strided.
        self.qkv = torch.randn((self.tokens, (2 * QH + 2 * KH) * D), device="cuda", dtype=torch.bfloat16)
        self.seqlens = torch.full((batch,), self.length, device="cuda", dtype=torch.int32)
        self.cu_q = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * query
        self.old_op = stock.FusedQKNorm(head_dim=D, num_q_heads=QH, num_kv_heads=KH, eps=1e-5)
        self.new_op = fused.FusedQKNorm(head_dim=D, num_q_heads=QH, num_kv_heads=KH, eps=1e-5)
        self.pools = [SWAKVPool(size=self.capacity - PAGE, size_swa=self.capacity - PAGE,
            page_size=PAGE, dtype=FP8, head_num=KH, head_dim=D,
            swa_attention_layer_ids=[1], full_attention_layer_ids=[0], device="cuda",
            enable_memory_saver=False, enable_alt_stream=True, kv_cache_layout="nhd") for _ in range(2)]
        self.backends = []
        self.forward = SimpleNamespace(out_cache_loc=self.locations[0], out_cache_loc_is_physical=True,
            dcp_kv_mask=None, forward_mode=ForwardMode.TARGET_VERIFY if query > 1 else ForwardMode.DECODE)
        for pool in self.pools:
            backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
            backend.kv_cache_dtype, backend.kv_cache_dtype_str = FP8, "fp8_e4m3"
            backend.fa_impl_ver, backend.kv_cache_is_mxfp8 = 3, False
            backend.use_mla, backend.fa_skip_kv_cache = False, False
            backend._kv_shard_pool = None
            backend.kv_index_translator = SimpleNamespace(is_translating=False)
            backend.use_sliding_window_kv_pool, backend.token_to_kv_pool = True, pool
            backend.forward_metadata = SimpleNamespace(swa_out_cache_loc=self.locations[1])
            self.backends.append(backend)
        for layer_id in (0, 1):
            for a, b in zip(self.pools[0].get_kv_buffer(layer_id), self.pools[1].get_kv_buffer(layer_id)):
                initial = torch.randn(a.shape, device="cuda", dtype=torch.bfloat16).to(FP8)
                a.copy_(initial)
                b.copy_(initial)

    def buffers(self, side):
        return self.pools[side].get_kv_buffer(self.layer_id)

    def stage(self, candidate, attention=True):
        side = int(candidate)
        backend, pool = self.backends[side], self.pools[side]
        positions = self.positions if self.rope else None
        cos_sin = self.cos_sin if self.rope else None
        if candidate:
            buffers = backend.get_fused_kv_write_buffers(self.layer, self.forward, allow_fp8=True)
            assert buffers is not None
            k_cache, v_cache, loc = buffers
            kv_store = (k_cache.view(self.capacity, -1), v_cache.view(self.capacity, -1), loc)
            q, k = self.new_op(self.qkv, positions, cos_sin, kv_store=kv_store, torch_fp8_cast=True)
        else:
            q, k = self.old_op(self.qkv, positions, cos_sin)
            v = self.qkv[:, (QH + KH) * D:(QH + 2 * KH) * D].view(-1, KH, D)
            pool.set_kv_buffer(self.layer, KVWriteLoc.for_layer(self.forward, self.layer,
                swa_loc=self.locations[1]), k.view(-1, KH, D), v, None, None)
        q = backend.prepare_paged_mha_query(q, None, None, self.layer,
            logical_batch_size=self.batch, kv_head_num=KH, is_prefill=False)[0]
        if not attention:
            return q.view(torch.uint8), k.view(torch.uint8)
        kc, vc = pool.get_kv_buffer(self.layer_id)
        output = flash_attn_with_kvcache(q=q.view(-1, QH, D),
            k_cache=kc.view(-1, PAGE, KH, D), v_cache=vc.view(-1, PAGE, KH, D),
            page_table=self.tables[self.layer_id], cache_seqlens=self.seqlens,
            cu_seqlens_q=self.cu_q, max_seqlen_q=self.query, softmax_scale=D ** -0.5,
            causal=True, window_size=(2048, 0) if self.swa else (-1, -1), num_splits=0)
        return q.view(torch.uint8), k.view(torch.uint8), output

    def exact(self, left, right):
        if not bench.same_output(left, right):
            return False
        return all(raw_equal(a, b) for layer in (0, 1)
                   for a, b in zip(self.pools[0].get_kv_buffer(layer), self.pools[1].get_kv_buffer(layer)))

    def mutate(self):
        self.qkv.normal_()
        # Mutate addresses as well as values without changing graph tensor identities.
        # All live suffix slots remain unique and in the same request's pages.
        for loc in self.locations:
            loc.copy_(loc.reshape(self.batch, self.query).flip(-1).reshape(-1))

    def check(self, attention=True):
        before = self.qkv.clone()
        untouched = [tuple(b.clone() for b in self.buffers(side)) for side in (0, 1)]
        old, new = self.stage(False, attention), self.stage(True, attention)
        torch.cuda.synchronize()
        assert self.exact(old, new), "Stock/candidate Q, K, FA3 output or cache mismatch"
        assert raw_equal(before, self.qkv), "QKV projection was mutated"
        live = torch.zeros(self.capacity, device="cuda", dtype=torch.bool)
        live[self.locations[self.layer_id]] = True
        live[0] = False
        for side in (0, 1):
            for a, b in zip(untouched[side], self.buffers(side)):
                assert torch.equal(a.view(torch.uint8)[~live], b.view(torch.uint8)[~live]), "Untouched cache changed"
        if attention:
            assert torch.isfinite(old[-1]).all() and torch.isfinite(new[-1]).all()


def guard_gate(case, stock_root):
    backend, layer, batch = case.backends[1], case.layer, case.forward
    method = backend.get_fused_kv_write_buffers
    assert method(layer, batch) is None, "Existing BF16-only callers must remain opt-in"
    assert method(layer, batch, allow_fp8=True) is not None
    count = 2
    for obj, key, value in ((backend, "fa_impl_ver", 4), (backend, "kv_cache_dtype_str", "auto"),
        (backend, "kv_cache_is_mxfp8", True), (backend, "use_mla", True),
        (backend, "_kv_shard_pool", object()), (backend, "fa_skip_kv_cache", True),
        (backend.kv_index_translator, "is_translating", True), (layer, "is_cross_attention", True),
        (layer, "k_scale", 1.0), (layer, "v_scale", 1.0), (layer, "tp_v_head_num", KH + 1),
        (layer, "head_dim", 512), (layer, "v_head_dim", 32),
        (batch, "dcp_kv_mask", torch.ones(1, device="cuda"))):
        previous = getattr(obj, key)
        setattr(obj, key, value)
        try:
            assert method(layer, batch, allow_fp8=True) is None, key
            count += 1
        finally:
            setattr(obj, key, previous)
    from sglang.srt.layers.attention import flashattention_backend as fa_module
    with patch.object(fa_module, "can_use_store_cache", return_value=False):
        assert method(layer, batch, allow_fp8=True) is None
        count += 1
    selected_pool = case.pools[1].swa_kv_pool if case.swa else case.pools[1].full_kv_pool
    for key, value in (("quant_method", object()), ("kv_cache_layout", "hnd")):
        with patch.object(selected_pool, key, value):
            assert method(layer, batch, allow_fp8=True) is None
            count += 1
    with patch.object(backend, "token_to_kv_pool", SimpleNamespace()):
        assert method(layer, batch, allow_fp8=True) is None
        count += 1
    with patch.object(fa_module, "is_cp_active", return_value=True):
        assert method(layer, batch, allow_fp8=True) is None
        count += 1
    # A last-dimension-contiguous but row-strided pool cannot use flat addressing.
    real_get = case.pools[1].get_kv_buffer
    with patch.object(case.pools[1], "get_kv_buffer", side_effect=lambda n: tuple(x[::2] for x in real_get(n))):
        assert method(layer, batch, allow_fp8=True) is None
        count += 1
    # Model-level dispatch must reject prefill/FA4/unified and select decode/verify.
    from sglang.srt.models import muse_spark as model
    attention = model.MuseSpark1xAttention.__new__(model.MuseSpark1xAttention)
    torch.nn.Module.__init__(attention)
    attention.attn, attention.head_dim, attention.layer_idx = layer, D, case.layer_id
    memory = SimpleNamespace(enable_unified_memory=False)
    with patch.object(model, "get_attn_backend", return_value=backend), \
         patch.object(model, "get_token_to_kv_pool", return_value=case.pools[1]), \
         patch.object(model, "get_memory", return_value=memory):
        for mode, expected in ((ForwardMode.DECODE, True), (ForwardMode.TARGET_VERIFY, True),
                               (ForwardMode.EXTEND, False)):
            batch.forward_mode = mode
            assert (attention._fused_kv_store(batch, case.qkv) is not None) == expected
            count += 1
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        memory.enable_unified_memory = True
        assert attention._fused_kv_store(batch, case.qkv) is None
        memory.enable_unified_memory = False
        assert attention._fused_kv_store(batch, case.qkv.float()) is None
        count += 2
        for obj, key, value in ((backend, "fa_impl_ver", 4),
                                (attention, "head_dim", 128),
                                (backend, "kv_cache_dtype", torch.bfloat16)):
            previous = getattr(obj, key)
            setattr(obj, key, value)
            try:
                assert attention._fused_kv_store(batch, case.qkv) is None, key
                count += 1
            finally:
                setattr(obj, key, previous)
        with patch.object(torch, "__version__", "2.14.0+cu130"):
            assert attention._fused_kv_store(batch, case.qkv) is None
            count += 1
        assert attention._fused_kv_store(batch, case.qkv[:, ::2]) is None
        assert attention._fused_kv_store(batch, case.qkv.flatten()) is None
        assert attention._fused_kv_store(batch) is None
        count += 3
        with patch.object(fa_module, "can_use_store_cache", return_value=False):
            assert attention._fused_kv_store(batch, case.qkv) is None
            count += 1
    # Invoke the original and patched model methods on the same TRT backend.
    trt = model.TRTLLMHAAttnBackend.__new__(model.TRTLLMHAAttnBackend)
    trt.data_type, trt.is_xqa_impl = FP8, False
    trt._get_layer_cache_loc = lambda layer, batch: case.locations[case.layer_id]
    with patch.object(model, "get_attn_backend", return_value=trt), \
         patch.object(model, "get_token_to_kv_pool", return_value=case.pools[1]), \
         patch.object(model, "get_memory", return_value=memory):
        old_method = bench.original_function(stock_root / "python/sglang/srt/models/muse_spark.py",
                                            "_fused_kv_store", model.__dict__, "MuseSpark1xAttention")
        old, new = old_method(attention, batch), attention._fused_kv_store(batch, case.qkv)
        assert all(a.data_ptr() == b.data_ptr() and a.shape == b.shape for a, b in zip(old, new))
        count += 1
    return count


def fallback_writer_gate(stock):
    """Force stock JIT unavailability: fusion must decline its different padding policy."""
    from sglang.srt.layers.attention import flashattention_backend as fa_module
    from sglang.srt.mem_cache import memory_pool
    for swa in (False, True):
        case = AttentionCase(stock, query=8, swa=swa, padding=True)
        case.qkv[-1, (QH + KH) * D:(QH + 2 * KH) * D].fill_(7.0)
        case.buffers(0)[1].view(torch.uint8)[0].zero_()
        with patch.object(fa_module, "can_use_store_cache", return_value=False), \
             patch.object(memory_pool, "can_use_store_cache", return_value=False):
            assert case.backends[1].get_fused_kv_write_buffers(
                case.layer, case.forward, allow_fp8=True) is None
            case.stage(False, attention=False)
        expected = case.qkv[-1, (QH + KH) * D:(QH + 2 * KH) * D].to(FP8).view(KH, D)
        assert raw_equal(case.buffers(0)[1][0], expected), "Stock fallback no longer writes slot zero"
    return {"full": True, "swa": True, "fusion_declines": True,
            "stock_naive_writer": "writes padding slot zero"}


def restore_gate(case):
    """Exercise real HiCache getter waits with an asynchronous pinned-host restore.

    Only prefix rows are restored, matching stock's disjoint prefix/suffix writes.
    This checks ordering, not end-to-end HiCache overlap performance.
    """
    from sglang.srt.managers.cache_controller import LayerDoneCounter
    counters = [LayerDoneCounter(2) for _ in range(2)]
    for pool, counter in zip(case.pools, counters):
        pool.layer_transfer_counter = counter
    case.check()  # consumer=-1, ordinary idle getter path
    destinations = [case.buffers(side) for side in (0, 1)]
    source = torch.randint(0, 64, (8, KH, D), dtype=torch.uint8, pin_memory=True)
    start = int(case.tables[case.layer_id][0, 0]) * PAGE
    for buffers in destinations:
        for buffer in buffers:
            buffer.view(torch.uint8)[start:start + 8].copy_(source)
    case.check()
    expected = tuple(t.clone() for t in case.stage(False))
    torch.cuda.synchronize()
    transfer = torch.cuda.Stream()
    # Test each side independently: a preceding stock wait must not hide a
    # missing candidate wait by draining the common transfer stream first.
    for side in (0, 1):
        buffers, counter = destinations[side], counters[side]
        for buffer in buffers:
            buffer.view(torch.uint8)[start:start + 8].zero_()
        poisoned = case.stage(bool(side))
        assert not bench.same_output(expected, poisoned), "Restore fixture did not affect attention output"
        ready = torch.cuda.Event()
        ready.record()
        with torch.cuda.stream(transfer):
            transfer.wait_event(ready)
            torch.cuda._sleep(2_000_000)
            index = counter.update_producer()
            counter.set_consumer(index)
            for buffer in buffers:
                buffer.view(torch.uint8)[start:start + 8].copy_(source, non_blocking=True)
            for layer in (0, 1):
                counter.events[index].complete(layer)
        # No synchronize: the public getter must insert the event dependency.
        actual = case.stage(bool(side))
        torch.cuda.synchronize()
        assert case.exact(expected, actual), "Active HiCache restore raced the fused writer/FA3 reader"
        counter.reset()
    for buffers in destinations:
        for buffer in buffers:
            assert torch.equal(buffer.view(torch.uint8)[start:start + 8].cpu(), source)
    for pool in case.pools:
        pool.layer_transfer_counter = None
    return {"idle": True, "active": True, "independently_delayed": ["stock", "candidate"],
            "counter": "stock LayerDoneCounter",
            "transfer": "asynchronous pinned-host prefix restore", "overlap_throughput_measured": False}


def invalid_slot_child(stock, kind):
    case = AttentionCase(stock, query=1)
    case.locations[0][0] = -1 if kind == "negative" else case.capacity
    try:
        case.stage(True, attention=False)
        torch.cuda.synchronize()
    except RuntimeError as error:
        if "assert" in str(error).lower():
            print("EXPECTED_DEVICE_ASSERT", flush=True)
            return 77
        raise
    raise AssertionError("Out-of-range cache slot did not fail")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--family", choices=("fa3",), default="fa3")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--invalid-slot", choices=("negative", "upper"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    stock = load_stock(args.stock_root)
    if args.invalid_slot:
        return invalid_slot_child(stock, args.invalid_slot)
    report = {"status": "RUNNING", "family": "fa3", "seed": args.seed, "cases": [],
        "official_score": None, "device": torch.cuda.get_device_name(),
        "torch": torch.__version__, "triton": triton.__version__,
        "scope": "one-rank QK norm/RoPE, FP8 casts, real full/SWA pool writes and real FA3; no full server proof",
        "correctness": {}}
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
    save()
    try:
        assert "H200" in report["device"]
        assert torch.__version__.split("+")[0] == "2.14.1", "Conversion policy is pinned to Torch 2.14.1"
        assert triton.__version__.split("+")[0] == "3.8.0"
        def record_cast(result):
            report["correctness"]["bf16_cast"] = result
            save()
        cast_gate(record_cast)
        report["correctness"]["unchanged_default_policy_cases"] = default_policy_gate(stock)
        save()
        count = 0
        # Stock QK launch thresholds 1024/8192/65536 rows and expanded-row crossings.
        for tokens in (1, 7, 8, 16, 32, 51, 52, 56, 57, 64, 128, 256,
                       409, 410, 455, 456, 3276, 3277, 3640, 3641):
            for swa, rope in ((False, True), (True, False), (True, True), (False, False)):
                case = AttentionCase(stock, query=tokens, swa=swa, rope=rope, padding=True)
                # Include both ends of the valid address range; slot zero remains padding.
                if tokens > 1:
                    case.locations[case.layer_id][0] = case.capacity - 1
                case.check(attention=False)
                old_graph, old = bench.graph_of(lambda: case.stage(False, attention=False))
                new_graph, new = bench.graph_of(lambda: case.stage(True, attention=False))
                case.mutate()
                old_graph.replay()
                new_graph.replay()
                torch.cuda.synchronize()
                assert case.exact(old, new), "Graph input/address mutation mismatch"
                count += 1
                del old_graph, new_graph, case
        report["correctness"]["exact_stage_graph_cases"] = count
        for scale in (0.0, 1e-30, 1e19):
            for rope in (False, True):
                extreme = AttentionCase(stock, query=7, rope=rope)
                extreme.qkv.mul_(scale)
                extreme.check(attention=False)
        extreme = AttentionCase(stock, query=7)
        special = torch.tensor([float("nan"), -float("nan"), float("inf"), -float("inf"), -0.0],
                               dtype=torch.bfloat16, device="cuda")
        extreme.qkv[:, :5].copy_(special)
        extreme.qkv[:, QH * D:QH * D + 5].copy_(special)
        extreme.check(attention=False)
        report["correctness"]["extreme_qk_stage_cases"] = 7
        # Every BF16 V pattern reaches the actual fused direct scatter as well.
        case = AttentionCase(stock, query=512, swa=True)
        values = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
        case.qkv[:, (QH + KH) * D:(QH + 2 * KH) * D].copy_(values.view(512, KH * D))
        case.check(attention=False)
        report["correctness"]["raw_v_all_bf16_patterns"] = True
        case = AttentionCase(stock, batch=2, query=8, context=2048, swa=True)
        report["correctness"]["guard_cases"] = guard_gate(case, args.stock_root)
        report["correctness"]["jit_unavailable_fallback"] = fallback_writer_gate(stock)
        report["correctness"]["restore_swa"] = restore_gate(case)
        full = AttentionCase(stock, batch=2, query=8, context=2048)
        report["correctness"]["restore_full"] = restore_gate(full)
        for swa in (False, True):
            for rope in (False, True):
                padded = AttentionCase(stock, batch=2, query=8, context=2048,
                                       swa=swa, rope=rope, padding=True)
                padded.check()
        report["correctness"]["padded_real_fa3_cases"] = 4
        for kind in ("negative", "upper"):
            command = [sys.executable, str(Path(__file__).resolve()), "--stock-root", str(args.stock_root),
                       "--seed", str(args.seed), "--output", str(args.output), "--invalid-slot", kind]
            result = subprocess.run(command, capture_output=True, text=True, timeout=180)
            assert result.returncode == 77 and "EXPECTED_DEVICE_ASSERT" in result.stdout, (
                kind, result.returncode, result.stdout[-1000:], result.stderr[-2000:])
        report["correctness"]["invalid_slot_device_asserts"] = ["negative", "upper"]
        save()
        # Real workload geometries: decode and eight-token target verification;
        # full and sliding attention, short and long prefixes, up to 32 requests.
        for batch, query, context in ((1, 1, 128), (32, 1, 2048), (1, 8, 128),
                                      (8, 8, 2048), (32, 8, 2048), (32, 8, 8192)):
            for swa in (False, True):
                case = AttentionCase(stock, batch, query, context, swa=swa)
                case.check()
                for attention in (False, True):
                    result = bench.compare(lambda: case.stage(False, attention),
                                           lambda: case.stage(True, attention),
                                           30, 20, case.mutate, validator=case.exact)
                    scope = "attention" if attention else "qk-cast-cache"
                    window = "swa2048" if swa else "full"
                    result.update(name=f"fa3-b{batch}-q{query}-ctx{context}-{window}-{scope}",
                        tokens=case.tokens, batch=batch, query_tokens=query, context=context,
                        sliding_window=2048 if swa else None,
                        measurement="CUDA graph " + ("full attention stage" if attention else "QK/cast/cache stage"),
                        correctness_gate="exact Q bytes, BF16 K bytes, full KV cache bytes"
                                         + (", and real FA3 output" if attention else ""))
                    report["cases"].append(result)
                    bench.emit({k: v for k, v in result.items() if k not in ("pairs", "timing_blocks")})
                    save()
        # Profiles are separate from timings. Include both sides for launch-count proof.
        for candidate, label in ((False, "stock"), (True, "candidate")):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as profiler:
                case.stage(candidate)
                torch.cuda.synchronize()
            profiler.export_chrome_trace(str(args.output.with_suffix("." + label + ".trace.json")))
        memory = {}
        for candidate, label in ((False, "stock"), (True, "candidate")):
            torch.cuda.synchronize()
            baseline = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            output = case.stage(candidate)
            torch.cuda.synchronize()
            memory[label] = torch.cuda.max_memory_allocated() - baseline
            del output
        memory["candidate_minus_stock"] = memory["candidate"] - memory["stock"]
        report["temporary_peak_bytes"] = memory
        report["status"] = "PASS"
    except Exception as error:
        report.update(status="FAIL", error=type(error).__name__ + ": " + str(error)[-4000:])
        raise
    finally:
        save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
