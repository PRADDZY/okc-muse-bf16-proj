"""Exact-byte, single-H200 FA4 screens against the reconstructed S007 parent.

Real backend/cache writer/table QK norm-RoPE/FA4 and dense projections, synthetic
TP8-local draft dimensions. No model weights, TP collectives, or serving claims.
"""
import argparse
import ast
from collections import Counter
import hashlib
import inspect
from itertools import accumulate
import json
import math
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch
import torch.nn.functional as F
import bench_moe as bench

BACKEND = "python/sglang/srt/layers/attention/flashattention_backend.py"
WRAPPER = "python/sglang/kernels/ops/attention/flash_attention_v4.py"
QH, KH, D, HIDDEN = 8, 1, 128, 8192
PRODUCTION_PAGE, PRODUCTION_WINDOW = 1, 2047
DRAFT_CONFIG_NAME = "draft-config-46c90f4.raw.json"
DRAFT_CONFIG_SHA256 = "2f88d111418b4018678b8a80ed0bdf83c14b0e395cd6cc163153bce4dd8ba0ae"


def load_pinned_draft_config():
    paths = (Path(__file__).with_name(DRAFT_CONFIG_NAME),
             Path(__file__).parent / "snapshots" / DRAFT_CONFIG_NAME)
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing pinned draft config: {DRAFT_CONFIG_NAME}")
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == DRAFT_CONFIG_SHA256, "Draft config hash mismatch"
    config = json.loads(raw)
    assert (config["num_attention_heads"] // 8,
            max(1, config["num_key_value_heads"] // 8),
            config["head_dim"], config["hidden_size"]) == (QH, KH, D, HIDDEN)
    assert config["dtype"] == "bfloat16" and config["attention_bias"] is False
    assert config["dflash_config"]["block_size"] == 8
    assert config["num_hidden_layers"] == 5
    assert config["rms_norm_eps"] == 1e-5 and config["rope_theta"] == 500000
    return config, {"path": str(path.resolve()), "sha256": DRAFT_CONFIG_SHA256,
        "repository": "RadixArk/Muse-Spark-Open-DFlash2",
        "revision": "46c90f412549c472941a68382d91a99e5e6372a0", "config": config}


def verify_production_attention(config, backend):
    from sglang.srt.models import dflash
    hf_config = SimpleNamespace(**config)
    hf_config.get_text_config = lambda: hf_config
    layers = [dflash._get_dflash_layer_attention_params(hf_config, i)
              for i in range(config["num_hidden_layers"])]
    assert all(window == PRODUCTION_WINDOW and kind == backend.AttentionType.ENCODER_ONLY
               for window, kind in layers), "Production attention path changed"
    return {"model_source": dflash.__file__, "tp_size": 8,
        "attention_type": "ENCODER_ONLY", "causal": False,
        "config_sliding_window": config["sliding_window"],
        "backend_window_size": [PRODUCTION_WINDOW, PRODUCTION_WINDOW],
        "layer_count": len(layers), "page_size": PRODUCTION_PAGE,
        "kv_cache_layout": "nhd", "num_splits": 0, "provided_output_buffer": False,
        "page_source": "S007 resolved page_size=1; ModelRunner uses get_schedule().page_size for draft too",
        "output_source": "TARGET_VERIFY bypasses prefill output wrapper; ForwardBatch._attn_output defaults None"}


def source_function(path, name, namespace, class_name=None):
    """Extract one function with its source module's future-import semantics."""
    tree = ast.parse(path.read_text(), filename=str(path))
    future_imports = [node for node in tree.body
                      if isinstance(node, ast.ImportFrom) and node.module == "__future__"]
    body = tree.body
    if class_name is not None:
        body = next(node for node in body
                    if isinstance(node, ast.ClassDef) and node.name == class_name).body
    function = next(node for node in body
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name)
    scope = dict(namespace)
    module = ast.Module(body=[*future_imports, function], type_ignores=[])
    # TYPE_CHECKING-only names (such as RadixAttention) must stay postponed,
    # just as when the original module is imported. Do not inherit our flags.
    exec(compile(module, str(path), "exec", dont_inherit=True), scope)
    return scope[name]


def graph_on_warmed_stream(fn):
    """Warm projections and FA4 on the same explicit stream used for capture."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with bench.CAPTURE_CONTEXT():
        with torch.cuda.graph(graph, stream=stream):
            output = fn()
    torch.cuda.current_stream().wait_stream(stream)
    return graph, output


def raw_equal(a, b):
    if isinstance(a, (tuple, list)):
        return isinstance(b, (tuple, list)) and len(a) == len(b) and all(raw_equal(x, y) for x, y in zip(a, b))
    if a is None or b is None:
        return a is b
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def load_paths(root, family):
    from sglang.srt.layers.attention import flashattention_backend as backend
    from sglang.kernels.ops.attention import flash_attention_v4 as wrapper
    from sglang.kernels.ops.attention.flash_attn.cute import interface

    old_wrapper = source_function(root / WRAPPER, "flash_attn_with_kvcache", wrapper.__dict__)
    wrappers = (old_wrapper, wrapper.flash_attn_with_kvcache)
    installed = Path(backend.__file__)
    sources = (root / BACKEND, installed)
    methods = []
    for source, call in zip(sources, wrappers):
        namespace = dict(backend.__dict__)
        namespace["flash_attn_with_kvcache"] = call
        methods.append(source_function(source, "forward_extend", namespace, "FlashAttentionBackend"))
    old_backend = (root / BACKEND).read_text()
    new_backend = installed.read_text()
    old_wrap_text = (root / WRAPPER).read_text()
    new_wrap_text = Path(wrapper.__file__).read_text()
    assert "_prepare_fa4_draft_query" not in old_backend
    assert "omit_final_lse" not in old_wrap_text
    assert ("_prepare_fa4_draft_query" in new_backend) == (family == "fa4_q")
    assert ("omit_final_lse" in new_wrap_text) == (family == "fa4_lse")
    proof = {"parent_root": str(root.resolve()), "installed_backend": str(installed),
             "installed_wrapper": wrapper.__file__, "actual_fa4_interface": interface.__file__,
             "hashes": {name: hashlib.sha256(text.encode()).hexdigest() for name, text in
                        (("parent_backend", old_backend), ("candidate_backend", new_backend),
                         ("parent_wrapper", old_wrap_text), ("candidate_wrapper", new_wrap_text))}}
    return backend, wrapper, interface, methods, wrappers, proof


class Case:
    def __init__(self, backend, methods, batch=1, context=128, page=PRODUCTION_PAGE,
                 splits=0, window=PRODUCTION_WINDOW, ragged=False, output_buffer=False,
                 causal=False):
        from sglang.kernels.ops.attention.table_qk_norm_rope import table_qk_norm_rope_
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        self.norm = table_qk_norm_rope_
        self.batch, self.context, self.page = batch, context, page
        self.splits, self.window = splits, window
        self.causal, self.output_buffer = causal, output_buffer
        qlens = [8 if not ragged else (8, 7, 1, 0)[i % 4] for i in range(batch)]
        self.qlens = qlens
        self.tokens = sum(qlens)
        prefixes = [max(0, context - (i % 3)) for i in range(batch)]
        lengths = [p + q for p, q in zip(prefixes, qlens)]
        self.max_pages = max(1, math.ceil(max(lengths) / page))
        self.capacity = (batch * self.max_pages + 2) * page
        self.table = torch.randperm(batch * self.max_pages, device="cuda", dtype=torch.int64).add_(1).reshape(batch, self.max_pages).int()
        req = [i for i, q in enumerate(qlens) for _ in range(q)]
        pos = [prefixes[i] + j for i, q in enumerate(qlens) for j in range(q)]
        self.req = torch.tensor(req, device="cuda", dtype=torch.int64)
        self.logical_pos = torch.tensor(pos, device="cuda", dtype=torch.int64)
        self.loc = self.table[self.req, self.logical_pos // page].long() * page + self.logical_pos % page
        self.positions = self.logical_pos.clone()
        self.seqlens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
        self.cu_q = torch.tensor([0] + list(accumulate(qlens)), device="cuda", dtype=torch.int32)
        self.layer = SimpleNamespace(layer_id=0, tp_q_head_num=QH, tp_k_head_num=KH,
            tp_v_head_num=KH, head_dim=D, v_head_dim=D, k_scale=None, v_scale=None,
            sliding_window_size=window, is_cross_attention=False,
            attn_type=(backend.AttentionType.DECODER if causal else backend.AttentionType.ENCODER_ONLY),
            scaling=D ** -0.5, logit_cap=0.0)
        self.forward = SimpleNamespace(out_cache_loc=self.loc, out_cache_loc_is_physical=True,
            forward_mode=ForwardMode.TARGET_VERIFY, spec_algorithm=SpeculativeAlgorithm.DFLASH,
            batch_size=batch, dcp_kv_mask=None, kv_loc_plan=None)
        width = (QH + 2 * KH) * D
        self.hidden = torch.randn((self.tokens, HIDDEN), device="cuda", dtype=torch.bfloat16)
        self.qweight = torch.randn((width, HIDDEN), device="cuda", dtype=torch.bfloat16) * 0.01
        self.oweight = torch.randn((HIDDEN, QH * D), device="cuda", dtype=torch.bfloat16) * 0.01
        self.qnorm = torch.ones(D, device="cuda", dtype=torch.bfloat16)
        self.knorm = torch.ones_like(self.qnorm)
        self.rotary = RotaryEmbedding(D, D, max(lengths) + 1024, 500000,
                                      True, torch.bfloat16).cuda()
        self.cos_sin = self.rotary.cos_sin_cache
        self.prepared = torch.empty((self.tokens, width), device="cuda", dtype=torch.bfloat16)
        self.backends = []
        self.pool_initial = None
        for method in methods:
            pool = MHATokenToKVPool(size=self.capacity - page, page_size=page,
                dtype=torch.bfloat16, head_num=KH, head_dim=D, layer_num=1,
                device="cuda", enable_memory_saver=False, kv_cache_layout="nhd")
            for buf in pool.get_kv_buffer(0):
                buf.zero_()
            obj = backend.FlashAttentionBackend.__new__(backend.FlashAttentionBackend)
            obj.fa_impl_ver, obj.is_draft_runner = 4, True
            obj.use_mla, obj.fa_skip_kv_cache = False, False
            obj.kv_cache_dtype, obj.kv_cache_dtype_str = torch.bfloat16, "auto"
            obj.kv_cache_is_mxfp8 = False
            obj.local_attn_builder = None
            obj.use_sliding_window_kv_pool = False
            obj.topk, obj.num_splits, obj.page_size = 1, splits, page
            obj.token_to_kv_pool = pool
            obj.forward_metadata = SimpleNamespace(image_token_ranges=None,
                swa_spec_metadata=None, page_table=self.table, cu_seqlens_q=self.cu_q,
                cache_seqlens_int32=self.seqlens, max_seq_len_q=max(qlens),
                cu_seqlens_k=None, swa_out_cache_loc=None)
            obj.run = MethodType(method, obj)
            self.backends.append(obj)
        self.outputs = [torch.empty((self.tokens, QH * D), device="cuda", dtype=torch.bfloat16)
                        if output_buffer else None for _ in range(2)]
        self.last_qkv = [None, None]
        self.mutate()

    def buffers(self, side):
        return self.backends[side].token_to_kv_pool.get_kv_buffer(0)

    def mutate(self):
        self.hidden.normal_()
        self.prepared.normal_()
        self.positions.copy_(self.logical_pos + int(torch.randint(0, 512, ()).item()))
        self.norm(self.prepared, self.positions, self.qnorm, self.knorm,
                  self.cos_sin, QH, KH, D, 1e-5)
        # Change physical pages without changing the captured tensor identities.
        self.table.copy_(self.table.roll(1, dims=1))
        self.loc.copy_(self.table[self.req, self.logical_pos // self.page].long() * self.page + self.logical_pos % self.page)
        for old, new in zip(self.buffers(0), self.buffers(1)):
            old.normal_()
            new.copy_(old)

    def stage(self, side, enclosing=False, return_lse=False):
        qkv = F.linear(self.hidden, self.qweight) if enclosing else self.prepared
        if enclosing:
            self.norm(qkv, self.positions, self.qnorm, self.knorm,
                      self.cos_sin, QH, KH, D, 1e-5)
        self.last_qkv[side] = qkv
        q, k, v = qkv.split((QH * D, KH * D, KH * D), -1)
        self.forward._attn_output = self.outputs[side]
        result = self.backends[side].run(q, k.view(-1, KH, D), v.view(-1, KH, D),
                                       self.layer, self.forward, return_lse=return_lse)
        if return_lse:
            out, lse = result
            return (F.linear(out, self.oweight) if enclosing else out), lse
        return F.linear(result, self.oweight) if enclosing else result

    def exact(self, a, b):
        return raw_equal(a, b) and raw_equal(self.buffers(0), self.buffers(1))

    def check(self, enclosing=False, return_lse=False):
        initial = tuple(x.clone() for x in self.buffers(0))
        prepared = self.prepared.clone()
        left, right = self.stage(0, enclosing, return_lse), self.stage(1, enclosing, return_lse)
        torch.cuda.synchronize()
        assert self.exact(left, right), "FA4 output/LSE/cache byte mismatch"
        assert raw_equal(self.last_qkv[0], self.last_qkv[1]), "QKV arithmetic changed"
        assert raw_equal(prepared, self.prepared), "Prepared QKV mutated"
        untouched = torch.ones(self.capacity, device="cuda", dtype=torch.bool)
        untouched[self.loc] = False
        for old, new in zip(initial, self.buffers(1)):
            assert raw_equal(old[untouched], new[untouched]), "Unrelated cache rows changed"
        return {"batch": self.batch, "tokens": self.tokens, "context": self.context,
                "page": self.page, "splits": self.splits, "window": self.window,
                 "causal": self.causal, "output_buffer": self.output_buffer,
                 "backend_window_size": [self.window, 0 if self.causal else self.window],
                "qlens": self.qlens, "enclosing": enclosing, "return_lse": return_lse,
                "exact_bytes": True}


def query_guard_checks(backend):
    helper = backend._prepare_fa4_draft_query
    checks = []
    for dtype, width, col_step, offset, enabled in (
        (torch.bfloat16, 128, 1, 0, True), (torch.bfloat16, 128, 1, 1, True),
        (torch.bfloat16, 128, 2, 0, True), (torch.float16, 128, 1, 0, True),
        (torch.bfloat16, 256, 1, 0, True), (torch.bfloat16, 128, 1, 0, False)):
        backing = torch.randn((9, (QH + 2) * width * col_step + 16), device="cuda", dtype=dtype)
        q = backing[:, offset:offset + QH * width * col_step:col_step]
        expected = q.contiguous().view(-1, QH, width)
        actual = helper(q, QH, width, allow_strided=enabled)
        assert raw_equal(expected, actual)
        admitted = enabled and dtype == torch.bfloat16 and width == 128 and col_step == 1 and offset == 0
        assert (actual.data_ptr() == q.data_ptr()) == admitted
        checks.append({"dtype": str(dtype), "head_dim": width, "col_step": col_step,
                       "offset": offset, "enabled": enabled, "admitted": admitted})
    return checks


def wrapper_flag_checks(wrappers, fixture, candidate_omits):
    # Inspect only argument propagation: the real kernels run in the cases below.
    observed = []
    for side, original in enumerate(wrappers):
        fn = inspect.unwrap(original)
        namespace = dict(fn.__globals__)
        def sink(**kw):
            observed.append(kw["return_softmax_lse"])
            return (kw["q"], torch.empty(0, device="cuda"))
        namespace["flash_attn_varlen_func"] = sink
        source = Path(fn.__code__.co_filename)
        call = source_function(source, "flash_attn_with_kvcache", namespace)
        q = fixture.prepared[:, :QH * D].contiguous().view(-1, QH, D)
        k, v = fixture.buffers(side)
        kwargs = dict(q=q, k_cache=k.view(-1, fixture.page, KH, D),
            v_cache=v.view(-1, fixture.page, KH, D), page_table=fixture.table,
            cu_seqlens_q=fixture.cu_q, cache_seqlens=fixture.seqlens)
        for requested in (False, True):
            call(**kwargs, return_softmax_lse=requested)
            assert observed[-1] == (requested or not (side == 1 and candidate_omits))
        with torch.enable_grad():
            call(**kwargs)
            assert observed[-1] is True
        call(**kwargs, sinks=torch.zeros(QH, device="cuda"))
        assert observed[-1] is True
        for change in ({"q": q.to(torch.float16)},
                       {"q": q[..., :64]}, {"aux_tensors": [q]},
                       {"rel_bias_prep_cache": {}}):
            call(**(kwargs | change))
            assert observed[-1] is True
    return {"request_grad_sink_flags": observed, "exact": True}


def real_lse_gate(wrapper, fixture, family):
    """Observe the real CuTe call/result, leaving numerical work intact."""
    original = wrapper._flash_attn_varlen_func
    seen = []
    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        seen.append({"requested": kwargs["return_lse"],
                     "final_lse_is_none": result[1] is None,
                     "causal": kwargs["causal"], "window_size": list(kwargs["window_size"]),
                     "page_size": kwargs["k"].shape[1], "q_shape": list(kwargs["q"].shape),
                     "q_stride": list(kwargs["q"].stride()),
                     "provided_output_buffer": kwargs.get("out") is not None})
        return result
    wrapper._flash_attn_varlen_func = observe
    try:
        fixture.stage(0)
        fixture.stage(1)
        fixture.stage(1, return_lse=True)
        torch.cuda.synchronize()
    finally:
        wrapper._flash_attn_varlen_func = original
    assert len(seen) == 3
    omitted = family == "fa4_lse"
    for result, requested, absent in zip(seen, (True, not omitted, True), (False, omitted, False)):
        assert result["requested"] == requested and result["final_lse_is_none"] == absent
        assert result["causal"] == fixture.causal
        assert result["window_size"] == [fixture.window, 0 if fixture.causal else fixture.window]
        assert result["page_size"] == fixture.page
        assert result["provided_output_buffer"] == fixture.output_buffer
    if family == "fa4_q":
        assert seen[0]["q_stride"] == [QH * D, D, 1]
        assert seen[1]["q_stride"] == [(QH + 2 * KH) * D, D, 1]
    return seen


def compile_order_gate(interface, fixture):
    """A clean correctness-only cache for each stride compilation order."""
    fwd = interface._flash_attn_fwd
    saved = fwd.compile_cache
    checked = []
    try:
        for order in ((0, 1), (1, 0)):
            fwd.compile_cache = {}
            outputs = {}
            for side in order:
                outputs[side] = fixture.stage(side)
            torch.cuda.synchronize()
            assert fixture.exact(outputs[0], outputs[1]), "FA4 compile order affected bytes"
            checked.append(list(order))
    finally:
        fwd.compile_cache = saved
    return checked


def trace_counts(path):
    events = json.loads(path.read_text())["traceEvents"]
    result = {}
    for span in events:
        if span.get("ph") != "X" or not span.get("name", "").startswith("FA4_"):
            continue
        counts = Counter(e["name"] for e in events if e.get("cat") in ("kernel", "gpu_memcpy")
                         and span["ts"] <= e.get("ts", -1) < span["ts"] + span["dur"])
        aten = Counter(e["name"] for e in events if e.get("ph") == "X"
                       and e.get("name", "").startswith("aten::")
                       and span["ts"] <= e.get("ts", -1) < span["ts"] + span["dur"])
        result[span["name"]] = {"gpu": dict(counts), "aten": dict(aten)}
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--family", choices=("fa4_q", "fa4_lse"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    report = {"status": "RUNNING", "family": args.family, "seed": args.seed, "cases": [],
        "official_score": None, "device": torch.cuda.get_device_name(),
        "scope": "pinned DFlash2 noncausal SWA2048/page1 FA4 plus local QKV projection/norm/RoPE/cache/output projection; synthetic weights",
        "prior_fixture_scope": "Earlier FA4 screens used causal attention and page128 timings; they do not establish production-path performance",
        "dimensions": {"local_q_heads": QH, "local_kv_heads": KH, "head_dim": D, "hidden_size": HIDDEN},
        "limitations": ["No TP8 collectives or checkpoint/model tokens", "No full-model TTFT/throughput or HiCache restore experiment",
                        "Unsupported features retain the original path; static guard tests do not validate their kernels"]}
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    save()
    original_graph_of = bench.graph_of
    bench.graph_of = graph_on_warmed_stream
    try:
        assert "H200" in report["device"], report["device"]
        draft_config, report["draft_config_proof"] = load_pinned_draft_config()
        backend, wrapper, interface, methods, wrappers, proof = load_paths(args.stock_root, args.family)
        report["source_proof"] = proof
        report["production_attention"] = verify_production_attention(draft_config, backend)
        if args.family == "fa4_q":
            report["query_guard_checks"] = query_guard_checks(backend)
        fixture = Case(backend, methods, batch=4, context=129, ragged=True, output_buffer=True)
        report["wrapper_flag_checks"] = wrapper_flag_checks(wrappers, fixture, args.family == "fa4_lse")
        report["actual_final_lse"] = real_lse_gate(wrapper, fixture, args.family)
        if args.family == "fa4_q":
            report["compile_order_checks"] = compile_order_gate(interface, fixture)
        split_fixture = Case(backend, methods, batch=2, context=4096, splits=2)
        report["split_kv_final_lse"] = real_lse_gate(wrapper, split_fixture, args.family)
        del split_fixture, fixture
        checks = []
        geometries = [(1, 0, 1, 0, 2047, False, False), (2, 127, 1, 0, 2047, False, False),
            (4, 129, 1, 1, 2047, True, False), (2, 2047, 1, 2, 2047, False, False),
            (4, 2048, 1, 0, 2047, True, False), (1, 32768, 1, 0, 2047, False, False),
            (31, 128, 1, 0, 2047, False, False), (32, 4096, 1, 0, 2047, False, False),
            # Extra layout/causality coverage; production timings below use page1/noncausal.
            (2, 2047, 128, 2, -1, False, True), (4, 2048, 128, 0, 1024, True, True)]
        for b, c, page, splits, window, ragged, causal in geometries:
            fixture = Case(backend, methods, b, c, page, splits, window, ragged, b % 2 == 0, causal)
            for enclosing, requested in ((False, False), (True, False), (False, True)):
                checks.append(fixture.check(enclosing, requested))
            old_graph, old_out = bench.graph_of(lambda: fixture.stage(0, True))
            new_graph, new_out = bench.graph_of(lambda: fixture.stage(1, True))
            for _ in range(3):
                fixture.mutate()
                old_graph.replay()
                new_graph.replay()
                torch.cuda.synchronize()
                assert fixture.exact(old_out, new_out), "Mutated CUDA graph byte mismatch"
            del old_graph, new_graph, fixture
            report["correctness_cases"] = checks
            save()
        for enclosing in (False, True):
            for batch, context, splits in ((1, 128, 0), (16, 2048, 0), (32, 4096, 0), (2, 4096, 2)):
                fixture = Case(backend, methods, batch, context, splits=splits)
                fixture.check(enclosing)
                assert (fixture.page, fixture.window, fixture.causal, fixture.output_buffer) == (
                    PRODUCTION_PAGE, PRODUCTION_WINDOW, False, False)
                result = bench.compare(lambda: fixture.stage(0, enclosing), lambda: fixture.stage(1, enclosing),
                                       30, 20, fixture.mutate, validator=fixture.exact)
                stage = "enclosing" if enclosing else "attention"
                result.update(name=f"{stage}-noncausal-swa2048-page1-b{batch}-k{context}-split{splits}", tokens=fixture.tokens,
                    stage=stage, batch=batch, context=context, splits=splits,
                    causal=False, backend_window_size=[2047, 2047], page_size=1,
                    kv_cache_layout="nhd", provided_output_buffer=False,
                    production_default=splits == 0,
                    split_scope="production auto" if splits == 0 else "explicit split-KV stress",
                    promotion_eligible=enclosing and splits == 0,
                    measurement="QKV projection/norm/RoPE/cache/FA4/output projection" if enclosing else "Q preparation/cache store/FA4",
                    correctness_gate="exact bytes, including complete KV caches")
                report["cases"].append(result)
                bench.emit({k: v for k, v in result.items() if k not in ("pairs", "timing_blocks")})
                save()
                del fixture
        fixture = Case(backend, methods, batch=16, context=2048)
        for side in (0, 1):
            fixture.stage(side, True)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as profiler:
            for side, label in ((0, "PARENT"), (1, "CANDIDATE")):
                with torch.profiler.record_function("FA4_" + label + "_ENCLOSING"):
                    fixture.stage(side, True)
                    torch.cuda.synchronize()
                with torch.profiler.record_function("FA4_" + label + "_FIVE_CALLS"):
                    for _ in range(5):
                        fixture.stage(side, True)
                    torch.cuda.synchronize()
        trace = args.output.with_suffix(".trace.json")
        profiler.export_chrome_trace(str(trace))
        report["trace_launch_counts"] = trace_counts(trace)
        report["trace_scope"] = "production noncausal SWA2048/page1/no-provided-output: one enclosing stage and five sequential calls with the same fixture; not a five-layer transformer"
        if args.family == "fa4_q":
            for label, count in (("ENCLOSING", 1), ("FIVE_CALLS", 5)):
                old = report["trace_launch_counts"]["FA4_PARENT_" + label]
                new = report["trace_launch_counts"]["FA4_CANDIDATE_" + label]
                assert old["aten"].get("aten::clone", 0) - new["aten"].get("aten::clone", 0) == count, "Missing Q-clone removal in trace"
                assert sum(old["gpu"].values()) - sum(new["gpu"].values()) == count, "Missing Q-copy GPU-launch removal in trace"
            report["query_copy_trace_gate"] = "one and five Q copies removed in matched enclosing ranges"
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=type(exc).__name__ + ": " + str(exc)[-2000:])
        raise
    finally:
        bench.graph_of = original_graph_of
        save()


if __name__ == "__main__":
    main()
