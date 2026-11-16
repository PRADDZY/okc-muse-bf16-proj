"""S024: supplied versus internal FA3 scheduler metadata, without a source patch.

The measured unit is a sequence of target FA3 calls with fresh metadata inside
every graph replay. It excludes model projections, cache writes and collectives.
This diagnostic cannot qualify an official patch or estimate a serving score.
"""
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import inspect
import json
import math
from pathlib import Path


TARGET_CONFIG = "target-config-6b5fa7b.raw.json"
TARGET_CONFIG_SHA256 = "439857095414fb030946020aea144b8d3545ce95b704893b341548db2e466567"
PARENT_SHA256 = "8c365412a0dc25821509619924f4a1f97e2288acb21de53e0b8708b9ddeb82b2"
NATIVE_REVISION = "f89bc2306632d1ec5f97b014dded4254f5b4a907"
BACKEND = "python/sglang/srt/layers/attention/flashattention_backend.py"
WRAPPER = "python/sglang/kernels/ops/attention/flash_attention_v3.py"
AOT = "python/sglang/kernels/aot/python/sgl_kernel/flash_attn.py"
CMAKE = "python/sglang/kernels/aot/CMakeLists.txt"
QH, KH, D, PAGE, WINDOW = 16, 2, 64, 1, 2047
GRAPH_CONTEXT_CAPACITY = 131072


@dataclass(frozen=True)
class Geometry:
    batch: int
    query: int
    context: int
    page: int = PAGE
    splits: int = 0
    q_heads: int = QH
    kv_heads: int = KH
    head_dim: int = D
    value_dim: int = D
    causal: bool = True
    max_context: int | None = None

    def __post_init__(self):
        if self.max_context is not None and self.max_context < self.context + self.query:
            raise ValueError("Page-table capacity must cover the live context and query")

    @property
    def pages_per_request(self):
        # Physical KV storage covers live slots only, plus a separate sink page.
        return math.ceil((self.context + self.query) / self.page)

    @property
    def table_pages_per_request(self):
        capacity = self.context + self.query if self.max_context is None else self.max_context
        return math.ceil(capacity / self.page)

    @property
    def max_k(self):
        # Native paged mha_fwd uses page_table.width * page_size, not max(seq).
        return self.table_pages_per_request * self.page

    def input_storage_bytes(self, layers, tables=2):
        # FP8 Q/K/V and int32 tables; excludes outputs and native workspaces.
        pages = self.batch * self.pages_per_request + 1
        return dict(page_tables=tables * self.batch * self.table_pages_per_request * 4,
            kv=layers * pages * self.page * self.kv_heads * (self.head_dim + self.value_dim),
            queries=layers * self.batch * self.query * self.q_heads * self.head_dim)

    def preparation(self, window, dtype, lengths, cu_q):
        return dict(batch_size=self.batch, max_seqlen_q=self.query,
            max_seqlen_k=self.max_k, num_heads=self.q_heads,
            num_heads_k=self.kv_heads, headdim=self.head_dim,
            headdim_v=self.value_dim, cache_seqlens=lengths,
            qkv_dtype=dtype, cu_seqlens_q=cu_q, cu_seqlens_k=None,
            # mha_fwd ignores cu_seqlens_k_new when k_new is absent, whereas
            # this helper always consumes it. Match the effective native
            # arguments, otherwise the helper adds cache lengths a second time.
            cu_seqlens_k_new=None, seqused_q=None, leftpad_k=None,
            page_size=self.page, max_seqlen_k_new=0, causal=self.causal,
            window_size=window, attention_chunk=0, has_softcap=False,
            num_splits=self.splits, pack_gqa=None, sm_margin=0)

    def vector_count(self, window):
        """f89bc's canonical causal/local flags determine the packed layout."""
        left, right = window
        left = -1 if left >= self.max_k - 1 else left
        right = -1 if right >= self.query - 1 else right
        causal = self.causal
        if self.query == 1 and left == right == -1:
            if self.head_dim <= 64 or self.head_dim > 128:
                causal = False
        if causal:
            right = 0
        is_causal = left < 0 and right == 0
        is_local = (left >= 0 or right >= 0) and not is_causal
        return 2 + int(not is_local) + int(is_causal or is_local)

    def metadata_size(self, window):
        return 1 + ((self.batch + 3) // 4 * 4) * self.vector_count(window)

    def active_metadata_indices(self, window):
        rounded = (self.batch + 3) // 4 * 4
        # Native preparation leaves alignment padding unspecified. Compare every
        # live vector element, not allocator contents in inactive padding lanes.
        return [v * rounded + b for v in range(self.vector_count(window))
                for b in range(self.batch)]


def correctness_geometries():
    return [Geometry(*x) for x in (
        (1, 8, 128), (4, 8, 2047), (16, 8, 2048), (32, 8, 2049),
        (3, 8, 129), (15, 7, 2040), (17, 9, 2048), (31, 1, 4096),
        (33, 8, 256), (1, 8, 32768), (2, 1, 127, 128, 1),
        (4, 7, 2047, 128, 2), (3, 9, 4096, 1, 2),
        (4, 8, 4096, 1, 1))] + [
        Geometry(b, 8, context, max_context=GRAPH_CONTEXT_CAPACITY)
        for b, context in ((1, 32768), (4, 2047), (16, 2048), (32, 4096))]


def timing_geometries():
    return [Geometry(b, 8, context, max_context=GRAPH_CONTEXT_CAPACITY)
            for b, context in ((1, 4096), (4, 4096), (16, 4096), (32, 4096),
                               (1, 32768), (16, 2048))]


def load_config(path=None):
    choices = [Path(path)] if path else [Path(__file__).with_name(TARGET_CONFIG),
        Path(__file__).parent / "candidates/S024-fa3-scheduler" / TARGET_CONFIG]
    config_path = next((p for p in choices if p.is_file()), None)
    if config_path is None:
        raise FileNotFoundError(TARGET_CONFIG)
    raw = config_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TARGET_CONFIG_SHA256:
        raise AssertionError("Pinned target config hash mismatch")
    text = json.loads(raw)["text_config"]
    assert (text["num_attention_heads"] // 8, text["num_key_value_heads"] // 8,
            text["head_dim"], text["num_hidden_layers"], text["sliding_window"]) == (
                QH, KH, D, 62, WINDOW + 1)
    counts = Counter(text["layer_types"])
    assert counts == {"sliding_attention": 46, "full_attention": 16}, counts
    assert not text.get("attn_logit_softcapping", 0)
    return text, {"path": str(config_path), "sha256": TARGET_CONFIG_SHA256,
                  "layer_type_counts": dict(counts), "tp_size": 8}


def raw_equal(torch, a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def graph_on_warmed_stream(torch, bench, fn):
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


class Sequence:
    def __init__(self, torch, native, attention, geometry, layer_types, scale):
        self.torch, self.native, self.attention = torch, native, attention
        self.geometry, self.layer_types, self.scale = geometry, tuple(layer_types), scale
        self.windows = tuple((WINDOW, 0) if x == "sliding_attention" else (-1, -1)
                             for x in self.layer_types)
        self.unique_windows = tuple(dict.fromkeys(self.windows))
        g = geometry
        self.lengths = torch.full((g.batch,), g.context + g.query, device="cuda", dtype=torch.int32)
        self.cu_q = torch.arange(g.batch + 1, device="cuda", dtype=torch.int32) * g.query
        self.cu_k_new = torch.zeros(g.batch + 1, device="cuda", dtype=torch.int32)
        self.cu_k_new[1:].copy_(torch.cumsum(self.lengths, 0, dtype=torch.int32))
        num_pages = g.batch * g.pages_per_request + 1
        self.tables = {}
        for window in self.unique_windows:
            table = torch.zeros((g.batch, g.table_pages_per_request),
                                device="cuda", dtype=torch.int32)
            table[:, :g.pages_per_request].copy_(torch.randperm(
                num_pages - 1, device="cuda", dtype=torch.int64).add_(1).reshape(
                    g.batch, g.pages_per_request))
            self.tables[window] = table
        self.queries, self.caches = [], []
        for _ in self.layer_types:
            self.queries.append(torch.randn((g.batch * g.query, g.q_heads, g.head_dim),
                device="cuda", dtype=torch.bfloat16).mul_(0.25).to(torch.float8_e4m3fn))
            shape = (num_pages, g.page, g.kv_heads, g.head_dim)
            self.caches.append(tuple(torch.randn(shape, device="cuda", dtype=torch.bfloat16)
                               .mul_(0.25).to(torch.float8_e4m3fn) for _ in range(2)))
            for cache in self.caches[-1]:
                cache[0].zero_()  # Safely backed sink for every zero-padded table entry.
        self.turn = 0

    def prepare(self, window):
        args = self.geometry.preparation(
            window, self.torch.float8_e4m3fn, self.lengths, self.cu_q)
        args["max_seqlen_k"] = self.tables[window].shape[1] * self.geometry.page
        assert args["max_seqlen_k"] == self.geometry.max_k
        return self.native.get_scheduler_metadata(**args)

    def memory_summary(self):
        sizes = lambda tensors: sum(t.numel() * t.element_size() for t in tensors)
        measured = dict(page_tables=sizes(self.tables.values()),
            kv=sizes(t for pair in self.caches for t in pair), queries=sizes(self.queries))
        assert measured == self.geometry.input_storage_bytes(
            len(self.layer_types), len(self.unique_windows))
        return dict(input_bytes=measured, native_max_k=self.geometry.max_k,
            table_pages_per_request=self.geometry.table_pages_per_request,
            live_pages_per_request=self.geometry.pages_per_request,
            scope="synthetic input allocations; excludes outputs and native workspace")

    def call(self, index, metadata=None, return_lse=False):
        g = self.geometry
        key, value = self.caches[index]
        return self.attention(q=self.queries[index], k_cache=key, v_cache=value,
            page_table=self.tables[self.windows[index]], cache_seqlens=self.lengths,
            cu_seqlens_q=self.cu_q, cu_seqlens_k_new=self.cu_k_new,
            max_seqlen_q=g.query, softmax_scale=self.scale, causal=g.causal,
            window_size=self.windows[index], softcap=0., num_splits=g.splits,
            scheduler_metadata=metadata, return_softmax_lse=return_lse)

    def stage(self, supplied):
        # Preparation is INSIDE the captured timed unit and therefore runs on
        # every replay with the current GPU lengths; never time stale metadata.
        metadata = {w: self.prepare(w) for w in self.unique_windows} if supplied else {}
        output = tuple(self.call(i, metadata.get(w)) for i, w in enumerate(self.windows))
        # Retain the allocations referenced by captured kernels, including the
        # mutable metadata counter, for both independent graph lifetimes.
        return output, tuple(metadata.values())

    def mutate(self):
        torch, g = self.torch, self.geometry
        self.turn += 1
        # Alternate unequal live lengths and physical page addresses while
        # preserving every captured tensor's identity and maximum page bound.
        delta = min(g.context, 19)
        lane = torch.arange(g.batch, device="cuda", dtype=torch.int32)
        self.lengths.copy_(g.context + g.query - (lane + self.turn) % (delta + 1))
        if self.turn % 3 == 0 and g.batch > 1:
            # ModelRunner pads a captured request bucket with seq_len=1; target
            # verification adds its query width. Exercise those short tails.
            self.lengths[g.batch // 2:].fill_(g.query + 1)
        self.cu_k_new[1:].copy_(torch.cumsum(self.lengths, 0, dtype=torch.int32))
        for table in self.tables.values():
            live = table[:, :g.pages_per_request]
            live.copy_(live.roll(1, dims=1))
        for q, (key, value) in zip(self.queries, self.caches):
            q.copy_(torch.randn(q.shape, device="cuda", dtype=torch.bfloat16).mul_(0.25))
            # Modify live cache data without refilling the entire multi-layer
            # bank between paired blocks. This operation is outside timing.
            for cache in (key, value):
                first = cache[1:min(130, cache.shape[0])]
                first.copy_(torch.randn(first.shape, device="cuda", dtype=torch.bfloat16).mul_(0.25))

    def exact(self, left, right):
        torch = self.torch
        for table in self.tables.values():
            assert not bool(torch.count_nonzero(table[:, self.geometry.pages_per_request:])), (
                "Page-table padding changed", asdict(self.geometry), self.turn)
        if len(left[0]) != len(right[0]):
            return False
        for index, (old, new) in enumerate(zip(left[0], right[0])):
            if not raw_equal(torch, old, new) or not bool(torch.isfinite(new).all()):
                raise AssertionError(("attention replay bytes", asdict(self.geometry),
                    "layer", index, "window", self.windows[index], "turn", self.turn,
                    "max_abs", float((old.float() - new.float()).abs().max()),
                    "candidate_finite", bool(torch.isfinite(new).all())))
        # Recompute outside capture/timing to prove each graph replay used live
        # lengths and did not preserve stale vectors. Padding is unspecified.
        for buffers in (left[1], right[1]):
            for window, metadata in zip(self.unique_windows, buffers):
                fresh = self.prepare(window)
                idx = torch.tensor(self.geometry.active_metadata_indices(window),
                                   device="cuda", dtype=torch.int64)
                assert torch.equal(metadata[idx], fresh[idx]), (
                    "stale replay metadata", asdict(self.geometry), window, self.turn)
                assert int(metadata[-1]) == int(fresh[-1]) == 0, (
                    "mutable counter not reset", asdict(self.geometry), window, self.turn)
        return True

    def metadata_gate(self):
        torch, g = self.torch, self.geometry
        records = []
        for window in self.unique_windows:
            a, independent = self.prepare(window), self.prepare(window)
            assert a.dtype == torch.int32 and a.numel() == g.metadata_size(window), (
                "native metadata layout differs from f89bc", window, tuple(a.shape))
            idx = torch.tensor(g.active_metadata_indices(window), device="cuda", dtype=torch.int64)
            before = a[idx].clone()
            assert torch.equal(before, independent[idx]), "Independent live scheduling vectors differ"
            assert int(a[-1]) == int(independent[-1]) == 0
            indices = [i for i, w in enumerate(self.windows) if w == window]
            for index in indices:
                old, old_lse, *_ = self.call(index, return_lse=True)
                new, new_lse, *_ = self.call(index, a, return_lse=True)
                torch.cuda.synchronize()
                assert raw_equal(torch, old, new), ("attention bytes", asdict(g), window, index)
                assert raw_equal(torch, old_lse, new_lse), ("LSE bytes", asdict(g), window, index)
                assert torch.equal(before, a[idx]), "Attention mutated read-only scheduling vectors"
                assert int(a[-1]) == 0, "Native attention failed to reset mutable end counter"
            records.append({"window": list(window), "metadata_elements": a.numel(),
                "active_vector_elements": idx.numel(), "calls": len(indices),
                "vector_bytes_equal": True, "counter_zero_after_each_call": True,
                "output_and_lse_bytes_equal": True})
        return records


def trace_counts(path):
    events = json.loads(path.read_text())["traceEvents"]
    result = {}
    for span in events:
        if span.get("ph") != "X" or not span.get("name", "").startswith("FA3_SCHED_"):
            continue
        names = Counter(e["name"] for e in events if e.get("cat") in ("kernel", "gpu_memcpy")
                        and span["ts"] <= e.get("ts", -1) < span["ts"] + span["dur"])
        result[span["name"]] = {"gpu": dict(names), "prepare_launches": sum(
            n for name, n in names.items() if "prepare_varlen_num_blocks" in name),
            "total_gpu_launches": sum(names.values())}
    return result


def main():
    import argparse
    import gc
    import torch
    import bench_moe as bench
    import sgl_kernel.flash_attn as native
    from sglang.kernels.ops.attention import flash_attention_v3 as wrapper
    from sglang.srt.layers.attention import flashattention_backend as backend

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--family", choices=("fa3_scheduler",), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    report = dict(status="RUNNING", family=args.family, seed=args.seed, cases=[],
        correctness_cases=[], device=torch.cuda.get_device_name(), official_score=None,
        reference="exact S007", parent_patch_sha256=PARENT_SHA256,
        production_patch_delta=False, promotion_eligible=False,
        scope="62 target FA3 attention calls with actual layer order; fresh metadata each replay",
        limitations=["Synthetic prefetched FP8 Q/K/V; no projections, KV writes or transformer dependencies",
            "No TP8 collectives, full-model correctness, HiCache lifecycle, TTFT or serving score",
            "Cached metadata may add reset launches and disable prepare-to-attention PDL"])
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    save()
    original_graph_of = bench.graph_of
    bench.graph_of = lambda fn: graph_on_warmed_stream(torch, bench, fn)
    try:
        assert "H200" in report["device"] and torch.cuda.get_device_capability() == (9, 0)
        config, report["target_config"] = load_config()
        selected = wrapper._load_fa3_kernels()["flash_attn_with_kvcache"]
        assert selected is native.flash_attn_with_kvcache, "Different native FA3 provider; stop"
        report["source_proof"] = {}
        for path, installed in ((BACKEND, Path(backend.__file__)), (WRAPPER, Path(wrapper.__file__))):
            expected = (args.stock_root / path).read_bytes()
            actual = installed.read_bytes()
            assert actual == expected, "Diagnostic requires unchanged parent attention source: " + path
            report["source_proof"][path] = hashlib.sha256(actual).hexdigest()
        assert NATIVE_REVISION in (args.stock_root / CMAKE).read_text()
        assert "get_scheduler_metadata" in (args.stock_root / AOT).read_text()
        report["native"] = dict(expected_source_revision=NATIVE_REVISION,
            python_path=native.__file__, python_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
            preparation_signature=str(inspect.signature(native.get_scheduler_metadata)),
            attention_signature=str(inspect.signature(native.flash_attn_with_kvcache)),
            torch=torch.__version__, cuda=torch.version.cuda)
        scale = D ** -0.5 * config["qk_scale_factor"]
        with torch.inference_mode():
            for geometry in correctness_geometries():
                fixture = Sequence(torch, native, wrapper.flash_attn_with_kvcache, geometry,
                    ("sliding_attention", "full_attention", "sliding_attention", "full_attention"), scale)
                entry = dict(geometry=asdict(geometry), checks=fixture.metadata_gate())
                old, old_out = bench.graph_of(lambda: fixture.stage(False))
                new, new_out = bench.graph_of(lambda: fixture.stage(True))
                for _ in range(4):
                    fixture.mutate()
                    old.replay()
                    new.replay()
                    torch.cuda.synchronize()
                    assert fixture.exact(old_out, new_out), ("changing replay", asdict(geometry))
                entry.update(changing_replays=4, exact=True)
                report["correctness_cases"].append(entry)
                save()
                del old, new, old_out, new_out, fixture
                gc.collect()
            for geometry in timing_geometries():
                fixture = Sequence(torch, native, wrapper.flash_attn_with_kvcache, geometry,
                                   config["layer_types"], scale)
                memory = fixture.memory_summary()
                torch.cuda.reset_peak_memory_stats()
                memory["allocated_before_capture"] = torch.cuda.memory_allocated()
                if geometry.batch in (1, 32) and geometry.context == 4096:
                    aa = bench.compare(lambda: fixture.stage(False), lambda: fixture.stage(False),
                        30, 20, fixture.mutate, validator=fixture.exact)
                    aa.update(name=f"parent_AA-b{geometry.batch}", kind="parent_AA",
                        tokens=geometry.batch * geometry.query, promotion_eligible=False)
                    report["cases"].append(aa)
                    save()
                result = bench.compare(lambda: fixture.stage(False), lambda: fixture.stage(True),
                    30, 20, fixture.mutate, validator=fixture.exact)
                result.update(name=f"attention_sequence-b{geometry.batch}-q8-k{geometry.context}",
                    kind="attention_sequence", tokens=geometry.batch * geometry.query,
                    geometry=asdict(geometry), layer_count=62,
                    metadata_refresh="two preparations inside every candidate graph replay",
                    promotion_eligible=False, production_patch_delta=False,
                    correctness_gate="exact outputs; live metadata vectors and reset checked separately")
                memory["peak_allocated_during_screen"] = torch.cuda.max_memory_allocated()
                result["memory"] = memory
                report["cases"].append(result)
                bench.emit({k: v for k, v in result.items() if k not in ("pairs", "timing_blocks")})
                save()
                if geometry.batch == 16 and geometry.context == 4096:
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA]) as profiler:
                        for supplied, name in ((False, "PARENT"), (True, "SUPPLIED")):
                            with torch.profiler.record_function("FA3_SCHED_" + name):
                                held = fixture.stage(supplied)
                                torch.cuda.synchronize()
                    trace = args.output.with_suffix(".trace.json")
                    profiler.export_chrome_trace(str(trace))
                    report["trace"] = trace_counts(trace)
                    assert report["trace"]["FA3_SCHED_PARENT"]["prepare_launches"] == 62
                    assert report["trace"]["FA3_SCHED_SUPPLIED"]["prepare_launches"] == 2
                    report["trace_scope"] = "eager 62-call same-stream attention sequence; all resets counted"
                    del held
                del fixture
                gc.collect()
            report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=type(exc).__name__ + ": " + str(exc)[-3000:])
        raise
    finally:
        bench.graph_of = original_graph_of
        save()


if __name__ == "__main__":
    main()
