"""S027: actual parent/candidate FA3 backend lifecycle and attention sequence.

Uses synthetic FP8 cache data, real backend metadata methods and native FA3.
The capture callback runs the production in-graph hook before every layer
sequence; scheduler preparation must be recorded there, never staged outside.
No transformer projections, KV writes, collectives or service score are modeled.
"""
import argparse
import ast
from dataclasses import asdict, dataclass, replace
import gc
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

if __package__:
    from . import bench_fa3_scheduler as data
else:
    import bench_fa3_scheduler as data


BACKEND = data.BACKEND
FAMILY = "fa3_scheduler_integration"
PARENT_BACKEND_SHA256 = "a7b8d205742765e12bf0bad48b151007258736e31f6c97a03725cac6ca2c1d17"


def source_class(path, namespace):
    """Load the exact parent class, preserving its original future imports."""
    tree = ast.parse(path.read_text(), filename=str(path))
    nodes = [n for n in tree.body if isinstance(n, ast.ImportFrom) and n.module == "__future__"]
    nodes.append(next(n for n in tree.body if isinstance(n, ast.ClassDef)
                      and n.name == "FlashAttentionBackend"))
    scope = dict(namespace)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec", dont_inherit=True), scope)
    return scope["FlashAttentionBackend"]


def constructor_guard(path, namespace, instance, capability):
    """Evaluate the shipped constructor predicate with real runtime getters.

    Other constructor work needs a fully loaded model runner. Extract only its
    unchanged expression; do not reconstruct the policy in this harness.
    """
    tree = ast.parse(path.read_text(), filename=str(path))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "FlashAttentionBackend")
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    assignment = next(n for n in ast.walk(init) if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Attribute) and t.attr == "_fa3_verify_reuse_enabled"
                              for t in n.targets))
    scope = dict(namespace, self=instance, device_capability=capability)
    return bool(eval(compile(ast.Expression(assignment.value), str(path), "eval"), scope))


def retained_schedule_storage(owners):
    tensors = {tensor.data_ptr(): tensor for owner in owners for tensor in owner.values()}
    return {"captured_cache_owners": len(owners), "unique_schedule_allocations": len(tensors),
            "retained_schedule_bytes": sum(t.numel() * t.element_size() for t in tensors.values())}


def model_callback(backend, forward, layers, invoke):
    """The actual runner ordering; this function is also the graph callback."""
    backend.init_forward_metadata_in_graph(forward)
    return tuple(invoke(layer) for layer in layers)


def same_tensors(torch, left, right):
    if isinstance(left, (tuple, list)):
        return isinstance(right, (tuple, list)) and len(left) == len(right) and all(
            same_tensors(torch, a, b) for a, b in zip(left, right))
    return data.raw_equal(torch, left, right) and bool(torch.isfinite(right).all())


@dataclass
class StageResult:
    outputs: tuple
    schedules: tuple
    owner: object
    lengths: object
    cu_q: object
    max_k: int


class TensorPool:
    """Tensor-only storage adapter; backend cache views and metadata stay real.

    The optional SWA map is identity, so both pool layouts can share the same
    synthetic physical cache contents. No cache writer is replaced or timed.
    """
    def __init__(self, torch, sequence):
        self.sequence = sequence
        slots = sequence.caches[0][0].shape[0] * sequence.geometry.page
        self.full_to_swa_index_mapping = torch.arange(slots, device="cuda", dtype=torch.int64)

    def get_kv_buffer(self, layer_id):
        return tuple(t.reshape(-1, t.shape[-2], t.shape[-1]) for t in self.sequence.caches[layer_id])

    def translate_loc_from_full_to_swa(self, ids):
        return self.full_to_swa_index_mapping[ids.long()]


class PhysicalTranslator:
    is_translating = False
    reads_are_translated = False

    def write_ids(self, forward, kind):
        return forward.out_cache_loc


class BackendSequence:
    def __init__(self, torch, bench, native, module, parent_class, geometry,
                 layer_types, scale, *, swa_pool=False, fallback=None):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        self.torch, self.bench, self.native = torch, bench, native
        self.geometry, self.swa_pool, self.fallback = geometry, swa_pool, fallback
        self.sequence = data.Sequence(torch, native, None, geometry, layer_types, scale)
        self.windows = tuple((data.WINDOW, 0 if geometry.causal else data.WINDOW)
                             if x == "sliding_attention" else (-1, -1) for x in layer_types)
        self.unique_windows = tuple(dict.fromkeys(self.windows))
        self.pool = TensorPool(torch, self.sequence)
        if fallback == "bf16":
            self.sequence.queries = [q.bfloat16() for q in self.sequence.queries]
            self.sequence.caches = [tuple(t.bfloat16() for t in pair) for pair in self.sequence.caches]
        g = geometry
        self.req_table = torch.zeros((g.batch, g.max_k), dtype=torch.int32, device="cuda")
        self.req = torch.arange(g.batch, dtype=torch.int64, device="cuda")
        self.prefix = torch.empty(g.batch, dtype=torch.int32, device="cuda")
        self.positions = torch.empty(g.batch, g.query, dtype=torch.int64, device="cuda")
        self.locations = torch.empty_like(self.positions)
        # A safe eager upper bound; graph metadata uses its static capacity.
        self.cpu_prefix_bound = torch.full((g.batch,), g.context, dtype=torch.int32)
        self.layers = [SimpleNamespace(layer_id=i, tp_q_head_num=g.q_heads,
            tp_k_head_num=g.kv_heads, tp_v_head_num=g.kv_heads, head_dim=g.head_dim,
            v_head_dim=g.value_dim, k_scale=None, v_scale=None,
            sliding_window_size=data.WINDOW if kind == "sliding_attention" else -1,
            is_cross_attention=False, attn_type=(module.AttentionType.DECODER if g.causal
                                               else module.AttentionType.ENCODER_ONLY),
            scaling=scale, logit_cap=0.0) for i, kind in enumerate(layer_types)]
        self.backends, self.forwards = [], []
        for side, cls in enumerate((parent_class, module.FlashAttentionBackend)):
            backend = cls.__new__(cls)
            backend.fa_impl_ver, backend.is_draft_runner = 3, False
            backend.use_mla = backend.fa_skip_kv_cache = backend.kv_cache_is_mxfp8 = False
            backend.kv_cache_dtype = torch.bfloat16 if fallback == "bf16" else torch.float8_e4m3fn
            backend.kv_cache_dtype_str = "auto" if fallback == "bf16" else "fp8_e4m3"
            backend.local_attn_builder = backend._kv_shard_pool = None
            backend.use_sliding_window_kv_pool = swa_pool
            backend.is_prefill_aware_swa, backend.has_swa = False, swa_pool
            backend.topk, backend.num_splits, backend.page_size = 1, g.splits, g.page
            backend.speculative_num_draft_tokens = g.query
            backend.device, backend.max_context_len = "cuda", g.max_k
            backend.max_num_pages = g.table_pages_per_request
            backend._get_scheduler_metadata = native.get_scheduler_metadata
            backend._disable_scheduler_metadata_precompute = module._should_disable_scheduler_metadata_precompute()
            backend.skip_prefill = backend.is_encoder_decoder = False
            backend.full_cg_prefill_metadata = None
            backend.token_to_kv_pool = self.pool
            backend.req_to_token_pool = SimpleNamespace(req_to_token=self.req_table)
            backend.req_to_token = self.req_table
            backend.kv_index_translator = PhysicalTranslator()
            backend.flash_attn_with_kvcache = native.flash_attn_with_kvcache
            backend.flash_attn_varlen_func = native.flash_attn_varlen_func
            if side:
                enabled = constructor_guard(Path(module.__file__), module.__dict__, backend,
                                            torch.cuda.get_device_capability())
                assert enabled, "Published runtime context unexpectedly disables the candidate"
                backend._fa3_verify_reuse_enabled = enabled and fallback != "disabled"
                backend._fa3_verify_native_provider = False if fallback == "provider" else None
                backend._fa3_verify_graph_caches = []
            backend.init_cuda_graph_state(g.batch, g.batch * g.query)
            forward = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY,
                spec_algorithm=SpeculativeAlgorithm.DFLASH, batch_size=g.batch,
                req_pool_indices=self.req, seq_lens=self.prefix, seq_lens_cpu=self.cpu_prefix_bound,
                positions=self.positions.view(-1), out_cache_loc=self.locations.view(-1),
                out_cache_loc_is_physical=True, encoder_lens=None, encoder_lens_cpu=None,
                spec_info=None, kv_loc_plan=None, dcp_kv_mask=None, _attn_output=None)
            self.backends.append(backend)
            self.forwards.append(forward)
        self.expected_reuse = fallback is None and g.causal
        self.refresh_request_state()
        for side in (0, 1):
            self.backends[side].init_forward_metadata_out_graph(self.forwards[side], in_capture=True)
        self.metadata_ptrs = tuple(self.metadata_addresses(side) for side in (0, 1))

    def refresh_request_state(self):
        torch, g = self.torch, self.geometry
        # A production request mapping is common to all layers. The S024 data
        # fixture's independently generated per-window tables are made equal.
        base = next(iter(self.sequence.tables.values()))
        for table in self.sequence.tables.values():
            if table is not base:
                table.copy_(base)
        pages = base[:, :g.pages_per_request].long()
        offsets = torch.arange(g.page, device="cuda", dtype=torch.int64)
        slots = (pages[:, :, None] * g.page + offsets).reshape(g.batch, -1)
        self.req_table[:, :slots.shape[1]].copy_(slots)
        self.prefix.copy_(self.sequence.lengths - g.query)
        self.positions.copy_(self.prefix[:, None].long() + torch.arange(g.query, device="cuda"))
        self.locations.copy_(self.req_table.gather(1, self.positions).long())

    def mutate(self):
        self.sequence.mutate()
        self.refresh_request_state()

    def metadata_addresses(self, side):
        metadata = self.backends[side].forward_metadata
        names = ("cache_seqlens_int32", "cu_seqlens_q", "cu_seqlens_k", "page_table")
        if self.swa_pool:
            names += ("swa_page_table",)
        return tuple(getattr(metadata, name).data_ptr() for name in names)

    def prepare_graph(self, side):
        self.backends[side].init_forward_metadata_out_graph(self.forwards[side])
        assert self.metadata_addresses(side) == self.metadata_ptrs[side]

    def invoke(self, side, layer, return_lse=False):
        # k/v are absent because the fixture starts with prefetched FP8 caches.
        # The real backend selects native windows, query cast and paged views.
        return self.backends[side].forward_extend(self.sequence.queries[layer.layer_id],
            None, None, layer, self.forwards[side], save_kv_cache=False, return_lse=return_lse)

    def snapshot_result(self, side, outputs):
        metadata = self.backends[side].forward_metadata
        owner = getattr(metadata, "fa3_verify_scheduler_cache", None)
        return StageResult(outputs, tuple(owner.values()) if owner else (), owner,
            metadata.cache_seqlens_int32, metadata.cu_seqlens_q,
            metadata.page_table.shape[1] * self.geometry.page)

    def graph_callback(self, side, return_lse=False):
        outputs = model_callback(self.backends[side], self.forwards[side], self.layers,
                                 lambda layer: self.invoke(side, layer, return_lse))
        return self.snapshot_result(side, outputs)

    def eager(self, side, return_lse=False):
        backend = self.backends[side]
        backend.init_forward_metadata(self.forwards[side])
        return self.snapshot_result(side, tuple(self.invoke(side, layer, return_lse)
                                               for layer in self.layers))

    def capture(self, side, return_lse=False):
        self.prepare_graph(side)
        fn = lambda: self.graph_callback(side, return_lse)
        graph, result = data.graph_on_warmed_stream(self.torch, self.bench, fn)
        if side and result.owner is not None:
            assert any(result.owner is x for x in self.backends[side]._fa3_verify_graph_caches)
        return BackendReplay(self, side, graph), result

    def exact(self, parent, candidate):
        assert same_tensors(self.torch, parent.outputs, candidate.outputs), "Backend output/LSE differs"
        for result in (parent, candidate):
            assert self.torch.equal(result.lengths, self.sequence.lengths), "Stale cache lengths"
            assert self.torch.equal(result.cu_q, self.sequence.cu_q), "Query layout differs"
            if result.schedules:
                assert len(result.schedules) == len(self.unique_windows)
                geometry = replace(self.geometry, max_context=result.max_k)
                for window, schedule in zip(self.unique_windows, result.schedules):
                    fresh = self.native.get_scheduler_metadata(**geometry.preparation(
                        window, self.torch.float8_e4m3fn, result.lengths, result.cu_q))
                    indices = self.torch.tensor(geometry.active_metadata_indices(window),
                                                device="cuda", dtype=self.torch.int64)
                    assert schedule.numel() == geometry.metadata_size(window)
                    assert self.torch.equal(schedule[indices], fresh[indices]), "Stale captured schedule"
                    assert int(schedule[-1]) == int(fresh[-1]) == 0, "Mutable counter was not reset"
        return True

    def check_lifecycle(self):
        # Eager uses fresh metadata dataclasses and cannot inherit a stale cache.
        left, right = self.eager(0, True), self.eager(1, True)
        self.exact(left, right)
        first_owner = right.owner
        self.mutate()
        left, right = self.eager(0, True), self.eager(1, True)
        self.exact(left, right)
        assert right.owner is not first_owner or right.owner is None
        if self.expected_reuse:
            assert len(right.schedules) == len(self.unique_windows)
        else:
            assert not right.schedules, "Fallback unexpectedly supplied metadata"
        assert not self.backends[1]._fa3_verify_graph_caches, "Eager leaked captured owners"

        old, old_result = self.capture(0, True)
        new, new_result = self.capture(1, True)
        retained, retained_result = self.capture(1, True)
        if self.expected_reuse:
            assert new_result.owner is not retained_result.owner
            assert {x.data_ptr() for x in new_result.schedules}.isdisjoint(
                x.data_ptr() for x in retained_result.schedules)
        for iteration in range(4):
            self.mutate()
            old.replay()
            new.replay()
            self.torch.cuda.synchronize()
            self.exact(old_result, new_result)
            # An eager forward and another graph may replace the metadata object's
            # Python cache field; the first graph must retain its own tensors.
            eager_parent, eager = self.eager(0, True), self.eager(1, True)
            # Eager and graph have different physical table widths, so native
            # split heuristics need not be identical across execution modes.
            self.exact(eager_parent, eager)
            retained.replay()
            new.replay()
            self.torch.cuda.synchronize()
            self.exact(old_result, retained_result)
            self.exact(old_result, new_result)
        recaptured, recaptured_result = self.capture(1, True)
        self.mutate()
        old.replay()
        recaptured.replay()
        new.replay()
        self.torch.cuda.synchronize()
        self.exact(old_result, recaptured_result)
        self.exact(old_result, new_result)
        if self.swa_pool:
            for backend in self.backends:
                metadata = backend.forward_metadata
                assert metadata.swa_page_table is not None
                assert metadata.swa_page_table.data_ptr() != metadata.page_table.data_ptr()
                assert self.torch.equal(metadata.swa_page_table, metadata.page_table)
        storage = retained_schedule_storage(self.backends[1]._fa3_verify_graph_caches)
        if self.expected_reuse:
            assert storage["captured_cache_owners"] == 3
            assert storage["unique_schedule_allocations"] == 3 * len(self.unique_windows)
        return {"geometry": asdict(self.geometry), "swa_pool": self.swa_pool,
                "fallback": self.fallback, "expected_reuse": self.expected_reuse,
                "changing_replays": 4, "eager_output_lse_exact": True,
                "graph_output_lse_exact": True,
                "independent_graph_owners": True if self.expected_reuse else None,
                "eager_then_old_graph_exact": True,
                "swa_separate_populated_table": self.swa_pool,
                "recapture_then_old_graph_exact": True, **storage,
                "scheduler_entries_per_forward": len(new_result.schedules)}


class BackendReplay:
    def __init__(self, fixture, side, graph):
        self.fixture, self.side, self.graph = fixture, side, graph

    def replay(self):
        # The production runner stages request metadata outside the model graph.
        # The candidate's *scheduler* metadata is refreshed inside that graph.
        self.fixture.prepare_graph(self.side)
        self.graph.replay()


class ModelCall:
    def __init__(self, fixture, side):
        self.fixture, self.side = fixture, side

    def __call__(self):
        return self.fixture.graph_callback(self.side)

    def capture(self):
        return self.fixture.capture(self.side)


def main():
    import torch
    import bench_moe as bench
    import sgl_kernel.flash_attn as native
    from sglang.kernels.ops.attention import flash_attention_v3 as wrapper
    from sglang.srt.layers.attention import flashattention_backend as backend
    from sglang.srt.runtime_context import get_context, get_disagg, get_exec, get_parallel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--family", choices=(FAMILY,), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    report = dict(status="RUNNING", family=args.family, seed=args.seed,
        cases=[], correctness_cases=[], official_score=None, device=torch.cuda.get_device_name(),
        reference="exact S007 backend", production_patch_delta=True,
        scope="real backend metadata lifecycle plus 62 independent target attention calls; synthetic data",
        timing_scope="CUDA event interval encloses real out-of-graph request metadata and model graph replay",
        limitations=["No projections, KV writes, layer dependencies, collectives or service score",
                     "Synthetic identity SWA mapping; complete allocator/cache lifecycle untested",
                     "Fixture seeds runner fields; evaluates shipped constructor guard in real runtime context",
                     "Captured dictionaries remain owned for backend lifetime; historical recapture growth is not bounded"])
    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    save()
    original_graph = bench.graph_of
    bench.graph_of = lambda fn: fn.capture()
    try:
        assert "H200" in report["device"] and torch.cuda.get_device_capability() == (9, 0)
        assert wrapper._load_fa3_kernels()["flash_attn_with_kvcache"] is native.flash_attn_with_kvcache
        config, report["target_config"] = data.load_config()
        parent_class = source_class(args.stock_root / BACKEND, backend.__dict__)
        assert not hasattr(parent_class, "_get_verify_scheduler_metadata")
        assert hasattr(backend.FlashAttentionBackend, "_get_verify_scheduler_metadata")
        report["source_sha256"] = {
            "parent_backend": hashlib.sha256((args.stock_root / BACKEND).read_bytes()).hexdigest(),
            "candidate_backend": hashlib.sha256(Path(backend.__file__).read_bytes()).hexdigest(),
            "native_python": hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()}
        assert report["source_sha256"]["parent_backend"] == PARENT_BACKEND_SHA256
        assert data.NATIVE_REVISION in (args.stock_root / data.CMAKE).read_text()
        scale = data.D ** -0.5 * config["qk_scale_factor"]
        with torch.inference_mode(), get_context().override_server_args(), get_parallel().override(
                tp_size=8, ep_size=8, attn_tp_size=8, attn_tp_rank=2, tp_rank=2,
                moe_ep_size=8, moe_ep_rank=2, moe_tp_size=1, moe_tp_rank=0):
            report["resolved_runtime_guard_inputs"] = dict(
                enable_two_batch_overlap=get_exec().overlap.enable_two_batch_overlap,
                enable_torch_compile=get_exec().graph.enable_torch_compile,
                enable_pdmux=get_disagg().enable_pdmux,
                enable_prefill_cp=get_parallel().enable_prefill_cp,
                attn_dp_enabled=get_parallel().attn_dp_enabled,
                evaluation="shipped constructor AST expression; real published runtime getters")
            assert not any(v for k, v in report["resolved_runtime_guard_inputs"].items() if k != "evaluation")
            save()
            short_order = ("sliding_attention", "full_attention", "sliding_attention", "full_attention")
            for index, geometry in enumerate(data.correctness_geometries()):
                fixture = BackendSequence(torch, bench, native, backend, parent_class, geometry,
                    short_order, scale, swa_pool=index % 2 == 1)
                report["correctness_cases"].append(fixture.check_lifecycle())
                save()
                del fixture
                gc.collect()
            for fallback in ("disabled", "provider", "bf16", "noncausal"):
                geometry = data.Geometry(4, 8, 4096, causal=fallback != "noncausal",
                                         max_context=data.GRAPH_CONTEXT_CAPACITY)
                fixture = BackendSequence(torch, bench, native, backend, parent_class, geometry,
                    short_order, scale, fallback=None if fallback == "noncausal" else fallback)
                record = fixture.check_lifecycle()
                record["fallback_case"] = fallback
                report["correctness_cases"].append(record)
                save()
                del fixture
                gc.collect()
            for geometry in data.timing_geometries():
                fixture = BackendSequence(torch, bench, native, backend, parent_class, geometry,
                    config["layer_types"], scale, swa_pool=True)
                if geometry.batch in (1, 32) and geometry.context == 4096:
                    aa = bench.compare(ModelCall(fixture, 0), ModelCall(fixture, 0),
                                       30, 20, fixture.mutate, validator=fixture.exact)
                    aa.update(name=f"parent_AA-b{geometry.batch}", tokens=geometry.batch * geometry.query,
                              kind="parent_AA", promotion_eligible=False,
                              correctness_gate="exact backend outputs and live request metadata")
                    report["cases"].append(aa)
                    save()
                result = bench.compare(ModelCall(fixture, 0), ModelCall(fixture, 1),
                                       30, 20, fixture.mutate, validator=fixture.exact)
                result.update(name=f"backend_sequence-b{geometry.batch}-q8-k{geometry.context}",
                    tokens=geometry.batch * geometry.query, kind="backend_sequence",
                    geometry=asdict(geometry), layer_count=62, swa_pool=True,
                    correctness_gate="exact backend outputs and live schedules; lifecycle matrix also checks LSE and ownership",
                    service_validation_required=True, promotion_eligible=True)
                report["cases"].append(result)
                save()
                if geometry.batch == 16 and geometry.context == 4096:
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA]) as profiler:
                        for side, label in ((0, "PARENT"), (1, "CANDIDATE")):
                            fixture.prepare_graph(side)
                            with torch.profiler.record_function("FA3_SCHED_" + label):
                                held = fixture.graph_callback(side)
                                torch.cuda.synchronize()
                    trace = args.output.with_suffix(".trace.json")
                    profiler.export_chrome_trace(str(trace))
                    report["trace"] = data.trace_counts(trace)
                    assert report["trace"]["FA3_SCHED_PARENT"]["prepare_launches"] == 62
                    assert report["trace"]["FA3_SCHED_CANDIDATE"]["prepare_launches"] == 2
                    report["trace_scope"] = "uncaptured execution of actual in-graph hook and 62 backend calls, graph metadata buffers"
                    del held
                    save()
                del fixture
                gc.collect()
            report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=type(exc).__name__ + ": " + str(exc)[-4000:])
        raise
    finally:
        bench.graph_of = original_graph
        save()


if __name__ == "__main__":
    main()
