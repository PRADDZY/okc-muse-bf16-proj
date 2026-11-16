"""S007 versus its existing 2048-token compact draft-window launch option.

Single-H200 diagnostic: real worker mapping rebuild, real backend metadata,
absolute-position QK norm/RoPE, KV writes and all five native-window FA4 calls.
The global KV allocation is shared and never reduced by the compact arm.
This is not a complete draft transformer or a selected-proposal qualification.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shlex
import statistics
import time
from types import MethodType, SimpleNamespace

import torch
import bench_moe as bench
from bench_fa4 import (D, KH, QH, load_pinned_draft_config,
                       verify_production_attention, graph_on_warmed_stream,
                       raw_equal, source_function)


WINDOW, BLOCK, LAYERS = 2048, 8, 5
CONTEXT_CAPACITY = 131072  # Pinned serving launch --context-length; both graph arms.
WORKER = "python/sglang/srt/speculative/dflash_worker_v2.py"
BACKEND = "python/sglang/srt/layers/attention/flashattention_backend.py"
WRAPPER = "python/sglang/kernels/ops/attention/flash_attention_v4.py"
REFERENCE = "python/sglang/kernels/ops/attention/flash_attn/cute/testing.py"
NUMERICAL_POLICY = {
    "source": "test/registered/kernels/ops/attention/test_flash_attention_4.py::test_flash_attn_kvcache",
    "base_commit": "297e54fd105e974cdf401e5b4d20253a22c16f90",
    "max_error": "2 * max(abs(low_precision_reference - upcast_reference)) + 1e-5",
    "mean_error": "1.5 * mean(abs(low_precision_reference - upcast_reference))",
    "reference_options": {"upcast_reference": True,
                          "low_precision_reference": {"upcast": False, "reorder_ops": True}},
    "structural_gate": "exact attended physical IDs, absolute positions, BF16 cache writes and finite outputs",
    "bitwise_output": "reported; not required across different FA4 tilings",
    "promotion_eligible": False,
}


def compact_layout(prefix, window=2048, page=1):
    """Independent CPU oracle for the worker's page-aligned retained suffix."""
    if prefix < 0 or window <= 0 or page <= 0:
        raise ValueError("invalid prefix/window/page")
    start = max(0, prefix - window)
    start -= start % page
    return start, prefix - start


def attended_physical_ids(row, prefix, query_index, block=8, radius=2047):
    """Native bidirectional draft window, aligned to the last block of keys."""
    if not 0 <= query_index < block or prefix < 0 or len(row) < prefix + block:
        raise ValueError("invalid attention extent")
    position = prefix + query_index
    return tuple(row[max(0, position - radius):min(prefix + block, position + radius + 1)])


def certified_compact_row(row, prefix, verify, window=2048, page=1):
    start, visible = compact_layout(prefix, window, page)
    if len(row) < prefix or not verify:
        raise ValueError("missing committed prefix or verify block")
    return list(row[start:prefix]) + list(verify), start, visible


def configure_window_worker(worker, runtime, requested_window):
    """Resolve each arm through the same config bag consumed by DFlashWorkerV2."""
    with runtime.get_context().override_server_args(
            speculative_algorithm="DFLASH", speculative_num_draft_tokens=BLOCK,
            speculative_draft_window_size=requested_window):
        worker.draft_window_size = runtime.get_spec().speculative_draft_window_size
        worker.use_compact_draft_cache = worker.draft_window_size is not None
    return {"requested_window": requested_window,
            "resolved_window": worker.draft_window_size,
            "use_compact_draft_cache": worker.use_compact_draft_cache}


def attest_flags(directory):
    raw = (directory / "flags").read_bytes()
    manifest = json.loads((directory / "manifest.json").read_text())
    tokens = shlex.split(raw.decode("utf-8"))
    assert tokens == manifest["launch_flag_delta"] == ["--speculative-draft-window-size", "2048"]
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == manifest["flags_sha256"], "Candidate flags changed"
    return {"sha256": digest, "tokens": tokens, "requested_window": int(tokens[1])}


def provenance(root):
    """The flag lane must not accidentally compare different implementation code."""
    from sglang.srt.speculative import dflash_worker_v2 as worker
    from sglang.srt.layers.attention import flashattention_backend as backend
    from sglang.kernels.ops.attention import flash_attention_v4 as wrapper
    from sglang.kernels.ops.attention.flash_attn.cute import testing
    from sglang.kernels.ops.attention import metadata
    from sglang.srt import runtime_context
    paths = ((WORKER, worker.__file__), (BACKEND, backend.__file__),
             (WRAPPER, wrapper.__file__), (REFERENCE, testing.__file__),
             ("python/sglang/kernels/ops/attention/metadata.py", metadata.__file__),
             ("python/sglang/srt/runtime_context.py", runtime_context.__file__))
    hashes = {}
    for relative, actual in paths:
        expected = (root / relative).read_bytes()
        assert expected == Path(actual).read_bytes(), "S007 source changed: " + relative
        hashes[relative] = hashlib.sha256(expected).hexdigest()
    return worker, backend, testing.attention_ref, hashes


class WindowCase:
    def __init__(self, root, worker_module, backend_module, attention_ref, prefixes,
                 *, prefix_hits=False, candidate_window=WINDOW):
        from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.kernels.ops.attention.table_qk_norm_rope import table_qk_norm_rope_
        from sglang.srt import runtime_context

        self.base_prefixes = list(prefixes)
        self.batch, self.tokens = len(prefixes), len(prefixes) * BLOCK
        self.prefix_hits, self.phase, self.generation = prefix_hits, 0, 0
        self.attention_ref, self.norm = attention_ref, table_qk_norm_rope_
        self.row_capacity = max(prefixes) + 2 * BLOCK + 1
        assert self.row_capacity <= CONTEXT_CAPACITY
        self.slots = self.batch * self.row_capacity + 1
        self.target_table = torch.randperm(self.slots - 1, device="cuda", dtype=torch.int64).add_(1)
        self.target_table = self.target_table.reshape(self.batch, self.row_capacity).int()
        self.compact_table = torch.full((self.batch, WINDOW + 2 * BLOCK + 1), -1,
                                       device="cuda", dtype=torch.int32)
        self.req = torch.arange(self.batch, device="cuda", dtype=torch.int64)
        self.prefix = torch.empty(self.batch, device="cuda", dtype=torch.int32)
        self.positions = torch.empty((self.batch, BLOCK), device="cuda", dtype=torch.int64)
        self.verify = torch.empty_like(self.positions)
        self.host_bound = torch.tensor(prefixes, dtype=torch.int32)
        self.parent_host_bound = torch.empty_like(self.host_bound)
        self.compact_host_bound = torch.empty_like(self.host_bound)
        self.pool = MHATokenToKVPool(size=self.slots - 1, page_size=1,
            dtype=torch.bfloat16, head_num=KH, head_dim=D, layer_num=LAYERS,
            device="cuda", enable_memory_saver=False, kv_cache_layout="nhd")
        self.pool_pointers = tuple(t.data_ptr() for t in self.cache_tensors())
        self.pool_bytes = sum(t.numel() * t.element_size() for t in self.cache_tensors())
        self.prepared = [torch.empty((self.tokens, (QH + 2 * KH) * D),
                                    device="cuda", dtype=torch.bfloat16) for _ in range(LAYERS)]
        self.norm_weight = torch.ones(D, device="cuda", dtype=torch.bfloat16)
        self.rotary = RotaryEmbedding(D, D, self.row_capacity + BLOCK, 500000,
                                     True, torch.bfloat16).cuda()
        self.backends, self.forwards, self.workers = [], [], []
        self.runtime_resolution = []
        self.last_qkv = [[], []]
        worker_names = ("_compute_compact_draft_seq_lens",
                        "_compute_compact_draft_seq_lens_host", "_fill_compact_seq_lens_cpu_bound",
                        "_rebuild_compact_draft_cache")
        for side in (0, 1):
            worker = SimpleNamespace(page_size=1, device="cuda", _use_triton_compact_rebuild=True)
            resolved = configure_window_worker(worker, runtime_context, candidate_window if side else None)
            assert resolved["resolved_window"] == (candidate_window if side else None)
            self.runtime_resolution.append(resolved)
            table = self.compact_table if worker.use_compact_draft_cache else self.target_table
            obj = backend_module.FlashAttentionBackend.__new__(backend_module.FlashAttentionBackend)
            obj.fa_impl_ver, obj.is_draft_runner = 4, True
            obj.use_mla, obj.fa_skip_kv_cache = False, False
            obj.kv_cache_dtype, obj.kv_cache_dtype_str = torch.bfloat16, "auto"
            obj.kv_cache_is_mxfp8, obj.use_sliding_window_kv_pool = False, False
            obj.local_attn_builder, obj._kv_shard_pool = None, None
            obj.is_prefill_aware_swa, obj.has_swa = False, False
            obj.topk, obj.num_splits, obj.page_size = 1, 0, 1
            obj.speculative_num_draft_tokens = BLOCK
            obj.device, obj.max_context_len = "cuda", CONTEXT_CAPACITY
            obj.max_num_pages = CONTEXT_CAPACITY
            obj._get_scheduler_metadata = None
            obj.skip_prefill, obj.is_encoder_decoder = False, False
            obj.token_to_kv_pool = self.pool
            obj.req_to_token_pool = SimpleNamespace(req_to_token=table)
            obj.req_to_token = table
            obj.kv_index_translator = SimpleNamespace(is_translating=False, reads_are_translated=False)
            obj.run = MethodType(source_function(root / BACKEND, "forward_extend",
                backend_module.__dict__, "FlashAttentionBackend"), obj)
            obj.init_cuda_graph_state(self.batch, self.tokens)
            self.backends.append(obj)
            self.forwards.append(SimpleNamespace(out_cache_loc=self.verify.view(-1),
                out_cache_loc_is_physical=True, forward_mode=ForwardMode.TARGET_VERIFY,
                spec_algorithm=SpeculativeAlgorithm.DFLASH, batch_size=self.batch,
                req_pool_indices=self.req, seq_lens=self.prefix,
                seq_lens_cpu=self.compact_host_bound if worker.use_compact_draft_cache else self.parent_host_bound,
                positions=self.positions.view(-1), dcp_kv_mask=None, kv_loc_plan=None,
                spec_info=None, encoder_lens=None, encoder_lens_cpu=None, _attn_output=None))
            worker.draft_model_runner = SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token=table))
            worker.model_runner = SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token=self.target_table))
            for name in worker_names:
                setattr(worker, name, MethodType(source_function(root / WORKER, name,
                    worker_module.__dict__, "DFlashWorkerV2"), worker))
            self.workers.append(worker)
        self.layers = [SimpleNamespace(layer_id=i, tp_q_head_num=QH, tp_k_head_num=KH,
            tp_v_head_num=KH, head_dim=D, v_head_dim=D, k_scale=None, v_scale=None,
            sliding_window_size=WINDOW - 1, is_cross_attention=False,
            attn_type=backend_module.AttentionType.ENCODER_ONLY, scaling=D ** -0.5,
            logit_cap=0.0) for i in range(LAYERS)]
        self.mutate()
        for side in (0, 1):
            self.prepare(side, in_capture=True)
        self.metadata_pointers = tuple(self.metadata_addresses(side) for side in (0, 1))

    def cache_tensors(self):
        return tuple(t for i in range(LAYERS) for t in self.pool.get_kv_buffer(i))

    def mutate(self):
        # Fixed addresses with rejected/all-accepted/partially-accepted next-prefix
        # snapshots. These model cache-state transitions, not a real token sampler.
        commits = (0, 1, 8, 3)
        offset = commits[self.phase % len(commits)]
        self.current_prefixes = [p + offset for p in self.base_prefixes]
        self.host_bound.copy_(torch.tensor(self.current_prefixes, dtype=torch.int32))
        self.prefix.copy_(torch.tensor(self.current_prefixes, device="cuda", dtype=torch.int32))
        if self.phase % len(commits) == 0:
            self.target_table.copy_(self.target_table.roll(1, dims=1))
            self.generation += 1
        shared = min(64, min(self.base_prefixes)) if self.prefix_hits else 0
        if shared:
            self.target_table[1:, :shared].copy_(self.target_table[:1, :shared].expand(self.batch - 1, -1))
        self.positions.copy_(self.prefix[:, None].long() + torch.arange(BLOCK, device="cuda"))
        self.verify.copy_(self.target_table.gather(1, self.positions).long())
        for qkv in self.prepared:
            qkv.normal_()
        for tensor in self.cache_tensors():
            tensor.normal_()
        self.phase += 1

    def prepare(self, side, *, in_capture=False):
        """Production worker planning and decode metadata, outside the model graph."""
        worker, forward, backend = self.workers[side], self.forwards[side], self.backends[side]
        if worker.use_compact_draft_cache:
            visible = worker._compute_compact_draft_seq_lens(self.prefix)
            worker._fill_compact_seq_lens_cpu_bound(batch_seq_lens_cpu=self.host_bound,
                nxt_kv_lens_cpu=None, out=forward.seq_lens_cpu)
            worker._rebuild_compact_draft_cache(req_pool_indices=self.req,
                prefix_lens=self.prefix, draft_prefix_lens=visible,
                verify_out_cache_loc_2d=self.verify, bs=self.batch, block_size=BLOCK)
            forward.seq_lens = visible
        else:
            forward.seq_lens = self.prefix
            forward.seq_lens_cpu.copy_(self.host_bound)
            forward.seq_lens_cpu.add_(BLOCK)
        forward.seq_lens_sum = int(forward.seq_lens_cpu.sum().item())
        backend.init_forward_metadata_out_graph(forward, in_capture=in_capture)

    def model_stage(self, side):
        forward, backend = self.forwards[side], self.backends[side]
        outputs, self.last_qkv[side] = [], []
        for prepared, layer in zip(self.prepared, self.layers):
            qkv = prepared.clone()
            self.norm(qkv, self.positions.view(-1), self.norm_weight, self.norm_weight,
                      self.rotary.cos_sin_cache, QH, KH, D, 1e-5)
            self.last_qkv[side].append(qkv)
            q, k, v = qkv.split((QH * D, KH * D, KH * D), dim=-1)
            outputs.append(backend.run(q, k.view(-1, KH, D), v.view(-1, KH, D), layer, forward))
        return tuple(outputs)

    def stage(self, side):
        self.prepare(side)
        return self.model_stage(side)

    def metadata_addresses(self, side):
        metadata = self.backends[side].forward_metadata
        return tuple(getattr(metadata, name).data_ptr() for name in
                     ("cache_seqlens_int32", "cu_seqlens_q", "cu_seqlens_k", "page_table"))

    def capture_arm(self, side):
        self.prepare(side)
        graph, outputs = graph_on_warmed_stream(lambda: self.model_stage(side))
        return PreparedReplay(self, side, graph), outputs

    def certify_structure(self):
        assert tuple(t.data_ptr() for t in self.cache_tensors()) == self.pool_pointers
        assert all(b.token_to_kv_pool is self.pool for b in self.backends)
        assert tuple(self.metadata_addresses(side) for side in (0, 1)) == self.metadata_pointers
        assert self.backends[0].forward_metadata.page_table.shape == self.backends[1].forward_metadata.page_table.shape
        target, compact = self.target_table.cpu().tolist(), self.compact_table.cpu().tolist()
        verify, positions = self.verify.cpu().tolist(), self.positions.cpu().tolist()
        visible = self.forwards[1].seq_lens.cpu().tolist()
        for i, prefix in enumerate(self.current_prefixes):
            expected, _, count = certified_compact_row(target[i], prefix, verify[i])
            assert visible[i] == count and compact[i][:count + BLOCK] == expected
            assert positions[i] == list(range(prefix, prefix + BLOCK)), "RoPE positions rebased"
            for j in range(BLOCK):
                assert attended_physical_ids(target[i], prefix, j) == attended_physical_ids(compact[i], count, j)
        for side, expected_rows in enumerate((target, compact)):
            metadata = self.backends[side].forward_metadata
            lengths = self.forwards[side].seq_lens.cpu().tolist()
            assert metadata.cache_seqlens_int32.cpu().tolist() == [n + BLOCK for n in lengths]
            pages = metadata.page_table.cpu().tolist()
            for row, length in enumerate(lengths):
                assert pages[row][:length + BLOCK] == expected_rows[row][:length + BLOCK]
        assert raw_equal(self.last_qkv[0], self.last_qkv[1]), "QKV arithmetic or RoPE changed"
        for i, qkv in enumerate(self.last_qkv[1]):
            _, k, v = qkv.split((QH * D, KH * D, KH * D), dim=-1)
            buffers = self.pool.get_kv_buffer(i)
            assert raw_equal(buffers[0][self.verify.view(-1)], k.view(-1, KH, D))
            assert raw_equal(buffers[1][self.verify.view(-1)], v.view(-1, KH, D))
        return self.batch * BLOCK * LAYERS

    def numerical(self, outputs):
        """Both arms obey the pinned paged-FA4 reference-error budget."""
        details = []
        for layer in range(LAYERS):
            q = self.last_qkv[0][layer][:, :QH * D].reshape(self.batch, BLOCK, QH, D)
            refs, lows = [], []
            for row, prefix in enumerate(self.current_prefixes):
                _, count = compact_layout(prefix)
                ids = self.compact_table[row, :count + BLOCK].long()
                k, v = (t[ids][None] for t in self.pool.get_kv_buffer(layer))
                kwargs = dict(causal=False, window_size=(WINDOW - 1, WINDOW - 1))
                # Match the pinned test: FP32 internal reference arithmetic,
                # followed by its original BF16 output cast.
                ref, _ = self.attention_ref(q[row:row + 1], k, v, **kwargs)
                low, _ = self.attention_ref(q[row:row + 1], k, v,
                                           upcast=False, reorder_ops=True, **kwargs)
                refs.append(ref)
                lows.append(low)
            ref = torch.cat(refs).reshape(self.tokens, QH * D).float()
            low = torch.cat(lows).reshape_as(ref).float()
            baseline_error = (low - ref).abs()
            max_bound = 2 * baseline_error.max().item() + 1e-5
            mean_bound = 1.5 * baseline_error.mean().item()
            row = {"layer": layer, "max_bound": max_bound, "mean_bound": mean_bound,
                   "parent_candidate": bench.difference(outputs[0][layer], outputs[1][layer])}
            for label, values in zip(("parent", "candidate"), outputs):
                value = values[layer].float()
                error = (value - ref).abs()
                metrics = {"max_abs": error.max().item(), "mean_abs": error.mean().item(),
                           "relative_l2": (error.norm() / ref.norm().clamp_min(1e-30)).item()}
                assert torch.isfinite(value).all(), (label, layer, "nonfinite")
                assert metrics["max_abs"] <= max_bound and metrics["mean_abs"] <= mean_bound, (label, row, metrics)
                row[label] = metrics
            details.append(row)
        return details

    def validate(self, left, right):
        self.certify_structure()
        self.last_numerical = self.numerical((left, right))
        return True

    def check(self):
        before = tuple(t.clone() for t in self.cache_tensors())
        left, right = self.stage(0), self.stage(1)
        torch.cuda.synchronize()
        self.validate(left, right)
        untouched = torch.ones(self.slots, device="cuda", dtype=torch.bool)
        untouched[self.verify.view(-1)] = False
        assert all(raw_equal(old[untouched], new[untouched])
                   for old, new in zip(before, self.cache_tensors())), "Unrelated global KV changed"
        return {"prefixes": self.current_prefixes, "prefix_hits": self.prefix_hits,
                "exact_attended_id_checks": self.batch * BLOCK * LAYERS,
                "global_kv_bytes": self.pool_bytes, "layers": self.last_numerical,
                "resolved_runtime": self.runtime_resolution,
                "graph_page_table_shape": list(self.backends[0].forward_metadata.page_table.shape)}


class PreparedReplay:
    """A production-order replay: host/device preparation followed by model CG."""
    def __init__(self, fixture, side, graph):
        self.fixture, self.side, self.graph = fixture, side, graph
        self.last_device_ms = None

    def replay(self):
        self.fixture.prepare(self.side)
        self.graph.replay()


def complete_elapsed_ms(replay, count):
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    began = time.perf_counter()
    start.record()
    for _ in range(count):
        replay.replay()
    end.record()
    end.synchronize()
    elapsed = (time.perf_counter() - began) * 1000
    replay.last_device_ms = start.elapsed_time(end)
    return elapsed


def compare_prepared(fixture, right_side, blocks=30, block_ms=20):
    old, old_out = fixture.capture_arm(0)
    new, new_out = fixture.capture_arm(right_side)
    validator = bench.same_output if right_side == 0 else fixture.validate
    for _ in range(4):
        fixture.mutate()
        old.replay()
        new.replay()
        torch.cuda.synchronize()
        assert validator(old_out, new_out), "Production replay mismatch after input mutation"
    trial = max(min(complete_elapsed_ms(old, 10), complete_elapsed_ms(new, 10)) / 10, .001)
    repeats = max(1, math.ceil(block_ms / trial))
    pairs, timing_blocks = [], []
    for index in range(blocks):
        fixture.mutate()
        order = (("stock", old), ("candidate", new))
        if index % 2:
            order = order[::-1]
        pair, timing = bench.timed_pair(order, repeats, block_ms, complete_elapsed_ms)
        timing["gpu_interval_ms"] = {label: replay.last_device_ms for label, replay in order}
        pairs.append(pair)
        timing_blocks.append(timing)
    gains = [100 * (pair["stock"] / pair["candidate"] - 1) for pair in pairs]
    return {"stock_us": statistics.median(pair["stock"] for pair in pairs),
            "candidate_us": statistics.median(pair["candidate"] for pair in pairs),
            "speedup_percent": statistics.median(gains),
            "paired_bootstrap_95_percent": bench.bootstrap(gains),
            "pairs": pairs, "timing_blocks": timing_blocks, "blocks": blocks,
            "initial_repeats_per_block": repeats, "block_ms_target": block_ms,
            "timing_clock": "synchronized perf_counter enclosing CPU/device preparation and model graph replay",
            "local_correctness_pass": True}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1301)
    parser.add_argument("--family", default="draft_window")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    report = {"status": "RUNNING", "family": args.family, "seed": args.seed, "cases": [],
              "correctness_cases": [], "official_score": None, "device": torch.cuda.get_device_name(),
              "scope": "single TP8-local rank; five independent native-window attention layers, not a full transformer",
              "selected_proposal_equivalence": "UNTESTED: no released weights, complete draft MLPs or selector/TP8",
              "numerical_policy": NUMERICAL_POLICY, "promotion_eligible": False,
              "static_graph_context_capacity": CONTEXT_CAPACITY,
              "host_planning": "actual worker CPU bounds and device mapping plus actual out-of-graph decode metadata included in enclosing wall time; scheduler/whole-model work absent"}
    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    save()
    from sglang.srt.runtime_context import get_context
    context = get_context().override_server_args()
    context.install()
    try:
        assert "H200" in report["device"]
        artifact_dir = Path(__file__).parent
        if not (artifact_dir / "manifest.json").is_file():
            artifact_dir = artifact_dir / "candidates/S025-draft-window"
        report["flags_identity"] = attest_flags(artifact_dir)
        candidate_window = report["flags_identity"]["requested_window"]
        worker, backend, reference, hashes = provenance(args.stock_root)
        config, report["draft_config"] = load_pinned_draft_config()
        report["production_attention"] = verify_production_attention(config, backend)
        report["source_sha256"] = hashes
        for prefixes, hits in (([0], False), ([2047, 2048, 2049], False),
                               ([128, 2049, 8192, 16384], True), ([65536], False)):
            fixture = WindowCase(args.stock_root, worker, backend, reference, prefixes,
                                 prefix_hits=hits, candidate_window=candidate_window)
            for _ in range(4):
                report["correctness_cases"].append(fixture.check())
                fixture.mutate()
                save()
            del fixture
        for batch, context_len, mixed in ((1, 2048, False), (4, 8192, True),
                                          (16, 8192, True), (32, 16384, True), (1, 65536, False)):
            prefixes = [max(128, context_len // (1 + i % 4)) if mixed else context_len
                        for i in range(batch)]
            fixture = WindowCase(args.stock_root, worker, backend, reference, prefixes,
                                 prefix_hits=mixed, candidate_window=candidate_window)
            fixture.check()
            for kind in ("parent_AA", "candidate"):
                right_side = 0 if kind == "parent_AA" else 1
                result = compare_prepared(fixture, right_side)
                result.update(name=f"{kind}-draft-window-b{batch}-p{context_len}", kind=kind,
                    batch=batch, tokens=batch * BLOCK, prefixes=prefixes, prefix_hits=mixed,
                    measurement="worker CPU bounds + device mapping rebuild + production out-of-graph metadata + five QK-norm/RoPE/KV-write/FA4 calls",
                    reference="S007 unchanged source, full mapping", candidate_window=WINDOW,
                    global_kv_bytes=fixture.pool_bytes, promotion_eligible=False,
                    resolved_runtime=fixture.runtime_resolution,
                    graph_page_table_shape=list(fixture.backends[0].forward_metadata.page_table.shape),
                    correctness_gate="exact structure + pinned FA4 reference budget; proposals untested",
                    numerical_diagnostics=fixture.last_numerical)
                report["cases"].append(result)
                bench.emit({k: v for k, v in result.items() if k not in ("pairs", "timing_blocks", "numerical_diagnostics")})
                save()
            del fixture
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=type(exc).__name__ + ": " + str(exc)[-4000:])
        raise
    finally:
        context.restore()
        save()


if __name__ == "__main__":
    main()
