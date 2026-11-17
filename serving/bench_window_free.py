"""S031 real cache/allocator/HiCache lifecycle, without transformer weights.

The only A/B switch is the value resolved by the parent/candidate Muse hook.
Production pools, both tree implementations, checkpoint/free and asynchronous
write-through/load-back paths run unchanged. Exact KV byte checks use synthetic
contents. Timings omit synthetic KV production and its byte-check oracle;
recomputed-token counts are reported separately, never turned into a score.
"""
from array import array
import argparse
import ast
import atexit
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

FAMILY = "window_free"
HOOK = "python/sglang/srt/arg_groups/muse_spark_hook.py"
FLAG = "SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS"
WINDOW = 2048
PARENT_SHA = "7207378a7d17ad1e5e6344cb00f9b5082d0f8e903172b5b5da8a5407368dcf60"


@dataclass(frozen=True)
class Scenario:
    name: str
    concurrency: int
    prompt: int
    shared: int
    turns: int = 3
    chunk: int = 2048
    growth: int = 513
    # All scenarios use the same 0.8 ratio; pressure changes total capacity.
    capacity: int = 98304
    force_host_roundtrip: bool = False
    abort_after_load: bool = False
    background_sessions: int = 0


SCENARIOS = (
    Scenario("window-boundaries", 4, 2049, 1023, chunk=2047, capacity=32768),
    Scenario("long-shared-prefix-control", 1, 32769, 32767, chunk=4097, capacity=98304),
    Scenario("shared-prefix-forks-4", 4, 8193, 4096, chunk=4095, capacity=98304),
    Scenario("pressure-16", 16, 8193, 2048, capacity=229376, background_sessions=16),
    Scenario("pressure-32", 32, 8193, 2048, capacity=393216, background_sessions=16),
    Scenario("host-load-abort-slot-reuse", 4, 8193, 4096, capacity=98304,
             force_host_roundtrip=True, abort_after_load=True),
)


def load_hook(path):
    spec = importlib.util.spec_from_file_location("s031_measured_hook_" + str(id(path)), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_hook(path, explicit=None):
    """Run the actual hook; only substitute the already-known architecture config."""
    from sglang.srt.environ import envs
    hook = load_hook(path)
    args = SimpleNamespace(model_path="s031-synthetic-no-download", trust_remote_code=False,
                           revision=None, model_config_parser="auto", quantization="modelopt_fp4")
    fields = [field.name for field, _ in hook.MUSE_SPARK_ENV_DEFAULTS] + [FLAG]
    with patch.dict(os.environ):
        for name in fields:
            os.environ.pop(name, None)
        if explicit is not None:
            os.environ[FLAG] = str(int(explicit))
        with patch.object(hook, "resolving_view", return_value=args), patch.object(
                hook, "get_config", return_value=SimpleNamespace(architectures=["MuseSparkForConditionalGeneration"])):
            hook.apply_muse_spark_env_defaults(args)
        return bool(envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.get())


def source_identity(stock_root, artifact):
    import sglang
    root = Path(sglang.__file__).resolve().parents[2]
    manifest = json.loads((artifact / "manifest.json").read_text())
    assert manifest["comparison_parent"]["patch_sha256"] == PARENT_SHA
    assert manifest["changed_from_parent"] == [HOOK]
    hashes = {}
    for entry in manifest["benchmark_reference_files"]:
        data = (root / entry["path"]).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        assert digest == entry["stock_sha256"], entry["path"]
        hashes[entry["path"]] = digest
    parent = (stock_root / HOOK).read_text()
    candidate = (root / HOOK).read_text()
    assert parent.replace("    (envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS, False),\n", "", 1) == candidate
    assert resolve_hook(stock_root / HOOK) is False
    assert resolve_hook(root / HOOK) is True
    for explicit in (False, True):
        assert resolve_hook(stock_root / HOOK, explicit) == explicit
        assert resolve_hook(root / HOOK, explicit) == explicit
    hashes[HOOK] = {"parent": hashlib.sha256(parent.encode()).hexdigest(),
                    "candidate": hashlib.sha256(candidate.encode()).hexdigest()}
    flags = (artifact / "flags").read_text()
    assert not any(line.strip() and not line.lstrip().startswith("#") for line in flags.splitlines())
    return hashes


def tokens_for(case, user, turn):
    # Identical prefixes produce identical synthetic bytes, including on forks.
    prefix = list(range(100, 100 + case.shared))
    private = case.prompt - case.shared + turn * case.growth
    return array("q", prefix + list(range(100000 + user * 100000, 100000 + user * 100000 + private)))


class Lifecycle:
    def __init__(self, case, core, geometry, *, ratio=0.8, host_gb=0):
        import torch
        from sglang.srt.environ import envs
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
        from sglang.srt.mem_cache.unified_cache.components.base import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import build_hicache_draft_sidecars
        from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
        if not 0 < ratio <= 1 or host_gb < 0:
            raise ValueError("Invalid separate-pool cache budget")
        self.torch, self.case, self.core = torch, case, core
        self.ratio, self.swa_capacity = ratio, int(case.capacity * ratio)
        self.stack = ExitStack()
        self.stack.enter_context(envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override(core))
        # The published runtime context resolves ServerArgs. Its documented
        # dummy boundary avoids model/config retrieval for this cache-only test.
        args = ServerArgs(model_path="dummy", device="cuda", page_size=1,
                          enable_hierarchical_cache=True, enable_unified_memory=False,
                          hicache_ratio=2, hicache_size=host_gb, hicache_write_policy="write_through",
                          hicache_io_backend="kernel", hicache_mem_layout="page_first",
                          hicache_storage_backend=None, context_length=131072)
        args._mamba_cache_chunk_size = 64
        self.server_args = args
        set_global_server_args_for_scheduler(args)
        # Muse text: 62 layers, 16 FULL/46 SWA, TP8-local 2 KV heads x 64.
        full_layers = [i for i, kind in enumerate(geometry["target_layer_types"]) if kind == "full_attention"]
        swa_layers = [i for i, kind in enumerate(geometry["target_layer_types"]) if kind == "sliding_attention"]
        assert len(full_layers) == 16 and len(swa_layers) == 46
        assert geometry["target_head_dim"] == 64 and geometry["target_kv_heads_per_tp8_rank"] == 2
        assert geometry["draft_head_dim"] == 128 and geometry["draft_kv_heads_per_tp8_rank"] == 1
        assert geometry["draft_layers"] == 5 and geometry["window"] == WINDOW
        self.pool = SWAKVPool(size=case.capacity, size_swa=self.swa_capacity,
            page_size=1, dtype=torch.float8_e4m3fn, head_num=2, head_dim=64,
            full_attention_layer_ids=full_layers, swa_attention_layer_ids=swa_layers, device="cuda")
        self.allocator = SWATokenToKVPoolAllocator(size=case.capacity, size_swa=self.swa_capacity,
            page_size=1, dtype=torch.float8_e4m3fn, device="cuda", kvcache=self.pool, need_sort=False)
        self.rows = ReqToTokenPool(size=case.concurrency + 4, max_context_len=131072,
                                  device="cuda", enable_memory_saver=False)
        self.draft = MHATokenToKVPool(size=case.capacity, dtype=torch.bfloat16, page_size=1,
            head_num=1, head_dim=128, layer_num=5, device="cuda", enable_memory_saver=False)
        params = CacheInitParams(disable=False, req_to_token_pool=self.rows,
            token_to_kv_pool_allocator=self.allocator, page_size=1, sliding_window_size=WINDOW,
            tree_components=(ComponentType.FULL, ComponentType.SWA), tree_core_backend=core,
            chunked_prefill_size=case.chunk)
        self.cache = UnifiedRadixCache(params=params)
        assert self.cache._tree_core_backend == core, "Tree-core fallback invalidates the requested test"
        self.cache.init_hicache(args, params)
        specs, entries = build_hicache_draft_sidecars(draft_device_pools=(self.draft,), tree_cache=self.cache)
        for spec, entry in zip(specs, entries, strict=True):
            self.cache.register_sidecar_pool(spec, entry)
        assert self.cache.write_through_threshold == 1
        assert not self.cache.is_write_back and not self.cache.enable_storage
        self.buffers = []
        for kind, pool in (("full", self.pool.full_kv_pool), ("swa", self.pool.swa_kv_pool), ("draft", self.draft)):
            for layer in range(pool.layer_num):
                for plane, get in enumerate((pool.get_key_buffer, pool.get_value_buffer)):
                    self.buffers.append((kind, layer, plane, get(layer).view(torch.uint8)))
        self.pool_bytes = {kind: sum(buf.numel() for k, _, _, buf in self.buffers if k == kind)
                           for kind in ("full", "swa", "draft")}
        self.rid = 0
        self.active = []

    def close(self):
        try:
            self.drain()
            atexit.unregister(self.cache.shutdown)
            self.cache.release_host_resources()
        finally:
            self.stack.close()

    def reset(self, check):
        self.drain()
        assert not self.active
        self.cache.reset()
        self.allocator.clear()
        self.rows.clear()
        self.check = check
        self.stats = dict(completed=0, aborted=0, allocation_retries=0, allocation_failures=0,
                          gpu_hit_tokens=0, host_exposed_tokens=0, recompute_tokens=0,
                          backup_bytes=0, load_bytes=0, peak_full_tokens=0, peak_swa_tokens=0,
                          checkpoints=0, byte_checks=0, max_pending_writes=0, max_pending_loads=0,
                          full_evicted_tokens=0, swa_evicted_tokens=0, requested_tokens=0,
                          foreground_recompute_tokens=0, aborts_with_pending_load=0,
                          full_reclaimed_for_alloc=0, swa_reclaimed_for_alloc=0)

    def drain(self):
        if not hasattr(self, "cache"):
            return
        cache, cc = self.cache, self.cache.cache_controller
        if cc is None:
            return
        cache.flush_pending_backups()
        cache.ready_to_load_host_cache()
        for queue in (cc.ack_write_queue, cc.ack_load_queue):
            for ack in queue:
                ack.finish_event.synchronize()
        if hasattr(self, "stats"):
            self.stats["backup_bytes"] += sum(int(a.num_bytes) for a in cc.ack_write_queue)
            self.stats["load_bytes"] += sum(int(a.num_bytes) for a in cc.ack_load_queue)
            self.stats["max_pending_writes"] = max(self.stats["max_pending_writes"], len(cc.ack_write_queue))
            self.stats["max_pending_loads"] = max(self.stats["max_pending_loads"], len(cc.ack_load_queue))
        cache.writing_check(finish_count=len(cc.ack_write_queue))
        cache.loading_check(finish_count=len(cc.ack_load_queue))
        self.torch.cuda.synchronize()
        assert not cache.ongoing_load_back and not cache.ongoing_write_through

    def observe(self):
        self.stats["peak_full_tokens"] = max(self.stats["peak_full_tokens"],
            self.case.capacity - self.allocator.full_available_size())
        self.stats["peak_swa_tokens"] = max(self.stats["peak_swa_tokens"],
            self.swa_capacity - self.allocator.swa_available_size())

    def pattern(self, tokens, positions, layer, plane, buf):
        torch = self.torch
        width = buf[0].numel()
        byte = torch.arange(width, device="cuda", dtype=torch.int64)
        # Raw bytes exercise NaN encodings too; no floating arithmetic is used.
        tag = tokens[:, None] ^ (positions[:, None] << 32)
        raw = (((tag ^ (byte[None, :] * 0x9E3779B1)) >> ((byte[None, :] % 8) * 8))
               + layer * 23 + plane * 61) % 256
        return raw.to(torch.uint8).reshape(-1, *buf.shape[1:])

    def access_bytes(self, req, start, end, write=False):
        if not self.check or start >= end:
            return
        torch = self.torch
        row = self.rows.req_to_token[req.kv.req_pool_idx, start:end].long()
        tids = torch.tensor(req.full_untruncated_fill_ids[start:end], device="cuda", dtype=torch.int64)
        pos = torch.arange(start, end, device="cuda", dtype=torch.int64)
        swa = self.allocator.full_to_swa_index_mapping[row]
        if not write:
            # Every token required by the next SWA attention must be resident.
            needed = pos >= max(0, end - WINDOW)
            assert bool((swa[needed] > 0).all()), "Live SWA window contains a freed slot"
        for kind, layer, plane, buf in self.buffers:
            ids = swa if kind == "swa" else row
            mask = ids > 0
            if kind != "swa":
                assert bool(mask.all()), "Missing FULL/draft row"
            expected = self.pattern(tids[mask], pos[mask], layer, plane, buf)
            if write:
                buf[ids[mask]] = expected
            else:
                assert torch.equal(buf[ids[mask]], expected), (kind, layer, plane, start, end)
                self.stats["byte_checks"] += int(expected.numel())

    def admit(self, tokens, foreground=True):
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.mem_cache.base_prefix_cache import InitLoadBackParams
        req = Req(rid=f"s031-{self.rid}", origin_input_text="", origin_input_ids=tokens,
                  sampling_params=SamplingParams(temperature=0, max_new_tokens=1))
        self.rid += 1
        req.s031_foreground = foreground
        req.init_next_round_input(self.cache)
        assert self.rows.alloc([req]) is not None
        req.lock = self.cache.lock(req.last_node)
        self.stats["requested_tokens"] += len(tokens)
        self.stats["gpu_hit_tokens"] += req.prefix_len
        if req.host_hit_length or req.swa_host_hit_length:
            node = req.best_match_node
            host_lock = self.cache.inc_host_lock_ref(node).to_dec_params()
            node_lock = self.cache.lock(node)
            try:
                loaded = self.cache.init_load_back(InitLoadBackParams(best_match_node=node,
                    host_hit_length=req.host_hit_length, req=req))
                assert loaded is not None
                count, last_node = loaded
                req.prefix_len += count
                req.kv.cache_protected_len = req.prefix_len
                self.cache.unlock(req.lock)
                req.last_node = last_node
                req.lock = self.cache.lock(last_node)
                self.stats["host_exposed_tokens"] += count
            finally:
                self.cache.unlock(node_lock)
                self.cache.dec_host_lock_ref(node, host_lock)
        indices = self.cache.path_device_indices(req.last_node)
        assert len(indices) == req.prefix_len
        self.rows.write((req.kv.req_pool_idx, slice(0, req.prefix_len)), indices)
        req.kv.cache_protected_len = req.prefix_len
        req.kv.kv_committed_len = req.prefix_len
        req.kv.kv_allocated_len = req.prefix_len
        req.extend_end = req.prefix_len
        self.active.append(req)
        return req

    def extend(self, req):
        from sglang.srt.mem_cache.common import checkpoint_kv_cache
        start = req.kv.kv_committed_len
        end = min(len(req.full_untruncated_fill_ids), start + self.case.chunk)
        count = end - start
        if count == 0:
            return
        # Production separate-pool allocation and eviction; bounded retry after
        # outstanding transfers complete, never assume only the window is live.
        self.reclaim(count)
        ids = self.allocator.alloc(count)
        if ids is None:
            self.stats["allocation_retries"] += 1
            self.drain()
            self.reclaim(count)
            ids = self.allocator.alloc(count)
        if ids is None:
            self.stats["allocation_failures"] += 1
            raise RuntimeError("Real allocator cannot make forward progress")
        self.rows.write((req.kv.req_pool_idx, slice(start, end)), ids)
        req.kv.kv_committed_len = req.kv.kv_allocated_len = req.extend_end = end
        self.stats["recompute_tokens"] += count
        if req.s031_foreground:
            self.stats["foreground_recompute_tokens"] += count
        self.access_bytes(req, start, end, write=True)
        self.observe()
        checkpoint_kv_cache(req, self.cache)
        self.stats["checkpoints"] += 1
        self.cache.flush_pending_backups()
        self.observe()

    def reclaim(self, count):
        before = self.allocator.full_available_size(), self.allocator.swa_available_size()
        self.allocator.evict_to_free_tokens(self.cache, count)
        self.stats["full_reclaimed_for_alloc"] += max(0, self.allocator.full_available_size() - before[0])
        self.stats["swa_reclaimed_for_alloc"] += max(0, self.allocator.swa_available_size() - before[1])

    def finish(self, req, abort=False):
        from sglang.srt.managers.schedule_batch import FINISH_ABORT, FINISH_LENGTH
        from sglang.srt.mem_cache.common import release_kv_cache
        req.finished_reason = FINISH_ABORT("S031 lifecycle test") if abort else FINISH_LENGTH(length=0)
        release_kv_cache(req, self.cache, checkpoint=not abort)
        self.active.remove(req)
        self.stats["aborted" if abort else "completed"] += 1

    def evict_all(self):
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams
        self.drain()
        result = self.cache.evict(EvictParams(num_tokens=self.case.capacity,
                                             swa_num_tokens=self.swa_capacity))
        self.stats["full_evicted_tokens"] += result.num_tokens_evicted
        self.stats["swa_evicted_tokens"] += result.swa_num_tokens_evicted

    def run(self, free_window, check):
        from sglang.srt.environ import envs
        from sglang.srt.server_args import set_global_server_args_for_scheduler
        set_global_server_args_for_scheduler(self.server_args)
        self.reset(check)
        start_clock = time.perf_counter()
        with envs.SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS.override(free_window):
            for turn in range(self.case.turns):
                if turn and self.case.force_host_roundtrip:
                    self.evict_all()
                reqs = [self.admit(tokens_for(self.case, user, turn))
                        for user in range(self.case.concurrency)]
                # Queue multiple loads before waiting: real transfer locks and
                # stream dependencies are exercised across concurrently live rows.
                if turn == 1 and self.case.abort_after_load:
                    assert self.cache.ongoing_load_back, "Abort must exercise a pending real host load"
                    self.stats["aborts_with_pending_load"] += 1
                    self.finish(reqs.pop(0), abort=True)
                    # Immediate row reuse while cache-owned transfer locks live.
                    replacement = self.admit(tokens_for(self.case, 99, turn))
                    reqs.insert(0, replacement)
                self.drain()
                for req in reqs:
                    self.access_bytes(req, 0, req.kv.kv_committed_len)
                while any(req.kv.kv_committed_len < len(req.full_untruncated_fill_ids) for req in reqs):
                    for req in reqs:
                        self.extend(req)
                    # A queued write can overlap subsequent requests' checkpoints.
                    self.drain()
                    for req in reqs:
                        self.access_bytes(req, 0, req.kv.kv_committed_len)
                    if time.perf_counter() - start_clock > 300:
                        raise RuntimeError("Bounded cache trace exceeded 300 seconds")
                for req in reqs:
                    self.finish(req)
                self.drain()
                # Independent completed sessions create bounded cache pressure.
                # This is declared synthetic interference, not judge trace data.
                if turn + 1 < self.case.turns:
                    for background in range(self.case.background_sessions):
                        req = self.admit(tokens_for(self.case, 1000 + turn * 100 + background, 0), foreground=False)
                        self.drain()
                        self.access_bytes(req, 0, req.kv.kv_committed_len)
                        while req.kv.kv_committed_len < len(req.full_untruncated_fill_ids):
                            self.extend(req)
                            self.drain()
                        self.access_bytes(req, 0, req.kv.kv_committed_len)
                        self.finish(req)
                        self.drain()
            if self.case.force_host_roundtrip:
                assert self.stats["load_bytes"] > 0, "Forced roundtrip did not execute actual H2D"
            self.evict_all()
            self.drain()
            assert self.rows.available_size() == self.case.concurrency + 4
            assert self.allocator.full_available_size() == self.case.capacity
            assert self.allocator.swa_available_size() == self.swa_capacity
            if check:
                for sub in (self.allocator.full_attn_allocator, self.allocator.swa_attn_allocator):
                    expected = self.torch.arange(1, sub.size + 1, device="cuda", dtype=self.torch.int64)
                    self.torch.testing.assert_close(self.torch.sort(sub.free_pages).values, expected, rtol=0, atol=0)
                assert bool((self.allocator.full_to_swa_index_mapping[:-1] == 0).all()), "Released slots retain stale SWA mappings"
        elapsed_us = (time.perf_counter() - start_clock) * 1e6
        return elapsed_us, dict(self.stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1301)
    parser.add_argument("--family", default=FAMILY)
    parser.add_argument("--only", help="Single declared scenario, for bounded diagnosis")
    parser.add_argument("--blocks", type=int, default=7)
    args = parser.parse_args()
    import torch
    import bench_moe as bench
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    artifact = Path(__file__).parent
    if not (artifact / "manifest.json").exists():
        artifact = artifact / "candidates/S031-window-free"
    report = dict(status="RUNNING", family=args.family, seed=args.seed,
        device=torch.cuda.get_device_name(), cases=[], correctness_cases=[], official_score=None,
        promotion_eligible=False, scope="actual one-rank cache stage; no model compute, TP collectives or serving scheduler",
        timing_clock="synchronized perf_counter, CPU tree/allocator operations plus actual D2H/H2D completion",
        numerical_gate="all live FULL/SWA/draft raw KV bytes exact; no floating-point change",
        workload_origin="synthetic public cache invariants; not official request data",
        runtime=dict(page_size=1, ratio=0.8, unified_memory=False, host_write_policy="write_through",
                     host_layout="page_first", io_backend="kernel", storage_backend=None))
    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    save()
    try:
        assert args.family == FAMILY and args.blocks >= 3
        assert "H200" in report["device"]
        report["source_identity"] = source_identity(args.stock_root, artifact)
        geometry = json.loads((artifact / "manifest.json").read_text())["benchmark_geometry"]
        report["geometry"] = geometry
        for core in ("python", "rust"):
            for case in SCENARIOS:
                if args.only and args.only != case.name:
                    continue
                fixture = Lifecycle(case, core, geometry)
                try:
                    correct = {}
                    for label, flag in (("parent", False), ("candidate", True)):
                        _, correct[label] = fixture.run(flag, check=True)
                    report["correctness_cases"].append(dict(name=case.name, core=core,
                        status="PASS", exact_raw_bytes=True, counters=correct))
                    save()
                    for kind in ("parent_AA", "candidate"):
                        pairs, counters = [], []
                        for block in range(args.blocks):
                            order = (("stock", False), ("candidate", False if kind == "parent_AA" else True))
                            if block % 2:
                                order = order[::-1]
                            pair, counts = {}, {}
                            for label, flag in order:
                                # Setup/reset is outside measured run; each member
                                # has the same cold tree and complete trace.
                                pair[label], counts[label] = fixture.run(flag, check=False)
                            pairs.append(pair)
                            counters.append(counts)
                        gains = [100 * (p["stock"] / p["candidate"] - 1) for p in pairs]
                        result = dict(name=f"{kind}-{core}-{case.name}", kind=kind, core=core,
                            scenario=asdict(case), stock_us=statistics.median(p["stock"] for p in pairs),
                            candidate_us=statistics.median(p["candidate"] for p in pairs),
                            speedup_percent=statistics.median(gains), paired_bootstrap_95_percent=bench.bootstrap(gains),
                            pairs=pairs, counters=counters, pool_bytes=fixture.pool_bytes,
                            local_correctness_pass=True, promotion_eligible=False,
                            recompute_no_regression=all(p["candidate"]["foreground_recompute_tokens"] <= p["stock"]["foreground_recompute_tokens"] for p in counters),
                            complete_stage="cache/allocator/real HiCache lifecycle; recompute GPU kernels absent")
                        report["cases"].append(result)
                        bench.emit({k: v for k, v in result.items() if k not in ("pairs", "counters")})
                        save()
                finally:
                    fixture.close()
                del fixture
                torch.cuda.empty_cache()
        assert report["cases"], "Unknown --only scenario"
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=type(exc).__name__ + ": " + str(exc)[-4000:])
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
