"""S040 local DFlash host-preparation cycle on one H200, not full serving.

Actual prepare_for_verify/init_new, registry and both load_batch calls, a small
graph that consumes live metadata, and actual make_draft_input_v2 are timed.
Attention planning, model compute, acceptance, scheduling and collectives are
excluded. Scalar-only traces establish mechanism, never a performance gain.
"""
import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
import statistics
import time
from types import MethodType, SimpleNamespace

import torch
import bench_moe as bench
from host_count_support import (REGISTRY, REFERENCES, RUNNER, function_from_source,
                                metadata_trace_summary, assert_metadata_trace, qualify_local)
from paired_timing import timed_pair

WIDTH = 8
MAX_BS = 32
BUCKETS = tuple(range(1, 9)) + tuple(range(10, 33, 2))
BATCHES = (1, 4, 9, 16, 17, 32)
PARENT_SHA = "8e56ac729ac956684110f95bd9f97a6c55d02c993cd914018f329f6d5d8f9684"


def source_identity(stock_root):
    import sglang
    root = Path(sglang.__file__).resolve().parents[2]
    manifest = json.loads(Path("/tmp/okc/manifest.json").read_bytes())
    parent = json.loads(Path("/tmp/okc/parent.manifest.json").read_bytes())
    assert manifest["comparison_parent"]["patch_sha256"] == parent["patch_sha256"] == PARENT_SHA
    records = []
    for path in REFERENCES:
        before, after = (stock_root / path).read_bytes(), (root / path).read_bytes()
        assert before == after, ("Enclosing source differs", path)
        records.append({"path": path, "sha256": hashlib.sha256(after).hexdigest()})
    entry = next(e for e in manifest["files"] if e["path"] == REGISTRY)
    assert hashlib.sha256((root / REGISTRY).read_bytes()).hexdigest() == entry["candidate_sha256"]
    assert hashlib.sha256((stock_root / REGISTRY).read_bytes()).hexdigest() == entry["stock_sha256"]
    return records


def make_inputs(bs, offset=0):
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    reqs = [SimpleNamespace(lora_id=None, rid=f"host-count-{i}", token_type_ids=None) for i in range(bs)]
    batch = ScheduleBatch(reqs=reqs, device="cuda", spec_algorithm=SpeculativeAlgorithm.DFLASH)
    batch.forward_mode = ForwardMode.IDLE if not bs else ForwardMode.DECODE
    batch.req_pool_indices = torch.arange(bs, dtype=torch.int64, device="cuda")
    batch.seq_lens = torch.full((bs,), 257 + offset, dtype=torch.int64, device="cuda")
    batch.seq_lens_cpu = torch.full((bs,), 257 + offset, dtype=torch.int64)
    batch.seq_lens_sum = (257 + offset) * bs
    batch.out_cache_loc = torch.arange(bs * WIDTH, dtype=torch.int64, device="cuda").add_(1)
    batch.input_ids = torch.arange(bs * WIDTH, dtype=torch.int64, device="cuda").add_(offset)
    batch.can_run_decode_cuda_graph = True
    batch.sampling_info = SimpleNamespace(grammars=None)
    batch.model_config = SimpleNamespace(is_matryoshka=False)
    return SimpleNamespace(batch=batch, ids=batch.input_ids,
        positions=torch.arange(bs * WIDTH, dtype=torch.int64, device="cuda").add_(257 + offset))


class Fixture:
    """Same actual host functions in both arms; only registry source differs."""
    def __init__(self, stock_root, candidate):
        from sglang.srt.model_executor import cuda_graph_buffer_registry as registry
        from sglang.srt.model_executor.runner import decode_cuda_graph_runner as runner
        from sglang.srt.mem_cache.kv_index_translator import KVIndexTranslator
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.srt.speculative.dflash_info import DFlashVerifyInput
        from sglang.srt.speculative.draft_worker_common import make_draft_input_v2

        self.candidate = candidate
        self.verify_class, self.make_draft = DFlashVerifyInput, make_draft_input_v2
        source = Path(registry.__file__).read_text() if candidate else (stock_root / REGISTRY).read_text()
        self.registry_source = source
        builder = function_from_source(source, "build_decode_registry", vars(registry))
        self.buffer_registry = builder(device=torch.device("cuda"), max_bs=MAX_BS,
            max_num_token=MAX_BS * WIDTH, seq_len_fill_value=1, cache_loc_dtype=torch.int64,
            enable_num_token_non_padded=True, share_pool=False, attn_tp_sharded_fn=lambda n: False)
        self.buffers = SimpleNamespace(**{n: self.buffer_registry.get_slot(n).buffer
                                         for n in self.buffer_registry.slot_names()},
                                      custom_mask=None, pp_proxy_tensors=None, input_embeds=None)
        table = torch.zeros((MAX_BS, 512), dtype=torch.int64, device="cuda")
        translator = KVIndexTranslator(req_to_token=table, token_to_kv_pool_allocator=None,
            token_to_kv_pool=None, page_size=1, device="cuda")
        self.model_runner = SimpleNamespace(is_draft_worker=False, lora_manager=None,
            hisparse_coordinator=None, spec_algorithm=SpeculativeAlgorithm.DFLASH,
            device=torch.device("cuda"), kv_index_translator=translator,
            ngram_embedding_manager=SimpleNamespace(enabled=False),
            model_config=SimpleNamespace(requires_mm_token_modalities=False, model_is_mrope=False),
            decode_cuda_graph_runner=self)
        self.worker = SimpleNamespace(model_runner=self.model_runner)
        for name, value in {
            "dllm_uses_input_embeds": False, "dllm_input_preparation": None,
            "ragged_verify_mode": False, "enable_pdmux": False,
            "enable_two_batch_overlap": False, "require_mlp_tp_gather": False,
            "pp_size": 1, "capture_bs": BUCKETS, "captured_req_width": WIDTH,
            "_skips_prefilled_inputs": False, "_prefilled_inputs": None,
            "_draft_metadata_glue": False, "_target_metadata_glue": False,
            "_early_verify_metadata": None}.items():
            setattr(self, name, value)
        self.deepep_adapter = SimpleNamespace(replay=lambda: None)
        self._validate_capture_hidden_mode = lambda fb: None
        self._pad_to_bucket = lambda bs, buckets: next(n for n in buckets if n >= bs)
        self._capture_graph_size = lambda *, bs, num_tokens: bs
        self._resolve_attention_variant = lambda *args: None
        self._resolve_lora_variant = lambda fb: None
        self._glue_key = self._make_graph_key = lambda *args: args
        self._take_early_verify_metadata = lambda *args, **kwargs: False
        self._set_dp_real_num_tokens = lambda n: None
        # The attention backend and model are deliberately outside this scope.
        self._init_replay_attn_metadata = lambda *args, **kwargs: None
        self._note_prefilled_input_skip = lambda: None
        self.can_run_graph = lambda fb: fb.batch_size <= MAX_BS
        for name in ("load_batch", "_copy_replay_inputs"):
            method = function_from_source((stock_root / RUNNER).read_text(), name,
                                          vars(runner), class_name="DecodeCudaGraphRunner")
            setattr(self, name, MethodType(method, self))
        self.output = torch.empty(MAX_BS * WIDTH, dtype=torch.int64, device="cuda")
        self.rows = torch.arange(MAX_BS * WIDTH, device="cuda")
        self.graphs = {}
        for bs in sorted({self._pad_to_bucket(b, BUCKETS) for b in (*BATCHES, 0, 31)}):
            def consume(n=bs * WIDTH):
                values = self.buffers.input_ids[:n] + self.buffers.positions[:n]
                torch.mul(values, self.rows[:n] < self.buffers.num_token_non_padded,
                          out=self.output[:n])
                return self.output[:n]
            self.graphs[bs], _ = bench.graph_of(consume)
        self.last_fb = self.last_draft = None

    def prepare(self, inputs, *, defer=False):
        b = inputs.batch
        verify = self.verify_class(draft_token=inputs.ids, positions=inputs.positions,
                                   draft_token_num=WIDTH, custom_mask=None)
        # Match the worker's host-length preparation/restore around the real API.
        saved, saved_sum = b.seq_lens_cpu, b.seq_lens_sum
        b.seq_lens_cpu = saved + WIDTH
        b.seq_lens_sum = int(b.seq_lens_cpu.sum())
        try:
            fb, can_graph = verify.prepare_for_verify(b, self.worker, defer_metadata_init=defer)
        finally:
            b.seq_lens_cpu, b.seq_lens_sum = saved, saved_sum
        assert can_graph
        return fb

    def finish(self, fb, inputs):
        # Target worker's skip_attn_backend_init=True marks the pre-planned FB.
        fb.mark_forward_metadata_ready()
        self.load_batch(fb)
        self.graphs[self.bs].replay()
        self.last_draft = self.make_draft(bonus_tokens=self.output[:fb.batch_size * WIDTH:WIDTH],
                                          new_seq_lens=inputs.batch.seq_lens)
        self.last_fb = fb
        return self.output[:self.bs * WIDTH]

    def run(self, inputs):
        return self.finish(self.prepare(inputs), inputs)

    def run_missing_host(self, inputs):
        fb = self.prepare(inputs, defer=True)
        fb.global_num_token_non_padded_cpu = None
        self.load_batch(fb)
        return self.finish(fb, inputs)


def assert_output(fixture, inputs, expected, *, missing_host=False):
    torch.cuda.synchronize()
    count = len(inputs.ids)
    output = fixture.output[:fixture.bs * WIDTH]
    assert torch.equal(output[:count], expected)
    assert not bool(output[count:].any())
    assert int(fixture.buffers.num_token_non_padded.item()) == count
    assert fixture.last_fb.global_num_token_non_padded_cpu == (None if missing_host else count)
    assert torch.equal(fixture.last_draft.bonus_tokens, expected[::WIDTH])
    assert torch.equal(fixture.last_draft.new_seq_lens, inputs.batch.seq_lens)


def correctness(parent, candidate):
    records = []
    for bs in (32, 9, 1, 17, 0, 4, 31, 16, 1):
        inputs = make_inputs(bs)
        pointers = [f.buffers.num_token_non_padded.data_ptr() for f in (parent, candidate)]
        for turn in range(3):
            inputs.ids.add_(turn + 1)
            inputs.positions.add_(2)
            expected = inputs.ids + inputs.positions
            left = parent.run(inputs).clone()
            right = candidate.run(inputs)
            torch.cuda.synchronize()
            assert torch.equal(left, right)
            for f in (parent, candidate):
                assert_output(f, inputs, expected)
            assert pointers == [f.buffers.num_token_non_padded.data_ptr() for f in (parent, candidate)]
            records.append({"case": "mutated_reused_graph", "batch_size": bs, "iteration": turn})
        # Fresh tensor addresses must be consumed without a stale host/device count.
        inputs.ids, inputs.positions = inputs.ids.clone().add_(11), inputs.positions.clone().add_(19)
        for f in (parent, candidate):
            f.run(inputs)
            assert_output(f, inputs, inputs.ids + inputs.positions)
    # Direct real registry hooks test fallback and all sharding boundaries. No
    # scheduling or collective behavior is inferred from these rank-math checks.
    from sglang.srt.runtime_context import get_parallel
    for sharded, cp in ((False, False), (True, False), (True, True)):
        for rank in range(8):
            with get_parallel().override(attn_tp_rank=rank, tp_rank=rank):
                operations = []
                for f in (parent, candidate):
                    slot = f.buffer_registry.get_slot("num_token_non_padded")
                    ns = dict(slot.post_fill.__globals__)
                    ns.update(inspect.getclosurevars(slot.post_fill).nonlocals)
                    ns.update(enable_prefill_cp=cp, attn_tp_sharded_fn=lambda n: sharded)
                    callback = function_from_source(f.registry_source,
                        "_num_token_non_padded_post_fill", ns, nested=True)
                    operations.append((slot.buffer, callback))
                for padded in (8, 32, 80, 256):
                    for total in (0, 1, padded // 2, padded - 1, padded):
                        for host_mode in ("present", "missing", "local_only", "both_missing"):
                            outputs = []
                            for buffer, callback in operations:
                                fb = SimpleNamespace(global_num_token_non_padded=torch.tensor(total, device="cuda", dtype=torch.int32),
                                    global_num_token_non_padded_cpu=total if host_mode == "present" else None,
                                    num_token_non_padded=torch.tensor([total], device="cuda", dtype=torch.int32))
                                if host_mode in ("local_only", "both_missing"):
                                    fb.global_num_token_non_padded = None
                                if host_mode == "both_missing":
                                    fb.num_token_non_padded = None
                                buffer.fill_(73)
                                callback(buffer, fb, SimpleNamespace(padded_num_tokens=padded))
                                outputs.append(int(buffer.item()))
                            bound = padded // 8 if sharded and not cp else padded
                            offset = rank * bound if sharded and not cp else 0
                            expected = (73 if host_mode == "both_missing" else total if host_mode == "local_only"
                                        else min(max(total - offset, 0), bound))
                            assert outputs == [expected, expected], (sharded, cp, rank, padded, total, host_mode, outputs)
        records.append({"case": "all_rank_scalar_boundaries_and_fallbacks", "sharded": sharded, "prefill_cp": cp})
    return records


def elapsed_host_ms(call, repeats):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    for _ in range(repeats):
        call()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - start) / 1e6


def measure(left, right, inputs, seed, name, *, missing_host=False):
    method = "run_missing_host" if missing_host else "run"
    left_run, right_run = getattr(left, method), getattr(right, method)
    calls = {"stock": lambda: left_run(inputs), "candidate": lambda: right_run(inputs)}
    for _ in range(5):
        calls["stock"]()
        calls["candidate"]()
    trial = min(elapsed_host_ms(call, 10) / 10 for call in calls.values())
    repeats = max(1, math.ceil(20 / max(trial, .001)))
    pairs, blocks = [], []
    for index in range(30):
        # Identical live inputs for both arms; mutation is outside both timings.
        inputs.ids.add_(1)
        inputs.positions.add_(1)
        order = ("stock", "candidate") if (index + seed) % 2 else ("candidate", "stock")
        times, block = timed_pair([(n, calls[n]) for n in order], repeats, 20., elapsed_host_ms)
        pairs.append(times)
        blocks.append(block)
    for f in (left, right):
        assert_output(f, inputs, inputs.ids + inputs.positions, missing_host=missing_host)
    gains = [100 * (p["stock"] / p["candidate"] - 1) for p in pairs]
    return {"name": name, "batch_size": len(inputs.batch.reqs), "tokens": len(inputs.ids),
            "stock_us": statistics.median(p["stock"] for p in pairs),
            "candidate_us": statistics.median(p["candidate"] for p in pairs),
            "speedup_percent": statistics.median(gains), "paired_bootstrap_95_percent": bench.bootstrap(gains),
            "pairs": pairs, "blocks": 30, "timing_blocks": blocks,
            "local_correctness_pass": True, "correctness_gate": "exact metadata and graph output",
            "timing_scope": "synchronized host wall; prepare/init_new -> load -> load -> consumer graph -> next draft input"}


def trace_counts(parent, candidate, path):
    inputs = make_inputs(1)
    originals = {}
    for label, f in (("parent", parent), ("candidate", candidate)):
        slot = f.buffer_registry.get_slot("num_token_non_padded")
        originals[label] = slot.post_fill
        def traced(*args, operation=slot.post_fill, label=label):
            with torch.profiler.record_function("host_count/" + label + "/post_fill"):
                return operation(*args)
        slot.post_fill = traced
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            for label, f in (("parent", parent), ("candidate", candidate)):
                with torch.profiler.record_function("host_count/" + label + "/local_cycle"):
                    f.run(inputs)
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(path))
    finally:
        for label, f in (("parent", parent), ("candidate", candidate)):
            f.buffer_registry.get_slot("num_token_non_padded").post_fill = originals[label]
    events = json.loads(path.read_text())["traceEvents"]
    result = {name: metadata_trace_summary(events, "host_count/" + name + "/post_fill")
              for name in ("parent", "candidate")}
    assert_metadata_trace(result["parent"], result["candidate"])
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--family", default="host_count")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"status": "RUNNING", "family": args.family, "seed": args.seed,
              "cases": [], "aa_controls": [], "fallback_cases": [], "scope": __doc__, "official_score": None,
              "promotion_eligible": False, "device": torch.cuda.get_device_name()}
    from sglang.srt.runtime_context import get_context, get_parallel
    context = get_context().override_server_args(tp_size=8, ep_size=8)
    context.install()
    try:
        if "H200" not in report["device"] or torch.cuda.get_device_capability() != (9, 0):
            raise RuntimeError("This screen requires H200")
        torch.manual_seed(args.seed)
        torch.set_num_threads(8)
        report["source_identity"] = source_identity(args.stock_root)
        with get_parallel().override(attn_tp_rank=0, tp_rank=0):
            parent, candidate, control = (Fixture(args.stock_root, c) for c in (False, True, False))
            report["correctness_cases"] = correctness(parent, candidate)
            report["trace"] = trace_counts(parent, candidate, args.output.with_suffix(".trace.json"))
            # Controls bracket the measured cases; preserve them, never subtract.
            report["aa_controls"].append(measure(parent, control, make_inputs(1), args.seed, "parent_AA"))
            for bs in BATCHES:
                case = measure(parent, candidate, make_inputs(bs), args.seed, "local_host_preparation_cycle")
                report["cases"].append(case)
                bench.emit({"batch_size": bs, "local_host_gain_percent": case["speedup_percent"],
                            "official_score_delta": None})
            report["aa_controls"].append(measure(parent, control, make_inputs(16), args.seed, "parent_AA"))
            for bs in (1, 16):
                report["fallback_cases"].append(measure(parent, candidate, make_inputs(bs), args.seed,
                    "missing_host_local_cycle", missing_host=True))
            report["local_timing_qualified"] = qualify_local(report["cases"], report["aa_controls"])
            noise = max(abs(x) for c in report["aa_controls"] for x in c["paired_bootstrap_95_percent"])
            report["fallback_regression_detected"] = any(
                c["paired_bootstrap_95_percent"][1] < -noise for c in report["fallback_cases"])
            report["local_timing_qualified"] &= not report["fallback_regression_detected"]
        report["status"] = "PASS"
    except BaseException as error:
        report.update(status="FAIL", error=repr(error))
        raise
    finally:
        context.restore()
        args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
