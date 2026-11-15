"""S014 synthetic runner staging plus CUDA-graph consumption on one H200.

Runs the real S007/candidate load_batch, registry fill and replay-copy methods.
Model, attention metadata, scheduler and TP/EP collectives are stubbed/excluded.
The consumer graph reads staged IDs/positions. This is not a full-server test.
Host staging stays eager: capturing the enclosing fixture with bench.compare
would erase the provenance bookkeeping and misrepresent the proposed change.
"""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import statistics
import time
from types import MethodType, SimpleNamespace

import torch
import bench_moe as bench
from paired_timing import timed_pair

RUNNER = "python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py"
REGISTRY = "python/sglang/srt/model_executor/cuda_graph_buffer_registry.py"
WIDTH = 8
BATCHES = (1, 4, 9, 16, 17, 31, 32)
BUCKETS = tuple(range(1, 9)) + tuple(range(10, 33, 2))


class Batch(SimpleNamespace):
    def needs_forward_metadata_init(self):
        return not self.ready


def make_batch(bs, *, inference=True):
    # Exercise actual inference tensors as well as normal tensors with counters.
    with torch.inference_mode(inference):
        return Batch(batch_size=bs, input_ids=torch.arange(bs * WIDTH, device="cuda"),
            positions=torch.arange(bs * WIDTH, device="cuda").add_(257),
            out_cache_loc=torch.arange(bs * WIDTH, device="cuda").add_(1),
            req_pool_indices=torch.arange(bs, device="cuda"),
            seq_lens=torch.full((bs,), 257, dtype=torch.int64, device="cuda"),
            input_embeds=None, spec_info=None, ready=False,
            forward_mode=SimpleNamespace(is_idle=lambda: False, is_target_verify=lambda: True))


class Fixture:
    def __init__(self, stock_root, candidate, *, shared_buffers=None):
        from sglang.srt.model_executor.runner import decode_cuda_graph_runner as runner_module
        from sglang.srt.model_executor.runner import dflash_preload as helper
        from sglang.srt.model_executor import cuda_graph_buffer_registry as registry

        self.candidate = candidate
        self.helper = helper
        self.registry_module = registry
        path = Path(runner_module.__file__) if candidate else stock_root / RUNNER
        namespace = dict(vars(runner_module),
                         get_parallel=lambda: SimpleNamespace(attn_dp_enabled=False))
        load = bench.original_function(path, "load_batch", namespace,
                                       class_name="DecodeCudaGraphRunner")
        copy = bench.original_function(path, "_copy_replay_inputs", namespace,
                                       class_name="DecodeCudaGraphRunner")
        if candidate:
            mark = bench.original_function(path, "mark_dflash_preloaded_inputs", namespace,
                                           class_name="DecodeCudaGraphRunner")
        self.buffers = shared_buffers or SimpleNamespace(
            input_ids=torch.zeros(32 * WIDTH, dtype=torch.int64, device="cuda"),
            positions=torch.zeros(32 * WIDTH, dtype=torch.int64, device="cuda"),
            out_cache_loc=torch.zeros(32 * WIDTH, dtype=torch.int64, device="cuda"),
            req_pool_indices=torch.zeros(32, dtype=torch.int64, device="cuda"),
            seq_lens=torch.zeros(32, dtype=torch.int64, device="cuda"),
            pp_proxy_tensors=None, input_embeds=None)
        self.buffer_registry = registry.CudaGraphBufferRegistry(
            device=torch.device("cuda"), max_bs=32, max_num_tokens=32 * WIDTH)
        for name in ("input_ids", "positions", "out_cache_loc", "req_pool_indices", "seq_lens"):
            axis = "bs" if name in ("req_pool_indices", "seq_lens") else "tokens"
            shape = (lambda bs, tokens: (bs,)) if axis == "bs" else (lambda bs, tokens: (tokens,))
            padding = (registry.PaddingPolicy.FOREACH_COPY if name == "input_ids"
                       else registry.PaddingPolicy.FILL_SENTINEL if name == "seq_lens"
                       else registry.PaddingPolicy.ZERO)
            slot = registry.GraphSlot(name, shape, torch.int64, axis=axis,
                                      padding_policy=padding, pad_value=1)
            self.buffer_registry.register_slot(slot, bind=getattr(self.buffers, name))
        if not candidate:
            for name in ("fill_from", "copy_slots"):
                fn = bench.original_function(stock_root / REGISTRY, name,
                                             dict(vars(registry), ForwardBatch=object),
                                             class_name="CudaGraphBufferRegistry")
                setattr(self.buffer_registry, name, MethodType(fn, self.buffer_registry))
        self.model_runner = SimpleNamespace(is_draft_worker=False, lora_manager=None,
            hisparse_coordinator=None,
            spec_algorithm=SimpleNamespace(is_dflash=lambda: True, is_dflash_family=lambda: True))
        self.dllm_uses_input_embeds = False
        self.dllm_input_preparation = None
        self.ragged_verify_mode = False
        self.enable_pdmux = False
        self.enable_two_batch_overlap = False
        self.require_mlp_tp_gather = False
        self.pp_size = 1
        self.capture_bs = BUCKETS
        self.captured_req_width = WIDTH
        self._skips_prefilled_inputs = False
        self._prefilled_inputs = None
        self._dflash_preloaded_inputs = None
        self._draft_metadata_glue = False
        self._target_metadata_glue = False
        self._early_verify_metadata = None
        self.deepep_adapter = SimpleNamespace(replay=lambda: None)
        self._validate_capture_hidden_mode = lambda batch: None
        self._pad_to_bucket = lambda bs, buckets: next(size for size in buckets if size >= bs)
        self._capture_graph_size = lambda *, bs, num_tokens: bs
        self._resolve_attention_variant = lambda *args: None
        self._resolve_lora_variant = lambda batch: None
        self._glue_key = lambda *args: args
        self._make_graph_key = lambda *args: args
        self._take_early_verify_metadata = lambda *args, **kwargs: False
        self._set_dp_real_num_tokens = lambda count: None
        self._init_replay_attn_metadata = lambda *args, **kwargs: None
        self._note_prefilled_input_skip = lambda: None
        self.load_batch = MethodType(load, self)
        self._copy_replay_inputs = MethodType(copy, self)
        self.mark = MethodType(mark, self) if candidate else lambda batch: None
        self.output = torch.empty(32 * WIDTH, dtype=torch.int64, device="cuda")
        self.graphs = {}
        for size in sorted({self._pad_to_bucket(bs, BUCKETS) for bs in BATCHES}):
            count = size * WIDTH
            def consume(n=count):
                torch.add(self.buffers.input_ids[:n], self.buffers.positions[:n],
                          out=self.output[:n])
                return self.output[:n]
            self.graphs[size], _ = bench.graph_of(consume)

    def stage(self, batch):
        batch.ready = False
        self.load_batch(batch)
        self.mark(batch)

    def finish(self, batch, *, scoped=True, graph=True):
        batch.ready = True
        scope = (self.helper.paired_replay(self, batch)
                 if self.candidate and scoped else nullcontext())
        with scope:
            if graph:
                self.load_batch(batch)
                self.graphs[self.bs].replay()
            else:
                # Eager fallback deliberately does not consume the lease.
                torch.add(batch.input_ids, batch.positions,
                          out=self.output[:batch.batch_size * WIDTH])
        return self.output[:batch.batch_size * WIDTH]

    def run(self, batch):
        self.stage(batch)
        return self.finish(batch)


def correctness(old, new, stock_root):
    checks = []
    # Reuse allocations and mutate between iterations, including inference tensors.
    for inference in (False, True):
        for bs in (32, 9, 31, 1, 17, 4, 16, 9):
            batch = make_batch(bs, inference=inference)
            for iteration in range(3):
                batch.input_ids.add_(iteration + 1)
                batch.positions.add_(iteration + 2)
                expected = old.run(batch).clone()
                actual = new.run(batch)
                torch.cuda.synchronize()
                assert torch.equal(expected, actual)
                assert torch.equal(actual, batch.input_ids + batch.positions)
                assert not bool(new.buffers.positions[bs * WIDTH:new.bs * WIDTH].any())
                assert new._dflash_preloaded_inputs is None
                checks.append({"case": "fresh_mutation_and_bucket_transition", "batch": bs,
                               "inference": inference, "iteration": iteration})
    for mode in ("replace_ids", "replace_positions", "mutate_ids", "mutate_positions",
                 "writer", "other_preload", "unscoped", "eager_fallback"):
        batch = make_batch(9, inference=False)
        new.stage(batch)
        if mode.startswith("replace"):
            name = "input_ids" if mode == "replace_ids" else "positions"
            setattr(batch, name, getattr(batch, name).clone().add_(41))
        elif mode.startswith("mutate"):
            name = "input_ids" if mode == "mutate_ids" else "positions"
            getattr(batch, name).add_(43)
        elif mode == "writer":
            # Real registry API, same storage, invalidates even inference buffers.
            new.buffer_registry.copy_slots({"positions": torch.zeros_like(batch.positions)})
        elif mode == "other_preload":
            other = Fixture(stock_root, True, shared_buffers=new.buffers)
            other.stage(make_batch(9))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            actual = new.finish(batch, scoped=mode != "unscoped", graph=mode != "eager_fallback")
        torch.cuda.synchronize()
        assert torch.equal(actual, batch.input_ids + batch.positions), mode
        assert new._dflash_preloaded_inputs is None, mode
        copies = sum(event.count for event in prof.key_averages() if event.key == "aten::copy_")
        assert copies == (0 if mode == "eager_fallback" else 2), (mode, copies)
        checks.append({"case": mode, "batch": 9, "replay_copy_calls": copies})
    return checks


def elapsed_gpu_ms(call, count):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(count):
        call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def elapsed_host_ms(call, count):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    for _ in range(count):
        call()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - start) / 1e6


def measure(old, new, batch, elapsed, seed):
    calls = {"stock": lambda: old.run(batch), "candidate": lambda: new.run(batch)}
    for _ in range(5):
        calls["stock"]()
        calls["candidate"]()
    trial = min(elapsed(call, 10) / 10 for call in calls.values())
    repeats = max(1, math.ceil(20 / max(trial, 0.001)))
    pairs, blocks = [], []
    for index in range(30):
        batch.input_ids.add_(1 + (index % 3))
        batch.positions.add_(1)
        names = ("stock", "candidate") if (index + seed) % 2 == 0 else ("candidate", "stock")
        times, timing = timed_pair([(name, calls[name]) for name in names],
                                   repeats, 20.0, elapsed)
        pairs.append(times)
        blocks.append(timing)
    gains = [100 * (pair["stock"] / pair["candidate"] - 1) for pair in pairs]
    return {"stock_us": statistics.median(pair["stock"] for pair in pairs),
            "candidate_us": statistics.median(pair["candidate"] for pair in pairs),
            "speedup_percent": statistics.median(gains),
            "paired_bootstrap_95_percent": bench.bootstrap(gains),
            "pairs": pairs, "blocks": 30, "timing_blocks": blocks,
            "initial_repeats_per_block": repeats, "block_ms_target": 20,
            "correctness_gate": "exact staged consumer output and padded positions",
            "local_correctness_pass": True}


def trace_counts(old, new, path):
    batch = make_batch(9)
    originals = {}
    for name, fixture in (("stock", old), ("candidate", new)):
        originals[name] = fixture._copy_replay_inputs
        def traced(batch, operation=originals[name], label=name):
            with torch.profiler.record_function("verify_preload/" + label + "/replay_copy"):
                return operation(batch)
        fixture._copy_replay_inputs = traced
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            for name, fixture in (("stock", old), ("candidate", new)):
                with torch.profiler.record_function("verify_preload/" + name + "/enclosing"):
                    fixture.run(batch)
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(path))
    finally:
        for name, fixture in (("stock", old), ("candidate", new)):
            fixture._copy_replay_inputs = originals[name]
    events = json.loads(path.read_text())["traceEvents"]
    result = {}
    for name in ("stock", "candidate"):
        label = "verify_preload/" + name + "/replay_copy"
        span = next(event for event in events if event.get("name") == label and "dur" in event)
        inside = [event for event in events if event.get("cat") == "cpu_op"
                  and event.get("tid") == span.get("tid")
                  and span["ts"] <= event.get("ts", -1) < span["ts"] + span["dur"]]
        result[name] = {"aten_copy_calls": sum(event.get("name") == "aten::copy_" for event in inside),
                        "cpu_op_names": [event["name"] for event in inside]}
    assert result["stock"]["aten_copy_calls"] == 2, result
    assert result["candidate"]["aten_copy_calls"] == 0, result
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--family", default="verify_preload")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    report = {"status": "RUNNING", "family": args.family, "seed": args.seed,
              "device": torch.cuda.get_device_name(), "cases": [], "host_latency_cases": [],
              "official_score": None, "scope": __doc__, "stock_root": str(args.stock_root),
              "comparison_parent": "S007-map-norm-prefix", "tp_ep_validation": "not performed"}
    try:
        old, new = Fixture(args.stock_root, False), Fixture(args.stock_root, True)
        report["correctness_cases"] = correctness(old, new, args.stock_root)
        report["trace_copy_counts"] = trace_counts(old, new, args.output.with_suffix(".trace.json"))
        for bs in BATCHES:
            batch = make_batch(bs)
            case = measure(old, new, batch, elapsed_gpu_ms, args.seed)
            case.update(name="runner_stage_and_graph", tokens=bs * WIDTH, batch_size=bs,
                        timing_scope="CUDA events enclosing eager host staging and consumer graph replay")
            report["cases"].append(case)
            host = measure(old, new, batch, elapsed_host_ms, args.seed)
            host.update(name="runner_stage_and_graph_host_wall", tokens=bs * WIDTH, batch_size=bs,
                        timing_scope="synchronized host wall latency of the same enclosing fixture")
            report["host_latency_cases"].append(host)
            # Feed both metrics to the shared report gate so a host regression
            # cannot disappear behind a positive GPU-event-only result.
            report["cases"].append(host)
            bench.emit({"batch_size": bs, "gpu_speedup_percent": case["speedup_percent"],
                        "host_speedup_percent": host["speedup_percent"]})
        report["status"] = "PASS"
    except Exception as error:
        report["status"] = "FAIL"
        report["error"] = repr(error)
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
