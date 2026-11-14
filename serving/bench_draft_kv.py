"""Single-H200 exact-cache screen for the complete DFlash KV append stages.

Uses the pinned helper, worker append, pool setters and context FC/RMSNorm.
Synthetic weights and inputs cannot establish a serving leaderboard score.
"""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace

import torch
import bench_moe as bench


KERNEL = "python/sglang/kernels/ops/speculative/fused_kv_materialize.py"
WORKER = "python/sglang/srt/speculative/dflash_worker_v2.py"
LAYERS, HEADS, HEAD_DIM, HIDDEN, FEATURES = 5, 1, 128, 8192, 5
SLOTS, PAGE = 16384, 128


def load_stock(path):
    spec = importlib.util.spec_from_file_location("s010_stock_materialize", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def cache_tensors(worker):
    pool = worker.draft_model_runner.token_to_kv_pool
    return tuple(pool.k_buffer + pool.v_buffer)


def reset_cache(worker):
    for buf in cache_tensors(worker):
        buf.fill_(-7.25)


def exact_cache(old, new):
    return all(torch.equal(a, b) for a, b in zip(old, new))


def make_worker(helper_class, layers, rotary, fc, norm, project, append, direct=None):
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    device = torch.device("cuda", torch.cuda.current_device())
    pool = MHATokenToKVPool(
        size=SLOTS, page_size=PAGE, dtype=torch.bfloat16,
        head_num=HEADS, head_dim=HEAD_DIM, layer_num=LAYERS,
        device=str(device), enable_memory_saver=False,
        enable_alt_stream=True, kv_cache_layout="nhd",
    )
    model = SimpleNamespace(layers=layers, fc=fc, hidden_norm=norm,
                            quantizable=False, num_context_features=FEATURES,
                            config=SimpleNamespace(hidden_size=HIDDEN))
    model.project_target_hidden = MethodType(project, model)
    worker = SimpleNamespace(
        draft_model=model, draft_model_runner=SimpleNamespace(token_to_kv_pool=pool),
        _fused_kv_helper=helper_class(layers, rotary, HEADS, HEAD_DIM, device,
                                     max_position_hint=8192),
    )
    worker.append = MethodType(append, worker)
    if direct is not None:
        worker._direct_draft_kv_store = MethodType(direct, worker)
    reset_cache(worker)
    return worker


def make_inputs(tokens, prefix=False, strided=False, target=False):
    width = HIDDEN * FEATURES if target else HIDDEN
    backing = torch.randn((tokens, width * (2 if strided else 1)),
                          dtype=torch.bfloat16, device="cuda")
    hidden = backing[:, ::2] if strided else backing
    positions = torch.randint(0, 8192, (tokens,), dtype=torch.int64, device="cuda")
    # Unique physical destinations deliberately cross page boundaries and include
    # padding slot zero. There is no virtual-to-physical translation in this test.
    loc = torch.randperm(tokens, device="cuda", dtype=torch.int64)
    if strided:
        loc_backing = torch.empty((tokens * 2,), dtype=torch.int64, device="cuda")
        loc_backing[::2].copy_(loc)
        loc = loc_backing[::2]
    loc_2d, commits = None, None
    if prefix:
        assert tokens % 8 == 0
        batch = tokens // 8
        if strided:
            backing = torch.empty((batch * 2, 16), dtype=torch.int64, device="cuda")
            loc_2d = backing[::2, ::2]
            loc_2d.copy_(loc.reshape(batch, 8))
            commits = torch.empty((batch * 2,), dtype=torch.int32, device="cuda")[::2]
        else:
            loc_2d = loc.reshape(batch, 8)
            commits = torch.empty((batch,), dtype=torch.int32, device="cuda")
        commits.copy_(torch.arange(batch, device="cuda", dtype=torch.int32) % 9)
    return hidden, positions, loc, loc_2d, commits


def invoke(worker, inputs, enclosing=False):
    hidden, positions, loc, loc_2d, commits = inputs
    if enclosing:
        hidden = worker.draft_model.project_target_hidden(hidden)
    worker.append(hidden, positions, loc, loc_2d, commits)
    return cache_tensors(worker)


def check_untouched(worker, inputs, ordinary_skip_zero=True):
    _, _, loc, loc_2d, commits = inputs
    selected = loc
    if loc_2d is not None:
        valid = torch.arange(8, device="cuda")[None, :] < commits[:, None]
        selected = loc_2d[valid]
    elif ordinary_skip_zero:
        selected = selected[selected != 0]
    touched = torch.zeros(SLOTS + PAGE, device="cuda", dtype=torch.bool)
    touched[selected] = True
    for buf in cache_tensors(worker):
        assert bool((buf[~touched] == -7.25).all()), "Uncommitted cache row changed"


def mutate(inputs):
    hidden, positions, loc, loc_2d, commits = inputs
    hidden.normal_()
    positions.random_(0, 8192)
    # Ordinary timing represents real tokens, not an all-padding slot-zero case.
    loc.copy_(torch.randperm(loc.numel(), device="cuda", dtype=loc.dtype)
              + (1 if loc_2d is None else 0))
    if loc_2d is not None:
        loc_2d.copy_(loc.reshape(loc_2d.shape))
        commits.random_(0, 9)


def trace_launches(path):
    """Count GPU kernels enclosed by synchronized profiler stage annotations."""
    events = json.loads(path.read_text())["traceEvents"]
    ranges = [event for event in events
              if event.get("ph") == "X" and event.get("name", "").startswith("S010_")]
    kernels = [event for event in events if event.get("cat") == "kernel"]
    result = {}
    for span in ranges:
        start, end = span["ts"], span["ts"] + span["dur"]
        names = Counter(event["name"] for event in kernels
                        if start <= event.get("ts", -1) < end)
        result[span["name"]] = {"kernel_launches": sum(names.values()),
                                "kernels": dict(names)}
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--family", default="draft_kv", choices=["draft_kv", "draft_kv_prefix"])
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    report = {"status": "RUNNING", "family": args.family, "seed": args.seed,
              "cases": [], "official_score": None, "device": torch.cuda.get_device_name(),
              "scope": "single-rank DFlash materialize and FC/norm plus materialize; no attention or collectives",
              "dimensions": {"layers": LAYERS, "local_kv_heads": HEADS,
                             "head_dim": HEAD_DIM, "hidden": HIDDEN,
                             "target_features": FEATURES,
                             "rms_norm_eps": 1e-5, "rope_theta": 500000}}

    def save():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    save()
    try:
        assert "H200" in report["device"], report["device"]
        from sglang.kernels.ops.speculative import fused_kv_materialize as candidate
        from sglang.srt.speculative import dflash_worker_v2 as worker_module
        from sglang.srt.models.dflash import DFlashDraftModel
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
        from sglang.srt.mem_cache import memory_pool

        stock = load_stock(args.stock_root / KERNEL)
        stock_append = bench.original_function(args.stock_root / WORKER,
            "_append_target_hidden_fused", worker_module.__dict__, "DFlashWorkerV2")
        cls = worker_module.DFlashWorkerV2
        rotary = RotaryEmbedding(HEAD_DIM, HEAD_DIM, 8192, 500000, True,
                                  torch.bfloat16).cuda()
        layers = []
        for index in range(LAYERS):
            # TP8 draft Q size: eight local 128-wide heads; one KV head.
            q_size, kv_size = 8 * HEAD_DIM, HEADS * HEAD_DIM
            weight = torch.randn((q_size + 2 * kv_size, HIDDEN),
                                 device="cuda", dtype=torch.bfloat16) * 0.01
            k_norm = RMSNorm(HEAD_DIM, eps=1e-5).cuda().bfloat16()
            k_norm.weight.uniform_(0.75, 1.25)
            attention = SimpleNamespace(layer_id=index, k_scale=None, v_scale=None)
            layer = SimpleNamespace(self_attn=SimpleNamespace(
                num_kv_heads=HEADS, head_dim=HEAD_DIM, q_size=q_size,
                kv_size=kv_size, qkv_proj=SimpleNamespace(weight=weight),
                k_norm=k_norm, rotary_emb=rotary, attn=attention))
            layers.append(layer)
        fc = torch.nn.Linear(HIDDEN * FEATURES, HIDDEN, bias=False,
                             device="cuda", dtype=torch.bfloat16)
        norm = RMSNorm(HIDDEN, eps=1e-5).cuda().bfloat16()
        norm.weight.uniform_(0.75, 1.25)
        old = make_worker(stock.FusedKVMaterializeHelper, layers, rotary, fc, norm,
                          DFlashDraftModel.project_target_hidden, stock_append)
        new = make_worker(candidate.FusedKVMaterializeHelper, layers, rotary, fc, norm,
                          DFlashDraftModel.project_target_hidden,
                          cls._append_target_hidden_fused, cls._direct_draft_kv_store)
        assert memory_pool.can_use_store_cache(HEADS * HEAD_DIM * 2, HEADS * HEAD_DIM * 2), \
            "Ordinary direct-store benchmark requires the stock JIT writer"
        report["ordinary_jit_writer_available"] = True
        report["ordinary_bounds_assertion"] = "source-wiring checked; invalid-address GPU trap not exercised"
        ordinary_probe = make_inputs(129, False, True)
        ordinary_direct = new._direct_draft_kv_store(
            ordinary_probe[0], ordinary_probe[2], None, None) is not None
        assert ordinary_direct == (args.family == "draft_kv")
        report["ordinary_direct_store_admitted"] = ordinary_direct

        checks = []
        for prefix in (False, True):
            for strided in (False, True):
                sizes = (0, 8, 72, 128, 256) if prefix else (0, 1, 7, 8, 127, 128, 129, 257)
                for tokens in sizes:
                    inputs = make_inputs(tokens, prefix, strided)
                    reset_cache(old)
                    reset_cache(new)
                    invoke(old, inputs)
                    invoke(new, inputs)
                    assert exact_cache(cache_tensors(old), cache_tensors(new)), (prefix, strided, tokens)
                    check_untouched(new, inputs)
                    checks.append({"tokens": tokens, "prefix": prefix, "strided": strided,
                                   "exact_cache": True, "untouched_rows": True})
        report["correctness_cases"] = checks
        report["prefix_commit_lengths_tested"] = list(range(9))
        high_checks = []
        for prefix in (False, True):
            for strided in (False, True):
                inputs = make_inputs(256, prefix, strided)
                # Keep zero, both sides of page boundaries, and the last valid
                # address, then sample unique fragmented addresses across the pool.
                fixed = torch.tensor([0, 127, 128, 129, 255, 256, SLOTS + PAGE - 1],
                                     dtype=torch.int64, device="cuda")
                available = torch.ones(SLOTS + PAGE, dtype=torch.bool, device="cuda")
                available[fixed] = False
                rest = torch.arange(SLOTS + PAGE, device="cuda")[available]
                random_rest = rest[torch.randperm(rest.numel(), device="cuda")[:256 - fixed.numel()]]
                destinations = torch.cat((fixed, random_rest))
                destinations = destinations[torch.randperm(256, device="cuda")]
                inputs[2].copy_(destinations)
                if prefix:
                    inputs[3].copy_(destinations.reshape(inputs[3].shape))
                    inputs[4].fill_(8)
                reset_cache(old)
                reset_cache(new)
                invoke(old, inputs)
                invoke(new, inputs)
                assert exact_cache(cache_tensors(old), cache_tensors(new))
                check_untouched(new, inputs)
                if prefix:
                    assert any(bool((buf[0] != -7.25).any()) for buf in cache_tensors(new))
                else:
                    assert all(bool((buf[0] == -7.25).all()) for buf in cache_tensors(new))
                high_checks.append({"prefix": prefix, "strided": strided,
                                    "last_valid_slot": SLOTS + PAGE - 1,
                                    "unique_destinations": 256, "exact_cache": True})
        report["fragmented_high_address_cases"] = high_checks

        # If JIT cannot load, stock takes the naive setter and writes slot zero.
        # Force that environment for both sides; direct admission must reject it.
        fallback_inputs = make_inputs(129, False, True)
        original_can_use = memory_pool.can_use_store_cache
        try:
            memory_pool.can_use_store_cache = lambda *args, **kwargs: False
            assert new._direct_draft_kv_store(fallback_inputs[0], fallback_inputs[2], None, None) is None
            reset_cache(old)
            reset_cache(new)
            invoke(old, fallback_inputs)
            invoke(new, fallback_inputs)
            assert exact_cache(cache_tensors(old), cache_tensors(new))
            check_untouched(new, fallback_inputs, ordinary_skip_zero=False)
            assert any(bool((buf[0] != -7.25).any()) for buf in cache_tensors(new))
        finally:
            memory_pool.can_use_store_cache = original_can_use
        report["forced_jit_unavailable_fallback_cases"] = 1
        invalid_suffix = make_inputs(72, True, True)
        valid = torch.arange(8, device="cuda")[None, :] < invalid_suffix[4][:, None]
        invalid_suffix[3][~valid] = -123
        reset_cache(old)
        reset_cache(new)
        invoke(old, invalid_suffix)
        invoke(new, invalid_suffix)
        assert exact_cache(cache_tensors(old), cache_tensors(new))
        check_untouched(new, invalid_suffix)
        report["masked_invalid_destination_cases"] = 1
        # Explicitly verify the admitted layout executes the direct store. A
        # silent fallback would otherwise make an exact but meaningless benchmark.
        probe = make_inputs(72, True, True)
        assert new._direct_draft_kv_store(probe[0], probe[2], probe[3], probe[4]) is not None
        report["direct_store_admitted"] = True
        # A valid BF16 nonunit scale is ignored by the stock setters but must
        # conservatively reject our direct-store admission and use callbacks.
        layers[2].self_attn.attn.k_scale = 0.5
        assert new._direct_draft_kv_store(probe[0], probe[2], probe[3], probe[4]) is None
        reset_cache(old)
        reset_cache(new)
        invoke(old, probe)
        invoke(new, probe)
        assert exact_cache(cache_tensors(old), cache_tensors(new))
        check_untouched(new, probe)
        layers[2].self_attn.attn.k_scale = None
        report["callback_fallback_exact_cases"] = 1

        # Replay mutation changes hidden, position, physical destinations, and
        # commit lengths in place. Both graph outputs are the complete caches.
        graph_inputs = make_inputs(264, True, True)
        reset_cache(old)
        reset_cache(new)
        old_graph, _ = bench.graph_of(lambda: invoke(old, graph_inputs))
        new_graph, _ = bench.graph_of(lambda: invoke(new, graph_inputs))
        for _ in range(9):
            mutate(graph_inputs)
            reset_cache(old)
            reset_cache(new)
            old_graph.replay()
            new_graph.replay()
            torch.cuda.synchronize()
            assert exact_cache(cache_tensors(old), cache_tensors(new))
            check_untouched(new, graph_inputs)
        report["graph_mutation_cases"] = 9
        del old_graph, new_graph

        for enclosing in (False, True):
            for tokens, prefix in ((1, False), (8, True), (32, True),
                                   (128, True), (512, True), (1024, False),
                                   (4096, False)):
                inputs = make_inputs(tokens, prefix, target=enclosing)
                # Keep timed prefix cases nonempty; each mutation samples 0..8.
                if prefix:
                    inputs[4].fill_(8)
                else:
                    inputs[2].add_(1)
                reset_cache(old)
                reset_cache(new)
                before = inputs[0].clone()
                invoke(old, inputs, enclosing)
                invoke(new, inputs, enclosing)
                assert torch.equal(inputs[0], before), "Input mutated"
                assert exact_cache(cache_tensors(old), cache_tensors(new))
                case = bench.compare(lambda: invoke(old, inputs, enclosing),
                                     lambda: invoke(new, inputs, enclosing),
                                     30, 20, lambda: mutate(inputs))
                stage = "append" if enclosing else "materialize"
                case.update(name=stage + ("-prefix" if prefix else "-ordinary"),
                    tokens=tokens, prefix=prefix,
                    measurement="FC/RMSNorm plus complete KV materialize/cache write" if enclosing
                                else "complete KV projection/norm/RoPE/cache write",
                    stage=stage)
                report["cases"].append(case)
                bench.emit({key: value for key, value in case.items()
                            if key not in ("pairs", "timing_blocks")})
                save()

        # Profile separately from paired timing, after both variants are warm.
        # Synchronizing inside each annotation makes its GPU launch accounting
        # unambiguous without changing the benchmarked graph measurements.
        profile_inputs = {False: make_inputs(128, True),
                          True: make_inputs(128, True, target=True)}
        for enclosing, inputs in profile_inputs.items():
            inputs[4].fill_(8)
            invoke(old, inputs, enclosing)
            invoke(new, inputs, enclosing)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            for enclosing, inputs in profile_inputs.items():
                stage = "APPEND" if enclosing else "MATERIALIZE"
                for variant, worker in (("STOCK", old), ("CANDIDATE", new)):
                    with torch.profiler.record_function("S010_" + variant + "_" + stage):
                        invoke(worker, inputs, enclosing)
                        torch.cuda.synchronize()
        trace_path = args.output.with_suffix(".trace.json")
        prof.export_chrome_trace(str(trace_path))
        report["trace_launch_counts"] = trace_launches(trace_path)
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=type(exc).__name__ + ": " + str(exc)[-2000:])
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
