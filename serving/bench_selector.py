"""S008: actual selector walk/output publication and complete real TP1 sampler.

The TP1 sampler uses the released dimensions with synthetic BF16 parameters. It
includes the real LM head, top-k, selector projection/lattice, RNG and output
publication. It excludes the draft transformer and TP8 collectives; neither
scope is an official serving score.
"""
import argparse
import json
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch
import bench_moe as bench


KERNEL = "python/sglang/kernels/ops/speculative/dflash.py"
MODEL = "python/sglang/srt/models/dflash.py"
WORKER = "python/sglang/srt/speculative/dflash_worker_v2.py"
VOCAB, WIDTH, RANK, TOP_K, BLOCK = 202048, 8192, 256, 16, 8
BATCHES = (1, 4, 7, 8, 16, 31, 32, 47)


def fixtures(batch, slots, top_k, device="cuda", strided=False):
    scale = 2 if strided else 1
    ids = torch.randint(0, VOCAB, (batch, slots, top_k * scale),
                        device=device, dtype=torch.int64)[..., ::scale]
    scores = torch.randn((batch, slots, top_k, top_k * scale), device=device)[..., ::scale]
    uniforms = torch.rand((batch, slots * scale), device=device)[:, ::scale]
    temps = torch.rand(batch * scale, device=device)[::scale].add_(0.1)
    greedy = (torch.arange(batch * scale, device=device)[::scale] % 2 == 0)
    return dict(candidate_ids=ids, scores=scores, uniforms=uniforms,
                temperatures=temps, greedy_mask=greedy)


def buffers(batch, slots, top_k, device="cuda", extra=3):
    # Sentinel tails catch writes through the capacity rather than the live view.
    capacity = batch + extra
    return (torch.full((capacity, slots), -777, dtype=torch.int64, device=device),
            torch.full((capacity, slots, top_k), -777, dtype=torch.float32, device=device),
            torch.full((capacity, slots, top_k), -777, dtype=torch.int64, device=device))


def views(buf, batch):
    return tuple(x[:batch] for x in buf)


def arguments(buf, batch):
    tokens, q_rows, ids = views(buf, batch)
    return dict(tokens_out=tokens, q_out=q_rows, candidate_ids_out=ids)


def publish_stock(stock, data, buf):
    tokens, q_rows = stock(**data)
    batch = data["candidate_ids"].shape[0]
    out_tokens, out_q, out_ids = views(buf, batch)
    out_tokens.copy_(tokens)
    out_ids.copy_(data["candidate_ids"])
    out_q.copy_(q_rows)
    return out_tokens, out_q, out_ids


def publish_candidate(candidate, data, buf):
    batch = data["candidate_ids"].shape[0]
    candidate(**data, **arguments(buf, batch))
    return views(buf, batch)


def check_tails(buf, batch):
    assert all(bool((x[batch:] == -777).all()) for x in buf), "Output tail overwritten"


def output_correctness(stock, candidate):
    checks = 0
    for batch, slots, top_k in ((0, 7, 16), (1, 1, 1), (3, 3, 4),
                               (7, 7, 16), (31, 9, 32), (47, 7, 16)):
        for strided in (False, True):
            data = fixtures(batch, slots, top_k, strided=strided)
            for mode in ("greedy", "sampled", "mixed", "ties", "nan"):
                data["scores"].normal_()
                data["greedy_mask"].copy_(torch.arange(batch, device="cuda") % 2 == 0)
                if mode in ("greedy", "ties", "nan"):
                    data["greedy_mask"].fill_(True)
                elif mode == "sampled":
                    data["greedy_mask"].fill_(False)
                if mode == "ties":
                    data["scores"].zero_()
                elif mode == "nan":
                    data["scores"][..., 0] = float("nan")
                    data["scores"][..., -1] = float("nan")
                old = stock(**data)
                default = candidate(**data)
                assert bench.same_output(old, default), (batch, slots, top_k, mode, "default")
                buf = buffers(batch, slots, top_k)
                new = candidate(**data, **arguments(buf, batch))
                assert bench.same_output(old, new), (batch, slots, top_k, mode, "outputs")
                # Empty views have data_ptr()==0 even when their backing storage
                # is nonempty. Compare the requested live view, not its parent.
                live = views(buf, batch)
                assert new[0].data_ptr() == live[0].data_ptr()
                assert new[1].data_ptr() == live[1].data_ptr()
                assert torch.equal(buf[2][:batch], data["candidate_ids"])
                check_tails(buf, batch)
                checks += 1
    # IDs are copied as integers, including values not exactly representable by FP32.
    data = fixtures(7, 7, 16)
    data["candidate_ids"].add_(2**40)
    buf = buffers(7, 7, 16)
    assert bench.same_output(stock(**data), candidate(**data, **arguments(buf, 7)))
    assert torch.equal(buf[2][:7], data["candidate_ids"])
    return checks + 1


def invalid_output_checks(candidate):
    data = fixtures(3, 7, 16)
    valid = arguments(buffers(3, 7, 16), 3)
    tests = [dict(tokens_out=torch.empty((3, 6), device="cuda", dtype=torch.int64)),
             dict(q_out=torch.empty((3, 7, 16), device="cuda", dtype=torch.bfloat16)),
             dict(candidate_ids_out=torch.empty((3, 7, 32), device="cuda", dtype=torch.int64)[..., ::2]),
             dict(tokens_out=torch.empty((3, 7), dtype=torch.int64)),
             dict(candidate_ids_out=data["candidate_ids"])]
    for bad in tests:
        try:
            candidate(**data, **(valid | bad))
        except ValueError:
            continue
        raise AssertionError("Invalid output buffer accepted")
    return len(tests)


def cpu_checks(stock_method, candidate_method):
    checks = 0
    selector = SimpleNamespace(top_k=4)
    for mode in ("greedy", "mixed", "nan"):
        data = fixtures(3, 3, 4, device="cpu", strided=True)
        if mode != "mixed":
            data["greedy_mask"].fill_(True)
        if mode == "nan":
            data["scores"][..., 0] = float("nan")
        old = stock_method(selector, **data)
        assert bench.same_output(old, candidate_method(selector, **data))
        buf = buffers(3, 3, 4, device="cpu")
        new = candidate_method(selector, **data, **arguments(buf, 3))
        assert bench.same_output(old, new)
        assert torch.equal(buf[2][:3], data["candidate_ids"])
        check_tails(buf, 3)
        checks += 1
    return checks


def make_model(model):
    # Normal parameters match model loading, avoiding inference-tensor version
    # counters in torch.compile's guards. No draft transformer is constructed.
    with torch.inference_mode(False):
        draft = model.DFlash2DraftModel.__new__(model.DFlash2DraftModel)
        torch.nn.Module.__init__(draft)
        draft.candidate_selector = model.CandidateSelector(
            hidden_size=WIDTH, vocab_size=VOCAB, state_rank=RANK, top_k=TOP_K,
        ).to(device="cuda", dtype=torch.bfloat16)
        draft.lm_head = torch.nn.Module()
        draft.lm_head.weight = torch.nn.Parameter(
            torch.empty((VOCAB, WIDTH), device="cuda", dtype=torch.bfloat16), requires_grad=False)
    draft.lm_head.weight.normal_(std=0.01)
    draft.lm_head.org_vocab_size = VOCAB
    for p in draft.candidate_selector.parameters():
        p.requires_grad_(False)
        p.normal_(std=0.01)
    draft.draft_config = SimpleNamespace(output_multiplier=0.1767766952966369,
                                         final_logit_softcapping=20)
    return draft


def rng_graph_checks(stock_call, candidate_call, old_sampler, new_sampler,
                     hidden, input_ids, old_method, new_method, selector):
    def run_old():
        selector.sample_path = MethodType(old_method, selector)
        stock_call(old_sampler, hidden, input_ids)
        return old_sampler.out, old_sampler.q_out, old_sampler.candidate_out
    def run_new():
        selector.sample_path = MethodType(new_method, selector)
        candidate_call(new_sampler, hidden, input_ids)
        return new_sampler.out, new_sampler.q_out, new_sampler.candidate_out
    old_graph, old_out = bench.graph_of(run_old)
    new_graph, new_out = bench.graph_of(run_new)
    previous_uniforms = None
    checks = 0
    bs = hidden.shape[0] // BLOCK
    for mode in ("greedy", "mixed", "sampled", "greedy", "mixed"):
        hidden.normal_()
        mask = torch.arange(bs, device="cuda") % 2 == 0
        if mode != "mixed":
            mask.fill_(mode == "greedy")
        old_sampler.greedy_mask[:bs].copy_(mask)
        new_sampler.greedy_mask[:bs].copy_(mask)
        state = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(state)
        old_graph.replay()
        torch.cuda.synchronize()
        expected = tuple(x.clone() for x in old_out)
        old_uniforms = old_sampler.uniforms[:bs].clone()
        next_state = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(state)
        new_graph.replay()
        torch.cuda.synchronize()
        assert bench.same_output(expected, new_out), "Graph output differs with identical RNG state"
        assert torch.equal(old_uniforms, new_sampler.uniforms[:bs])
        assert torch.equal(next_state, torch.cuda.get_rng_state()), "RNG advancement changed"
        if previous_uniforms is not None:
            assert not torch.equal(previous_uniforms, old_uniforms), "Graph replay reused RNG draws"
        previous_uniforms = old_uniforms
        checks += 1
    return checks


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--family", default="selector")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    from sglang.kernels.ops.speculative import dflash as kernels
    from sglang.srt.models import dflash as model
    from sglang.srt.speculative import dflash_worker_v2 as worker
    from sglang.srt.runtime_context import get_parallel
    report = {"status": "RUNNING", "family": "selector", "seed": args.seed, "cases": [],
              "walk_cases": [], "official_score": None, "device": torch.cuda.get_device_name(),
              "scope": "real TP1 LM head + lattice + selector sampler, synthetic BF16 weights; no draft transformer or TP8",
              "micro_scope": "actual pinned selector walk plus all three output copies",
              "dimensions": {"vocab": VOCAB, "hidden": WIDTH, "rank": RANK,
                             "top_k": TOP_K, "block": BLOCK}}
    def save():
        args.output.write_text(json.dumps(report, indent=2))
    save()
    try:
        assert "H200" in report["device"]
        stock_kernel = bench.original_function(args.stock_root / KERNEL, "_selector_walk_kernel", kernels.__dict__)
        stock_walk = bench.original_function(args.stock_root / KERNEL, "selector_walk_triton",
                                             kernels.__dict__ | {"_selector_walk_kernel": stock_kernel})
        stock_method = bench.original_function(args.stock_root / MODEL, "sample_path",
                                               model.__dict__ | {"selector_walk_triton": stock_walk}, "CandidateSelector")
        candidate_method = model.CandidateSelector.sample_path
        stock_call = bench.original_function(args.stock_root / WORKER, "__call__", worker.__dict__, "_SelectorDraftSampler")
        candidate_call = worker._SelectorDraftSampler.__call__
        report["exact_walk_checks"] = output_correctness(stock_walk, kernels.selector_walk_triton)
        report["invalid_output_checks"] = invalid_output_checks(kernels.selector_walk_triton)
        report["cpu_checks"] = cpu_checks(stock_method, candidate_method)
        save()
        for bs in BATCHES:
            data = fixtures(bs, BLOCK - 1, TOP_K)
            old_buf, new_buf = buffers(bs, BLOCK - 1, TOP_K), buffers(bs, BLOCK - 1, TOP_K)
            old = lambda: publish_stock(stock_walk, data, old_buf)
            new = lambda: publish_candidate(kernels.selector_walk_triton, data, new_buf)
            def mutate_walk():
                data["scores"].normal_()
                data["uniforms"].uniform_()
                data["candidate_ids"].random_(0, VOCAB)
            case = bench.compare(old, new, 30, 20, mutate_walk)
            case.update(tokens=bs * (BLOCK - 1), batch=bs,
                        measurement="CUDA graph selector walk plus three output copies")
            report["walk_cases"].append(case)
            bench.emit({k: v for k, v in case.items() if k not in ("pairs", "timing_blocks")})
            save()
        with get_parallel().override(tp_size=1, tp_rank=0):
            draft = make_model(model)
            selector = draft.candidate_selector
            # Exact graph/RNG checks use full live buffers, avoiding undefined tails.
            samplers = [worker._SelectorDraftSampler(draft_model=draft, block_size=BLOCK,
                        max_bs=7, device="cuda", sampling_enabled=True) for _ in range(2)]
            hidden = torch.randn((7 * BLOCK, WIDTH), device="cuda", dtype=torch.bfloat16)
            input_ids = torch.randint(0, VOCAB, (7 * BLOCK,), device="cuda", dtype=torch.int64)
            report["rng_graph_checks"] = rng_graph_checks(stock_call, candidate_call, *samplers,
                hidden, input_ids, stock_method, candidate_method, selector)
            save()
            for bs in BATCHES:
                old_sampler, new_sampler = [worker._SelectorDraftSampler(draft_model=draft,
                    block_size=BLOCK, max_bs=bs, device="cuda", sampling_enabled=True) for _ in range(2)]
                hidden = torch.randn((bs * BLOCK, WIDTH), device="cuda", dtype=torch.bfloat16)
                input_ids = torch.randint(0, VOCAB, (bs * BLOCK,), device="cuda", dtype=torch.int64)
                # Greedy timing still executes the unchanged in-graph RNG draw.
                def full_old():
                    selector.sample_path = MethodType(stock_method, selector)
                    stock_call(old_sampler, hidden, input_ids)
                    return old_sampler.out, old_sampler.q_out, old_sampler.candidate_out
                def full_new():
                    selector.sample_path = MethodType(candidate_method, selector)
                    candidate_call(new_sampler, hidden, input_ids)
                    return new_sampler.out, new_sampler.q_out, new_sampler.candidate_out
                def mutate_full():
                    hidden.normal_()
                    input_ids.random_(0, VOCAB)
                case = bench.compare(full_old, full_new, 30, 20, mutate_full)
                case.update(tokens=bs * (BLOCK - 1), batch=bs,
                            measurement="CUDA graph complete real TP1 candidate LM head, lattice and sampler")
                report["cases"].append(case)
                bench.emit({k: v for k, v in case.items() if k not in ("pairs", "timing_blocks")})
                save()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                for name, fn in (("S008_STOCK_WALK", old), ("S008_CANDIDATE_WALK", new),
                                 ("S008_STOCK_FULL", full_old), ("S008_CANDIDATE_FULL", full_new)):
                    with torch.profiler.record_function(name):
                        fn()
                        torch.cuda.synchronize()
            prof.export_chrome_trace(str(args.output.with_suffix(".trace.json")))
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=type(exc).__name__ + ": " + str(exc)[-2500:])
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
