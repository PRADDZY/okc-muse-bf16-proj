"""Matched placement-only test of S041's gated MoE path on eight sequential H200 rank fixtures."""
import argparse
import gc
import json
from pathlib import Path
import statistics

import numpy as np
import torch

from bench_ep8_critical_path import aggregate_metrics, build_rank_fixtures, rank_context
from bench_grouped_schedule_profile import cold_replay_us, FLUSH_BYTES
from bench_moe import bootstrap, emit
from bench_workspace import graph_on_warmed_stream
from expert_placement import balanced_layout, control_routes


BASE = np.arange(256, dtype=np.int32).reshape(8, 32)
TRIALS = 16


def load_text_experts(fixtures, model):
    from safetensors import safe_open
    from sglang.kernels.ops.quantization.nvfp4_sm90_repack import pack_marlin_nvfp4_sm90_experts

    prefix = "model.language_model.layers.1.mlp."
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    def read(name, rank=None):
        key = prefix + name
        with safe_open(model / index[key], framework="pt", device="cpu") as data:
            t = (data.get_tensor(key) if rank is None else data.get_slice(key)[rank * 32:(rank + 1) * 32])
            return t.cuda()
    names = ("gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2",
             "down_proj", "down_proj_weight_scale", "down_proj_weight_scale_2")
    pre = (read("pre_expert_norm.weight").bfloat16() + 1)
    post = (read("experts.post_expert_norm.weight").bfloat16() + 1)
    for rank, f in enumerate(fixtures):
        p = f["layer"]._s029_experts
        pack_marlin_nvfp4_sm90_experts(*(read("experts." + n, rank) for n in names), out=p)
        f["moe"].pre_expert_norm.weight.copy_(pre)
        f["layer"].post_expert_norm.weight.copy_(post)
        assert torch.equal(f["layer"]._post_expert_norm_weight, post)


def materialize(fixtures, layout):
    """Move all four packed tensors together, keeping global IDs and hot-path map lookup unchanged."""
    from sglang.kernels.ops.quantization.nvfp4_sm90_repack import Nvfp4Sm90Experts

    originals = [f["layer"]._s029_experts for f in fixtures]
    if np.array_equal(BASE, layout):
        return [(p, f["layer"]._expert_map) for p, f in zip(originals, fixtures)]
    result = []
    for ids in layout:
        packed = {}
        for name in ("w13", "w2", "gs13", "gs2"):
            dest = torch.empty_like(getattr(originals[0], name))
            for slot, expert in enumerate(ids):
                src_rank, src_slot = divmod(int(expert), 32)
                dest[slot].copy_(getattr(originals[src_rank], name)[src_slot])
            packed[name] = dest
        mapping = torch.full((256,), -1, dtype=torch.int32, device="cuda")
        mapping[torch.as_tensor(ids.astype("int64"), device="cuda")] = torch.arange(32, dtype=torch.int32, device="cuda")
        p = originals[0]
        result.append((Nvfp4Sm90Experts(**packed, hidden=p.hidden, intermediate=p.intermediate), mapping))
    return result


def bind(fixture, state):
    fixture["layer"]._s029_experts, fixture["layer"]._expert_map = state


def validate_routes(fixtures, layouts, states):
    """Individually compare the 256 active expert outputs, before any rank-local addition."""
    x = torch.randn((32, 4096), device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(256, device="cuda", dtype=torch.int32).reshape(32, 8)
    scores = torch.full((32, 8), 0.125, device="cuda")
    canonical = []
    for layout, state in zip(layouts, states):
        out = torch.empty((256, 4096), device="cuda", dtype=torch.bfloat16)
        for rank, fixture in enumerate(fixtures):
            bind(fixture, state[rank])
            with rank_context(rank):
                rows, local_ids = fixture["layer"]._marlin_expert_outputs(x, scores, ids)
            target = torch.as_tensor(layout[rank].astype("int64"), device="cuda")
            assert torch.equal(local_ids.reshape(-1)[target], torch.arange(32, device="cuda", dtype=torch.int32))
            assert int((local_ids >= 0).sum()) == 32
            out[target] = rows.reshape(256, 4096)[target]
        canonical.append(out)
    assert torch.isfinite(canonical[0]).all() and torch.equal(*canonical), "Per-route output changed"


def rank_loads(route_ids, layout):
    owner = np.empty(256, dtype=np.int32)
    owner[layout] = np.arange(8)[:, None]
    return np.bincount(owner[route_ids].ravel(), minlength=8).tolist()


def measure(fixtures, states, layouts, corpus, name, tokens, seed, flush, operands=None):
    x = torch.empty((tokens, 4096), device="cuda", dtype=torch.bfloat16)
    scores = torch.empty((tokens, 8), device="cuda", dtype=torch.float32)
    ids = torch.empty_like(scores, dtype=torch.int32)
    rng = np.random.default_rng(seed + tokens)
    gpu_rng = torch.Generator(device="cuda").manual_seed(seed + tokens)

    def inputs():
        if corpus.ndim == 3:
            # Eight contiguous verifier positions per independent request.
            # The prefill case is the concatenation of sixteen 256-token segments.
            segment = 8 if tokens <= 256 else 256
            requests = rng.choice(len(corpus), size=tokens // segment, replace=False)
            starts = rng.integers(0, corpus.shape[1] - segment + 1, size=len(requests))
            routes = np.concatenate([corpus[req, a:a + segment] for req, a in zip(requests, starts)])
            x.copy_(torch.cat([operands[req][0][a:a + segment] for req, a in zip(requests, starts)]))
            scores.copy_(torch.cat([operands[req][1][a:a + segment] for req, a in zip(requests, starts)]))
        else:
            start = rng.integers(0, len(corpus) - tokens + 1)
            routes = corpus[start:start + tokens]
            x.normal_(generator=gpu_rng)
            scores.copy_(torch.randn(scores.shape, generator=gpu_rng, device="cuda").softmax(-1))
        ids.copy_(torch.as_tensor(routes, device="cuda", dtype=torch.int32))
        return routes

    inputs()
    arms = []
    for state in states:
        graphs = []
        for rank, fixture in enumerate(fixtures):
            bind(fixture, state[rank])
            with rank_context(rank):
                graphs.append(graph_on_warmed_stream(lambda: fixture["local"](x, scores, ids, True)))
        arms.append(graphs)
    samples, parity = [], []
    for trial in range(TRIALS):
        routes = inputs()
        timing = [[0.] * 8 for _ in states]
        for offset in range(8):
            rank = (trial + offset) % 8
            order = (0, 1) if (rank + trial) % 2 == 0 else (1, 0)
            for arm in order:
                timing[arm][rank] = cold_replay_us(arms[arm][rank][0], flush)
        if trial in (0, TRIALS - 1):
            aggregate = aggregate_metrics(*[[out for _, out in arm] for arm in arms])
            parity.append({k: aggregate[k] for k in ("relative_l2", "expected_finite", "actual_finite")})
        samples.append({"base_us": timing[0], "placed_us": timing[1],
                        "base_counts": rank_loads(routes, layouts[0]),
                        "placed_counts": rank_loads(routes, layouts[1])})
    del arms, graphs
    savings = [100 * (1 - max(t["placed_us"]) / max(t["base_us"])) for t in samples]
    row = dict(mode=name, tokens=tokens, trials=TRIALS, samples=samples, aggregate_checks=parity,
               base_us=statistics.median(max(t["base_us"]) for t in samples),
               placed_us=statistics.median(max(t["placed_us"]) for t in samples),
               paired_time_reduction_pct=statistics.median(savings), bootstrap_95_pct=bootstrap(savings))
    emit({k: v for k, v in row.items() if k not in ("samples", "aggregate_checks")})
    return row


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    from sglang.srt.runtime_context import get_context
    report = dict(status="RUNNING", family=args.family, seed=args.seed, device=torch.cuda.get_device_name(),
                  reference="S041", scope="Sequential logical EP8, one local MoE stage, synthetic activations",
                  cases=[], layouts={}, rank_fixtures=[])
    def save():
        args.output.write_text(json.dumps(report))
    ctx = get_context().override_server_args()
    ctx.install()
    try:
        assert "H200" in report["device"]
        fixtures = build_rank_fixtures(args.stock_root, args.seed, report, save)
        text_trace = args.family == "expert_placement_text"
        root = Path("/tmp/placement")
        if text_trace:
            load_text_experts(fixtures, root / "model")
            report["scope"] = "Native text-prefix operands and trained layer 1 experts; sequential local EP8, no collective."
        original = materialize(fixtures, BASE)
        flush = torch.zeros(FLUSH_BYTES // 4, device="cuda", dtype=torch.int32)
        trace_file = (root / "okc-text-routes.npz" if text_trace else
                      Path(__file__).with_name("okc-expert-routes-4239e4db.npz"))
        modes = ("aa", "text") if text_trace else ("aa", "layer1", "layer30", "layer60", "uniform", "clustered")
        with np.load(trace_file) as checkpoint:
            operands = None
            if text_trace:
                operands = [torch.load(root / "operands" / f"{args.seed}-{i}.pt", weights_only=True, map_location="cpu")
                            for i in range(len(checkpoint[f"text_seed{args.seed}"]))]
            for mode in modes:
                if mode.startswith("layer") or mode == "text":
                    calibration = checkpoint[f"{mode}_seed101"]
                    evaluation = checkpoint[f"{mode}_seed{args.seed}"]
                elif text_trace:
                    calibration = checkpoint["text_seed101"]
                    evaluation = checkpoint[f"text_seed{args.seed}"]
                else:
                    calibration = control_routes(101, mode == "clustered")
                    evaluation = control_routes(args.seed, mode == "clustered")
                layout = BASE if mode == "aa" else balanced_layout(calibration)
                for fixture, state in zip(fixtures, original):
                    bind(fixture, state)
                placed = materialize(fixtures, layout)
                validate_routes(fixtures, (BASE, layout), (original, placed))
                report["layouts"][mode] = {"experts_by_rank": layout.tolist(), "exact_active_routes": 256}
                for tokens in ((32, 256) if mode == "aa" else (8, 32, 128, 256, 4096)):
                    report["cases"].append(measure(fixtures, (original, placed), (BASE, layout),
                                                   evaluation, mode, tokens, args.seed, flush, operands))
                    save()
                    gc.collect()
                    torch.cuda.empty_cache()
                for fixture, state in zip(fixtures, original):
                    bind(fixture, state)
                del placed
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        ctx.restore()
        save()


if __name__ == "__main__":
    main()
