"""Screen EP tile occupancy against S007 without sharing incompatible padded tables.

Correctness uses an independent canonical route order, padded afresh for each
tile. Production alignment is certified separately and stays live during timing.
The numerical gate is exact BF16 equality; it is never weakened after a failure.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import torch
import bench_moe as bench
from bench_workspace import graph_on_warmed_stream, local_ep8_topology, make_fixture


TILES = (8, 16, 32, 48, 64)
TOKENS = (1, 8, 17, 32, 128, 256, 1024, 4096, 16384)


def canonical_route_lists(flat_ids, block, experts):
    """CPU oracle: visit every (token, top-k slot) once, even inactive routes."""
    if block <= 0 or experts <= 0:
        raise ValueError("positive tile and expert count required")
    if any(expert < -1 or expert >= experts for expert in flat_ids):
        raise ValueError("route outside expert domain")
    sentinel = len(flat_ids)
    tokens, blocks = [], []
    inactive = 0
    buckets = [[] for _ in range(experts + 1)]
    for route, expert in enumerate(flat_ids):
        buckets[expert + 1].append(route)
    for expert in range(-1, experts):
        routes = buckets[expert + 1]
        count = (len(routes) + block - 1) // block
        tokens.extend(routes + [sentinel] * (count * block - len(routes)))
        blocks.extend([expert] * count)
        if expert == -1:
            inactive = count
    return tokens, blocks, [len(tokens), inactive]


def logical_routes(tokens, blocks, padded, block, flat_ids):
    """Validate padding ownership and recover the unordered logical routes."""
    if padded % block or padded > len(tokens) or padded // block > len(blocks):
        raise AssertionError("invalid padded table extent")
    routes = []
    for index, route in enumerate(tokens[:padded]):
        if route < 0 or route > len(flat_ids):
            raise AssertionError("invalid route sentinel")
        if route == len(flat_ids):
            continue
        expert = blocks[index // block]
        if flat_ids[route] != expert:
            raise AssertionError("route belongs to another expert")
        routes.append((route, expert))
    if sorted(route for route, _ in routes) != list(range(len(flat_ids))):
        raise AssertionError("missing or duplicated logical route")
    return sorted(routes)


class CanonicalTables:
    """Own fixed-address, independently padded tables for all candidate tiles."""
    def __init__(self, global_ids, experts=256):
        self.shape = tuple(global_ids.shape)
        self.experts = experts
        self.buffers = {}
        self.requested_blocks = []
        for block in TILES:
            routes = global_ids.numel()
            capacity = routes * block if routes < experts + 1 else routes + (experts + 1) * (block - 1)
            capacity = (capacity + 3) // 4 * 4
            self.buffers[block] = (
                torch.full((capacity,), global_ids.numel(), dtype=torch.int32, device="cuda"),
                torch.full(((capacity + block - 1) // block,), -1, dtype=torch.int32, device="cuda"),
                torch.zeros(2, dtype=torch.int32, device="cuda"),
            )
        self.refresh(global_ids)

    def refresh(self, global_ids):
        flat = global_ids.cpu().flatten().tolist()
        mapped = [expert - 64 if 64 <= expert < 96 else -1 for expert in flat]
        reference = None
        for block, tensors in self.buffers.items():
            tokens, blocks, metadata = canonical_route_lists(mapped, block, self.experts)
            logical = logical_routes(tokens, blocks, metadata[0], block, mapped)
            if reference is not None:
                assert logical == reference, "canonical topology changed with tile"
            reference = logical
            padded_tokens = tokens + [len(mapped)] * (tensors[0].numel() - len(tokens))
            padded_blocks = blocks + [-1] * (tensors[1].numel() - len(blocks))
            for target, values in zip(tensors, (padded_tokens, padded_blocks, metadata)):
                target.copy_(torch.tensor(values, dtype=torch.int32, device="cuda"))

    @contextmanager
    def install(self):
        from sglang.srt.layers.moe import fused_moe_triton as routing
        original = routing.moe_align_block_size
        def align(ids, block, experts, *args, **kwargs):
            assert tuple(ids.shape) == self.shape and experts == self.experts
            assert kwargs.get("return_inactive_prefix_count") is True
            self.requested_blocks.append(block)
            return self.buffers[block]
        routing.moe_align_block_size = align
        try:
            yield
        finally:
            routing.moe_align_block_size = original


def certify_live_alignment():
    from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
    checked = 0
    for m in (1, 7, 32, 129):
        for mode in ("mixed", "remote", "local", "concentrated"):
            _, _, ids = bench.make_inputs(m, mode)
            mapped = torch.where((ids >= 64) & (ids < 96), ids - 64, -1)
            flat = mapped.cpu().flatten().tolist()
            for block in TILES:
                tokens, owners, metadata = moe_align_block_size(mapped, block, 256,
                    return_inactive_prefix_count=True)
                padded, inactive = metadata.cpu().tolist()
                expected = canonical_route_lists(flat, block, 256)
                assert [padded, inactive] == expected[2]
                owner_list = owners.cpu().tolist()
                assert owner_list[:padded // block] == expected[1]
                actual_routes = logical_routes(tokens.cpu().tolist(), owner_list, padded, block, flat)
                assert actual_routes == logical_routes(*expected[:2], padded, block, flat)
                checked += 1
    return checked


def exact_canonical_case(local, m, mode, report, save):
    x, scores, ids = bench.make_inputs(m, mode)
    tables = CanonicalTables(ids)
    with tables.install():
        old, expected = graph_on_warmed_stream(lambda: local(x, scores, ids, False))
        control, repeated = graph_on_warmed_stream(lambda: local(x, scores, ids, False))
        new, actual = graph_on_warmed_stream(lambda: local(x, scores, ids, True))
    for iteration in range(3):
        x.normal_()
        _, next_scores, next_ids = bench.make_inputs(m, mode)
        scores.copy_(next_scores)
        ids.copy_(next_ids)
        tables.refresh(ids)
        old.replay()
        control.replay()
        new.replay()
        torch.cuda.synchronize()
        detail = {"tokens": m, "routing": mode, "iteration": iteration,
                  "parent_tile": tables.requested_blocks[0],
                  "candidate_tile": tables.requested_blocks[-1],
                  "parent_control": bench.difference(expected, repeated),
                  "parent_candidate": bench.difference(expected, actual)}
        report["canonical_checks"].append(detail)
        save()
        assert torch.equal(expected, repeated), ("parent nondeterminism under canonical routes", detail)
        assert torch.isfinite(expected).all() and torch.isfinite(actual).all(), detail
        assert torch.equal(expected, actual), ("exact BF16 tile-change gate failed", detail)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1301)
    parser.add_argument("--family", default="ep_tiles")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    report = {"status": "RUNNING", "family": args.family, "seed": args.seed,
              "cases": [], "canonical_checks": [], "reference": "exact S007",
              "official_score": None, "device": torch.cuda.get_device_name(),
              "scope": "synthetic single local EP8 rank; no collectives or serving score",
              "numerical_gate": "exact BF16 full local stage under independently padded canonical routes"}
    def save():
        args.output.write_text(json.dumps(report, indent=2))
    save()
    from sglang.srt.runtime_context import get_context
    context = get_context().override_server_args()
    context.install()
    original_graph = bench.graph_of
    bench.graph_of = graph_on_warmed_stream
    try:
        assert "H200" in report["device"]
        report["alignment_topology_cases"] = certify_live_alignment()
        layer, moe, local, router = make_fixture(args.stock_root)
        with local_ep8_topology():
            for m in TOKENS:
                modes = ("mixed", "remote", "local", "concentrated") if m <= 256 else ("mixed", "local")
                for mode in modes:
                    exact_canonical_case(local, m, mode, report, save)
            report["canonical_exact_pass"] = True
            save()
            for m in TOKENS:
                for mode in (("mixed", "concentrated", "local") if m <= 1024 else ("mixed", "local")):
                    x, scores, ids = bench.make_inputs(m, mode)
                    def mutate():
                        x.normal_()
                        _, next_scores, next_ids = bench.make_inputs(m, mode)
                        scores.copy_(next_scores)
                        ids.copy_(next_ids)
                    case = bench.compare(lambda: local(x, scores, ids, False),
                        lambda: local(x, scores, ids, True), 30, 20, mutate,
                        validator=bench.finite_stage)
                    case.update(name=f"local-m{m}-{mode}", tokens=m, routing=mode,
                        measurement="CUDA graph complete local MoE, production alignment",
                        reference="S007", exact_gate="all canonical cases passed before timing")
                    report["cases"].append(case)
                    save()
                hidden = torch.randn((m, 8192), dtype=torch.bfloat16, device="cuda")
                if m in (128, 256, 4096):
                    control = bench.compare(lambda: router(hidden, False),
                        lambda: router(hidden, False), 30, 20,
                        lambda: hidden.normal_(), validator=bench.finite_stage)
                    control.update(name=f"parent-AA-router-m{m}", tokens=m,
                        measurement="S007 versus independently captured S007 router and MoE",
                        promotion_eligible=False, kind="parent_AA", reference="S007")
                    report["cases"].append(control)
                    save()
                case = bench.compare(lambda: router(hidden, False), lambda: router(hidden, True),
                    30, 20, lambda: hidden.normal_(), validator=bench.finite_stage)
                case.update(name=f"router-m{m}", tokens=m,
                    measurement="CUDA graph router, pooler, complete local MoE", reference="S007")
                report["cases"].append(case)
                save()
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=type(exc).__name__ + ": " + str(exc)[-4000:])
        raise
    finally:
        bench.graph_of = original_graph
        context.restore()
        save()


if __name__ == "__main__":
    main()
