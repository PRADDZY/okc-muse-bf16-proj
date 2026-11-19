"""Paired comparison of cold S037 and the windowed expert tile schedule."""
import argparse
import csv
import gc
from hashlib import sha256
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

import bench_grouped_moe as grouped
from bench_ep8_critical_path import build_rank_fixtures, rank_context
from bench_grouped_schedule_profile import FLUSH_BYTES, LAYERS, build_layers, cold_replay_us
from bench_moe import bootstrap, emit
from bench_workspace import graph_on_warmed_stream
from ep8_critical_path import make_routes, rank_route_counts
from grouped_tile_schedule import transform_source


CASES = [(8, "uniform"), (32, "uniform"), (128, "uniform"),
         (256, "uniform"), (256, "skew"), (4096, "uniform"), (16384, "uniform"),
         (16384, "skew")]
TRIALS = 24
COUNTERS = ("dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_sectors_op_read.sum")


def load_candidate(report):
    import sglang.kernels.jit
    from sglang.kernels.jit.utils import load_jit
    from sglang.kernels.jit.utils.wgmma_rs_hazard import CHECK_VERSION, require_no_rs_wgmma_hazard

    header = Path(sglang.kernels.jit.__file__).resolve().parent / "csrc/moe/nvfp4_w4a16_sm90.cuh"
    parent = header.read_text(encoding="utf-8")
    source = transform_source(parent)
    report["parent_header_sha256"] = sha256(parent.encode()).hexdigest()
    report["candidate_header_sha256"] = digest = sha256(source.encode()).hexdigest()
    with TemporaryDirectory(prefix="okc-moe-tile-order-") as directory:
        out = Path(directory) / header.name
        out.write_text(source, encoding="utf-8")
        return load_jit("nvfp4_w4a16_windowed_schedule", digest[:16], f"rs-check-{CHECK_VERSION}",
                        cuda_files=[str(out)], cuda_wrappers=[("run", "nvfp4_w4a16_sm90::run")],
                        post_build=require_no_rs_wgmma_hazard)


def run_case(tokens, mode, layers, seed, flush, alternate, report, save, *, control=False):
    from sglang.kernels.ops.moe import nvfp4_w4a16_sm90 as ops

    x = torch.empty((tokens, 4096), device="cuda", dtype=torch.bfloat16)
    scores = torch.empty((tokens, 8), device="cuda", dtype=torch.float32)
    ids = torch.empty_like(scores, dtype=torch.int32)
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def mutate(trial):
        routes = make_routes({"tokens": tokens, "mode": mode}, seed, trial)
        ids.copy_(torch.as_tensor(routes, device="cuda"))
        x.normal_(generator=generator)
        scores.copy_(torch.softmax(torch.randn(scores.shape, device="cuda", generator=generator), dim=-1))
        return rank_route_counts(routes)

    def dispatch(rank):
        with rank_context(rank):
            return tuple(layer[rank]["local"](x, scores, ids, True) for layer in layers)

    row = {"tokens": tokens, "mode": mode, "control": control, "samples": [], "replay_checks": []}
    report["cases"].append(row)
    mutate(0)
    first = [graph_on_warmed_stream(lambda rank=rank: dispatch(rank)) for rank in range(8)]
    original = ops._module
    try:
        ops._module = lambda *args: alternate
        second = [graph_on_warmed_stream(lambda rank=rank: dispatch(rank)) for rank in range(8)]
    finally:
        ops._module = original
    for trial in range(TRIALS):
        counts = mutate(trial + 1)
        sample = {"parent": [None] * 8, "windowed": [None] * 8, "global_routes": counts}
        for offset in range(8):
            rank = (offset + trial) % 8
            parent, parent_outputs = first[rank]
            candidate, candidate_outputs = second[rank]
            order = (("parent", parent), ("windowed", candidate))
            if (trial + rank) % 2:
                order = order[::-1]
            for arm, graph in order:
                sample[arm][rank] = cold_replay_us(graph, flush) / LAYERS
            if trial in (0, TRIALS - 1):
                eager = dispatch(rank)
                for index, (expected, before, after) in enumerate(zip(eager, parent_outputs, candidate_outputs)):
                    before_errors = grouped.numerical_metrics(expected, before)
                    after_errors = grouped.numerical_metrics(before, after)
                    row["replay_checks"].append({"trial": trial, "rank": rank, "layer": index,
                                                 "baseline": before_errors, "windowed": after_errors})
                    if not grouped.qualified_outputs(expected, before) or not grouped.qualified_outputs(before, after):
                        save()
                        raise AssertionError(f"Numerical parity at {tokens=} {rank=} {trial=} {index=}")
                    if counts[rank] == 0:
                        assert not torch.count_nonzero(after), "Unexpected nonzero expert output on empty rank"
        old, new = max(sample["parent"]), max(sample["windowed"])
        row["samples"].append({**sample, "critical_parent_us": old, "critical_windowed_us": new,
                               "saved_us": old - new, "saving_percent": 100 * (1 - new / old)})
    changes = [s["saving_percent"] for s in row["samples"]]
    row.update(median_saved_us=statistics.median(s["saved_us"] for s in row["samples"]),
               median_saving_percent=statistics.median(changes), confidence_95_percent=bootstrap(changes))
    emit({key: value for key, value in row.items() if key not in ("samples", "replay_checks")})
    save()
    del first, second
    gc.collect()
    torch.cuda.empty_cache()


def profile_worker(args):
    from sglang.kernels.ops.moe import nvfp4_w4a16_sm90 as ops

    arm = args.counter_worker
    report = {"rank_fixtures": []}
    fixtures = build_rank_fixtures(args.stock_root, args.seed, report, lambda: None)
    if arm == "windowed":
        alternate = load_candidate(report)
        ops._module = lambda *unused: alternate
    flush = torch.zeros(FLUSH_BYTES // 4, device="cuda", dtype=torch.int32)
    inputs = []
    for tokens in (256, 16384):
        routes = make_routes({"tokens": tokens, "mode": "uniform"}, args.seed, 0)
        ids = torch.as_tensor(routes, device="cuda")
        x = torch.randn((tokens, 4096), device="cuda", dtype=torch.bfloat16)
        scores = torch.full((tokens, 8), 0.125, device="cuda", dtype=torch.float32)
        inputs.append((x, scores, ids))
    with rank_context(2):
        local = fixtures[2]["local"]
        for x, scores, ids in inputs:
            local(x, scores, ids, True)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for x, scores, ids in inputs:
                flush.add_(1)
                local(x, scores, ids, True)
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()


def hardware_counters(args, arm):
    executable = shutil.which("ncu")
    if not executable:
        return {"status": "UNAVAILABLE", "reason": "ncu executable absent"}
    with TemporaryDirectory(prefix="okc-moe-memory-counters-") as directory:
        csv_path = Path(directory) / "counters.csv"
        command = [executable, "--profile-from-start", "off", "--kernel-name",
                   "regex:(grouped_k|pair_k)", "--launch-count", "2", "--metrics", ",".join(COUNTERS),
                   "--csv", "--log-file", str(csv_path), sys.executable, str(Path(__file__).resolve()),
                   "--stock-root", str(args.stock_root), "--output", str(args.output),
                   "--family", args.family, "--seed", str(args.seed), "--counter-worker", arm]
        try:
            output = subprocess.run(command, capture_output=True, text=True, timeout=180)
        except subprocess.TimeoutExpired:
            return {"status": "UNAVAILABLE", "reason": "ncu launch timed out"}
        ncu_log = csv_path.read_text(encoding="utf-8", errors="replace") if csv_path.exists() else ""
        rows = list(csv.DictReader(line for line in ncu_log.splitlines() if line.startswith('"')))
        matched = [row for row in rows if row.get("Metric Name") in COUNTERS]
        expected = {"grouped_k": 256, "pair_k": 16384}
        counts = {name: sum(name in row.get("Kernel Name", "") for row in matched) for name in expected}
        if output.returncode or any(count != len(COUNTERS) for count in counts.values()):
            return {"status": "UNAVAILABLE", "exit_code": output.returncode,
                    "detail": (ncu_log + output.stderr + output.stdout)[-3600:]}
        return {"status": "PASS", "rows": matched, "tokens_by_kernel": expected}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--counter-worker", choices=("parent", "windowed"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    device = torch.cuda.get_device_name()
    report = {"status": "RUNNING", "seed": args.seed, "device": device, "family": args.family,
              "cases": [], "layers": [], "official_score": None, "serving_promotion_eligible": False,
              "scope": "cold isolated expert layers on one GPU, max over sequential logical ranks, excludes collective"}

    def save():
        args.output.write_text(json.dumps(report, indent=2))

    from sglang.srt.runtime_context import get_context
    context = get_context().override_server_args()
    context.install()
    try:
        assert "H200" in device
        if args.counter_worker:
            profile_worker(args)
            return
        alternate = load_candidate(report)
        layers = build_layers(args.stock_root, args.seed, report, save)
        flush = torch.zeros(FLUSH_BYTES // 4, device="cuda", dtype=torch.int32)
        from sglang.kernels.ops.moe import nvfp4_w4a16_sm90 as ops
        run_case(256, "uniform", layers, args.seed, flush, ops._module(), report, save, control=True)
        for i, (tokens, mode) in enumerate(CASES):
            run_case(tokens, mode, layers, args.seed + i, flush, alternate, report, save)
        del layers, flush
        gc.collect()
        torch.cuda.empty_cache()
        report["hardware_counters"] = {arm: hardware_counters(args, arm) for arm in ("parent", "windowed")}
        report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        context.restore()
        if not args.counter_worker:
            save()


if __name__ == "__main__":
    main()
