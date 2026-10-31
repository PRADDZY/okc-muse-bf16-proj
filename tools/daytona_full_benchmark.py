"""Off-board 30-shape H200 benchmark against the SGLang contract adapter."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import pathlib
import random
import statistics
import sys
import time
import traceback

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import reference

EXTENDED_CASES = (
    (1, "qkv_gate", "normal"),
    (7, "pooler", "normal"),
    (33, "o", "normal"),
    (130, "unpooler", "normal"),
    (5, "unpooler", "normal"),
    (8, "router", "normal"),
    (9, "router", "outliers"),
    (512, "qkv_gate", "outliers"),
    (1000, "unpooler", "outliers"),
)
LOADS = (("decode1", 1), ("decode16", 16), ("decode32", 32),
         ("verify1", 8), ("verify16", 128), ("verify32", 256))
LAYERS = tuple(reference.LAYERS)
L2_FLUSH_BYTES = 128 * 1024 * 1024
PAIRS_PER_DATASET = 24


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def import_file(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def instrument_klarge_plan_builds(module):
    """Record each exact cuBLASLt config without changing submission.py."""
    cls = getattr(module, "_KLargeLt", None)
    if cls is None or not hasattr(cls, "plan"):
        return {}
    records = {}
    original = cls.plan

    def recording_plan(self, mode, m, n, k, cfg):
        plan = original(self, mode, m, n, k, cfg)
        records[id(plan[2])] = dict(cfg)
        return plan

    cls.plan = recording_plan
    return records


def make_sglang_contract_adapter():
    """Implement baseline.py's documented H200 cuBLAS path without importing SGLang."""

    class Baseline:
        @staticmethod
        def prepare(weights):
            state = {name: weight.contiguous() for name, weight in weights.items()}
            router = weights["router"]
            hi = router.to(torch.bfloat16)
            lo = (router - hi.float()).to(torch.bfloat16)
            state["router_hi_t"] = hi.t().contiguous()
            state["router_lo_t"] = lo.t().contiguous()
            return state

        @staticmethod
        def kernel_fn(data, state):
            x, layer = data["x"], data["config"]["layer"]
            n = data["config"]["n"]
            if layer != "router":
                return F.linear(x, state[layer][:n])
            if x.shape[0] <= 8:
                return F.linear(x.float(), state["router"])
            acc = torch.mm(x, state["router_hi_t"], out_dtype=torch.float32)
            acc += torch.mm(x, state["router_lo_t"], out_dtype=torch.float32)
            return acc

    return Baseline


def run_correctness(name, module, state, weights, output):
    results = []
    cases = [(m, layer, dist, "extended") for m, layer, dist in EXTENDED_CASES]
    scored = [(m, layer, "normal", "scored")
              for _, m in LOADS for layer in LAYERS]
    for index, (m, layer, dist, kind) in enumerate(cases + scored):
        seed = 20261030 + index * 31 + (0 if kind == "extended" else 17000)
        data = reference.generate_input(m, layer, seed=seed, dist=dist, device="cuda")
        try:
            value = module.kernel_fn(data, state)
            passed, detail = reference.check_implementation(data, value, weights)
            item = {"m": m, "layer": layer, "kind": kind, "passed": bool(passed), "detail": detail}
        except Exception as exc:
            item = {"m": m, "layer": layer, "kind": kind, "passed": False,
                    "detail": f"{type(exc).__name__}: {exc}"}
        results.append(item)
        print(f"correctness {name}: {kind} m={m} {layer}: {item['passed']} {item['detail']}", flush=True)
        write_json(output, CURRENT_RESULT)
        if not item["passed"]:
            break
    return results


def write_json(path: pathlib.Path, obj: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def capture_graph(fn, data):
    # One eager call initializes any lazy framework state; a second warms the route.
    fn(data)
    fn(data)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn(data)
    torch.cuda.synchronize()
    return graph, output


def calibrate_graph_overhead_us(repetitions=40):
    """Estimate CUDA graph replay/event overhead as 2*T(single)-T(double)."""
    singles, doubles = [], []
    for _ in range(repetitions):
        one = torch.cuda.CUDAGraph()
        with torch.cuda.graph(one):
            torch.cuda._sleep(1)
        two = torch.cuda.CUDAGraph()
        with torch.cuda.graph(two):
            torch.cuda._sleep(1)
            torch.cuda._sleep(1)
        singles.append(event_time_us(one, None, None))
        doubles.append(event_time_us(two, None, None))
    return max(0.0, 2 * statistics.median(singles) - statistics.median(doubles)), singles, doubles


def event_time_us(graph, flush, sink):
    if flush is not None:
        torch.sum(flush, dim=0, out=sink)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0


def aggregate_score(shape_rows, candidate_name):
    per_shape = {(row["m"], row["layer"]): row for row in shape_rows}
    load_speeds = {}
    for load_name, m in LOADS:
        base = sum(per_shape[(m, layer)]["baseline_median_us"] for layer in LAYERS)
        cand = sum(per_shape[(m, layer)]["candidate_median_us"][candidate_name] for layer in LAYERS)
        load_speeds[load_name] = base / cand
    score = math.exp(sum(math.log(x) for x in load_speeds.values()) / len(load_speeds))
    return score, load_speeds


def bootstrap_ci(shape_rows, candidate_name, samples=1000):
    rng = random.Random(20261030)
    estimates = []
    for _ in range(samples):
        rows = []
        for row in shape_rows:
            ratios = row["paired_ratios"][candidate_name]
            resampled = [rng.choice(ratios) for _ in ratios]
            ratio = statistics.median(resampled)
            baseline = row["baseline_median_us"]
            rows.append({"m": row["m"], "layer": row["layer"],
                         "baseline_median_us": baseline,
                         "candidate_median_us": {candidate_name: baseline / ratio}})
        estimates.append(aggregate_score(rows, candidate_name)[0])
    estimates.sort()
    return {"low_95": estimates[int(0.025 * (samples - 1))],
            "high_95": estimates[int(0.975 * (samples - 1))], "resamples": samples}


def direct_arm_comparison(shape_rows, faster_arm, reference_arm, samples=2000):
    """Paired bootstrap of the six-load score ratio faster_arm/reference_arm."""
    def score(draws=None):
        per_shape = {}
        for row in shape_rows:
            key = (row["m"], row["layer"])
            fast = row["adjusted_samples_us"][faster_arm]
            ref = row["adjusted_samples_us"][reference_arm]
            if draws is not None:
                indices = draws[key]
                fast = [fast[i] for i in indices]
                ref = [ref[i] for i in indices]
            per_shape[key] = (statistics.median(fast), statistics.median(ref))
        load_ratios = []
        for _, m in LOADS:
            fast_total = sum(per_shape[(m, layer)][0] for layer in LAYERS)
            ref_total = sum(per_shape[(m, layer)][1] for layer in LAYERS)
            load_ratios.append(ref_total / fast_total)
        return math.exp(sum(math.log(x) for x in load_ratios) / len(load_ratios))

    point = score()
    rng = random.Random(20261031)
    estimates = []
    for _ in range(samples):
        draws = {}
        for row in shape_rows:
            key = (row["m"], row["layer"])
            count = len(row["adjusted_samples_us"][faster_arm])
            draws[key] = [rng.randrange(count) for _ in range(count)]
        estimates.append(score(draws))
    estimates.sort()
    return {"six_load_geomean_ratio": point,
            "bootstrap_95": {"low_95": estimates[int(0.025 * (samples - 1))],
                             "high_95": estimates[int(0.975 * (samples - 1))],
                             "resamples": samples}}


def main():
    global CURRENT_RESULT
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="daytona_full_benchmark.json")
    parser.add_argument("--candidate", default="submission.router_cluster8.py",
                        help="candidate Python file in the project root")
    parser.add_argument("--control", default=None,
                        help="optional prior candidate to time in the same H200 session")
    parser.add_argument("--aa-control", action="store_true",
                        help="prepare and time the candidate source a second time as an A/A control")
    parser.add_argument("--freeze-to-incumbent", action="store_true",
                        help="rebuild candidate cuBLASLt plans using the incumbent's selected configurations")
    args = parser.parse_args()
    output = pathlib.Path(args.output)
    CURRENT_RESULT = {
        "kind": "offboard_daytona_h200_full_benchmark",
        "official_okc_run": False,
        "official_score": None,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_hashes": {},
        "source_files": {},
        "environment": {},
        "correctness": {},
        "shapes": [],
        "scores": {},
        "notes": [
            "SGLang contract adapter uses the H200 cuBLAS/F.linear dense path documented in baseline.py.",
            "This Daytona measurement is development-only and is not an OKC score or leaderboard result.",
            "Per replay, a 128 MiB read reduction flushes L2; replay overhead uses the archived official per-shape reference.",
        ],
    }
    baseline_path = ROOT / "baseline.py"
    source_paths = {
        "submission": ROOT / "submission.py",
        "candidate": ROOT / args.candidate,
        "baseline_contract": baseline_path,
        "benchmark_harness": pathlib.Path(__file__).resolve(),
    }
    if args.control:
        source_paths["control"] = ROOT / args.control
    if args.aa_control:
        source_paths["aa_control"] = ROOT / args.candidate
    CURRENT_RESULT["source_hashes"] = {name: sha256(path) for name, path in source_paths.items()}
    CURRENT_RESULT["source_files"] = {name: path.name for name, path in source_paths.items()}
    CURRENT_RESULT["environment"] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "capability": torch.cuda.get_device_capability(0),
    }
    print(json.dumps({"python": sys.version.split()[0], "torch": torch.__version__,
                      "torch_cuda": torch.version.cuda,
                      "gpu": torch.cuda.get_device_name(0),
                      "capability": torch.cuda.get_device_capability(0),
                      "l2_flush_bytes": L2_FLUSH_BYTES,
                      "source_hashes": CURRENT_RESULT["source_hashes"]}), flush=True)
    if "H200" not in torch.cuda.get_device_name(0):
        raise RuntimeError("refusing to run: this is not an H200")

    start = time.monotonic()
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    print(f"weights_ready_seconds={time.monotonic() - start:.2f}", flush=True)
    arms = {"sglang_contract": make_sglang_contract_adapter()}
    arm_states = {"sglang_contract": arms["sglang_contract"].prepare(weights)}
    arm_specs = [("incumbent", "submission.py"), ("candidate", args.candidate)]
    if args.control:
        arm_specs.append(("control", args.control))
    if args.aa_control:
        arm_specs.append(("aa_control", args.candidate))
    plan_records = {}
    for name, filename in arm_specs:
        print(f"prepare_start {name}", flush=True)
        module = import_file(f"okc_{name}", ROOT / filename)
        arms[name] = module
        if args.freeze_to_incumbent and hasattr(module, "_combo_klarge_tune"):
            # The cuBLASLt plan objects are bound to each module's extension
            # type. Keep each module's own plans, but skip noisy per-arm retuning
            # so both sides use the identical base configs in _KLARGE_CONFIGS.
            module._combo_klarge_tune = lambda weights, state: None
            print(f"disabled per-arm combo cuBLASLt retuning for {name}", flush=True)
        plan_records[name] = instrument_klarge_plan_builds(module)
        prep_start = time.monotonic()
        try:
            arm_states[name] = module.prepare(weights)
            prep_seconds = time.monotonic() - prep_start
            CURRENT_RESULT.setdefault("prepare_seconds", {})[name] = prep_seconds
            choice = arm_states[name].get("choice", {}) if isinstance(arm_states[name], dict) else {}
            CURRENT_RESULT.setdefault("selected_choices", {})[name] = [
                {"layer": layer, "m": m, "route": list(route)}
                for (layer, m), route in sorted(choice.items(), key=lambda item: (item[0][1], item[0][0]))
            ]
            print(f"prepare_done {name}: {prep_seconds:.2f}s", flush=True)
        except Exception as exc:
            CURRENT_RESULT["prepare_errors"] = CURRENT_RESULT.get("prepare_errors", {})
            CURRENT_RESULT["prepare_errors"][name] = f"{type(exc).__name__}: {exc}"
            CURRENT_RESULT["prepare_errors"][name] += "\n" + traceback.format_exc()
            print(f"prepare_failed {name}: {type(exc).__name__}: {exc}", flush=True)
            write_json(output, CURRENT_RESULT)

    if args.freeze_to_incumbent and "incumbent" in arm_states:
        incumbent_state = arm_states["incumbent"]
        selected = {
            key: plan_records["incumbent"][id(plan[2])]
            for key, plan in incumbent_state.get("klarge_plans", {}).items()
            if id(plan[2]) in plan_records.get("incumbent", {})
        }
        CURRENT_RESULT["frozen_klarge_configs"] = {
            f"{layer}:{m}": dict(cfg) for (layer, m), cfg in selected.items()
        }
        for name, _ in arm_specs:
            if name == "incumbent" or name not in arm_states:
                continue
            module, target = arms[name], arm_states[name]
            if not isinstance(target, dict) or "klarge_plans" not in target:
                continue
            for (layer, m), cfg in selected.items():
                if (layer, m) not in target["klarge_plans"]:
                    continue
                mode, _ = module._KLARGE_CONFIGS[(layer, m)]
                n, k = target["raw"][layer].shape
                target["klarge_plans"][(layer, m)] = target["klarge_lt"].plan(
                    mode, m, n, k, dict(cfg))
            CURRENT_RESULT.setdefault("frozen_plan_rebuilds", []).append(name)
        print("rebuilt candidate cuBLASLt plans from incumbent's selected configurations", flush=True)

    if args.freeze_to_incumbent and "incumbent" in arm_states:
        incumbent_state = arm_states["incumbent"]
        for name, _ in arm_specs:
            if name == "incumbent":
                continue
            target = arm_states.get(name)
            if not isinstance(target, dict):
                continue
            for key in ("choice", "choice_alt"):
                if key in incumbent_state:
                    target[key] = dict(incumbent_state[key])
            CURRENT_RESULT.setdefault("selected_choices", {})[name] = [
                {"layer": layer, "m": m, "route": list(route)}
                for (layer, m), route in sorted(target["choice"].items(), key=lambda item: (item[0][1], item[0][0]))
            ]
        print("copied incumbent route choices; large cuBLASLt plans were rebuilt from incumbent selections", flush=True)

    enabled = ["sglang_contract"]
    for name, _ in arm_specs:
        if name not in arm_states:
            CURRENT_RESULT["correctness"][name] = {"passed": False, "results": []}
            continue
        print(f"correctness_start {name}", flush=True)
        results = run_correctness(name, arms[name], arm_states[name], weights, output)
        passed = len(results) == len(EXTENDED_CASES) + len(LOADS) * len(LAYERS) and all(x["passed"] for x in results)
        CURRENT_RESULT["correctness"][name] = {"passed": passed, "results": results}
        if passed:
            enabled.append(name)
        else:
            print(f"timing_skipped {name}: correctness gate failed", flush=True)
    # Time the official incumbent as a peer arm. It was correctness-checked in
    # prior versions but accidentally omitted from the timing list.
    enabled_candidates = [name for name, _ in arm_specs if name in enabled]
    if not enabled_candidates:
        write_json(output, CURRENT_RESULT)
        return 2

    datasets = {}
    for shape_index, (_, m) in enumerate(LOADS):
        for layer_index, layer in enumerate(LAYERS):
            for dataset_index in range(2):
                seed = 20261030 + shape_index * 1000 + layer_index * 20 + dataset_index
                datasets[(m, layer, dataset_index)] = reference.generate_input(
                    m, layer, seed=seed, dist="normal", device="cuda")

    graphs, graph_outputs = {}, {}
    for _, m in LOADS:
        for layer in LAYERS:
            for dataset_index in range(2):
                data = datasets[(m, layer, dataset_index)]
                for name in enabled:
                    fn = lambda data=data, name=name: arms[name].kernel_fn(data, arm_states[name])
                    print(f"capture {name} m={m} {layer} set={dataset_index}", flush=True)
                    graph, captured_output = capture_graph(fn, data)
                    graphs[(name, m, layer, dataset_index)] = graph
                    graph_outputs[(name, m, layer, dataset_index)] = captured_output

    flush = torch.empty((L2_FLUSH_BYTES // 4,), dtype=torch.float32, device="cuda")
    flush.uniform_(-1.0, 1.0)
    flush = flush.view(-1, 1024)
    sink = torch.empty((1024,), dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()
    overhead_reference_path = ROOT / "profiles/daytona_overhead_reference.json"
    overhead_reference = json.loads(overhead_reference_path.read_text(encoding="utf-8"))
    overhead_by_shape = {
        (int(item["m"]), item["layer"]): float(item["overhead_us"])
        for item in overhead_reference["shapes"]
    }
    if len(overhead_by_shape) != len(LOADS) * len(LAYERS):
        raise RuntimeError("official replay-overhead reference does not cover all scored shapes")
    CURRENT_RESULT["graph_overhead_calibration"] = {
        "method": "archived official per-shape replay overhead",
        "official_job": overhead_reference["official_job"],
        "source_profile": overhead_reference["source_profile"],
        "overhead_us_by_shape": {
            f"{layer}:{m}": overhead
            for (m, layer), overhead in sorted(overhead_by_shape.items())
        },
    }
    print(f"replay_overhead_reference_job={overhead_reference['official_job']} "
          f"range_us={min(overhead_by_shape.values()):.3f}..{max(overhead_by_shape.values()):.3f}", flush=True)
    for _, m in LOADS:
        for layer in LAYERS:
            overhead_us = overhead_by_shape[(m, layer)]
            baseline_samples = []
            baseline_raw_samples = []
            ratios = {name: [] for name in enabled_candidates}
            arm_samples = {name: [] for name in enabled_candidates}
            arm_raw_samples = {name: [] for name in enabled_candidates}
            for dataset_index in range(2):
                for repetition in range(PAIRS_PER_DATASET):
                    order = enabled_candidates.copy()
                    if repetition % 2:
                        order.reverse()
                    if repetition % 2:
                        t_candidates = {}
                        for name in order:
                            t_candidates[name] = event_time_us(
                                graphs[(name, m, layer, dataset_index)], flush, sink)
                        base_us = event_time_us(
                            graphs[("sglang_contract", m, layer, dataset_index)], flush, sink)
                    else:
                        base_us = event_time_us(
                            graphs[("sglang_contract", m, layer, dataset_index)], flush, sink)
                        t_candidates = {}
                        for name in order:
                            t_candidates[name] = event_time_us(
                                graphs[(name, m, layer, dataset_index)], flush, sink)
                    base_adjusted = max(0.05, base_us - overhead_us)
                    baseline_raw_samples.append(base_us)
                    baseline_samples.append(base_adjusted)
                    for name, candidate_us in t_candidates.items():
                        cand_adjusted = max(0.05, candidate_us - overhead_us)
                        arm_raw_samples[name].append(candidate_us)
                        arm_samples[name].append(cand_adjusted)
                        ratios[name].append(base_adjusted / cand_adjusted)
            baseline_median = statistics.median(baseline_samples)
            row = {"m": m, "layer": layer, "baseline_median_us": baseline_median,
                   "baseline_samples_us": baseline_samples,
                   "baseline_raw_samples_us": baseline_raw_samples,
                   "arm_raw_samples_us": arm_raw_samples,
                   "adjusted_samples_us": arm_samples,
                   "paired_ratios": ratios,
                   "candidate_median_us": {name: baseline_median / statistics.median(values)
                                            for name, values in ratios.items()},
                   "candidate_speedup": {name: statistics.median(values) for name, values in ratios.items()}}
            CURRENT_RESULT["shapes"].append(row)
            print(f"timed m={m} {layer}: baseline={baseline_median:.2f}us " +
                  " ".join(f"{name}={statistics.median(ratios[name]):.4f}x/{row['candidate_median_us'][name]:.2f}us"
                           for name in enabled_candidates), flush=True)
            write_json(output, CURRENT_RESULT)

    for name in enabled_candidates:
        score, load_speeds = aggregate_score(CURRENT_RESULT["shapes"], name)
        CURRENT_RESULT["scores"][name] = {
            "six_load_geomean_speedup": score,
            "load_speedups": load_speeds,
            "bootstrap_95": bootstrap_ci(CURRENT_RESULT["shapes"], name),
        }
    comparisons = {}
    for reference_arm in ("incumbent", "aa_control", "control"):
        if "candidate" in enabled_candidates and reference_arm in enabled_candidates and reference_arm != "candidate":
            comparisons[f"candidate_vs_{reference_arm}"] = direct_arm_comparison(
                CURRENT_RESULT["shapes"], "candidate", reference_arm)
    CURRENT_RESULT["paired_comparisons"] = comparisons
    CURRENT_RESULT["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    CURRENT_RESULT["elapsed_seconds"] = time.monotonic() - start
    CURRENT_RESULT["official_score"] = None
    CURRENT_RESULT["official_okc_run"] = False
    write_json(output, CURRENT_RESULT)
    print("summary:", json.dumps(CURRENT_RESULT["scores"], sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
