"""Collect order-swapped H200 samples and apply the reconstructed OKC estimator.

This is an off-board diagnostic. The private judge's timing calibration and
confidence interval are not reproduced by this script.
"""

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

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

torch = None
reference = None
event_time_us = None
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
LAYERS = ("qkv_gate", "o", "pooler", "unpooler", "router")
L2_FLUSH_BYTES = 1024 * 1024 * 1024

OFFICIAL_REFERENCE_JOB = "1adad13d7d3447a9"
OFFICIAL_REFERENCE_SCORE = 1.5845748341488002
OFFICIAL_REFERENCE_CANDIDATE_SHA256_LF = (
    "12dca23f6ba700e199f8d6d75935559138aabcd7f8a4fcc7d4f83f1b8fd41523"
)
OFFICIAL_BASELINE_SHA256_LF = (
    "39f52ea5b65505958aa9dee9c8129dd394cbba4e670046f862b5a88ce91a0574"
)
OFFICIAL_BASELINE_US = 4830.8
DEFAULT_REPETITIONS_PER_ARM = 60
DEFAULT_CALIBRATION_REPETITIONS = 40
DEFAULT_CALIBRATION_REFERENCE = "profiles/judge_official_best_1adad13d7d3447a9.json"


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_lf_normalized(path: pathlib.Path) -> str:
    content = path.read_bytes().replace(bytes((13, 10)), bytes((10,)))
    return hashlib.sha256(content).hexdigest()


def import_file(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_json(path: pathlib.Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def paired_shape_estimate(baseline_ns, candidate_ns, overhead_ns):
    if len(baseline_ns) != len(candidate_ns) or len(baseline_ns) % 2:
        raise ValueError("paired estimator requires equal, even raw sample counts")
    if any(x <= overhead_ns for x in (*baseline_ns, *candidate_ns)):
        raise ValueError("calibration overhead is not below every raw timing")
    ratios = [(b - overhead_ns) / (c - overhead_ns)
              for b, c in zip(baseline_ns, candidate_ns)]
    pair_geomeans = [math.sqrt(ratios[i] * ratios[i + 1])
                     for i in range(0, len(ratios), 2)]
    speedup = statistics.median(pair_geomeans)
    baseline_effective_ns = statistics.median(baseline_ns) - overhead_ns
    candidate_effective_ns = baseline_effective_ns / speedup
    return {
        "paired_speedup": speedup,
        "baseline_effective_ns": baseline_effective_ns,
        "candidate_effective_ns": candidate_effective_ns,
        "raw_adjusted_ratios": ratios,
        "adjacent_pair_geomeans": pair_geomeans,
    }


def aggregate_official_shape_formula(rows, cases):
    by_key = {(row["m"], row["layer"]): row for row in rows}
    cases_by_key = {(int(case["m"]), case["layer"]): case for case in cases}
    per_load = {}
    for load_name, m in LOADS:
        base_total = 0.0
        candidate_total = 0.0
        for layer in LAYERS:
            key = (m, layer)
            row = by_key[key]
            weight = int(cases_by_key[key]["weight"])
            base_total += weight * row["baseline_effective_ns"]
            candidate_total += weight * row["candidate_effective_ns"]
        per_load[load_name] = base_total / candidate_total
    score = math.exp(sum(math.log(value) for value in per_load.values()) / len(per_load))
    return score, per_load


def make_graph(fn, data):
    # Match the existing Daytona preparation path: eager initialize, warm, capture.
    fn(data)
    fn(data)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn(data)
    torch.cuda.synchronize()
    return graph, output


def check_case(name, module, state, data, weights):
    try:
        value = module.kernel_fn(data, state)
        passed, detail = reference.check_implementation(data, value, weights)
        return {"name": name, "passed": bool(passed), "detail": detail}
    except Exception as exc:
        return {"name": name, "passed": False,
                "detail": f"{type(exc).__name__}: {exc}"}


def check_output(name, data, value, weights):
    try:
        passed, detail = reference.check_implementation(data, value, weights)
        return {"name": name, "passed": bool(passed), "detail": detail}
    except Exception as exc:
        return {"name": name, "passed": False,
                "detail": f"{type(exc).__name__}: {exc}"}


def run_correctness(name, module, state, weights, scored_cases):
    cases = [(m, layer, dist, "extended") for m, layer, dist in EXTENDED_CASES]
    cases.extend((int(case["m"]), case["layer"], "normal", "scored")
                 for case in scored_cases)
    results = []
    for index, (m, layer, dist, kind) in enumerate(cases):
        seed = 20261103 + index * 37 + (0 if kind == "extended" else 19000)
        data = reference.generate_input(m, layer, seed=seed, dist=dist, device="cuda")
        result = check_case(name, module, state, data, weights)
        result.update({"m": m, "layer": layer, "kind": kind})
        results.append(result)
        print(f"correctness {name} {kind} m={m} {layer}: {result['passed']} "
              f"{result['detail']}", flush=True)
        if not result["passed"]:
            break
    return results


def calibrate_proxy_ns(repetitions):
    """Measure a local sleep-graph replay proxy, not the private judge gate."""
    one = torch.cuda.CUDAGraph()
    with torch.cuda.graph(one):
        torch.cuda._sleep(1)
    two = torch.cuda.CUDAGraph()
    with torch.cuda.graph(two):
        torch.cuda._sleep(1)
        torch.cuda._sleep(1)
    singles_ns, doubles_ns = [], []
    for _ in range(repetitions):
        singles_ns.append(event_time_us(one, None, None) * 1000.0)
        doubles_ns.append(event_time_us(two, None, None) * 1000.0)
    overhead_ns = (2.0 * statistics.median(singles_ns)
                   - statistics.median(doubles_ns))
    if overhead_ns <= 0:
        raise ValueError(f"non-positive same-session calibration proxy: {overhead_ns} ns")
    return overhead_ns, singles_ns, doubles_ns


def main() -> int:
    global torch, reference, event_time_us
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", default="submission.keell0renz_standalone.py")
    parser.add_argument("--baseline-contract", default="baseline.py")
    parser.add_argument("--output", default="daytona_judge_pairs.json")
    parser.add_argument("--repetitions-per-arm", type=int,
                        default=DEFAULT_REPETITIONS_PER_ARM,
                        help="must be even; archived official results contain 60 raw samples per arm")
    parser.add_argument("--calibration-repetitions", type=int,
                        default=DEFAULT_CALIBRATION_REPETITIONS)
    parser.add_argument("--calibration-reference", default=DEFAULT_CALIBRATION_REFERENCE,
                        help="archived official profile supplying per-shape overhead; local proxy remains diagnostic")
    parser.add_argument("--container-image", default=None,
                        help="container image digest supplied by the Daytona wrapper")
    args = parser.parse_args()
    if args.repetitions_per_arm < 2 or args.repetitions_per_arm % 2:
        parser.error("--repetitions-per-arm must be positive and even")
    if args.calibration_repetitions < 10:
        parser.error("--calibration-repetitions must be at least 10")

    import torch as torch_module
    import reference as reference_module
    from tools.daytona_full_benchmark import event_time_us as event_time_function
    torch = torch_module
    reference = reference_module
    event_time_us = event_time_function

    candidate_path = (ROOT / args.candidate).resolve()
    baseline_path = (ROOT / args.baseline_contract).resolve()
    output_path = pathlib.Path(args.output).resolve()
    if not candidate_path.is_relative_to(ROOT) or not candidate_path.is_file():
        parser.error("candidate must be an existing file inside the repository")
    if not baseline_path.is_relative_to(ROOT) or not baseline_path.is_file():
        parser.error("baseline contract must be an existing file inside the repository")

    case_path = ROOT / "profiles" / "okc_muse_bf16_proj_benchmarks.json"
    cases = json.loads(case_path.read_text(encoding="utf-8-sig"))
    expected = {(m, layer) for _, m in LOADS for layer in LAYERS}
    observed = {(int(case["m"]), case["layer"]) for case in cases}
    if len(cases) != 30 or observed != expected or any(int(c["weight"]) != 62 for c in cases):
        raise RuntimeError("benchmark file does not match the audited 30-shape, weight-62 contract")
    calibration_path = (ROOT / args.calibration_reference).resolve()
    if not calibration_path.is_relative_to(ROOT) or not calibration_path.is_file():
        parser.error("calibration reference must be an existing file inside the repository")
    calibration_profile = json.loads(calibration_path.read_text(encoding="utf-8-sig"))
    calibration_by_shape = {
        (int(row["case"]["m"]), row["case"]["layer"]):
            float(row["replay_overhead"]["overhead_ns"])
        for row in calibration_profile.get("benchmarks", [])
    }
    if set(calibration_by_shape) != expected or any(value <= 0 for value in calibration_by_shape.values()):
        raise RuntimeError("calibration profile does not provide positive overhead for all 30 scored shapes")

    result = {
        "kind": "offboard_judge_estimator_reconstruction",
        "official_okc_run": False,
        "official_score": None,
        "leaderboard_delta": None,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "official_reference": {
            "job_id": OFFICIAL_REFERENCE_JOB,
            "score": OFFICIAL_REFERENCE_SCORE,
            "baseline_us": OFFICIAL_BASELINE_US,
            "candidate_source_sha256_lf_normalized": OFFICIAL_REFERENCE_CANDIDATE_SHA256_LF,
            "baseline_source_sha256_lf_normalized": OFFICIAL_BASELINE_SHA256_LF,
            "candidate_source_matches": (
                sha256_lf_normalized(candidate_path)
                == OFFICIAL_REFERENCE_CANDIDATE_SHA256_LF
            ),
            "baseline_source_matches": (
                sha256_lf_normalized(baseline_path) == OFFICIAL_BASELINE_SHA256_LF
            ),
            "purpose": "archived reference only; this Daytona result is not a leaderboard delta",
        },
        "estimator_policy": {
            "raw_samples_per_arm": args.repetitions_per_arm,
            "opposite_order_pair_count": args.repetitions_per_arm // 2,
            "order_policy": "adjacent samples use opposite baseline/candidate order; block starting direction is seeded per shape",
            "shape_speedup": "median of adjacent geometric means of overhead-adjusted sample ratios",
            "aggregate": "weight-adjusted latency sums per load, then geometric mean of six load ratios",
            "score_us": "fixed audited nominal baseline_us divided by reconstructed speedup",
            "official_confidence_interval": None,
            "confidence_interval_note": "private judge interval algorithm is not reconstructed",
        },
        "calibration": {
            "method_used_for_estimator": "per-shape overhead from an archived official result",
            "official_source_job": calibration_profile.get("job_id"),
            "official_source_profile": str(calibration_path.relative_to(ROOT)),
            "official_source_profile_sha256": sha256(calibration_path),
            "official_reference_image": calibration_profile.get("summary", {}).get("evaluator", {}).get("image"),
            "same_session_diagnostic_method": "2*median(single torch.cuda._sleep(1) graph replay)-median(double graph replay)",
            "repetitions": args.calibration_repetitions,
            "status": "historical judge calibration used; current-run calibration remains unverified",
            "limitation": "the archived official overhead may differ from this H200 session; local sleep-graph calibration is recorded but not substituted because its first run exceeded measured arm times",
        },
        "timing_policy": {
            "timer": "CUDA events around one captured graph replay",
            "l2_flush_bytes": L2_FLUSH_BYTES,
            "flush_outside_event_interval": True,
            "fresh_activation_per_ordered_sample": True,
            "correctness_checked_after_every_timed_arm": True,
            "capture_warmup": "two eager calls per arm and shape; exact judge warmup count is unknown",
        },
        "source_hashes": {
            "candidate": sha256(candidate_path),
            "baseline_contract": sha256(baseline_path),
            "reference": sha256(ROOT / "reference.py"),
            "benchmark_cases": sha256(case_path),
            "calibration_reference": sha256(calibration_path),
            "collector": sha256(pathlib.Path(__file__).resolve()),
        },
        "source_hashes_lf_normalized": {
            "candidate": sha256_lf_normalized(candidate_path),
            "baseline_contract": sha256_lf_normalized(baseline_path),
            "reference": sha256_lf_normalized(ROOT / "reference.py"),
            "benchmark_cases": sha256_lf_normalized(case_path),
            "calibration_reference": sha256_lf_normalized(calibration_path),
            "collector": sha256_lf_normalized(pathlib.Path(__file__).resolve()),
        },
        "source_files": {
            "candidate": str(candidate_path.relative_to(ROOT)),
            "baseline_contract": str(baseline_path.relative_to(ROOT)),
        },
        "environment": {},
        "correctness": {},
        "shapes": [],
        "scores": {},
        "replay_correctness": {"checked": 0, "passed": 0, "failures": []},
    }
    write_json(output_path, result)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        gpu = torch.cuda.get_device_properties(0)
        result["environment"] = {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "capability": torch.cuda.get_device_capability(0),
            "gpu_total_memory_bytes": gpu.total_memory,
            "container_image": args.container_image,
        }
        if "H200" not in result["environment"]["gpu"]:
            raise RuntimeError("refusing to run: this is not an H200")

        started = time.monotonic()
        weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
        baseline = import_file("okc_judge_pairs_baseline", baseline_path)
        candidate = import_file("okc_judge_pairs_candidate", candidate_path)
        modules = {"baseline": baseline, "candidate": candidate}
        states = {}
        for name, module in modules.items():
            prepare_started = time.monotonic()
            states[name] = module.prepare(weights)
            result.setdefault("prepare_seconds", {})[name] = time.monotonic() - prepare_started
            print(f"prepare_done {name} {result['prepare_seconds'][name]:.2f}s", flush=True)

        result["correctness"] = {}
        for name, module in modules.items():
            checks = run_correctness(name, module, states[name], weights, cases)
            passed = len(checks) == len(EXTENDED_CASES) + len(cases) and all(
                check["passed"] for check in checks)
            result["correctness"][name] = {"passed": passed, "checks": checks}
            write_json(output_path, result)
            if not passed:
                raise RuntimeError(f"{name} correctness gate failed")

        flush = torch.empty((L2_FLUSH_BYTES // 4,), dtype=torch.float32, device="cuda")
        flush.uniform_(-1.0, 1.0)
        flush = flush.view(-1, 1024)
        sink = torch.empty((1024,), dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        scored_cases = {(int(case["m"]), case["layer"]): case for case in cases}

        for load_name, m in LOADS:
            for layer in LAYERS:
                case = scored_cases[(m, layer)]
                case_seed = int(case["seed"])
                initial = reference.generate_input(
                    m, layer, seed=case_seed, dist="normal", device="cuda")
                inputs = {
                    name: {"x": initial["x"].clone(), "config": dict(initial["config"])}
                    for name in modules
                }
                graphs, outputs = {}, {}
                for name, module in modules.items():
                    fn = lambda _data=None, name=name: modules[name].kernel_fn(
                        inputs[name], states[name])
                    graphs[name], outputs[name] = make_graph(fn, inputs[name])

                overhead_proxy_ns, one_ns, two_ns = calibrate_proxy_ns(
                    args.calibration_repetitions)
                overhead_ns = calibration_by_shape[(m, layer)]
                baseline_samples_ns, candidate_samples_ns = [], []
                order_rng = random.Random(case_seed ^ 0x5EED2026)
                for sample_index in range(args.repetitions_per_arm):
                    pair_index, pair_side = divmod(sample_index, 2)
                    first_is_baseline = bool(order_rng.getrandbits(1))
                    if pair_side:
                        first_is_baseline = not first_is_baseline
                    order = (("baseline", "candidate") if first_is_baseline
                             else ("candidate", "baseline"))
                    fresh = reference.generate_input(
                        m, layer,
                        seed=case_seed * 1_000_003 + sample_index * 97 + 20261102,
                        dist="normal", device="cuda")
                    for name in modules:
                        inputs[name]["x"].copy_(fresh["x"])
                    for name in order:
                        elapsed_ns = event_time_us(graphs[name], flush, sink) * 1000.0
                        if name == "baseline":
                            baseline_samples_ns.append(elapsed_ns)
                        else:
                            candidate_samples_ns.append(elapsed_ns)
                        checked = check_output(name, inputs[name], outputs[name], weights)
                        result["replay_correctness"]["checked"] += 1
                        if checked["passed"]:
                            result["replay_correctness"]["passed"] += 1
                        else:
                            result["replay_correctness"]["failures"].append({
                                "m": m, "layer": layer, "sample": sample_index,
                                **checked,
                            })
                        if not checked["passed"]:
                            write_json(output_path, result)
                            raise RuntimeError(
                                f"timed replay correctness failed at {layer}:{m} "
                                f"sample {sample_index} arm {name}: {checked['detail']}")
                    if sample_index % 10 == 9:
                        result["partial_shape"] = {
                            "load": load_name, "m": m, "layer": layer,
                            "overhead_ns_used": overhead_ns,
                            "overhead_proxy_ns": overhead_proxy_ns,
                            "calibration_single_ns": one_ns,
                            "calibration_double_ns": two_ns,
                            "baseline_runs_ns": baseline_samples_ns,
                            "candidate_runs_ns": candidate_samples_ns,
                        }
                        write_json(output_path, result)
                        print(f"timing {layer}:{m} samples={sample_index + 1}/"
                              f"{args.repetitions_per_arm} overhead_proxy={overhead_ns:.1f}ns",
                              flush=True)

                estimate = paired_shape_estimate(
                    baseline_samples_ns, candidate_samples_ns, overhead_ns)
                row = {
                    "load": load_name,
                    "m": m,
                    "layer": layer,
                    "weight": int(case["weight"]),
                    "seed": case_seed,
                    "overhead_ns_used": overhead_ns,
                    "same_session_overhead_proxy_ns": overhead_proxy_ns,
                    "calibration_single_ns": one_ns,
                    "calibration_double_ns": two_ns,
                    "baseline_runs_ns": baseline_samples_ns,
                    "candidate_runs_ns": candidate_samples_ns,
                    **estimate,
                }
                result["shapes"].append(row)
                result.pop("partial_shape", None)
                write_json(output_path, result)
                print(f"timed {layer}:{m} reconstructed={estimate['paired_speedup']:.6f}x",
                      flush=True)

        score, load_speeds = aggregate_official_shape_formula(result["shapes"], cases)
        result["scores"] = {
            "reconstructed_offboard_speedup": score,
            "reconstructed_offboard_score_us": OFFICIAL_BASELINE_US / score,
            "load_speedups": load_speeds,
            "comparison_to_archived_official_best_pct":
                100.0 * (score / OFFICIAL_REFERENCE_SCORE - 1.0),
            "interpretation": "offboard estimator reconstruction; not an OKC score or leaderboard delta",
        }
        result["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        result["elapsed_seconds"] = time.monotonic() - started
        write_json(output_path, result)
        print("summary:", json.dumps(result["scores"], sort_keys=True), flush=True)
        return 0
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        result["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        result["official_score"] = None
        result["leaderboard_delta"] = None
        write_json(output_path, result)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
