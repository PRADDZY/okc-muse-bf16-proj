"""Off-board 30-shape H200 benchmark against the SGLang contract adapter."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import itertools
import json
import math
import pathlib
import random
import statistics
import sys
import time
import traceback

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import reference
from tools.daytona_benchmark_helpers import (
    ag_plan_activation_gate,
    balanced_arm_orders,
    unchanged_rq128_gate,
    rq_variant_names,
    classify_raw_comparison,
    classify_target_screen,
    compare_manifest_arms,
    dispatch_state_snapshot,
    ensure_workspace_capacity,
    effective_manifest,
    freeze_dispatch_state,
    jsonable,
    module_route_selector_snapshot,
    paired_ratio_summary,
    primitive_call_arguments,
    project_overhead_samples,
    record_replay_correctness,
    confidence_interval_within_bounds,
    cutlass_pooler256_activation_gate,
    pooler128_gq_activation_gate,
    qkv256_gqx_activation_gate,
    qkv128_gqx_activation_gate,
    unpooler256_ans_activation_gate,
    required_enabled_arm,
    required_enabled_arms,
    rs128_activation_gate,
    validate_screening_runner_options,
    validity_summary,
)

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
SCREEN_CASES = tuple(f"{layer}:{m}" for _, m in LOADS for layer in LAYERS)
L2_FLUSH_BYTES = 1024 * 1024 * 1024
PAIRED_REPETITIONS = 120
OVERHEAD_CALIBRATION_REPETITIONS = 60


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


def current_plan_configs(state, records):
    """Describe active plans using configs captured when each plan was built."""
    result = {}
    if not isinstance(state, dict):
        return result
    for (layer, m), plan in state.get("klarge_plans", {}).items():
        try:
            mode = plan[0]
            config = records.get(id(plan[2]))
        except (IndexError, TypeError):
            mode, config = None, None
        result[f"{layer}:{m}"] = {
            "mode": mode,
            "config": dict(config) if config is not None else None,
            "introspectable": config is not None,
        }
    return result


def freeze_arm_to_reference(reference_state, reference_records, target_state,
                            target_records, preserve_keys=None):
    """Rebuild local plans, then copy the reference's complete dispatch state."""
    rebuilt = []
    reference_plans = reference_state.get("klarge_plans", {})
    target_plans = target_state.get("klarge_plans", {})
    target_lt = target_state.get("klarge_lt")
    for key, reference_plan in reference_plans.items():
        if key not in target_plans or target_lt is None:
            continue
        config = reference_records.get(id(reference_plan[2]))
        if config is None:
            continue
        layer, m = key
        if layer not in target_state.get("raw", {}):
            continue
        n, k = target_state["raw"][layer].shape
        mode = reference_plan[0]
        target_plans[key] = target_lt.plan(mode, m, n, k, dict(config))
        target_records[id(target_plans[key][2])] = dict(config)
        rebuilt.append(f"{layer}:{m}")

    def allocate_workspace(required, existing):
        raw_weights = target_state.get("raw", {})
        exemplar = next(iter(raw_weights.values()), None)
        device = (existing.device if existing is not None
                  else exemplar.device if exemplar is not None else "cuda")
        return torch.empty((required,), device=device, dtype=torch.uint8)

    workspace = (ensure_workspace_capacity(target_lt, allocate_workspace)
                 if target_lt is not None else {"available": False})
    selection = freeze_dispatch_state(
        reference_state, target_state, preserve_keys=preserve_keys)
    return {"plan_rebuilds": rebuilt, "workspace": workspace, "selection": selection}


def make_dispatch_manifest(name, module, state, plan_records, source_path,
                           source_hash, dispatch_trace):
    wrapper_code = getattr(module.kernel_fn, "__code__", None)
    wrapper = {
        "name": getattr(module.kernel_fn, "__name__", type(module.kernel_fn).__name__),
        "first_line": getattr(wrapper_code, "co_firstlineno", None),
        "code_sha256": (hashlib.sha256(wrapper_code.co_code).hexdigest()
                        if wrapper_code is not None else None),
    }
    source = {"file": source_path.name, "sha256": source_hash}
    selection = dispatch_state_snapshot(state)
    selection["__module_route_selectors__"] = module_route_selector_snapshot(module)
    manifest = effective_manifest(
        source,
        wrapper,
        selection,
        current_plan_configs(state, plan_records),
        dispatch_trace,
    )
    attestor = getattr(module, "dispatch_attestation", None)
    if callable(attestor):
        manifest["effective"]["source_dispatch_attestation"] = jsonable(
            attestor(state, dispatch_trace))
    return manifest


def external_composite_dispatch_gate(module, dispatch_trace):
    """Require the pinned composite table and each observed correctness route."""
    expected_commit = "8e30e1be994db4310794b8d04e90d18d895deb84"
    expected_source_hash = "922da8e54073b2836610d2832e06cf694dba691362dfc9969fc2e50c108c591b"
    failures = []
    if getattr(module, "EXTERNAL_COMPOSITE_ID", None) != f"keell0renz@{expected_commit}":
        failures.append("unexpected_composite_id")
    if getattr(module, "UPSTREAM_SOURCE_SHA256", None) != expected_source_hash:
        failures.append("upstream_source_hash_mismatch")
    route_table = getattr(module, "SCORING_ROUTE_TABLE", None)
    if not isinstance(route_table, dict) or len(route_table) != len(LOADS) * len(LAYERS):
        failures.append("scored_route_table_missing_or_incomplete")
        route_table = {}

    expected_cases = len(EXTENDED_CASES) + len(LOADS) * len(LAYERS)
    if len(dispatch_trace) != expected_cases:
        failures.append(f"correctness_dispatch_coverage_{len(dispatch_trace)}_of_{expected_cases}")
    scored_seen = set()
    mismatches = []
    for test_key, entry in dispatch_trace.items():
        try:
            kind, m_text, layer, _dist = test_key.split(":", 3)
            m = int(m_text)
        except (AttributeError, TypeError, ValueError):
            mismatches.append({"test": test_key, "reason": "malformed_test_key"})
            continue
        if not isinstance(entry, dict):
            mismatches.append({"test": test_key, "reason": "missing_source_route_trace"})
            continue
        actual = entry.get("source_route")
        expected = route_table.get(f"{layer}:{m}", "chenwainuo")
        if not isinstance(actual, dict) or actual.get("route") != expected:
            mismatches.append({"test": test_key, "expected": expected, "actual": actual})
        if kind == "scored":
            scored_seen.add((m, layer))
    required_scored = {(m, layer) for _, m in LOADS for layer in LAYERS}
    missing_scored = sorted(required_scored - scored_seen)
    if missing_scored:
        failures.append("scored_dispatch_coverage_incomplete")
    if mismatches:
        failures.append("observed_route_mismatch")
    return {
        "required": True,
        "passed": not failures,
        "failures": failures,
        "composite_id": getattr(module, "EXTERNAL_COMPOSITE_ID", None),
        "upstream_source_sha256": getattr(module, "UPSTREAM_SOURCE_SHA256", None),
        "correctness_dispatches": len(dispatch_trace),
        "required_correctness_dispatches": expected_cases,
        "scored_shapes_observed": len(scored_seen),
        "required_scored_shapes": len(required_scored),
        "missing_scored_shapes": [f"{layer}:{m}" for m, layer in missing_scored],
        "route_mismatches": mismatches,
    }


def comparison_projection_validity(shape_rows, first_arm, second_arm):
    invalid_shapes = []
    for row in shape_rows:
        by_arm = row.get("arm_adjusted_validity", {})
        bad = [name for name in (first_arm, second_arm)
               if not by_arm.get(name, {}).get("valid", False)]
        if bad:
            invalid_shapes.append({
                "m": row["m"],
                "layer": row["layer"],
                "invalid_arms": bad,
                "reasons": {name: by_arm[name].get("reason") for name in bad},
            })
    return {"valid": not invalid_shapes, "invalid_shapes": invalid_shapes}


def trace_dispatch_call(module, fn, data, state):
    """Record module-local route dispatch calls made by one kernel_fn call."""
    calls = []
    root_frame_id = None
    code = getattr(fn, "__code__", None)

    def profiler(frame, event, arg):
        nonlocal root_frame_id
        if event == "call":
            if root_frame_id is None and frame.f_code is code:
                root_frame_id = id(frame)
            if root_frame_id is None or frame.f_globals is not module.__dict__:
                return
            function_name = frame.f_code.co_name
            lowered = function_name.lower()
            nested_kernel_fn = function_name == "kernel_fn" and id(frame) != root_frame_id
            if not nested_kernel_fn and not any(
                    token in lowered for token in ("run", "route", "choice", "dispatch", "rqcall")):
                return
            argument_count = frame.f_code.co_argcount + frame.f_code.co_kwonlyargcount
            argument_names = frame.f_code.co_varnames[:argument_count]
            calls.append({
                "function": "nested_kernel_fn" if nested_kernel_fn else function_name,
                "code_sha256": hashlib.sha256(frame.f_code.co_code).hexdigest(),
                "arguments": primitive_call_arguments({
                    name: frame.f_locals[name]
                    for name in argument_names if name in frame.f_locals
                }),
            })
        elif event == "return" and root_frame_id == id(frame):
            root_frame_id = None

    previous = sys.getprofile()
    sys.setprofile(profiler)
    try:
        result = fn(data, state)
    finally:
        sys.setprofile(previous)
    return result, calls


def run_correctness(name, module, state, weights, output, dispatch_trace=None):
    results = []
    cases = [(m, layer, dist, "extended") for m, layer, dist in EXTENDED_CASES]
    scored = [(m, layer, "normal", "scored")
              for _, m in LOADS for layer in LAYERS]
    for index, (m, layer, dist, kind) in enumerate(cases + scored):
        seed = 20261030 + index * 31 + (0 if kind == "extended" else 17000)
        data = reference.generate_input(m, layer, seed=seed, dist=dist, device="cuda")
        try:
            value, calls = trace_dispatch_call(module, module.kernel_fn, data, state)
            if dispatch_trace is not None:
                trace_key = f"{kind}:{m}:{layer}:{dist}"
                route_reader = getattr(module, "last_dispatch_route", None)
                observed_route = route_reader() if callable(route_reader) else None
                dispatch_trace[trace_key] = (
                    {"python_calls": calls, "source_route": observed_route}
                    if observed_route is not None else calls
                )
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


def bootstrap_ci(shape_rows, candidate_name, samples=1000,
                 ratio_key="paired_ratios", baseline_key="baseline_median_us"):
    rng = random.Random(20261030)
    estimates = []
    for _ in range(samples):
        rows = []
        for row in shape_rows:
            ratios = row[ratio_key][candidate_name]
            resampled = [rng.choice(ratios) for _ in ratios]
            ratio = statistics.median(resampled)
            baseline = row[baseline_key]
            rows.append({"m": row["m"], "layer": row["layer"],
                         "baseline_median_us": baseline,
                         "candidate_median_us": {candidate_name: baseline / ratio}})
        estimates.append(aggregate_score(rows, candidate_name)[0])
    estimates.sort()
    return {"low_95": estimates[int(0.025 * (samples - 1))],
            "high_95": estimates[int(0.975 * (samples - 1))], "resamples": samples}


def direct_arm_comparison(shape_rows, faster_arm, reference_arm, samples=2000,
                          sample_key="arm_raw_samples_us"):
    """Paired bootstrap of the six-load ratio using the requested sample set."""
    def score(draws=None):
        per_shape = {}
        for row in shape_rows:
            key = (row["m"], row["layer"])
            fast = row[sample_key][faster_arm]
            ref = row[sample_key][reference_arm]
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
            count = len(row[sample_key][faster_arm])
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
    parser.add_argument("--incumbent", default="submission.keell0renz_standalone.py")
    parser.add_argument("--require-ag-plan", default=None, help="require layer:m:mode AG plan and observed call")
    parser.add_argument("--baseline-contract", default="baseline.py", help="baseline source; alternatives are diagnostic only")
    parser.add_argument("--candidate", default="submission.router_cluster8.py",
                        help="candidate Python file in the project root")
    parser.add_argument("--screen-case", choices=SCREEN_CASES, default=None,
                        help="run a 39-case correctness-gated, one-shape paired screen instead of the 30-shape score")
    parser.add_argument("--screen-repetitions", type=int, default=20,
                        help="balanced paired graph replays for --screen-case (default: 20)")
    parser.add_argument("--control", default=None,
                        help="optional prior candidate to time in the same H200 session")
    parser.add_argument("--source-dependency", action="append", default=[],
                        help="additional source file required by candidate/control; recorded in the result hashes")
    parser.add_argument("--aa-control", action="store_true",
                        help="prepare and time the candidate source a second time as an A/A control")
    parser.add_argument("--independent-composite", action="store_true",
                        help="benchmark a pinned external composite without freezing it to incumbent selectors")
    parser.add_argument("--independent-candidate", action="store_true",
                        help="time a standalone candidate against SGLang/A-A when incumbent co-loading has a route failure")
    parser.add_argument("--freeze-to-incumbent", action="store_true",
                        help="rebuild candidate cuBLASLt plans using the incumbent's selected configurations")
    parser.add_argument("--require-unchanged-rq128", action="store_true", help="require matching incumbent M128 RQ routes")
    parser.add_argument("--require-rs128-routes", action="store_true",
                        help="block timing unless all three RS128 M=128 routes are registered and observed")
    parser.add_argument("--require-cutlass-pooler256", action="store_true",
                        help="block timing unless CUTLASS runs for the scored pooler M=256 case")
    parser.add_argument("--require-qkv256-gqx", action="store_true",
                        help="block timing unless the declared GQX route runs for scored qkv_gate M=256")
    parser.add_argument("--require-pooler128-gq", action="store_true",
                        help="block timing unless the declared GQ route runs for scored pooler M=128")
    parser.add_argument("--require-qkv128-gqx", action="store_true",
                        help="block timing unless the declared GQX route runs for scored qkv_gate M=128")
    parser.add_argument("--require-unpooler256-ans", action="store_true",
                        help="block timing unless the declared fused ANS route runs for unpooler M=256")
    args = parser.parse_args()
    if args.screen_case and not args.aa_control:
        parser.error("--screen-case requires --aa-control")
    if args.screen_case and args.screen_repetitions < 6:
        parser.error("--screen-repetitions must be at least 6 for a balanced three-arm screen")
    if args.screen_case and (args.independent_candidate or args.independent_composite):
        parser.error("--screen-case requires the incumbent, candidate, and A/A comparison arms")
    if args.independent_composite and not args.aa_control:
        parser.error("--independent-composite requires --aa-control")
    if args.independent_composite and args.freeze_to_incumbent:
        parser.error("--independent-composite cannot freeze its nested external state to the incumbent")
    if args.independent_candidate and not args.aa_control:
        parser.error("--independent-candidate requires --aa-control")
    if args.independent_candidate and args.freeze_to_incumbent:
        parser.error("--independent-candidate cannot freeze the candidate to the incumbent")
    if args.independent_candidate and args.independent_composite:
        parser.error("choose only one independent candidate mode")
    try:
        validate_screening_runner_options(
            args.require_rs128_routes, args.require_cutlass_pooler256,
            args.aa_control, args.freeze_to_incumbent,
            require_qkv256_gqx=args.require_qkv256_gqx,
            require_pooler128_gq=args.require_pooler128_gq,
            require_qkv128_gqx=args.require_qkv128_gqx,
            require_unpooler256_ans=args.require_unpooler256_ans)
    except ValueError as exc:
        parser.error(str(exc))
    output = pathlib.Path(args.output)
    CURRENT_RESULT = {
        "kind": ("offboard_daytona_h200_target_screen" if args.screen_case
                  else "offboard_daytona_h200_full_benchmark"),
        "official_okc_run": False,
        "official_score": None,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_hashes": {},
        "source_files": {},
        "environment": {},
        "correctness": {},
        "shapes": [],
        "scores": {},
        "timing_policy": {
            "primary_measurement": "same-session raw CUDA graph replay timing",
            "overhead_adjustment": "archived official overhead is a sensitivity projection, not a Daytona calibration",
            "nonpositive_projection": "invalidates the shape and any dependent score/comparison",
            "clamp_adjusted_timing": False,
            "paired_repetitions_per_shape": (args.screen_repetitions if args.screen_case
                                              else PAIRED_REPETITIONS),
            "arm_order": "balanced permutations of all timed arms",
            "l2_flush_bytes": L2_FLUSH_BYTES,
        },
        "notes": [
            "SGLang arm imports and runs the bundled official baseline.py implementation.",
            "This Daytona measurement is development-only and is not an OKC score or leaderboard result.",
            "Every timed pair receives fresh activations from the public benchmark case seed; repetition seed derivation is local because the judge's derivation is private.",
            "Per replay, a 1 GiB read reduction flushes L2; each baseline/candidate/A-A comparison uses identical activation contents.",
            "The judge's private estimator remains unknown; archived official overhead-adjusted score is a local projection, same-session calibration is diagnostic, and values are never clamped.",
        ],
    }
    baseline_path = ROOT / args.baseline_contract
    if args.baseline_contract != "baseline.py":
        CURRENT_RESULT["notes"][0] = "Alternative torch F.linear diagnostic baseline; not official SGLang benchmark results."
    source_paths = {
        "submission": ROOT / args.incumbent,
        "candidate": ROOT / args.candidate,
        "baseline_contract": baseline_path,
        "reference_oracle": ROOT / "reference.py",
        "benchmark_cases": ROOT / "profiles" / "okc_muse_bf16_proj_benchmarks.json",
        "benchmark_helpers": ROOT / "tools" / "daytona_benchmark_helpers.py",
        "overhead_reference": ROOT / "profiles" / "daytona_overhead_reference.json",
        "benchmark_harness": pathlib.Path(__file__).resolve(),
    }
    if args.control:
        source_paths["control"] = ROOT / args.control
    for index, dependency in enumerate(args.source_dependency):
        source_paths[f"source_dependency_{index}"] = ROOT / dependency
    if args.aa_control:
        source_paths["aa_control"] = ROOT / args.candidate
    if args.independent_composite:
        source_paths["external_upstream"] = ROOT / "third_party/keell0renz/muse_bf16_proj.py"
        source_paths["external_route_manifest"] = ROOT / "third_party/keell0renz/route_manifest.json"
        CURRENT_RESULT["notes"].append(
            "External composite selectors are validated from the pinned source and correctness-call route trace; "
            "candidate is intentionally not frozen to incumbent dispatch state. A/A reuses the candidate's prepared state. "
            "If the co-loaded incumbent fails an unrelated route, candidate correctness, route attestation, and A/A still gate timing."
        )
    if args.independent_candidate:
        CURRENT_RESULT["notes"].append(
            "Standalone-candidate mode keeps incumbent correctness as a diagnostic but requires only candidate and A/A correctness; "
            "the A/A state is frozen to the candidate, both are timed against the SGLang contract, and no cross-source gain is inferred "
            "when the incumbent route fails."
        )
    CURRENT_RESULT["source_hashes"] = {name: sha256(path) for name, path in source_paths.items()}
    CURRENT_RESULT["source_files"] = {name: path.name for name, path in source_paths.items()}
    gpu_query = torch.cuda.get_device_properties(0)
    CURRENT_RESULT["environment"] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "capability": torch.cuda.get_device_capability(0),
        "gpu_total_memory_bytes": gpu_query.total_memory,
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
    arms = {"sglang_contract": import_file("okc_daytona_baseline", baseline_path)}
    arm_states = {"sglang_contract": arms["sglang_contract"].prepare(weights)}
    arm_specs = [("incumbent", args.incumbent), ("candidate", args.candidate)]
    if args.control:
        arm_specs.append(("control", args.control))
    if args.aa_control:
        arm_specs.append(("aa_control", args.candidate))
    plan_records = {}
    for name, filename in arm_specs:
        if args.independent_composite and name == "aa_control":
            if "candidate" not in arm_states:
                CURRENT_RESULT.setdefault("prepare_errors", {})[name] = (
                    "candidate preparation failed; shared-state A/A arm was not available")
                arms[name] = arms["candidate"]
                plan_records[name] = plan_records.get("candidate", {})
                print("prepare_skipped aa_control: candidate preparation failed", flush=True)
                continue
            arms[name] = arms["candidate"]
            arm_states[name] = arm_states["candidate"]
            plan_records[name] = plan_records["candidate"]
            CURRENT_RESULT.setdefault("prepare_seconds", {})[name] = 0.0
            CURRENT_RESULT.setdefault("prepare_reused_from", {})[name] = "candidate"
            CURRENT_RESULT.setdefault("selected_choices", {})[name] = CURRENT_RESULT.get(
                "selected_choices", {}).get("candidate", [])
            print("prepare_reused aa_control: shared external candidate module/state", flush=True)
            continue
        print(f"prepare_start {name}", flush=True)
        module = import_file(f"okc_{name}", ROOT / filename)
        arms[name] = module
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

    freeze_records = {}
    if args.freeze_to_incumbent and "incumbent" in arm_states:
        for name, _ in arm_specs:
            if name == "incumbent" or name not in arm_states:
                continue
            preserve_keys = None
            if name == "candidate":
                treatments = arm_states[name].get("dispatch_treatments", {})
                if any(isinstance(item, dict)
                       and item.get("backend") == "route_portfolio"
                       for item in treatments.values()):
                    preserve_keys = {"combo_route_choices"}
            freeze_records[name] = freeze_arm_to_reference(
                arm_states["incumbent"], plan_records["incumbent"],
                arm_states[name], plan_records[name],
                preserve_keys=preserve_keys)
        print("freeze_to_incumbent applied after all arm preparation/tuning and local plan rebuilds", flush=True)

    if (args.aa_control and not args.independent_composite
            and "candidate" in arm_states and "aa_control" in arm_states):
        # The A/A arm must use the candidate's exact effective choices even
        # when independent preparation happened to tune differently.
        freeze_records["aa_control_from_candidate"] = freeze_arm_to_reference(
            arm_states["candidate"], plan_records["candidate"],
            arm_states["aa_control"], plan_records["aa_control"])
        print("froze A/A control to candidate dispatch after local plan rebuilds", flush=True)
    CURRENT_RESULT["dispatch_freeze"] = {
        "requested_to_incumbent": bool(args.freeze_to_incumbent),
        "aa_control_frozen_to_candidate": bool(args.aa_control and not args.independent_composite),
        "accounting": freeze_records,
    }
    CURRENT_RESULT["dispatch_selection_state"] = {}
    for name, _ in arm_specs:
        state = arm_states.get(name)
        if not isinstance(state, dict):
            continue
        snapshot = dispatch_state_snapshot(state)
        CURRENT_RESULT["dispatch_selection_state"][name] = jsonable(snapshot)
        choice = state.get("choice", {})
        CURRENT_RESULT.setdefault("selected_choices", {})[name] = [
            {"layer": layer, "m": m, "route": list(route)}
            for (layer, m), route in sorted(
                choice.items(), key=lambda item: (item[0][1], item[0][0]))
        ]

    enabled = ["sglang_contract"]
    dispatch_traces = {name: {} for name, _ in arm_specs}
    for name, _ in arm_specs:
        if name not in arm_states:
            CURRENT_RESULT["correctness"][name] = {"passed": False, "results": []}
            continue
        print(f"correctness_start {name}", flush=True)
        results = run_correctness(name, arms[name], arm_states[name], weights, output,
                                  dispatch_traces[name])
        passed = len(results) == len(EXTENDED_CASES) + len(LOADS) * len(LAYERS) and all(x["passed"] for x in results)
        CURRENT_RESULT["correctness"][name] = {"passed": passed, "results": results}
        if passed:
            enabled.append(name)
        else:
            print(f"timing_skipped {name}: correctness gate failed", flush=True)

    source_name_for_arm = {"incumbent": "submission"}
    source_name_for_arm.update({name: name for name, _ in arm_specs if name != "incumbent"})
    CURRENT_RESULT["dispatch_manifests"] = {}
    for name, _ in arm_specs:
        if name not in arm_states:
            continue
        source_name = source_name_for_arm[name]
        CURRENT_RESULT["dispatch_manifests"][name] = make_dispatch_manifest(
            name, arms[name], arm_states[name], plan_records[name],
            source_paths[source_name], CURRENT_RESULT["source_hashes"][source_name],
            dispatch_traces.get(name, {}))

    manifest_comparisons = {}
    manifest_gate_failures = []

    def compare_arms(left_name, right_name, label, required,
                     allow_declared_treatments=False):
        result = compare_manifest_arms(
            CURRENT_RESULT["dispatch_manifests"], left_name, right_name, required,
            allow_declared_treatments=allow_declared_treatments)
        manifest_comparisons[label] = result
        if result["manifest_missing"]:
            print(f"dispatch_manifest {label}: missing arms="
                  f"{json.dumps(result['manifest_missing'], sort_keys=True)}", flush=True)
            if result["blocked"]:
                manifest_gate_failures.append(label)
            return
        state_text = "equal" if result["equal"] else (
            "declared differences only" if result["undeclared_equal"] else "undeclared differences")
        print(f"dispatch_manifest {label}: {state_text}; "
              f"effective_differences={len(result['differences'])}; "
              f"undeclared_differences={len(result['undeclared_differences'])}",
              flush=True)
        if not result["equal"]:
            for difference in result["differences"]:
                print(f"dispatch_manifest_difference {label}: {json.dumps(difference, sort_keys=True)}",
                      flush=True)
        if result["declared_differences"]:
            print(f"dispatch_manifest_declared_treatment {label}: "
                  f"{json.dumps(result['declared_differences'], sort_keys=True)}", flush=True)
        if result["blocked"]:
            manifest_gate_failures.append(label)

    if args.aa_control:
        compare_arms("candidate", "aa_control", "candidate_vs_aa_control", required=True)
    if args.freeze_to_incumbent:
        compare_arms("incumbent", "candidate", "candidate_vs_incumbent", required=True,
                     allow_declared_treatments=True)
    if args.independent_composite:
        external_gates = {
            name: external_composite_dispatch_gate(arms[name], dispatch_traces.get(name, {}))
            for name in ("candidate", "aa_control")
            if name in arms
        }
        CURRENT_RESULT["external_composite_dispatch_gates"] = external_gates
        failed_external = [name for name, gate in external_gates.items() if not gate["passed"]]
        if failed_external:
            manifest_gate_failures.append("external_composite_dispatch_gate")
        CURRENT_RESULT["cross_source_manifest_comparison"] = {
            "compared": False,
            "reason": "different composite source; route attestation, candidate correctness, and paired timing are the gates",
        }
    CURRENT_RESULT["dispatch_manifest_comparisons"] = manifest_comparisons
    CURRENT_RESULT["dispatch_manifest_gate"] = {
        "passed": not manifest_gate_failures,
        "timing_allowed": not manifest_gate_failures,
        "failures": manifest_gate_failures,
        "missing_arms": {
            label: result["manifest_missing"]
            for label, result in manifest_comparisons.items()
            if result["manifest_missing"]
        },
    }
    required_arm_names = (["candidate"] if (args.independent_composite or args.independent_candidate)
                          else ["incumbent", "candidate"])
    if args.control:
        required_arm_names.append("control")
    if args.aa_control:
        required_arm_names.append("aa_control")
    required_correctness_gate = required_enabled_arms(required_arm_names, enabled)
    CURRENT_RESULT["required_correctness_arms_gate"] = required_correctness_gate
    aa_control_arm_gate = required_correctness_gate["arms"].get(
        "aa_control", required_enabled_arm("aa_control", enabled, required=False))
    CURRENT_RESULT["aa_control_arm_gate"] = aa_control_arm_gate
    candidate_manifest = CURRENT_RESULT["dispatch_manifests"].get("candidate")
    CURRENT_RESULT["ag_plan_activation_gate"] = ag_plan_activation_gate(
        arm_states.get("candidate"), candidate_manifest, args.require_ag_plan)
    CURRENT_RESULT["rs128_activation_gate"] = rs128_activation_gate(
        candidate_manifest, required=bool(args.require_rs128_routes))
    CURRENT_RESULT["cutlass_pooler256_activation_gate"] = cutlass_pooler256_activation_gate(
        candidate_manifest, required=bool(args.require_cutlass_pooler256))
    CURRENT_RESULT["qkv256_gqx_activation_gate"] = qkv256_gqx_activation_gate(
        candidate_manifest, required=bool(args.require_qkv256_gqx))
    CURRENT_RESULT["pooler128_gq_activation_gate"] = pooler128_gq_activation_gate(
        candidate_manifest, required=bool(args.require_pooler128_gq))
    CURRENT_RESULT["qkv128_gqx_activation_gate"] = qkv128_gqx_activation_gate(
        candidate_manifest, required=bool(args.require_qkv128_gqx))
    CURRENT_RESULT["unpooler256_ans_activation_gate"] = unpooler256_ans_activation_gate(
        candidate_manifest, required=bool(args.require_unpooler256_ans))
    CURRENT_RESULT["unchanged_rq128_gate"] = unchanged_rq128_gate(arm_states.get("incumbent"), arm_states.get("candidate"), args.require_unchanged_rq128, candidate_manifest, rq_variant_names(arms.get("incumbent")), rq_variant_names(arms.get("candidate")))
    timing_gate_failures = list(manifest_gate_failures)
    if not CURRENT_RESULT["unchanged_rq128_gate"]["passed"]:
        timing_gate_failures.append("unchanged_rq128_gate_failed")
    if not CURRENT_RESULT["ag_plan_activation_gate"]["passed"]:
        timing_gate_failures.append("ag_plan_activation_gate_failed")
    if not required_correctness_gate["passed"]:
        timing_gate_failures.append("required_correctness_arms_not_enabled")
    if not CURRENT_RESULT["rs128_activation_gate"]["passed"]:
        timing_gate_failures.append("rs128_activation_gate_failed")
    if not CURRENT_RESULT["cutlass_pooler256_activation_gate"]["passed"]:
        timing_gate_failures.append("cutlass_pooler256_activation_gate_failed")
    if not CURRENT_RESULT["qkv256_gqx_activation_gate"]["passed"]:
        timing_gate_failures.append("qkv256_gqx_activation_gate_failed")
    if not CURRENT_RESULT["pooler128_gq_activation_gate"]["passed"]:
        timing_gate_failures.append("pooler128_gq_activation_gate_failed")
    if not CURRENT_RESULT["qkv128_gqx_activation_gate"]["passed"]:
        timing_gate_failures.append("qkv128_gqx_activation_gate_failed")
    if not CURRENT_RESULT["unpooler256_ans_activation_gate"]["passed"]:
        timing_gate_failures.append("unpooler256_ans_activation_gate_failed")
    CURRENT_RESULT["timing_gate"] = {
        "passed": not timing_gate_failures,
        "timing_allowed": not timing_gate_failures,
        "failures": timing_gate_failures,
    }
    if timing_gate_failures:
        reasons = []
        if not CURRENT_RESULT["ag_plan_activation_gate"]["passed"]:
            reasons.append(CURRENT_RESULT["ag_plan_activation_gate"]["reason"])
        if manifest_gate_failures:
            reasons.append("required effective dispatch manifests are missing or differ")
        if "external_composite_dispatch_gate" in manifest_gate_failures:
            reasons.append("external composite scored-route attestation failed")
        if not required_correctness_gate["passed"]:
            reasons.append("required correctness arms did not all pass: "
                           + ", ".join(required_correctness_gate["failures"]))
        if not CURRENT_RESULT["rs128_activation_gate"]["passed"]:
            reasons.append(CURRENT_RESULT["rs128_activation_gate"]["reason"])
        if not CURRENT_RESULT["cutlass_pooler256_activation_gate"]["passed"]:
            reasons.append(CURRENT_RESULT["cutlass_pooler256_activation_gate"]["reason"])
        if not CURRENT_RESULT["qkv256_gqx_activation_gate"]["passed"]:
            reasons.append(CURRENT_RESULT["qkv256_gqx_activation_gate"]["reason"])
        if not CURRENT_RESULT["pooler128_gq_activation_gate"]["passed"]:
            reasons.append(CURRENT_RESULT["pooler128_gq_activation_gate"]["reason"])
        if not CURRENT_RESULT["qkv128_gqx_activation_gate"]["passed"]:
            reasons.append(CURRENT_RESULT["qkv128_gqx_activation_gate"]["reason"])
        if not CURRENT_RESULT["unpooler256_ans_activation_gate"]["passed"]:
            reasons.append(CURRENT_RESULT["unpooler256_ans_activation_gate"]["reason"])
        reason = "; ".join(reasons)
        print(f"timing_skipped: {reason}", flush=True)
        CURRENT_RESULT["timing_skipped_reason"] = reason
        write_json(output, CURRENT_RESULT)
        return 3

    # Time the official incumbent as a peer arm. It was correctness-checked in
    # prior versions but accidentally omitted from the timing list.
    enabled_candidates = [name for name, _ in arm_specs if name in enabled]
    if not enabled_candidates:
        write_json(output, CURRENT_RESULT)
        return 2

    benchmark_path = ROOT / "profiles" / "okc_muse_bf16_proj_benchmarks.json"
    benchmark_cases = json.loads(benchmark_path.read_text(encoding="utf-8-sig"))
    expected_shapes = {(m, layer) for _, m in LOADS for layer in LAYERS}
    benchmark_shapes = {(int(case["m"]), case["layer"]) for case in benchmark_cases}
    if len(benchmark_cases) != 30 or benchmark_shapes != expected_shapes:
        raise RuntimeError("bundled official benchmark list does not cover the 30 scored shapes")
    if any(int(case["weight"]) != 62 for case in benchmark_cases):
        raise RuntimeError("official benchmark weight changed; update load aggregation before timing")
    benchmark_seeds = {(int(case["m"]), case["layer"]): int(case["seed"])
                       for case in benchmark_cases}
    CURRENT_RESULT["official_benchmark_cases"] = benchmark_cases
    CURRENT_RESULT["benchmark_case_source"] = {
        "url": "https://openkernelchallenge.dev/api/v1/problems/muse_bf16_proj",
        "sha256": sha256(benchmark_path),
        "count": len(benchmark_cases),
        "repetition_seed_policy": "official per-shape seed * 1000003 + repetition * 97 + 20261102; private judge derivation unknown",
    }

    expected_shapes = {(m, layer) for _, m in LOADS for layer in LAYERS}
    timing_shapes = expected_shapes
    if args.screen_case:
        screen_layer, screen_m_text = args.screen_case.split(":", 1)
        screen_shape = (int(screen_m_text), screen_layer)
        if screen_shape not in expected_shapes:
            raise RuntimeError(f"screen case is not scored: {args.screen_case}")
        timing_shapes = {screen_shape}
        CURRENT_RESULT["target_screen_policy"] = {
            "case": args.screen_case,
            "repetitions": args.screen_repetitions,
            "arms": ["incumbent", "candidate", "aa_control"],
            "aggregate_score": False,
            "promotion_rule": "A/A 95% CI inside [0.995,1.005] and candidate/incumbent speedup CI entirely above 1.0; then run the full 30-shape gate",
            "early_reject_rule": "reject if reciprocal speedup CI shows candidate latency entirely above 1.05x incumbent",
        }
    graphs, graph_inputs, graph_outputs = {}, {}, {}
    for m, layer in sorted(timing_shapes):
        data = reference.generate_input(
            m, layer, seed=benchmark_seeds[(m, layer)], dist="normal", device="cuda")
        capture_arms = [name for name in enabled if name != "sglang_contract"]
        if not args.screen_case:
            capture_arms = enabled
        for name in capture_arms:
            arm_data = {"x": data["x"].clone(), "config": dict(data["config"])}
            fn = lambda arm_data=arm_data, name=name: arms[name].kernel_fn(
                arm_data, arm_states[name])
            print(f"capture {name} m={m} {layer}", flush=True)
            graph, captured_output = capture_graph(fn, arm_data)
            graphs[(name, m, layer)] = graph
            graph_inputs[(name, m, layer)] = arm_data
            graph_outputs[(name, m, layer)] = captured_output

    flush = torch.empty((L2_FLUSH_BYTES // 4,), dtype=torch.float32, device="cuda")
    flush.uniform_(-1.0, 1.0)
    flush = flush.view(-1, 1024)
    sink = torch.empty((1024,), dtype=torch.float32, device="cuda")
    torch.cuda.synchronize()
    if args.screen_case:
        required_screen_arms = ["incumbent", "candidate", "aa_control"]
        if any(name not in enabled for name in required_screen_arms):
            CURRENT_RESULT["screen_gate"] = {
                "passed": False,
                "reason": "incumbent, candidate, and A/A must all pass correctness before timing",
            }
            write_json(output, CURRENT_RESULT)
            return 3
        m, layer = screen_shape
        seed = benchmark_seeds[screen_shape]
        orders = balanced_arm_orders(required_screen_arms, args.screen_repetitions, seed)
        raw_samples = {name: [] for name in required_screen_arms}
        CURRENT_RESULT["screen_replay_correctness"] = {
            "passed": True, "checked": 0, "failures": []}
        for repetition, order in enumerate(orders):
            fresh = reference.generate_input(
                m, layer,
                seed=seed * 1_000_003 + repetition * 97 + 20261102,
                dist="normal", device="cuda")
            for name in required_screen_arms:
                graph_inputs[(name, m, layer)]["x"].copy_(fresh["x"])
            for name in order:
                key = (name, m, layer)
                elapsed_us = event_time_us(graphs[key], flush, sink)
                raw_samples[name].append(elapsed_us)
                try:
                    passed, detail = reference.check_implementation(
                        graph_inputs[key], graph_outputs[key], weights)
                except Exception as exc:
                    passed, detail = False, f"{type(exc).__name__}: {exc}"
                gate = record_replay_correctness(
                    CURRENT_RESULT["screen_replay_correctness"], passed,
                    name, m, layer, repetition, detail)
                if not passed:
                    write_json(output, CURRENT_RESULT)
                    raise RuntimeError(f"screen graph replay correctness failed: {gate['failures'][-1]}")
            CURRENT_RESULT["screen_raw_samples_us"] = raw_samples
            write_json(output, CURRENT_RESULT)
            print(f"screen replay {repetition + 1}/{len(orders)} m={m} {layer}: "
                  + " ".join(f"{name}={raw_samples[name][-1]:.3f}us" for name in order),
                  flush=True)

        candidate_speedup = paired_ratio_summary(
            raw_samples["incumbent"], raw_samples["candidate"], seed + 11)
        candidate_vs_aa = paired_ratio_summary(
            raw_samples["aa_control"], raw_samples["candidate"], seed + 23)
        speed_interval = candidate_speedup["bootstrap_95"]
        aa_interval = candidate_vs_aa["bootstrap_95"]
        aa_passed = confidence_interval_within_bounds(aa_interval, 0.995, 1.005)
        decision = classify_target_screen(speed_interval, aa_interval)
        CURRENT_RESULT["screen_gate"] = {
            "passed": decision["passed"],
            "a_a_noise_gate": {
                "ratio_candidate_over_aa": candidate_vs_aa["median_ratio"],
                "bootstrap_95": aa_interval,
                "required_interval": {"low": 0.995, "high": 1.005},
                "passed": aa_passed,
            },
            "candidate_over_incumbent_speedup": {
                "ratio": candidate_speedup["median_ratio"],
                "bootstrap_95": speed_interval,
            },
            "candidate_over_incumbent_latency": {
                "ratio": 1.0 / candidate_speedup["median_ratio"],
                "bootstrap_95": decision["candidate_latency_interval"],
            },
            "decision": decision["decision"],
            "interpretation": "target-shape diagnostic only; not an OKC score or promotion result",
        }
        CURRENT_RESULT["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        CURRENT_RESULT["elapsed_seconds"] = time.monotonic() - start
        write_json(output, CURRENT_RESULT)
        print("target_screen_summary:", json.dumps(CURRENT_RESULT["screen_gate"], sort_keys=True),
              flush=True)
        return 0

    overhead_reference_path = ROOT / "profiles/daytona_overhead_reference.json"
    overhead_reference = json.loads(overhead_reference_path.read_text(encoding="utf-8"))
    overhead_by_shape = {
        (int(item["m"]), item["layer"]): float(item["overhead_us"])
        for item in overhead_reference["shapes"]
    }
    if len(overhead_by_shape) != len(LOADS) * len(LAYERS):
        raise RuntimeError("official replay-overhead reference does not cover all scored shapes")
    measured_overhead, overhead_singles, overhead_doubles = calibrate_graph_overhead_us(
        repetitions=OVERHEAD_CALIBRATION_REPETITIONS)
    CURRENT_RESULT["graph_overhead_calibration"] = {
            "primary_method": "raw same-session graph replay; archived overhead is a sensitivity projection",
        "primary_source_job": overhead_reference["official_job"],
        "primary_source_profile": overhead_reference["source_profile"],
        "same_session_diagnostic_method": "2*T(single one-cycle CUDA graph)-T(double one-cycle CUDA graph)",
        "same_session_diagnostic_overhead_us": measured_overhead,
        "calibration_repetitions": OVERHEAD_CALIBRATION_REPETITIONS,
        "single_graph_median_us": statistics.median(overhead_singles),
        "double_graph_median_us": statistics.median(overhead_doubles),
        "archived_official_overhead_us_by_shape": {
            f"{layer}:{m}": overhead
            for (m, layer), overhead in sorted(overhead_by_shape.items())
        },
    }
    print(f"archived_official_replay_overhead_job={overhead_reference['official_job']} "
          f"same_session_diagnostic_us={measured_overhead:.3f} "
          f"archived_official_range_us={min(overhead_by_shape.values()):.3f}.."
          f"{max(overhead_by_shape.values()):.3f}", flush=True)
    CURRENT_RESULT["replay_correctness"] = {"passed": True, "checked": 0, "failures": []}
    for _, m in LOADS:
        for layer in LAYERS:
            overhead_us = overhead_by_shape[(m, layer)]
            baseline_raw_samples = []
            raw_ratios = {name: [] for name in enabled_candidates}
            arm_raw_samples = {name: [] for name in enabled_candidates}
            official_seed = benchmark_seeds[(m, layer)]
            orders = list(itertools.permutations(["sglang_contract", *enabled_candidates]))
            if PAIRED_REPETITIONS % len(orders):
                raise RuntimeError("paired repetitions must cover complete arm-order cycles")
            random.Random(official_seed).shuffle(orders)
            for repetition in range(PAIRED_REPETITIONS):
                fresh = reference.generate_input(
                    m, layer,
                    seed=official_seed * 1_000_003 + repetition * 97 + 20261102,
                    dist="normal", device="cuda")
                for name in enabled:
                    graph_inputs[(name, m, layer)]["x"].copy_(fresh["x"])
                timings = {}
                for name in orders[repetition % len(orders)]:
                    key = (name, m, layer)
                    timings[name] = event_time_us(graphs[key], flush, sink)
                    # event_time_us synchronizes the end event before returning.
                    # Check the captured output against this replay's fresh input,
                    # outside the recorded interval and before another arm runs.
                    try:
                        passed, detail = reference.check_implementation(
                            graph_inputs[key], graph_outputs[key], weights)
                    except Exception as exc:
                        passed, detail = False, f"{type(exc).__name__}: {exc}"
                    gate = record_replay_correctness(
                        CURRENT_RESULT["replay_correctness"], passed,
                        name, m, layer, repetition, detail)
                    if not passed:
                        failure = gate["failures"][-1]
                        write_json(output, CURRENT_RESULT)
                        raise RuntimeError(f"captured replay correctness failed: {failure}")
                base_us = timings["sglang_contract"]
                t_candidates = {name: timings[name] for name in enabled_candidates}
                baseline_raw_samples.append(base_us)
                for name, candidate_us in t_candidates.items():
                    arm_raw_samples[name].append(candidate_us)
                    raw_ratios[name].append(base_us / candidate_us)

            baseline_projection = project_overhead_samples(baseline_raw_samples, overhead_us)
            arm_projections = {
                name: project_overhead_samples(values, overhead_us)
                for name, values in arm_raw_samples.items()
            }
            adjusted_ratios = {}
            for name in enabled_candidates:
                adjusted_ratios[name] = [
                    base / candidate if base is not None and candidate is not None else None
                    for base, candidate in zip(
                        baseline_projection["samples_us"],
                        arm_projections[name]["samples_us"],
                    )
                ]
            raw_baseline_median = statistics.median(baseline_raw_samples)
            candidate_medians = {
                name: raw_baseline_median / statistics.median(raw_ratios[name])
                for name in enabled_candidates
            }
            arm_adjusted_validity = {
                "sglang_contract": baseline_projection,
                **arm_projections,
            }
            adjusted_validity = validity_summary(arm_adjusted_validity)
            adjusted_baseline_median = (
                statistics.median(baseline_projection["samples_us"])
                if baseline_projection["valid"] else None
            )
            adjusted_candidate_medians = {}
            for name in enabled_candidates:
                if baseline_projection["valid"] and arm_projections[name]["valid"]:
                    adjusted_candidate_medians[name] = (
                        adjusted_baseline_median / statistics.median(adjusted_ratios[name]))
                else:
                    adjusted_candidate_medians[name] = None
            row = {
                "m": m,
                "layer": layer,
                "baseline_median_us": raw_baseline_median,
                "baseline_raw_samples_us": baseline_raw_samples,
                "baseline_samples_us": baseline_raw_samples,
                "arm_raw_samples_us": arm_raw_samples,
                "paired_ratios": raw_ratios,
                "candidate_median_us": candidate_medians,
                "candidate_speedup": {
                    name: statistics.median(values) for name, values in raw_ratios.items()
                },
                "baseline_adjusted_samples_us": baseline_projection["samples_us"],
                "baseline_adjusted_median_us": adjusted_baseline_median,
                "adjusted_samples_us": {
                    name: arm_projections[name]["samples_us"] for name in enabled_candidates
                },
                "adjusted_paired_ratios": adjusted_ratios,
                "adjusted_candidate_median_us": adjusted_candidate_medians,
                "arm_adjusted_validity": arm_adjusted_validity,
                "adjusted_validity": adjusted_validity,
                "raw_sample_validity": {"valid": True, "reason": None},
                "overhead_us": overhead_us,
            }
            CURRENT_RESULT["shapes"].append(row)
            print(f"timed m={m} {layer}: raw_baseline={raw_baseline_median:.2f}us " +
                  " ".join(
                      f"{name}={row['candidate_speedup'][name]:.4f}x/"
                      f"{candidate_medians[name]:.2f}us"
                      for name in enabled_candidates
                  ) + f" overhead_projection_valid={adjusted_validity['valid']}", flush=True)
            if not adjusted_validity["valid"]:
                print(f"timing_projection_invalid m={m} {layer}: "
                      f"{json.dumps(adjusted_validity['reason'], sort_keys=True)}", flush=True)
            write_json(output, CURRENT_RESULT)

    for name in enabled_candidates:
        raw_score, raw_load_speeds = aggregate_score(CURRENT_RESULT["shapes"], name)
        raw_bootstrap = bootstrap_ci(CURRENT_RESULT["shapes"], name)
        projection_validity = comparison_projection_validity(
            CURRENT_RESULT["shapes"], "sglang_contract", name)
        if projection_validity["valid"]:
            projection_rows = [{
                "m": row["m"],
                "layer": row["layer"],
                "baseline_median_us": row["baseline_adjusted_median_us"],
                "candidate_median_us": {
                    name: row["adjusted_candidate_median_us"][name],
                },
            } for row in CURRENT_RESULT["shapes"]]
            adjusted_score, adjusted_load_speeds = aggregate_score(projection_rows, name)
        else:
            adjusted_score, adjusted_load_speeds = None, None
        adjusted_bootstrap = None
        if projection_validity["valid"]:
            adjusted_bootstrap = bootstrap_ci(
                CURRENT_RESULT["shapes"], name, ratio_key="adjusted_paired_ratios",
                baseline_key="baseline_adjusted_median_us")
        CURRENT_RESULT["scores"][name] = {
            "valid": True,
            "raw_measurement_valid": True,
            "validity_reason": None,
            "score_metric": "raw same-session CUDA graph replay timing",
            "six_load_geomean_speedup": raw_score,
            "load_speedups": raw_load_speeds,
            "bootstrap_95": raw_bootstrap,
            "raw_primary_diagnostic": {
                "six_load_geomean_speedup": raw_score,
                "load_speedups": raw_load_speeds,
                "bootstrap_95": raw_bootstrap,
            },
            "overhead_adjusted_projection": {
                "valid": True,
                "validity_reason": None,
                "six_load_geomean_speedup": adjusted_score,
                "load_speedups": adjusted_load_speeds,
                "bootstrap_95": adjusted_bootstrap,
            },
        }
    comparisons = {}
    for reference_arm in ("incumbent", "aa_control", "control"):
        if "candidate" in enabled_candidates and reference_arm in enabled_candidates and reference_arm != "candidate":
            raw_comparison = direct_arm_comparison(
                CURRENT_RESULT["shapes"], "candidate", reference_arm)
            projection_validity = comparison_projection_validity(
                CURRENT_RESULT["shapes"], "candidate", reference_arm)
            adjusted_comparison = None
            if projection_validity["valid"]:
                adjusted_comparison = direct_arm_comparison(
                    CURRENT_RESULT["shapes"], "candidate", reference_arm,
                    sample_key="adjusted_samples_us")
            comparisons[f"candidate_vs_{reference_arm}"] = {
                "valid": projection_validity["valid"],
                "raw_measurement_valid": True,
                "validity_reason": None if projection_validity["valid"] else projection_validity["invalid_shapes"],
                "score_metric": "raw same-session CUDA graph replay timing",
                "six_load_geomean_ratio": raw_comparison["six_load_geomean_ratio"],
                "bootstrap_95": raw_comparison["bootstrap_95"],
                "raw_primary_diagnostic": raw_comparison,
                "overhead_adjusted_projection": {
                    "valid": projection_validity["valid"],
                    "validity_reason": None if projection_validity["valid"] else projection_validity["invalid_shapes"],
                    "six_load_geomean_ratio": (
                        adjusted_comparison["six_load_geomean_ratio"]
                        if adjusted_comparison is not None else None
                    ),
                    "bootstrap_95": (
                        adjusted_comparison["bootstrap_95"]
                        if adjusted_comparison is not None else None
                    ),
                },
            }
    aa_comparison = comparisons.get("candidate_vs_aa_control")
    if args.aa_control:
        aa_interval = aa_comparison["bootstrap_95"] if aa_comparison else None
        aa_equivalent = confidence_interval_within_bounds(aa_interval, 0.995, 1.005)
        CURRENT_RESULT["aa_noise_gate"] = {
            "required": True,
            "candidate_vs_aa_control_ratio": (
                aa_comparison["six_load_geomean_ratio"] if aa_comparison else None
            ),
            "bootstrap_95": aa_interval,
            "required_interval": {"low": 0.995, "high": 1.005},
            "passed": aa_equivalent,
            "reason": None if aa_equivalent else (
                "candidate/A-A 95% confidence interval is not fully inside [0.995, 1.005]"
            ),
        }
    else:
        aa_equivalent = True
        CURRENT_RESULT["aa_noise_gate"] = {"required": False, "passed": True}

    for reference_arm in ("incumbent", "control"):
        comparison = comparisons.get(f"candidate_vs_{reference_arm}")
        if comparison is None:
            continue
        interval = comparison["bootstrap_95"]
        decision = classify_raw_comparison(interval, aa_equivalent)
        comparison.update(decision)
        comparison["a_a_noise_gate_passed"] = aa_equivalent
        if not aa_equivalent:
            comparison["conclusion_reason"] = CURRENT_RESULT["aa_noise_gate"]["reason"]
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
