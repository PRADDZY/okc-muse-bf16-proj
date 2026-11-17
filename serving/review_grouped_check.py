"""Explicit S029b CHECK-only evidence review; never changes the automatic gate.

The <3 us empty-rank allowance was declared before seed 1302 completed. It is
not a serving-speed prediction: the single-rank harness omits the collective.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from serving.report_experiment import summarize, timing_protocol

ROOT = Path(__file__).resolve().parent
CANDIDATE = "S029b-hopper-grouped-deps"
PATCH = "cb10cc4d8792708319f4c398b5640e55f320b6d02780a7c248473e63272a5193"
BASE = "297e54fd105e974cdf401e5b4d20253a22c16f90"
PARENT = {"candidate": "S018-ep-tile-correction",
          "patch_sha256": "7207378a7d17ad1e5e6344cb00f9b5082d0f8e903172b5b5da8a5407368dcf60"}
IMAGE = "lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f"
FAMILY = "hopper_grouped_moe"
TOKENS = (1, 8, 17, 32, 64, 128, 256, 753, 1024, 4096, 16384)
ROUTER = (8, 128, 256, 4096, 16384)
LIMIT = 2 * 1024**3
HARNESS = ("bench_grouped_moe.py", "bench_moe.py", "bench_workspace.py",
           "bench_ep_tiles.py", "bench_ep_tiles_diagnostic.py",
           "paired_timing.py", "marlin_operand_reference.py",
           "validate_grouped_loading.py", "setup_experiment.py")
HOST_ONLY = {"run_experiment.py", "remote_retry.py"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def local_cases():
    return {(m, mode) for m in TOKENS for mode in
            (("mixed", "local", "concentrated", "remote") if m <= 256 else ("mixed", "local"))}


def expected_cases():
    result = {f"local-m{m}-{mode}": m for m, mode in local_cases()}
    result.update({f"router-m{m}": m for m in ROUTER})
    result.update({f"{side}-m{m}": m for side in ("parent-AA", "candidate-BB") for m in (1, 128, 4096)})
    return result


def identity(run):
    require(run.get("candidate") == CANDIDATE and run.get("patch_sha256") == PATCH,
            "Wrong candidate or patch")
    require(run.get("base_commit") == BASE and run.get("comparison_parent") == PARENT,
            "Wrong base or comparison parent")
    require(run.get("family") == FAMILY and run.get("artifact_family") == FAMILY
            and run.get("benchmark_family") in (None, FAMILY), "Wrong benchmark family")
    require(run.get("image") == IMAGE, "Wrong image")


def source_chain(run_path, run, root):
    folder = root / "candidates" / CANDIDATE
    manifest_path = folder / "manifest.json"
    manifest = read(manifest_path)
    require(manifest.get("name") == CANDIDATE and manifest.get("patch_sha256") == PATCH
            and manifest.get("base") == BASE and manifest.get("comparison_parent") == PARENT
            and manifest.get("family") == FAMILY, "Manifest identity mismatch")
    require(sha(folder / "patch.diff") == PATCH, "Patch bytes changed")
    require(sha(folder / "flags") == run.get("flags_sha256"), "Flags changed")
    require(set(HARNESS).issubset(run.get("harness_sha256", {})), "Required harness identity missing")
    for name in run["harness_sha256"]:
        if name in HOST_ONLY:
            continue
        require(Path(name).name == name, "Invalid harness filename")
        require(run.get("harness_sha256", {}).get(name) == sha(root / name),
                "Benchmark/setup source changed: " + name)
    receipts = {"manifest_sha256": sha(manifest_path), "flags_sha256": run["flags_sha256"],
                "harness_sha256": run["harness_sha256"]}
    if run.get("resume_from"):
        resume = run.get("resumed_evidence", {})
        source = Path(run["resume_from"]).resolve()
        require(Path(resume.get("source_report", "")).resolve() == source,
                "Resume source path mismatch")
        require(sha(source) == resume.get("source_report_sha256"), "Resume report changed")
        previous = read(source)
        identity(previous)
        require(previous.get("run_id") == resume.get("source_run_id")
                and previous.get("remaining_sandboxes") == 0, "Resume process identity/cleanup invalid")
        require(previous.get("sessions") == [{"index": 1, "exit_code": 0, "status": "PASS", "cases": 47}],
                "Resume source lacks its sole completed process")
        old = {k: v for k, v in previous.get("harness_sha256", {}).items() if k not in HOST_ONLY}
        new = {k: v for k, v in run["harness_sha256"].items() if k not in HOST_ONLY}
        require(old == new and previous.get("flags_sha256") == run["flags_sha256"],
                "Resume benchmark/flags source chain differs")
        require(resume.get("completed_seed") == 1301 and resume.get("remaining_seed") == 1302,
                "Resume seeds invalid")
        copied = resume.get("process_files_sha256", {})
        require({"session-1.json", "session-1.log"}.issubset(copied), "Resume files missing")
        for name, digest in copied.items():
            require(Path(name).name == name and name.startswith("session-1."), "Invalid resume filename")
            require(sha(source.with_suffix("") / name) == digest
                    and sha(run_path.with_suffix("") / name) == digest, "Copied process evidence changed")
        receipts["resumed_evidence"] = resume
    else:
        require(not run.get("resumed_evidence"), "Unbound resume evidence")
    if run.get("recovery"):
        recovery = run["recovery"]
        source = Path(recovery["source_report"])
        require(sha(source) == recovery.get("source_report_sha256"), "Recovery source report changed")
        original = read(source)
        identity(original)
        require(original.get("run_id") == run.get("run_id")
                and original.get("sandbox_id") == run.get("sandbox_id")
                and original.get("harness_sha256") == run.get("harness_sha256")
                and original.get("status") == "FAIL", "Recovery does not preserve failed controller identity")
        remote_hashes = recovery.get("remote_sha256", {})
        require(remote_hashes.get("/tmp/okc/patch.diff") == PATCH, "Recovered remote patch differs")
        for suffix in (".json", ".log", ".exit"):
            filename = "session-2" + suffix
            require(sha(run_path.with_suffix("") / filename) == remote_hashes.get("/tmp/okc/" + filename),
                    "Recovered process artifact differs from remote hash: " + filename)
        require((run_path.with_suffix("") / "session-2.exit").read_text().strip() == "0",
                "Recovered process did not exit successfully")
        receipts["recovery"] = recovery
    return receipts


def finite_outputs(item, label, *, exact=False):
    require(item.get("expected_finite") is True and item.get("actual_finite") is True,
            label + ": nonfinite/missing outputs")
    if exact:
        require(item.get("exact") is True and item.get("unequal_elements") == 0,
                label + ": exactness failed")
    else:
        value = item.get("relative_l2", float("inf"))
        require(math.isfinite(value) and 0 <= value <= 0.01, label + ": relative L2 gate failed")


def correctness(session):
    numerical = session.get("numerical_checks", [])
    shapes = Counter((c.get("name"), c.get("hidden"), c.get("intermediate")) for c in numerical)
    require(shapes == Counter({("heterogeneous-real-k", 256, 128): 3,
        ("heterogeneous-real-k", 4096, 128): 3, ("dense", 4096, 128): 1,
        ("sparse", 4096, 128): 1, ("full-muse-geometry", 4096, 4096): 1}),
        "Numerical probe coverage incomplete")
    for probe in numerical:
        experts = probe.get("experts", [])
        require(bool(experts), "Numerical probe has no live expert")
        for expert in experts:
            require(expert.get("checked_rows", 0) > 0 and expert.get("activation_outside_bound") == 0
                    and expert.get("fc2_outside_bound") == 0, "Independent numerical bound failed")
    underflow = session.get("underflow_checks", [])
    require(len(underflow) == 2 and {c.get("sparse") for c in underflow} == {False, True},
            "Underflow probe coverage incomplete")
    for check in underflow:
        finite_outputs(check, "underflow", exact=True)
    replay = session.get("replay_checks", [])
    require(len(replay) == len(local_cases()) and
            {(c.get("tokens"), c.get("routing")) for c in replay} == local_cases(),
            "Replay probe coverage incomplete")
    for check in replay:
        finite_outputs(check, "replay")
    require(session.get("zero_scale_and_empty_local_pass") is True, "Zero/empty correctness missing")

    loading = session.get("loading", [])
    require(len(loading) == 2 and {(c["shape"]["H"], c["shape"]["I"], c["shape"]["E"])
            for c in loading} == {(256, 128, 3), (4096, 4096, 32)}, "Production loading coverage incomplete")
    for check in loading:
        h, i, e = (check["shape"][key] for key in ("H", "I", "E"))
        checkpoint_bytes = e * 3 * h * i * 9 // 16
        require(check.get("checkpoint_bytes") == checkpoint_bytes, "Checkpoint size mismatch")
        require(check.get("ownership") == {"packed_codes_scale_bytes": checkpoint_bytes,
            "retained_checkpoint_bytes": 0, "global_scale_bytes": e * 8,
            "unique_packed_allocations": 4}, "Single-copy ownership failed")
        for phase in ("initial_conversion", "reload_conversion"):
            require(0 <= check.get(phase, {}).get("extra_peak_bytes", LIMIT + 1) <= LIMIT,
                    "Loading peak missing/exceeds original 2 GiB gate")
        for key in ("reload_same_pointers", "reload_matches_fresh_pack", "reload_matches_fresh_output_exact",
                    "changed_weights_change_output", "eager_matches_replay", "all_remote_replay_zero"):
            require(check.get(key) is True, "Production loading/reload gate failed: " + key)
    expected = [({}, True), ({"capability": "(8, 0)"}, False), ({"capability": "(10, 0)"}, False),
        ({"dtype": "torch.float16"}, False), ({"h": "320"}, False), ({"i": "192"}, False),
        ({"group": "32"}, False), ({"e": "1025"}, False)]
    fallbacks = session.get("fallbacks", [])
    require([(v.get("arguments"), v.get("grouped")) for v in fallbacks] == expected,
            "Fallback dispatch coverage failed")
    require(fallbacks[1].get("original_marlin_loading_and_execution") is True, "Marlin fallback not executed")
    scratch = session.get("scratch_checks", [])
    require(len(scratch) == len(TOKENS) and {c.get("tokens") for c in scratch} == set(TOKENS),
            "Scratch-memory coverage incomplete")
    for check in scratch:
        delta = check.get("candidate_peak_bytes", -1) - check.get("parent_peak_bytes", -1)
        require(check.get("candidate_peak_bytes", -1) >= 0 and check.get("parent_peak_bytes", -1) >= 0
                and check.get("extra_peak_bytes") == delta and delta <= LIMIT, "Scratch-memory gate failed")
    require(session.get("replacement_weight_bytes") == 905969920
            and session.get("marlin_weight_bytes") == 905969792, "Resident weight-size evidence changed/missing")


def review(run_path: Path, *, root: Path = ROOT, allow_bounded_m1_tradeoff=False):
    """Return a hash-bound CHECK-only receipt or raise ValueError. No mutations/API calls."""
    run_path, root = Path(run_path).resolve(), Path(root).resolve()
    run = read(run_path)
    identity(run)
    require(run.get("status") == "PASS" and run.get("remaining_sandboxes") == 0,
            "Two-process run must finish and cleanup must pass")
    records = run.get("sessions", [])
    require(len(records) == 2 and {r.get("index") for r in records} == {1, 2}
            and all(r.get("status") == "PASS" and r.get("exit_code") == 0 and r.get("cases") == 47
                    for r in records), "Two successful fresh process records required")
    provenance = source_chain(run_path, run, root)
    paths = sorted(p for p in run_path.with_suffix("").glob("session-*.json") if ".trace." not in p.name)
    require([p.name for p in paths] == ["session-1.json", "session-2.json"], "Exactly two process reports required")
    evidence = summarize(run_path)
    require(evidence["decision"] in ("REVIEW_MIXED_COMPONENT_RESULTS", "LOCAL_SURVIVOR_REQUIRES_OFFICIAL_CHECK"),
            "Automatic gate reports incomplete evidence or invalid timing")
    for index, path in enumerate(paths, 1):
        session = read(path)
        require(session.get("status") == "PASS" and session.get("family") == FAMILY
                and session.get("seed") == 1300 + index and session.get("reference") == "S018"
                and session.get("serving_promotion_eligible") is True
                and session.get("deployable", True) is True
                and "H200" in session.get("device", ""), "Process identity/status invalid")
        correctness(session)
        cases = session.get("cases", [])
        require(len(cases) == 47 and {c.get("name"): c.get("tokens") for c in cases} == expected_cases(),
                "Timing coverage incomplete or duplicated")
        for case in cases:
            name = case["name"]
            require(case.get("serving_promotion_eligible", True) is True,
                    "Case eligibility hidden from automatic gate: " + name)
            require(timing_protocol(case)[0], "Timing protocol failed: " + name)
            require(case.get("local_correctness_pass") is True, "Captured correctness failed: " + name)
            comparisons = case.get("correctness_comparisons", [])
            require(len(comparisons) == 3 and all(c.get("expected_finite") is True
                    and c.get("actual_finite") is True for c in comparisons), "Captured replay checks missing: " + name)
            values = [case.get("stock_us"), case.get("candidate_us"), *case.get("paired_bootstrap_95_percent", [])]
            require(len(values) == 4 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)
                    and min(values[:2]) > 0 and values[2] <= values[3], "Invalid timing values: " + name)
            low, high = values[2:]
            control = name.startswith(("parent-AA-", "candidate-BB-"))
            if control:
                require(case.get("promotion_eligible") is False, "Control eligibility changed")
                continue
            require(case.get("promotion_eligible", True) is True, "Work/control row hidden from automatic gate")
            if name.endswith("-remote"):
                require(case["candidate_us"] - case["stock_us"] < 3.0,
                        "Empty-rank penalty exceeds predeclared <3 us bound: " + name)
            elif name == "local-m1-mixed" and allow_bounded_m1_tradeoff:
                require(case["candidate_us"] - case["stock_us"] < 3.0,
                        "One-token mixed penalty exceeds explicit <3 us CHECK-only tradeoff")
            else:
                require(high >= 0, "Significant work-bearing regression: " + name)
                if case["tokens"] >= 8 or name.startswith("router-"):
                    require(low > 0, "Work-bearing gain not reproduced: " + name)
    rows = evidence["rows"]  # Preserve every automatic row, including controls and losses.
    strict_review = None
    if allow_bounded_m1_tradeoff:
        # This is an explicit performance tradeoff for a CHECK, not a change
        # to correctness or to the original strict review's recorded verdict.
        try:
            review(run_path, root=root)
        except ValueError as error:
            require(str(error) == "Significant work-bearing regression: local-m1-mixed",
                    "CHECK tradeoff cannot override any other strict rejection: " + str(error))
            strict_review = {"decision": "REJECT", "reason": str(error)}
        else:
            strict_review = {"decision": "PASS", "reason": "Exception was not needed"}
    return {"decision": "CHECK_ONLY_AFTER_EXPLICIT_EVIDENCE_REVIEW", "allowed_mode": "check",
        "bounded_m1_tradeoff_accepted": bool(allow_bounded_m1_tradeoff),
        "original_strict_review": strict_review,
        "review_implementation_sha256": sha(__file__),
        "automatic_decision": evidence["decision"], "candidate": CANDIDATE, "patch_sha256": PATCH,
        "comparison_parent": PARENT, "report_path": str(run_path), "report_sha256": sha(run_path),
        "session_sha256": {p.name: sha(p) for p in paths}, "source_chain": provenance,
        "policy": {"empty_rank_penalty_us_strictly_less_than": 3, "relative_l2_max_unchanged": 0.01,
            "work_bearing_m_ge_8_ci_lower_strictly_positive": True, "all_router_ci_lower_strictly_positive": True,
            "negative_work_bearing_ci_rejected_except_bounded_m1": bool(allow_bounded_m1_tradeoff),
            "m1_mixed_penalty_us_strictly_less_than": 3 if allow_bounded_m1_tradeoff else None,
            "memory_limit_bytes_unchanged": LIMIT},
        "rows": rows, "negative_ci_rows": [r for r in rows if r["ci95"][1] < 0],
        "negative_median_rows": [r for r in rows if r["speedup_percent"] < 0],
        "m1_mixed": [{**r, "interpretation": "inconclusive" if r["ci95"][0] <= 0 <= r["ci95"][1]
                       else "measured regression" if r["ci95"][1] < 0
                       else "positive local evidence"} for r in rows if r["case"] == "local-m1-mixed"],
        "same_variant_controls": [r for r in rows if not r["promotion_eligible"]],
        "reason": "Remote inputs use global experts 0..63; measured EP rank owns 64..95. Owners do real work before the final all-reduce. Empty-rank overhead alone does not establish the collective critical path.",
        "limitations": ["Single-rank synthetic timing excludes EP collective and full serving.",
            "The one-token mixed case may slow serving; its frequency and weighted impact are unknown. The explicit exception, when enabled, records the rejected strict review and permits measurement only.",
            "The official check must establish full-model correctness, memory fit and distributed latency.",
            "No weighted serving gain or 2x score is inferred; all negative rows remain visible."],
        "score_authorized": False, "full_model_validated": False, "official_score": None,
        "leaderboard_delta": "unmeasured", "official_quota_consumed_by_review": 0}


def validate_review_receipt(review_path, run_path, candidate, manifest, *, root=ROOT):
    """Revalidate and return prepare-compatible receipts, exclusively for CHECK.

    The caller must enforce its check-only command path; this never authorizes a
    score. Every record is recomputed, so modifying evidence invalidates a saved
    review rather than silently reapproving it.
    """
    require(candidate == CANDIDATE, "Review applies only to S029b")
    require(manifest == read(Path(root) / "candidates" / candidate / "manifest.json"),
            "Preparation manifest differs from reviewed artifact")
    saved = read(review_path)
    fresh = review(Path(run_path), root=Path(root),
                   allow_bounded_m1_tradeoff=saved.get("bounded_m1_tradeoff_accepted") is True)
    require(saved == fresh, "Saved review no longer matches exact current evidence")
    return [{"family": FAMILY, "path": fresh["report_path"],
        "report_sha256": fresh["report_sha256"], "session_sha256": fresh["session_sha256"],
        "decision": fresh["automatic_decision"], "review_decision": fresh["decision"],
        "review_path": str(Path(review_path).resolve()), "review_sha256": sha(review_path),
        "allowed_mode": "check", "score_authorized": False,
        "bounded_m1_tradeoff_accepted": fresh["bounded_m1_tradeoff_accepted"],
        "original_strict_review": fresh["original_strict_review"],
        "negative_ci_rows": fresh["negative_ci_rows"], "negative_median_rows": fresh["negative_median_rows"],
        "m1_mixed": fresh["m1_mixed"], "same_variant_controls": fresh["same_variant_controls"],
        "limitations": fresh["limitations"]}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--accept-bounded-m1-tradeoff", action="store_true",
                        help="Explicit CHECK-only exception: retain strict rejection, allow <3 us m1 mixed penalty")
    args = parser.parse_args()
    result = review(args.report, allow_bounded_m1_tradeoff=args.accept_bounded_m1_tradeoff)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(result["decision"] + ": " + str(args.output))


if __name__ == "__main__":
    main()
