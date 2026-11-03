"""Reconstruct official OKC scoring from returned samples, without GPU jobs."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from audit_scoring import load_totals, score


def paired_estimate(ratios):
    if not ratios or len(ratios) % 2:
        raise ValueError("complete adjacent pairs are required")
    return statistics.median(
        math.sqrt(a * b) for a, b in zip(ratios[::2], ratios[1::2])
    )


def audit(profile):
    rows = profile["benchmarks"]
    findings = []
    for row in rows:
        overhead = row["replay_overhead"]["overhead_ns"]
        base, candidate = row["baseline_runs_ns"], row["runs_ns"]
        if len(base) != len(candidate) or any(x <= overhead for x in base + candidate):
            raise ValueError("invalid timing sample arrays")
        ratios = [(a - overhead) / (b - overhead) for a, b in zip(base, candidate)]
        reconstructed = paired_estimate(ratios)
        relative_error = abs(reconstructed / row["paired_ratio"] - 1)
        if relative_error > 1e-6:
            raise ValueError(f"sample reconstruction failed: {row['case']}")
        findings.append({
            "case": row["case"], "samples": len(ratios),
            "paired_ratio": row["paired_ratio"],
            "raw_sample_reconstruction_relative_error": relative_error,
            "median_individual_ratio_relative_difference":
                statistics.median(ratios) / row["paired_ratio"] - 1,
            "overhead_identity_error_ns": abs(overhead - (
                2 * row["replay_overhead"]["one_ns"] - row["replay_overhead"]["two_ns"])),
        })
    totals = load_totals(rows)
    reconstructed_score = score(totals)
    reported = profile["summary"]["speedup"]
    if not math.isclose(reconstructed_score, reported, rel_tol=1e-12):
        raise ValueError("aggregate score reconstruction failed")
    nominal_baseline = profile["summary"].get("baseline_us", 4830.8)
    sensitivities = []
    for row in rows:
        case = row["case"]
        share = case["weight"] * row["median_ns"] / 1000 / totals[case["load"]][1]
        # Exact score arithmetic for an isolated 10% latency reduction.
        gain = (1 - 0.1 * share) ** (-1 / len(totals)) - 1
        sensitivities.append({"layer": case["layer"], "m": case["m"],
                              "load_time_share": share,
                              "aggregate_gain_if_target_10pct_faster_pct": 100 * gain})
    return {
        "job_id": profile["job_id"], "reported_score": reported,
        "reconstructed_score": reconstructed_score,
        "reported_score_us": profile["summary"]["score_us"],
        "reconstructed_score_us": nominal_baseline / reconstructed_score,
        "max_sample_reconstruction_relative_error": max(
            x["raw_sample_reconstruction_relative_error"] for x in findings),
        "max_individual_median_difference_pct": 100 * max(
            abs(x["median_individual_ratio_relative_difference"]) for x in findings),
        "shapes": findings,
        "sensitivity": sorted(sensitivities, key=lambda x:
            x["aggregate_gain_if_target_10pct_faster_pct"], reverse=True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [audit(json.loads(p.read_text(encoding="utf-8-sig"))) for p in args.profiles]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"audit_only": True, "jobs": reports}, indent=2) + "\n")
    for report in reports:
        print(json.dumps({k: v for k, v in report.items() if k not in ("shapes", "sensitivity")}))
        print("Top sensitivity:", json.dumps(report["sensitivity"][:5]))


if __name__ == "__main__":
    main()
