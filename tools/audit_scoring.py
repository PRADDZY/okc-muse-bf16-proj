"""Reproduce OKC load scoring and quantify hypothetical improvements (CPU only)."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def load_totals(rows, reduction=None):
    result = defaultdict(lambda: [0.0, 0.0])
    for row in rows:
        case = row["case"]
        weight = case["weight"]
        fraction = reduction(case) if reduction else 0.0
        result[case["load"]][0] += weight * row["baseline_ns"] / 1000
        result[case["load"]][1] += weight * row["median_ns"] / 1000 * (1 - fraction)
    return dict(result)


def score(totals):
    return math.exp(sum(math.log(base / ours) for base, ours in totals.values()) / len(totals))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=Path("profiles/submission.combo_autotune_v2.eeffc67036b44877.json"))
    parser.add_argument("--board", type=Path, default=Path("research/20261031-restart/leaderboard.json"))
    parser.add_argument("--output", type=Path, default=Path("research/20261031-restart/score-audit.json"))
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    board = json.loads(args.board.read_text(encoding="utf-8"))
    rows = profile["benchmarks"]
    totals = load_totals(rows)
    measured = score(totals)
    reported = profile["summary"]["speedup"]
    if not math.isclose(measured, reported, rel_tol=1e-9):
        raise ValueError(f"Reconstructed {measured} disagrees with reported {reported}")
    fifth = board["rows"][4]["speedup"]
    proposals = {
        "pooler_m256_20pct_less_time": lambda c: .20 if c["layer"] == "pooler" and c["m"] == 256 else 0,
        "all_small_m_6pct_less_time": lambda c: .06 if c["m"] <= 32 else 0,
        "all_large_m_12pct_less_time": lambda c: .12 if c["m"] >= 128 else 0,
        "all_shapes_5pct_less_time": lambda c: .05,
        "small_4pct_large_5pct_less_time": lambda c: .04 if c["m"] <= 32 else .05,
    }
    sensitivity = []
    for row in rows:
        c = row["case"]
        # Fixed saving, with every other shape unchanged. This is not a forecast.
        saving_us = min(1.0, row["median_ns"] / 1000)
        altered = {k: list(v) for k, v in totals.items()}
        altered[c["load"]][1] -= saving_us * c["weight"]
        sensitivity.append({"m": c["m"], "layer": c["layer"], "load": c["load"],
                            "ours_us": row["median_ns"] / 1000,
                            "baseline_us": row["baseline_ns"] / 1000,
                            "published_uncompressed_floor_us": row["speed_of_light_ns"] / 1000,
                            "load_time_share": c["weight"] * row["median_ns"] / 1000 / totals[c["load"]][1],
                            "aggregate_gain_if_one_us_saved_pct": 100 * (score(altered) / measured - 1)})
    overheads = [r["replay_overhead"]["overhead_ns"] / 1000 for r in rows]
    out = {
        "warning": "Scenarios are score arithmetic on a historical official profile, not predictions or new GPU measurements. Published floors assume uncompressed weights and ideal bandwidth.",
        "official_job": profile["job_id"], "reconstructed_score": measured, "reported_score": reported,
        "leaderboard_fifth": fifth, "required_relative_speedup_pct": 100 * (fifth / measured - 1),
        "required_aggregate_time_reduction_pct": 100 * (1 - measured / fifth),
        "official_load_totals_us_weighted": totals,
        "official_replay_overhead_us_range": [min(overheads), max(overheads)],
        "scenarios": {name: score(load_totals(rows, transform)) for name, transform in proposals.items()},
        "shape_sensitivity": sensitivity,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k not in ("shape_sensitivity", "official_load_totals_us_weighted")}, indent=2))


if __name__ == "__main__":
    main()
