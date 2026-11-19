"""Reconstruct official serving scores and screen candidate curves offline."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from math import exp, isfinite, log
from pathlib import Path
from statistics import geometric_mean


BASELINE = Path(__file__).with_name("results") / "official" / "S037-scored-20261118" / "terminal.json"
LOADS = {1, 4, 16, 32}


def result_data(document):
    if not isinstance(document, dict):
        raise ValueError("expected a JSON object")
    data = document.get("data", document)
    return data.get("result", data)


def positive(row, key):
    value = row[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be a finite positive number")
    return value


def reconstruct_score(receipt):
    """Use the judge's reported ratios at their published precision."""
    frontier = result_data(receipt)["frontier"]
    ratios = [positive(point, "ratio") for point in frontier["points"]]
    return {
        "mode": "reconstruction",
        "official_score": positive(frontier, "score"),
        "reconstructed_score": geometric_mean(ratios),
    }


@dataclass(frozen=True)
class Rung:
    load: int
    speed: float
    throughput: float
    source: str


def candidate_rungs(document):
    rungs = {}
    for row in result_data(document)["rungs"]:
        load = row["concurrency"]
        if type(load) is not int or load not in LOADS or load in rungs:
            raise ValueError(f"unsupported or duplicate load {load}")
        if row.get("truncated", False):
            raise ValueError(f"candidate load {load} was truncated")
        source = row.get("source", "observed")
        if source not in ("observed", "assumed"):
            raise ValueError(f"load {load} source must be observed or assumed")
        rungs[load] = Rung(load, positive(row, "tok_s_per_user_e2e"), positive(row, "tok_s_per_gpu"), source)
    return rungs


def throughput_at_speed(curve, target):
    for index, point in enumerate(curve):
        if point.speed == target:
            return point.throughput, (point,)
        if point.speed < target:
            if index == 0:
                return None, ()
            faster = curve[index - 1]
            fraction = (log(faster.speed) - log(target)) / (log(faster.speed) - log(point.speed))
            throughput = exp((1 - fraction) * log(faster.throughput) + fraction * log(point.throughput))
            return throughput, (faster, point)
    return curve[-1].throughput, (curve[-1],)


def estimate_score(candidate, baseline, *, assume_baseline=False):
    """Estimate at the reference receipt's stock speeds and throughputs."""
    rungs = candidate_rungs(candidate)
    missing = LOADS - rungs.keys()
    if missing and not assume_baseline:
        raise ValueError(f"missing candidate loads {sorted(missing)}")
    if missing:
        reference = candidate_rungs(baseline)
        for load in missing:
            row = reference[load]
            rungs[load] = Rung(load, row.speed, row.throughput, "assumed")

    curve = []
    for row in sorted(rungs.values(), key=lambda item: (-item.speed, -item.throughput)):
        if not curve or row.throughput > curve[-1].throughput:
            curve.append(row)

    stock_points = result_data(baseline)["frontier"]["points"]
    if sorted(point["concurrency"] for point in stock_points) != sorted(LOADS):
        raise ValueError("baseline must have four credited stock loads")
    points = []
    for stock in sorted(stock_points, key=lambda point: point["concurrency"]):
        speed = positive(stock, "tok_s_per_user")
        stock_throughput = positive(stock, "stock_tok_s_per_gpu")
        throughput, supporting = throughput_at_speed(curve, speed)
        points.append({
            "concurrency": stock["concurrency"],
            "stock_tok_s_per_user": speed,
            "stock_tok_s_per_gpu": stock_throughput,
            "tok_s_per_gpu": throughput,
            "ratio": None if throughput is None else throughput / stock_throughput,
            "candidate_loads": [row.load for row in supporting],
            "uses_assumptions": any(row.source == "assumed" for row in supporting),
        })
    ratios = [point["ratio"] for point in points]
    return {
        "mode": "log_log_estimate",
        "estimated_score": geometric_mean(ratios) if None not in ratios else None,
        "observed_loads": sorted(row.load for row in rungs.values() if row.source == "observed"),
        "assumed_loads": sorted(row.load for row in rungs.values() if row.source == "assumed"),
        "points": points,
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    official = commands.add_parser("official", help="Reconstruct the geometric mean from a scored receipt")
    official.add_argument("receipt", type=Path)
    estimate = commands.add_parser("estimate", help="Estimate a frontier from a receipt or JSON object with rungs")
    estimate.add_argument("candidate", type=Path, help="A rung's source defaults to observed. Set it to assumed for projections.")
    estimate.add_argument("--baseline", type=Path, default=BASELINE, help="Scored baseline receipt. Defaults to S037.")
    estimate.add_argument("--assume-baseline", action="store_true", help="Use the baseline build's raw measurements at missing loads.")
    args = parser.parse_args()
    try:
        if args.command == "official":
            output = reconstruct_score(read_json(args.receipt))
        else:
            output = estimate_score(read_json(args.candidate), read_json(args.baseline), assume_baseline=args.assume_baseline)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
