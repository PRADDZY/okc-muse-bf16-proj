"""Summarize paired component measurements without inventing an official score."""
import argparse
import json
import math
from pathlib import Path


def timing_protocol(case):
    pairs = case.get("pairs", [])
    blocks = case.get("timing_blocks")
    if len(pairs) != 30 or case.get("blocks") != 30:
        return False, None
    if blocks is None:
        repeats = case.get("repeats_per_block", 0)
        durations = [pair[key] * repeats / 1000 for pair in pairs for key in ("stock", "candidate")]
    else:
        if len(blocks) != len(pairs):
            return False, None
        durations = []
        for pair, block in zip(pairs, blocks):
            for key in ("stock", "candidate"):
                ms = block["elapsed_ms"][key]
                if not math.isclose(pair[key] * block["repeats"] / 1000, ms, rel_tol=1e-10):
                    return False, None
                durations.append(ms)
            durations.append(block["synchronized_minimum_ms"])
    valid = all(math.isfinite(ms) and ms >= 20 for ms in durations)
    return valid, min(durations)


def summarize(path):
    run = json.loads(path.read_text())
    rows = []
    diagnostics = []
    for session in sorted(path.with_suffix("").glob("session-*.json")):
        if ".trace." in session.name:
            continue
        data = json.loads(session.read_text())
        for case in data.get("cases", []):
            paired_fields = {"tokens", "stock_us", "candidate_us", "speedup_percent",
                             "paired_bootstrap_95_percent"}
            if not paired_fields.issubset(case):
                diagnostics.append({"session": session.stem, **case})
                continue
            timing_valid, minimum_ms = timing_protocol(case)
            rows.append({"session": session.stem, "tokens": case["tokens"],
                         "case": str(case.get("name", case.get("case", case["tokens"]))),
                         "stock_us": case["stock_us"], "candidate_us": case["candidate_us"],
                         "speedup_percent": case["speedup_percent"],
                         "ci95": case["paired_bootstrap_95_percent"],
                         "promotion_eligible": (case.get("promotion_eligible", True)
                             and case.get("serving_promotion_eligible", True)
                             and data.get("deployable", True)
                             and data.get("serving_promotion_eligible", True)),
                         "timing_protocol_pass": timing_valid, "minimum_block_ms": minimum_ms,
                         "correctness_gate": case.get("correctness_gate", "unknown")})
    sessions = run.get("sessions", [])
    reproducible = (run["status"] == "PASS" and run.get("remaining_sandboxes") == 0
                    and len(sessions) == 2 and all(s["status"] == "PASS" for s in sessions))
    by_session = {}
    for row in rows:
        by_session.setdefault(row["session"], []).append(row)
    coverage = [{(row["case"], row["tokens"]) for row in cells}
                for cells in by_session.values()]
    reproducible = (reproducible and len(coverage) == 2 and coverage[0] == coverage[1])
    positive = [{(row["case"], row["tokens"]) for row in cells
                 if row["promotion_eligible"] and row["ci95"][0] > 0}
                for cells in by_session.values()]
    gain = len(positive) == 2 and bool(positive[0] & positive[1])
    regression = any(row["promotion_eligible"] and row["ci95"][1] < 0 for row in rows)
    timing_valid = bool(rows) and all(row["timing_protocol_pass"] for row in rows)
    decision = ("REVIEW_TIMING_PROTOCOL" if reproducible and not timing_valid
                else "LOCAL_SURVIVOR_REQUIRES_OFFICIAL_CHECK" if reproducible and gain and not regression
                else "REVIEW_MIXED_COMPONENT_RESULTS" if reproducible
                else "INCOMPLETE_COMPONENT_VALIDATION")
    return {"candidate": run["candidate"], "patch_sha256": run.get("patch_sha256"),
            "comparison_parent": run.get("comparison_parent"),
            "run_status": run["status"], "decision": decision, "rows": rows,
            "diagnostics": diagnostics,
            "official_score": None, "leaderboard_delta": "unmeasured",
            "official_quota_consumed": run.get("official_quota_consumed", 0),
            "remaining_sandboxes": run.get("remaining_sandboxes")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    summary = summarize(args.report)
    if args.json:
        print(json.dumps(summary, indent=2))
        return
    print(summary["candidate"] + ": " + summary["run_status"] + " / " + summary["decision"])
    print("session | case | tokens | stock us | candidate us | speedup % | paired 95% interval")
    for row in summary["rows"]:
        print(f'{row["session"]} | {row["case"]} | {row["tokens"]} | {row["stock_us"]:.3f} | '
              f'{row["candidate_us"]:.3f} | {row["speedup_percent"]:+.3f} | '
              f'[{row["ci95"][0]:+.3f}, {row["ci95"][1]:+.3f}]')
    print("Official score / leaderboard delta: unmeasured. OKC quota consumed: "
          + str(summary["official_quota_consumed"]))


if __name__ == "__main__":
    main()
