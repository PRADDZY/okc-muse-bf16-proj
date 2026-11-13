"""Summarize paired component measurements without inventing an official score."""
import argparse
import json
from pathlib import Path


def summarize(path):
    run = json.loads(path.read_text())
    rows = []
    for session in sorted(path.with_suffix("").glob("session-*.json")):
        if ".trace." in session.name:
            continue
        data = json.loads(session.read_text())
        for case in data.get("cases", []):
            rows.append({"session": session.stem, "tokens": case["tokens"],
                         "stock_us": case["stock_us"], "candidate_us": case["candidate_us"],
                         "speedup_percent": case["speedup_percent"],
                         "ci95": case["paired_bootstrap_95_percent"],
                         "correctness_gate": case.get("correctness_gate", "unknown")})
    sessions = run.get("sessions", [])
    reproducible = (run["status"] == "PASS" and run.get("remaining_sandboxes") == 0
                    and len(sessions) == 2 and all(s["status"] == "PASS" for s in sessions))
    gain = any(row["ci95"][0] > 0 for row in rows)
    regression = any(row["ci95"][1] < 0 for row in rows)
    decision = ("LOCAL_SURVIVOR_REQUIRES_OFFICIAL_CHECK" if reproducible and gain and not regression
                else "REVIEW_MIXED_COMPONENT_RESULTS" if reproducible
                else "INCOMPLETE_COMPONENT_VALIDATION")
    return {"candidate": run["candidate"], "patch_sha256": run.get("patch_sha256"),
            "run_status": run["status"], "decision": decision, "rows": rows,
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
    print("session | tokens | stock us | candidate us | speedup % | paired 95% interval")
    for row in summary["rows"]:
        print(f'{row["session"]} | {row["tokens"]} | {row["stock_us"]:.3f} | '
              f'{row["candidate_us"]:.3f} | {row["speedup_percent"]:+.3f} | '
              f'[{row["ci95"][0]:+.3f}, {row["ci95"][1]:+.3f}]')
    print("Official score / leaderboard delta: unmeasured. OKC quota consumed: "
          + str(summary["official_quota_consumed"]))


if __name__ == "__main__":
    main()
