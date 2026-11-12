"""Run on the eight-H200 node after staging verified weights and the pinned source.

This is an unofficial workload, not the hidden OKC judge. No OKC API calls.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request


class RunDeadlineExceeded(Exception):
    pass


def matrix(smoke=False):
    if smoke:
        return [{"users": 1, "conversations": 1, "context": 128, "output": 16, "turns": 2, "tool": 32}]
    return [{"users": users, "conversations": 2 * users, "context": context, "output": output,
             "turns": 4, "tool": 753}
            for users in (1, 4, 16, 32) for context, output in ((16384, 128), (80000, 512))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/sgl-workspace/sglang"))
    parser.add_argument("--models", type=Path, default=Path("/opt/okc-models"))
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("smoke", "baseline"), default="smoke")
    parser.add_argument("--timeout-minutes", type=int, default=90)
    args = parser.parse_args()
    if os.name != "posix":
        raise SystemExit("Run this harness inside the Linux GPU sandbox")
    if not 1 <= args.timeout_minutes <= 240:
        raise SystemExit("Timeout must be 1..240 minutes")
    contract = json.loads(args.contract.read_text())["contract"]
    models = json.loads(args.model_manifest.read_text())["models"]
    model_dirs = []
    for model in models:
        directory = args.models / model["repository"] / model["revision"]
        marker = json.loads((directory / "OKC_CACHE_VERIFIED.json").read_text())
        if marker["revision"] != model["revision"] or marker["files_verified"] != len(model["files"]):
            raise SystemExit("Model verification marker does not match manifest")
        model_dirs.append(str(directory))
    head = subprocess.run(["git", "-C", str(args.source), "rev-parse", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(args.source), "status", "--porcelain"], capture_output=True, text=True)
    if head.returncode or head.stdout.strip() != contract["base"]["commit"] or dirty.returncode or dirty.stdout.strip():
        raise SystemExit("Stock source must be a clean checkout of the pinned official commit")
    client = args.source / "benchmark/agentic-rollout/simulate.py"
    if not client.is_file():
        raise SystemExit("Pinned upstream workload client is missing")
    args.output.mkdir(parents=True, exist_ok=False)
    launch = list(contract["launch"]["args"])
    # Local paths point to byte-verified snapshots; these are not submission flag overrides.
    for flag, path in zip(("--model-path", "--speculative-draft-model-path"), model_dirs):
        launch[launch.index(flag) + 1] = path
    env = dict(os.environ, **contract["launch"]["env"], HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    env["PYTHONPATH"] = str(args.source / "python") + os.pathsep + env.get("PYTHONPATH", "")
    record = {"started_at": datetime.now(timezone.utc).isoformat(), "status": "RUNNING",
              "official_score": None, "benchmark_role": "unofficial stock repeatability",
              "base_commit": head.stdout.strip(), "image": contract["base"]["image"],
              "launch_args": launch, "models": [{"repository": m["repository"], "revision": m["revision"]} for m in models],
              "runs": []}
    manifest = args.output / "stock-manifest.json"
    def save():
        manifest.write_text(json.dumps(record, indent=2) + "\n")
    save()
    server = None
    deadline = time.monotonic() + args.timeout_minutes * 60
    def expired(signum, frame):
        raise RunDeadlineExceeded("Whole stock-run deadline reached")
    signal.signal(signal.SIGALRM, expired)
    signal.signal(signal.SIGTERM, expired)
    signal.alarm(args.timeout_minutes * 60)
    try:
        with (args.output / "server.log").open("w") as log:
            server = subprocess.Popen([sys.executable, "-m", "sglang.launch_server", *launch],
                                      stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
            startup = time.monotonic()
            while True:
                if server.poll() is not None:
                    raise RuntimeError("Stock server exited before becoming healthy")
                try:
                    with urllib.request.urlopen("http://127.0.0.1:30000/health", timeout=5) as response:
                        if response.status == 200:
                            break
                except (OSError, TimeoutError):
                    pass
                if time.monotonic() - startup > 1800:
                    raise TimeoutError("Stock server startup exceeded 30 minutes")
                time.sleep(5)
            record["startup_seconds"] = time.monotonic() - startup
            save()
            # Warmup is explicit and excluded from timed workload summaries.
            cases = [("warmup", matrix(True)[0])] + [(f"case-{i}", c) for i, c in enumerate(matrix(args.suite == "smoke"))]
            for name, case in cases:
                command = [sys.executable, str(client), "--base-url", "http://127.0.0.1:30000",
                           "--tokenizer", model_dirs[0], "--mode", "full-history",
                           "--conversations", str(case["conversations"]), "--concurrency", str(case["users"]),
                           "--initial-tokens", str(case["context"]), "--output-tokens", str(case["output"]),
                           "--turns", str(case["turns"]), "--tool-tokens", str(case["tool"]),
                           "--tool-delay", "1", "3", "--seed", "20261112", "--output-dir", str(args.output / name)]
                started = time.monotonic()
                with (args.output / (name + ".log")).open("w") as log:
                    completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                               timeout=max(1, deadline - time.monotonic()))
                record["runs"].append({"case": name, "parameters": case, "exit_code": completed.returncode,
                                       "elapsed_seconds": time.monotonic() - started, "scored_locally": name != "warmup"})
                save()
                if completed.returncode:
                    raise RuntimeError("Workload client failed; retain logs, exclude run from comparisons")
            record["status"] = "PASS"
    except Exception as exc:
        record["status"] = "FAIL"
        record["error"] = type(exc).__name__ + ": " + str(exc)
    finally:
        signal.alarm(0)
        if server is not None and server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait(timeout=30)
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        save()
    return 0 if record["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
