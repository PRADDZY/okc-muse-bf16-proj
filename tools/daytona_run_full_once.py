"""Create one short-lived Daytona H200 sandbox, run the off-board benchmark, and delete it."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time
import zipfile

import requests
from daytona import (
    CreateSandboxFromImageParams,
    Daytona,
    DaytonaConfig,
    GpuType,
    Resources,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
IMAGE = "pytorch/pytorch:2.11.0-cuda13.0-cudnn9-devel"
FILES = (
    "submission.py",
    "submission.pilot_wide.py",
    "submission.pilot_shared.py",
    "baseline.py",
    "reference.py",
    "checks.py",
    "tools/daytona_full_benchmark.py",
)
REMOTE_HOME = "/home/daytona"
REMOTE_DIR = f"{REMOTE_HOME}/okc-full-benchmark"
REMOTE_ZIP = f"{REMOTE_HOME}/okc-full-benchmark.zip"
REMOTE_JSON = f"{REMOTE_DIR}/daytona_full_benchmark.json"
REMOTE_LOG = f"{REMOTE_DIR}/daytona_full_benchmark.log"
REMOTE_EXIT = f"{REMOTE_DIR}/daytona_full_benchmark.exit"


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"required environment variable is not set: {name}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-dir", default=str(ROOT / "profiles"))
    parser.add_argument("--sandbox-id", help="resume the benchmark in an existing H200 sandbox")
    args = parser.parse_args()
    profile_dir = pathlib.Path(args.profile_dir)
    profile_dir.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    bundle_path = pathlib.Path(os.environ.get("TEMP", "/tmp")) / f"okc-full-{run_id}.zip"
    log_path = profile_dir / f"daytona_full_{run_id}.log"
    result_path = profile_dir / f"daytona_full_{run_id}.json"

    api_url = require_env("DAYTONA_API_URL").rstrip("/")
    jwt = require_env("DAYTONA_JWT_TOKEN")
    organization_id = require_env("DAYTONA_ORGANIZATION_ID")
    headers = {
        "Authorization": f"Bearer {jwt}",
        "X-Daytona-Organization-ID": organization_id,
    }
    if not args.sandbox_id:
        capacity = requests.get(
            f"{api_url}/organizations/{organization_id}/gpu-capacity",
            headers=headers,
            timeout=30,
        )
        capacity.raise_for_status()
        report = capacity.json()
        h200 = next((item for item in report.get("capacity", []) if item.get("gpuType") == "H200"), {})
        print(f"capacity observed={report.get('observedAt')} H200 on_demand={h200.get('availableOnDemand')} spot={h200.get('availableSpot')}", flush=True)
        if int(h200.get("availableOnDemand", 0)) < 1:
            raise RuntimeError("no on-demand H200 capacity; no sandbox was created")

    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for relative in FILES:
            source = ROOT / relative
            archive.write(source, arcname=relative)
    print(f"bundle_bytes={bundle_path.stat().st_size}", flush=True)

    config = DaytonaConfig(
        jwt_token=jwt,
        organization_id=organization_id,
        api_url=api_url,
        target="us",
        otel_enabled=False,
    )
    client = Daytona(config)
    existing = list(client.list())
    if args.sandbox_id:
        if not any(item.id == args.sandbox_id for item in existing):
            raise RuntimeError(f"requested sandbox {args.sandbox_id} is not present in the active organization")
    elif existing:
        raise RuntimeError(f"refusing to create a second sandbox; {len(existing)} already exist")

    sandbox = None
    benchmark_result = None
    benchmark_logs = ""
    failure = None
    try:
        if args.sandbox_id:
            sandbox = client.get(args.sandbox_id)
            print(f"reattached existing H200 sandbox id={sandbox.id}", flush=True)
        else:
            print("creating one ephemeral H200 sandbox (4 CPU, 8 GiB RAM, 10 GiB disk, 30-minute TTL)", flush=True)
            sandbox = client.create(
                CreateSandboxFromImageParams(
                    name="okc-muse-full-benchmark",
                    image=IMAGE,
                    resources=Resources(cpu=4, memory=8, disk=10, gpu=1, gpu_type=GpuType.H200),
                    auto_delete_interval=0,
                    auto_stop_interval=0,
                    ttl_minutes=30,
                    ephemeral=True,
                ),
                timeout=900,
            )
            print(f"sandbox_created id={sandbox.id}", flush=True)

        gpu = sandbox.process.exec("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", timeout=60)
        print(f"gpu={gpu.result.strip()} exit={gpu.exit_code}", flush=True)
        if gpu.exit_code != 0 or "H200" not in gpu.result:
            raise RuntimeError("created sandbox did not report an NVIDIA H200")

        sandbox.process.exec(f"mkdir -p {REMOTE_DIR}", timeout=30)
        sandbox.fs.upload_file(bundle_path.read_bytes(), REMOTE_ZIP, timeout=120)
        unpack = sandbox.process.exec(
            "python -c \"import zipfile; zipfile.ZipFile('/home/daytona/okc-full-benchmark.zip').extractall('/home/daytona/okc-full-benchmark')\"",
            timeout=120,
        )
        if unpack.exit_code != 0:
            raise RuntimeError(f"bundle extraction failed: {unpack.result[-2000:]}")
        install = sandbox.process.exec("python -m pip install --no-deps --break-system-packages --no-cache-dir flashinfer-python", timeout=180)
        print(f"flashinfer_install_exit={install.exit_code} tail={(install.result or '')[-1000:]}", flush=True)
        print("bundle_uploaded; starting full correctness-gated 30-shape CUDA-graph benchmark", flush=True)

        command = (
            f"bash -lc 'nohup python -u {REMOTE_DIR}/tools/daytona_full_benchmark.py "
            f"--candidate submission.pilot_shared.py --output {REMOTE_JSON} > {REMOTE_LOG} 2>&1; echo $? > {REMOTE_EXIT}' "
            f"</dev/null >/dev/null 2>&1 & echo benchmark_pid:$!"
        )
        launch = sandbox.process.exec(command, cwd=REMOTE_DIR, timeout=60)
        print(f"benchmark_launched {launch.result.strip()}", flush=True)
        deadline = time.monotonic() + 24 * 60
        exit_code = None
        while time.monotonic() < deadline:
            poll = sandbox.process.exec(
                f"if test -f {REMOTE_EXIT}; then echo DONE; cat {REMOTE_EXIT}; else echo RUNNING; fi; tail -n 4 {REMOTE_LOG} 2>/dev/null",
                timeout=45,
            )
            poll_lines = (poll.result or "").splitlines()
            if poll_lines and poll_lines[0] == "DONE":
                exit_code = int(poll_lines[1]) if len(poll_lines) > 1 else 1
                break
            print("benchmark_progress: " + " | ".join(poll_lines[-4:]), flush=True)
            time.sleep(20)
        if exit_code is None:
            failure = "benchmark exceeded 24-minute controller deadline"
        elif exit_code != 0:
            failure = f"benchmark process exited {exit_code}"
        try:
            try:
                benchmark_logs = sandbox.fs.download_file(REMOTE_LOG, 120).decode("utf-8", errors="replace")
            except Exception:
                pass
            downloaded = sandbox.fs.download_file(REMOTE_JSON, 120)
            if downloaded:
                result_path.write_bytes(downloaded)
                benchmark_result = json.loads(downloaded.decode("utf-8"))
        except Exception as exc:
            failure = failure or f"result download failed: {type(exc).__name__}: {exc}"
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        print(f"run_error={failure}", flush=True)
    finally:
        log_path.write_text(benchmark_logs, encoding="utf-8")
        if sandbox is not None:
            try:
                print("deleting H200 sandbox", flush=True)
                sandbox.delete(timeout=120, wait=True)
                print("sandbox_deleted=true", flush=True)
            except Exception as exc:
                failure = failure or f"sandbox deletion failed: {type(exc).__name__}: {exc}"
                print(f"sandbox_delete_error={type(exc).__name__}: {exc}", flush=True)
        try:
            remaining = list(client.list())
            print(f"remaining_sandboxes={len(remaining)}", flush=True)
        except Exception as exc:
            print(f"remaining_sandbox_check_error={type(exc).__name__}", flush=True)

    if benchmark_logs:
        print("benchmark_log_tail:\n" + benchmark_logs[-12000:], flush=True)
    if benchmark_result:
        print(f"result_file={result_path}", flush=True)
        print("scores=" + json.dumps(benchmark_result.get("scores", {}), sort_keys=True), flush=True)
    if failure:
        print(f"final_status=failed detail={failure}", flush=True)
        return 2
    if not benchmark_result:
        print("final_status=failed detail=no benchmark result JSON", flush=True)
        return 3
    print("final_status=complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
