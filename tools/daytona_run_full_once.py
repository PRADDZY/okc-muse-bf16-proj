"""Create one short-lived Daytona H200 sandbox, run the off-board benchmark, and delete it."""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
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
sys.path.insert(0, str(ROOT))

from tools.daytona_benchmark_helpers import validate_screening_runner_options


IMAGE = "lmsysorg/sglang@sha256:8cfc5a72cb296771f5f8a4a4688cb6d05685610a830cbb616fa4ab0eb7bb2b0a"
ANS_PROBE_IMAGE = "lmsysorg/sglang@sha256:9611bd4c5624b0e9e17829506188a12f17205f2083de0dd44d6c521733553a50"
FILES = (
    "submission.py",
    "submission.pilot_wide.py",
    "submission.pilot_shared.py",
    "baseline.py",
    "reference.py",
    "checks.py",
    "profiles/okc_muse_bf16_proj_benchmarks.json",
    "profiles/daytona_overhead_reference.json",
    "profiles/judge_official_best_1adad13d7d3447a9.json",
    "tools/daytona_benchmark_helpers.py",
    "tools/daytona_full_benchmark.py",
    "tools/daytona_judge_pairs.py",
    "tools/daytona_ncu_cases.py",
    "tools/daytona_ans_probe.py",
    "third_party/keell0renz/__init__.py",
    "third_party/keell0renz/muse_bf16_proj.py",
    "third_party/keell0renz/route_manifest.json",
    "third_party/keell0renz/LICENSE",
    "third_party/keell0renz/NOTICE",
    "third_party/keell0renz/SOURCE.md",
)
REMOTE_HOME = "/home/daytona"
REMOTE_DIR = f"{REMOTE_HOME}/okc-full-benchmark"
REMOTE_ZIP = f"{REMOTE_HOME}/okc-full-benchmark.zip"
REMOTE_JSON = f"{REMOTE_DIR}/daytona_full_benchmark.json"
REMOTE_LOG = f"{REMOTE_DIR}/daytona_full_benchmark.log"
REMOTE_EXIT = f"{REMOTE_DIR}/daytona_full_benchmark.exit"
REMOTE_NCU = f"{REMOTE_DIR}/daytona_ncu.ncu-rep"
REMOTE_NCU_LOG = f"{REMOTE_DIR}/daytona_ncu.log"
REMOTE_NCU_READY = f"{REMOTE_DIR}/daytona_ncu.ready"
REMOTE_NCU_TRIGGER = f"{REMOTE_DIR}/daytona_ncu.trigger"
REMOTE_NCU_BIN_FILE = f"{REMOTE_DIR}/daytona_ncu.bin"


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"required environment variable is not set: {name}")
    return value


def load_cli_login_if_needed() -> None:
    """Use the active Daytona CLI profile when this shell has no exported JWT."""
    if all(os.environ.get(name) for name in
           ("DAYTONA_API_URL", "DAYTONA_JWT_TOKEN", "DAYTONA_ORGANIZATION_ID")):
        return
    configured = os.environ.get("DAYTONA_CONFIG_DIR")
    candidates = []
    if configured:
        candidates.append(pathlib.Path(configured) / "config.json")
    if os.environ.get("APPDATA"):
        candidates.append(pathlib.Path(os.environ["APPDATA"]) / "daytona" / "config.json")
    candidates.append(pathlib.Path.home() / ".config" / "daytona" / "config.json")
    config_path = next((path for path in candidates if path.is_file()), None)
    if config_path is None:
        return
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        active = config.get("activeProfile")
        profile = next((item for item in config.get("profiles", []) if item.get("id") == active), None)
        api = profile.get("api", {}) if profile else {}
        token = api.get("token", {}) or {}
        values = {
            "DAYTONA_API_URL": api.get("url"),
            "DAYTONA_JWT_TOKEN": token.get("accessToken"),
            "DAYTONA_ORGANIZATION_ID": profile.get("activeOrganizationId") if profile else None,
        }
    except (OSError, ValueError, TypeError):
        return
    for name, value in values.items():
        if value:
            os.environ.setdefault(name, value)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-dir", default=str(ROOT / "profiles"))
    parser.add_argument("--sandbox-id", help="resume the benchmark in an existing H200 sandbox")
    parser.add_argument("--incumbent", default="submission.keell0renz_standalone.py")
    parser.add_argument("--require-ag-plan", default=None, help="require layer:m:mode AG plan and observed call")
    parser.add_argument("--candidate", default="submission.pilot_shared.py")
    parser.add_argument("--screen-case", default=None,
                        help="paired one-shape regression screen, formatted layer:m (requires --aa-control)")
    parser.add_argument("--screen-repetitions", type=int, default=20,
                        help="balanced graph replays for --screen-case")
    parser.add_argument("--judge-shaped-pairs", action="store_true",
                        help="collect 30-shape opposite-order samples and apply the reconstructed official estimator")
    parser.add_argument("--judge-repetitions", type=int, default=60,
                        help="raw samples per arm and shape in --judge-shaped-pairs mode")
    parser.add_argument("--judge-calibration-repetitions", type=int, default=40,
                        help="same-session sleep-graph calibration repetitions per shape")
    parser.add_argument("--baseline-contract", default="baseline.py", help="baseline source; alternatives are diagnostic only")
    parser.add_argument("--image", default=None,
                        help="Daytona image; defaults to the OKC image, or the pinned compatible SGLang release for --ans-probe")
    parser.add_argument("--install-flashinfer", action="store_true",
                        help="install flashinfer-python before benchmarking")
    parser.add_argument("--control", default=None, help="optional earlier candidate to compare in the same session")
    parser.add_argument("--dependency", action="append", default=[],
                        help="additional repository file required by candidate/control at runtime; repeat as needed")
    parser.add_argument("--aa-control", action="store_true",
                        help="time the candidate source a second time as an A/A arm")
    parser.add_argument("--independent-composite", action="store_true",
                        help="benchmark a pinned external composite without incumbent route freezing")
    parser.add_argument("--independent-candidate", action="store_true",
                        help="time a correctness-passing standalone candidate against SGLang/A-A even if incumbent co-loading fails")
    parser.add_argument("--freeze-to-incumbent", action="store_true",
                        help="hold non-tested candidate route/config choices equal to incumbent")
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
    parser.add_argument("--probe-ncu", action="store_true",
                        help="create a temporary H200 sandbox and inspect Nsight Compute availability")
    parser.add_argument("--profile-ncu", action="store_true",
                        help="profile selected candidate cases with Nsight Compute")
    parser.add_argument("--ans-probe", action="store_true",
                        help="run the deterministic unpooler M=256 probe under Compute Sanitizer synccheck")
    parser.add_argument("--profile-case", choices=tuple(
        f"{layer}{m}" for m in (1, 16, 32, 8, 128, 256)
        for layer in ("qkv", "o", "pooler", "unpooler", "router")),
                        action="append", default=None)
    args = parser.parse_args()
    if args.require_ag_plan and not re.fullmatch(r"[a-z_]+:[0-9]+:(?:tn|nn|rownn)", args.require_ag_plan):
        parser.error("--require-ag-plan must be layer:m:mode with mode tn, nn, or rownn")
    if args.independent_composite and (not args.aa_control or args.freeze_to_incumbent):
        parser.error("--independent-composite requires --aa-control and cannot use --freeze-to-incumbent")
    if args.independent_candidate and (not args.aa_control or args.freeze_to_incumbent):
        parser.error("--independent-candidate requires --aa-control and cannot use --freeze-to-incumbent")
    if args.independent_candidate and args.independent_composite:
        parser.error("choose only one independent candidate mode")
    if args.screen_case:
        if not re.fullmatch(r"(?:qkv_gate|o|pooler|unpooler|router):(1|8|16|32|128|256)",
                            args.screen_case):
            parser.error("--screen-case must be a scored layer:m case such as pooler:128")
        if not args.aa_control or args.screen_repetitions < 6:
            parser.error("--screen-case requires --aa-control and at least six repetitions")
        if args.profile_ncu or args.probe_ncu or args.ans_probe or args.control:
            parser.error("--screen-case cannot be combined with diagnostic or extra control modes")
    if args.judge_shaped_pairs:
        if (args.screen_case or args.profile_ncu or args.probe_ncu or args.ans_probe
                or args.control or args.aa_control or args.independent_composite
                or args.independent_candidate or args.freeze_to_incumbent
                or args.require_ag_plan or args.require_unchanged_rq128
                or args.require_rs128_routes or args.require_cutlass_pooler256
                or args.require_qkv256_gqx or args.require_pooler128_gq
                or args.require_qkv128_gqx or args.require_unpooler256_ans):
            parser.error("--judge-shaped-pairs runs a separate baseline/candidate collector and cannot use other comparison or diagnostic modes")
        if args.judge_repetitions < 2 or args.judge_repetitions % 2:
            parser.error("--judge-repetitions must be positive and even")
        if args.judge_calibration_repetitions < 10:
            parser.error("--judge-calibration-repetitions must be at least 10")
    if args.image is None:
        args.image = ANS_PROBE_IMAGE if args.ans_probe else IMAGE
    try:
        validate_screening_runner_options(
            args.require_rs128_routes, args.require_cutlass_pooler256,
            args.aa_control, args.freeze_to_incumbent,
            diagnostic_mode=args.probe_ncu or args.profile_ncu,
            require_qkv256_gqx=args.require_qkv256_gqx,
            require_pooler128_gq=args.require_pooler128_gq,
            require_qkv128_gqx=args.require_qkv128_gqx,
            require_unpooler256_ans=args.require_unpooler256_ans)
    except ValueError as exc:
        parser.error(str(exc))
    if args.ans_probe and (args.probe_ncu or args.profile_ncu or args.aa_control or args.control):
        parser.error("--ans-probe cannot be combined with NCU profiling or multi-arm controls")
    extra_files = [ROOT / args.incumbent, ROOT / args.candidate, ROOT / args.baseline_contract]
    if args.control:
        extra_files.append(ROOT / args.control)
    extra_files.extend(ROOT / path for path in args.dependency)
    if any(not path.resolve().is_relative_to(ROOT.resolve()) or not path.is_file() for path in extra_files):
        raise RuntimeError("candidate/control must be existing files inside the repository root")
    profile_dir = pathlib.Path(args.profile_dir)
    profile_dir.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    sandbox_name = f"okc-muse-full-{run_id}"
    bundle_path = pathlib.Path(os.environ.get("TEMP", "/tmp")) / f"okc-full-{run_id}.zip"
    log_path = profile_dir / f"daytona_full_{run_id}.log"
    result_path = profile_dir / f"daytona_full_{run_id}.json"

    load_cli_login_if_needed()
    api_url = require_env("DAYTONA_API_URL").rstrip("/")
    jwt = require_env("DAYTONA_JWT_TOKEN")
    organization_id = require_env("DAYTONA_ORGANIZATION_ID")
    headers = {
        "Authorization": f"Bearer {jwt}",
        "X-Daytona-Organization-ID": organization_id,
    }
    if not args.sandbox_id:
        try:
            capacity = requests.get(
                f"{api_url}/organizations/{organization_id}/gpu-capacity",
                headers=headers,
                timeout=30,
            )
        except requests.exceptions.Timeout as exc:
            print(
                f"capacity preflight timed out ({type(exc).__name__}); "
                "attempting the actual on-demand H200 sandbox create",
                flush=True,
            )
        else:
            if capacity.status_code >= 500:
                print(
                    f"capacity preflight returned HTTP {capacity.status_code}; "
                    "attempting the actual on-demand H200 sandbox create",
                    flush=True,
                )
            else:
                capacity.raise_for_status()
                report = capacity.json()
                h200 = next((item for item in report.get("capacity", []) if item.get("gpuType") == "H200"), {})
                print(f"capacity observed={report.get('observedAt')} H200 on_demand={h200.get('availableOnDemand')} spot={h200.get('availableSpot')}", flush=True)
                if int(h200.get("availableOnDemand", 0)) < 1:
                    print("no immediate H200 capacity; Daytona will queue this on-demand request until capacity frees or its create timeout expires", flush=True)

    with zipfile.ZipFile(bundle_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for relative in dict.fromkeys((*FILES, *(str(path.relative_to(ROOT)) for path in extra_files))):
            source = ROOT / relative
            archive.write(source, arcname=relative)
    print(f"bundle_bytes={bundle_path.stat().st_size}", flush=True)
    print(f"daytona_image={args.image}", flush=True)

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
    setup_log = ""
    failure = None
    try:
        if args.sandbox_id:
            sandbox = client.get(args.sandbox_id)
            print(f"reattached existing H200 sandbox id={sandbox.id}", flush=True)
        else:
            print("creating one ephemeral H200 sandbox (16 CPU, 96 GiB RAM, 128 GiB disk, 90-minute TTL)", flush=True)
            sandbox = client.create(
                CreateSandboxFromImageParams(
                    name=sandbox_name,
                    image=args.image,
                    resources=Resources(cpu=16, memory=96, disk=128, gpu=1, gpu_type=GpuType.H200),
                    auto_delete_interval=0,
                    auto_stop_interval=0,
                    ttl_minutes=90,
                    ephemeral=True,
                ),
                timeout=1800,
            )
            print(f"sandbox_created id={sandbox.id}", flush=True)

        gpu = sandbox.process.exec(
            "nvidia-smi --query-gpu=name,uuid,memory.total,driver_version,power.limit,clocks.current.graphics,clocks.current.memory --format=csv,noheader",
            timeout=60)
        gpu_diagnostics = (gpu.result or "").strip()
        print(f"gpu_diagnostics={gpu_diagnostics} exit={gpu.exit_code}", flush=True)
        if gpu.exit_code != 0 or "H200" not in gpu_diagnostics:
            raise RuntimeError("created sandbox did not report an NVIDIA H200")

        sandbox.process.exec(f"mkdir -p {REMOTE_DIR}", timeout=30)
        sandbox.fs.upload_file(bundle_path.read_bytes(), REMOTE_ZIP, timeout=120)
        unpack = sandbox.process.exec(
            "python -c \"import zipfile; zipfile.ZipFile('/home/daytona/okc-full-benchmark.zip').extractall('/home/daytona/okc-full-benchmark')\"",
            timeout=120,
        )
        if unpack.exit_code != 0:
            raise RuntimeError(f"bundle extraction failed: {unpack.result[-2000:]}")
        if args.install_flashinfer:
            print("installing flashinfer-python in the development sandbox", flush=True)
            install = sandbox.process.exec(
                "python -m pip install -U flashinfer-python --break-system-packages", timeout=600
            )
            setup_log = "flashinfer install:\n" + (install.result or "")
            if install.exit_code != 0:
                raise RuntimeError(f"FlashInfer installation failed: {(install.result or '')[-2000:]}")
        if args.judge_shaped_pairs:
            print("bundle_uploaded; starting off-board judge-estimator reconstruction on H200", flush=True)
            command = (
                f"bash -lc 'nohup python -u {REMOTE_DIR}/tools/daytona_judge_pairs.py "
                f"--candidate {args.candidate} --baseline-contract {args.baseline_contract} "
                f"--repetitions-per-arm {args.judge_repetitions} "
                f"--calibration-repetitions {args.judge_calibration_repetitions} "
                f"--container-image {args.image} "
                f"--output {REMOTE_JSON} > {REMOTE_LOG} 2>&1; echo $? > {REMOTE_EXIT}' "
                f"</dev/null >/dev/null 2>&1 & echo judge_pairs_pid:$!"
            )
        elif args.ans_probe:
            command = (
                f"bash -lc 'compute-sanitizer --tool synccheck --error-exitcode 1 "
                f"python -u {REMOTE_DIR}/tools/daytona_ans_probe.py --candidate {args.candidate} "
                f"> {REMOTE_LOG} 2>&1; status=$?; "
                f"printf \"%s\\n\" \"{{\\\"diagnostic\\\":\\\"ans_probe\\\",\\\"exit_code\\\":$status}}\" > {REMOTE_JSON}; "
                f"echo $status > {REMOTE_EXIT}' </dev/null >/dev/null 2>&1 & echo ans_probe_pid:$!"
            )
            print("bundle_uploaded; starting Compute Sanitizer synccheck for unpooler M=256", flush=True)
        elif args.probe_ncu:
            command = (
                f"bash -lc '{{ command -v ncu || true; ncu --version 2>&1 || true; "
                f"cat /etc/os-release; "
                f"apt-cache policy cuda-nsight-compute-13-0 nsight-compute-2025.1.0 2>&1 || true; }} "
                f"> {REMOTE_LOG} 2>&1; echo 0 > {REMOTE_EXIT}' "
                f"</dev/null >/dev/null 2>&1 & echo probe_pid:$!"
            )
            print("bundle_uploaded; probing Nsight Compute availability", flush=True)
        elif args.profile_ncu:
            profile_cases = args.profile_case or [
                "pooler128", "qkv128", "unpooler128", "pooler1", "pooler8"]
            profile_args = " ".join(f"--case {case}" for case in profile_cases)
            command = (
                f"bash -lc 'set +e; "
                f": > {REMOTE_NCU_LOG}; "
                f"NCU_BIN=$(command -v ncu); "
                f"if ! $NCU_BIN --help 2>&1 | grep -q -- --process-id; then "
                f"NCU_INSTALL_DIR=/tmp/nsight-compute-2026.3.1; "
                f"NCU_RUNFILE=/tmp/nsight_compute-linux-x86_64-2026.3.1.2.run; "
                f"echo Installing_Nsight_Compute_2026.3.1_for_post_prepare_attach >> {REMOTE_NCU_LOG}; "
                f"curl -fL --retry 2 --connect-timeout 20 "
                f"https://developer.nvidia.com/downloads/assets/tools/secure/nsight-compute/2026_3_1/"
                f"nsight_compute-linux-x86_64-2026.3.1.2.run -o $NCU_RUNFILE >> {REMOTE_NCU_LOG} 2>&1 && "
                f"sh $NCU_RUNFILE --quiet -- -noprompt -targetpath=$NCU_INSTALL_DIR >> {REMOTE_NCU_LOG} 2>&1 && "
                f"rm -f $NCU_RUNFILE && NCU_BIN=$NCU_INSTALL_DIR/ncu; fi; "
                f"if ! $NCU_BIN --help 2>&1 | grep -q -- --process-id; then "
                f"echo Nsight_Compute_with_process_id_support_required >> {REMOTE_NCU_LOG}; "
                f"echo 71 > {REMOTE_EXIT}; exit 71; fi; "
                f"$NCU_BIN --version >> {REMOTE_NCU_LOG} 2>&1; "
                f"NCU_DIR=${{NCU_BIN%/*}}; export PATH=$NCU_DIR:$PATH; "
                f"echo $NCU_BIN > {REMOTE_NCU_BIN_FILE}; "
                f"python -u {REMOTE_DIR}/tools/daytona_ncu_cases.py --candidate {args.candidate} {profile_args} "
                f"--ready-file {REMOTE_NCU_READY} --trigger-file {REMOTE_NCU_TRIGGER} "
                f"> {REMOTE_LOG} 2>&1 & target_pid=$!; "
                f"for i in $(seq 1 240); do test -f {REMOTE_NCU_READY} && break; "
                f"kill -0 $target_pid 2>/dev/null || break; sleep 1; done; "
                f"if ! test -f {REMOTE_NCU_READY}; then wait $target_pid; status=$?; "
                f"echo target_prepare_failed:$status; echo $status > {REMOTE_EXIT}; exit $status; fi; "
                f"$NCU_BIN --mode attach --process-id $target_pid "
                f"--graph-profiling node --section SpeedOfLight "
                f"--section ComputeWorkloadAnalysis --section LaunchStats --section Occupancy "
                f"--section MemoryWorkloadAnalysis --section SchedulerStats "
                f"--section WarpStateStats --section SourceCounters --csv -o {REMOTE_NCU} "
                f">> {REMOTE_NCU_LOG} 2>&1 & ncu_pid=$!; attached=0; "
                f"for i in $(seq 1 120); do grep -q Connected {REMOTE_NCU_LOG} && attached=1 && break; "
                f"kill -0 $ncu_pid 2>/dev/null || break; sleep 0.25; done; "
                f"if test $attached -ne 1; then cat {REMOTE_NCU_LOG}; kill $target_pid $ncu_pid 2>/dev/null; "
                f"wait $target_pid 2>/dev/null; echo 70 > {REMOTE_EXIT}; exit 70; fi; "
                f"touch {REMOTE_NCU_TRIGGER}; wait $ncu_pid; ncu_status=$?; "
                f"wait $target_pid; target_status=$?; cat {REMOTE_NCU_LOG} >> {REMOTE_LOG}; "
                f"if test $ncu_status -ne 0; then status=$ncu_status; else status=$target_status; fi; "
                f"echo $status > {REMOTE_EXIT}; exit $status' "
                f"</dev/null >/dev/null 2>&1 & echo ncu_attach_pid:$!"
            )
            print("bundle_uploaded; preparing routes, then attaching NCU after correctness and graph capture", flush=True)
        else:
            print("bundle_uploaded; starting full correctness-gated 30-shape CUDA-graph benchmark", flush=True)
            command = (
            f"bash -lc 'nohup python -u {REMOTE_DIR}/tools/daytona_full_benchmark.py "
            f"--incumbent {args.incumbent} --candidate {args.candidate} "
            f"--baseline-contract {args.baseline_contract} "
            f"{('--require-ag-plan ' + args.require_ag_plan + ' ') if args.require_ag_plan else ''}"
            f"{('--control ' + args.control + ' ') if args.control else ''}"
            f"{''.join(f'--source-dependency {path} ' for path in args.dependency)}"
            f"{'--aa-control ' if args.aa_control else ''}"
            f"{'--independent-composite ' if args.independent_composite else ''}"
            f"{'--independent-candidate ' if args.independent_candidate else ''}"
            f"{'--freeze-to-incumbent ' if args.freeze_to_incumbent else ''}"
            f"{'--require-unchanged-rq128 ' if args.require_unchanged_rq128 else ''}"
            f"{'--require-rs128-routes ' if args.require_rs128_routes else ''}"
            f"{'--require-cutlass-pooler256 ' if args.require_cutlass_pooler256 else ''}"
            f"{'--require-qkv256-gqx ' if args.require_qkv256_gqx else ''}"
            f"{'--require-pooler128-gq ' if args.require_pooler128_gq else ''}"
            f"{'--require-qkv128-gqx ' if args.require_qkv128_gqx else ''}"
            f"{'--require-unpooler256-ans ' if args.require_unpooler256_ans else ''}"
            f"{('--screen-case ' + args.screen_case + ' ') if args.screen_case else ''}"
            f"{('--screen-repetitions ' + str(args.screen_repetitions) + ' ') if args.screen_case else ''}"
            f"--output {REMOTE_JSON} > {REMOTE_LOG} 2>&1; echo $? > {REMOTE_EXIT}' "
            f"</dev/null >/dev/null 2>&1 & echo benchmark_pid:$!"
            )
        launch = sandbox.process.exec(command, cwd=REMOTE_DIR, timeout=60)
        print(f"benchmark_launched {launch.result.strip()}", flush=True)
        deadline = time.monotonic() + 24 * 60
        exit_code = None
        while time.monotonic() < deadline:
            try:
                poll = sandbox.process.exec(
                    f"if test -f {REMOTE_EXIT}; then echo DONE; cat {REMOTE_EXIT}; else echo RUNNING; fi; tail -n 4 {REMOTE_LOG} 2>/dev/null",
                    timeout=45,
                )
            except Exception as exc:
                print(f"controller_poll_retry={type(exc).__name__}", flush=True)
                time.sleep(10)
                continue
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
            if args.profile_ncu and exit_code == 0:
                report_csv = f"{REMOTE_DIR}/daytona_ncu_{run_id}.csv"
                source_csv = f"{REMOTE_DIR}/daytona_ncu_{run_id}_source.csv"
                export = sandbox.process.exec(
                    f"read -r NCU_BIN < {REMOTE_NCU_BIN_FILE}; "
                    f"\"$NCU_BIN\" --import {REMOTE_NCU} --page raw --csv > {report_csv}",
                    timeout=180)
                if export.exit_code != 0:
                    failure = f"NCU report export failed: {(export.result or '')[-1000:]}"
                else:
                    csv_data = sandbox.fs.download_file(report_csv, 120)
                    (profile_dir / f"daytona_ncu_{run_id}.csv").write_bytes(csv_data)
                    source_export = sandbox.process.exec(
                        f"read -r NCU_BIN < {REMOTE_NCU_BIN_FILE}; "
                        f"\"$NCU_BIN\" --import {REMOTE_NCU} --page source "
                        f"--print-source sass --csv > {source_csv}",
                        timeout=180)
                    if source_export.exit_code != 0:
                        failure = (f"NCU source-page export failed: "
                                   f"{(source_export.result or '')[-1000:]}")
                    else:
                        source_data = sandbox.fs.download_file(source_csv, 120)
                        (profile_dir / f"daytona_ncu_{run_id}_source.csv").write_bytes(source_data)
            try:
                benchmark_logs = sandbox.fs.download_file(REMOTE_LOG, 120).decode("utf-8", errors="replace")
            except Exception:
                pass
            if args.probe_ncu or args.profile_ncu:
                probe = {"ncu_probe": True} if args.probe_ncu else {"ncu_profile": True}
                if args.profile_ncu:
                    probe.update({
                        "candidate_source": args.candidate,
                        "profile_cases": args.profile_case or [
                            "pooler128", "qkv128", "unpooler128", "pooler1", "pooler8"],
                        "attach_mode": "post_prepare_correctness_and_cuda_graph_capture",
                        "graph_profiling": "node",
                    })
                    try:
                        profile_data = sandbox.fs.download_file(REMOTE_NCU, 120)
                        if profile_data:
                            profile_path = profile_dir / f"daytona_ncu_{run_id}.ncu-rep"
                            profile_path.write_bytes(profile_data)
                            probe["ncu_report"] = str(profile_path)
                    except Exception as exc:
                        failure = failure or f"NCU report download failed: {type(exc).__name__}: {exc}"
                    try:
                        ncu_log = sandbox.fs.download_file(REMOTE_NCU_LOG, 120).decode(
                            "utf-8", errors="replace")
                        benchmark_logs += "\n--- Nsight Compute attach log ---\n" + ncu_log
                    except Exception:
                        pass
                result_path.write_text(json.dumps(probe, indent=2) + "\n", encoding="utf-8")
                benchmark_result = probe
            else:
                downloaded = sandbox.fs.download_file(REMOTE_JSON, 120)
                if downloaded:
                    result_path.write_bytes(downloaded)
                    benchmark_result = json.loads(downloaded.decode("utf-8"))
            if benchmark_result:
                benchmark_result["daytona_image"] = args.image
                benchmark_result["daytona_gpu_diagnostics"] = gpu_diagnostics
                benchmark_result["flashinfer_installed_by_runner"] = bool(args.install_flashinfer)
                result_path.write_text(json.dumps(benchmark_result, indent=2) + "\n", encoding="utf-8")
        except Exception as exc:
            failure = failure or f"result download failed: {type(exc).__name__}: {exc}"
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        print(f"run_error={failure}", flush=True)
    finally:
        log_path.write_text((setup_log + "\n" + benchmark_logs).strip() + "\n", encoding="utf-8")
        if sandbox is not None:
            try:
                print("deleting H200 sandbox", flush=True)
                sandbox.delete(timeout=120, wait=True)
                print("sandbox_deleted=true", flush=True)
            except Exception as exc:
                failure = failure or f"sandbox deletion failed: {type(exc).__name__}: {exc}"
                print(f"sandbox_delete_error={type(exc).__name__}: {exc}", flush=True)
        elif not args.sandbox_id:
            # create() can time out while its server-side snapshot build keeps
            # running. Clean up the named pending sandbox rather than leave an
            # orphaned GPU reservation behind.
            try:
                pending = [item for item in client.list()
                           if item.name == sandbox_name]
                for item in pending:
                    print(f"deleting pending sandbox id={item.id}", flush=True)
                    item.delete(timeout=120, wait=True)
                    print(f"pending_sandbox_deleted id={item.id}", flush=True)
            except Exception as exc:
                failure = failure or f"pending sandbox cleanup failed: {type(exc).__name__}: {exc}"
                print(f"pending_sandbox_cleanup_error={type(exc).__name__}: {exc}", flush=True)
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
