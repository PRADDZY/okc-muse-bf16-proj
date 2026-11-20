"""Allocate one H200, run paired component comparisons, persist evidence, delete it."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import tempfile
import time
import uuid

from daytona import CreateSandboxFromImageParams, GpuType, Image, Resources, SessionExecuteRequest
from serving.common import ROOT, daytona_client, daytona_credentials, daytona_get, now, safe_error, settings, write_json
from serving.preflight import allocation_checks
from serving.storage_smoke import cleanup_run
from serving.supervisor import read_report, supervise
from serving.remote_retry import retry_read, launch_once_command


BENCHMARKS = {
    "mapping": ("bench_moe.py", 1, False),
    "alignment": ("bench_moe.py", 1, False),
    "prefix": ("bench_moe.py", 1, False),
    "norm": ("bench_norm.py", 1, True),
    "combined": ("bench_norm.py", 1, True),
    "dflash": ("bench_dflash.py", 2, True),
    "selector": ("bench_selector.py", 1, True),
    "fa3": ("bench_fa3.py", 1, True),
    "draft_kv": ("bench_draft_kv.py", 1, True),
    "draft_kv_prefix": ("bench_draft_kv.py", 1, True),
    "fa4_q": ("bench_fa4.py", 1, True),
    "marlin_workspace": ("bench_workspace.py", 1, True),
    "verify_preload": ("bench_verify_preload.py", 1, True),
    "fa4_lse": ("bench_fa4.py", 1, True),
    "indexed_silu": ("bench_indexed_silu.py", 1, True),
    "ep_tiles": ("bench_ep_tiles.py", 1, False),
    "prefill_grouped": ("bench_prefill.py", 1, False),
    "projection_shard": ("bench_projection_shard.py", 1, False),
    "pooler_hopper": ("bench_pooler_hopper.py", 1, False),
    "projection_rows": ("bench_projection_rows.py", 1, False),
    "ep_tiles_diagnostic": ("bench_ep_tiles_diagnostic.py", 1, False),
    "bf16_finalize": ("bench_bf16_finalize.py", 1, False),
    "fa3_scheduler": ("bench_fa3_scheduler.py", 1, True),
    "fa3_scheduler_integration": ("bench_fa3_scheduler_integration.py", 1, True),
    "draft_window": ("bench_draft_window.py", 1, False),
    "hopper_grouped_moe": ("bench_grouped_moe.py", 1, False),
    "grouped_front_gather": ("bench_grouped_front_gather.py", 1, False),
    "grouped_row128": ("bench_grouped_row128.py", 1, False),
    "ep8_critical_path": ("bench_ep8_critical_path.py", 1, False),
    "expert_placement": ("bench_expert_placement.py", 1, False),
    "grouped_schedule_profile": ("bench_grouped_schedule_profile.py", 1, False),
    "grouped_schedule_compare": ("bench_grouped_schedule_compare.py", 1, False),
    "hopper_sequence_prefill": ("bench_hopper_sequence_prefill.py", 1, False),
    "loading_memory": ("bench_loading_memory.py", 1, False),
    "host_count": ("bench_host_count.py", 1, True),
    "route_buckets": ("bench_route_buckets.py", 1, False),
    "route_buckets_adaptive": ("bench_route_buckets_b.py", 1, False),
    "window_free": ("bench_window_free.py", 1, False),
}


def benchmark_spec(family):
    try:
        return BENCHMARKS[family]
    except KeyError as exc:
        raise ValueError("Unregistered experiment family: " + family) from exc


def process_timeout_seconds(manifest):
    value = manifest.get("benchmark_timeout_seconds", 5400)
    if type(value) is not int or not 60 <= value <= 5400:
        raise ValueError("Benchmark process timeout must be an integer from60 through5400 seconds")
    return value


def selected_benchmark(manifest, requested=None):
    """An explicit composite screen must cover a declared changed subsystem."""
    family = requested or manifest["family"]
    declared = set(manifest.get("validation_families", ())) | set(manifest.get("diagnostic_families", ()))
    if requested and requested not in declared:
        raise ValueError("Benchmark override is not a declared composite validation family")
    benchmark_spec(family)
    return family


def trace_suffixes(family):
    if not benchmark_spec(family)[2]:
        return ()
    if family == "fa3":
        return (".stock.trace.json", ".candidate.trace.json")
    if family in ("marlin_workspace", "indexed_silu"):
        return (".parent.trace.json", ".trace.json")
    return (".trace.json",)


def resume_completed_process(result, artifacts):
    """Carry forward one completed fresh process, never silently rerun its seed."""
    if not result.get("resume_from"):
        return []
    source = Path(result["resume_from"])
    raw = source.read_bytes()
    previous = json.loads(raw)
    for key in ("candidate", "patch_sha256", "family", "image", "base_commit", "comparison_parent", "fixture_sha256"):
        if previous.get(key) != result.get(key):
            raise ValueError("Resume artifact/environment mismatch: " + key)
    if previous.get("remaining_sandboxes") != 0:
        raise ValueError("Previous allocation cleanup must be verified before resuming")
    sessions = previous.get("sessions", [])
    if len(sessions) != 1 or sessions[0].get("index") != 1 or sessions[0].get("status") != "PASS" or sessions[0].get("exit_code") != 0:
        raise ValueError("Resume requires exactly one completed passing process")
    # Host retry/session orchestration may be repaired without changing the
    # completed process's uploaded benchmark, setup or numerical gates.
    host_only = {"run_experiment.py", "remote_retry.py"}
    prior_hashes = {key: value for key, value in previous["harness_sha256"].items() if key not in host_only}
    current_hashes = {key: value for key, value in result["harness_sha256"].items() if key not in host_only}
    if prior_hashes != current_hashes:
        raise ValueError("Resume benchmark/setup source differs from completed process")
    first = source.with_suffix("") / "session-1.json"
    data = json.loads(first.read_bytes())
    if data.get("status") != "PASS" or data.get("seed") != 1301 or data.get("family") != result["family"]:
        raise ValueError("Completed process identity is invalid")
    for suffix in (".json", ".log", *trace_suffixes(result["family"])):
        if not (source.with_suffix("") / ("session-1" + suffix)).is_file():
            raise ValueError("Completed process evidence is missing: " + suffix)
    copied = {}
    for path in sorted(source.with_suffix("").glob("session-1.*")):
        content = path.read_bytes()
        destination = artifacts / path.name
        if destination.exists():
            raise ValueError("Resume cannot replace existing process evidence")
        destination.write_bytes(content)
        copied[path.name] = hashlib.sha256(content).hexdigest()
    result["resumed_evidence"] = {"source_report": str(source.resolve()),
        "source_report_sha256": hashlib.sha256(raw).hexdigest(), "source_run_id": previous["run_id"],
        "process_files_sha256": copied, "completed_seed": 1301, "remaining_seed": 1302}
    return sessions


def worker(output, run_id):
    cfg = settings()
    result = read_report(output)
    candidate = ROOT / "candidates" / result["candidate"]
    manifest = json.loads((candidate / "manifest.json").read_text())
    result["patch_sha256"] = manifest["patch_sha256"]
    family = selected_benchmark(manifest, result.get("benchmark_family"))
    process_timeout = process_timeout_seconds(manifest)
    result["benchmark_timeout_seconds"] = process_timeout
    result["family"] = family
    result["artifact_family"] = manifest["family"]
    result["image"] = cfg["image"]
    result["base_commit"] = cfg["base_commit"]
    result["comparison_parent"] = manifest.get("comparison_parent")
    flags_path = candidate / "flags"
    if flags_path.is_file():
        result["flags_sha256"] = hashlib.sha256(flags_path.read_bytes()).hexdigest()
    script, gpu_count, collect_trace = benchmark_spec(family)
    if family == "window_free" and manifest.get("cache_plan"):
        script = "bench_window_free_s039.py"
    harness_files = sorted({"setup_experiment.py", "bench_moe.py", "bench_norm.py",
                            "bench_dflash.py", "paired_timing.py", script})
    if family in ("indexed_silu", "ep_tiles", "prefill_grouped", "projection_shard"):
        harness_files = sorted(set(harness_files) | {"bench_workspace.py"})
    if family == "projection_rows":
        harness_files = sorted(set(harness_files) | {"bench_pooler_hopper.py"})
    if family == "prefill_grouped":
        harness_files = sorted(set(harness_files) | {"marlin_operand_reference.py"})
    if family == "ep_tiles_diagnostic":
        harness_files = sorted(set(harness_files) | {
            "bench_workspace.py", "bench_ep_tiles.py", "marlin_operand_reference.py"})
    if family == "bf16_finalize":
        harness_files = sorted(set(harness_files) | {"bench_workspace.py"})
    if family == "draft_window":
        harness_files = sorted(set(harness_files) | {"bench_fa4.py"})
    if family == "fa3_scheduler_integration":
        harness_files = sorted(set(harness_files) | {"bench_fa3_scheduler.py"})
    if family in ("hopper_grouped_moe", "grouped_front_gather", "grouped_row128", "ep8_critical_path",
                  "grouped_schedule_profile", "grouped_schedule_compare", "hopper_sequence_prefill", "expert_placement",
                  "route_buckets", "route_buckets_adaptive"):
        harness_files = sorted(set(harness_files) | {
            "bench_workspace.py", "bench_ep_tiles.py", "bench_ep_tiles_diagnostic.py",
            "marlin_operand_reference.py"})
    if family in ("route_buckets", "route_buckets_adaptive"):
        harness_files = sorted(set(harness_files) | {"route_bucket_reference.py"})
    if family == "route_buckets_adaptive":
        harness_files = sorted(set(harness_files) | {
            "bench_route_buckets.py", "route_bucket_adaptive_reference.py"})
    if family == "hopper_grouped_moe":
        harness_files = sorted(set(harness_files) | {"validate_grouped_loading.py"})
    if family == "grouped_front_gather":
        harness_files = sorted(set(harness_files) | {"bench_grouped_moe.py"})
    if family == "grouped_row128":
        harness_files = sorted(set(harness_files) | {"bench_grouped_moe.py", "bench_grouped_front_gather.py"})
    if family == "host_count":
        harness_files = sorted(set(harness_files) | {"host_count_support.py"})
    if family == "window_free" and manifest.get("cache_plan"):
        harness_files = sorted(set(harness_files) | {"bench_window_free.py", "window_free_plan.py"})
    if family == "loading_memory":
        harness_files = sorted(set(harness_files) | {"validate_grouped_loading.py"})
    if family == "ep8_critical_path":
        harness_files = sorted(set(harness_files) | {"bench_grouped_moe.py", "ep8_critical_path.py"})
    if family == "expert_placement":
        harness_files = sorted(set(harness_files) | {"bench_grouped_moe.py", "bench_ep8_critical_path.py",
            "ep8_critical_path.py", "bench_grouped_schedule_profile.py", "expert_placement.py"})
    if family in ("grouped_schedule_profile", "grouped_schedule_compare"):
        harness_files = sorted(set(harness_files) | {"bench_grouped_moe.py", "ep8_critical_path.py",
                                                    "bench_ep8_critical_path.py", "profile_grouped_wait.py"})
    if family == "grouped_schedule_compare":
        harness_files = sorted(set(harness_files) | {"bench_grouped_schedule_profile.py",
                                                    "grouped_tile_schedule.py"})
    if family == "hopper_sequence_prefill":
        harness_files = sorted(set(harness_files) | {"bench_grouped_moe.py", "bench_ep8_critical_path.py",
                                                    "ep8_critical_path.py"})
    result["harness_sha256"] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                for name in ["run_experiment.py", "remote_retry.py", *harness_files]}
    model_fixture = (ROOT / "snapshots/draft-config-46c90f4.raw.json"
                     if family in ("fa4_q", "fa4_lse", "draft_window") else None)
    if family in ("fa3_scheduler", "fa3_scheduler_integration", "pooler_hopper", "projection_rows"):
        model_fixture = candidate / "target-config-6b5fa7b.raw.json"
    model_fixtures = [model_fixture] if model_fixture else []
    if family == "expert_placement":
        model_fixtures = [Path(tempfile.gettempdir()) / "okc-expert-routes-4239e4db.npz"]
    if family == "window_free" and manifest.get("cache_plan"):
        model_fixtures = [candidate / name for name in
                          ("target-config-6b5fa7b.raw.json", "draft-config-46c90f4.raw.json")]
    if model_fixtures:
        result["fixture_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in model_fixtures}
    result["sessions"] = []
    artifacts = Path(output).with_suffix("")
    artifacts.mkdir(parents=True, exist_ok=True)
    result["sessions"] = resume_completed_process(result, artifacts)
    client = sandbox = None
    resources = dict(cfg["component_resources"])
    resources["gpu"] = gpu_count
    def phase(name):
        result["phase"] = name
        write_json(output, result)
    phase("resources")
    try:
        org = daytona_credentials()["organization_id"]
        checks = allocation_checks(daytona_get("/organizations/" + org + "/gpu-capacity"),
                                    daytona_get("/organizations/" + org + "/usage"), resources,
                                    cfg.get("observed_total_gpu_limit"))
        result["resource_checks"] = [vars(c) for c in checks]
        admission_limit = cfg.get("observed_allocation_gpu_limit")
        admission_blocked = admission_limit is not None and resources["gpu"] > admission_limit
        if admission_limit is not None:
            result["resource_checks"].append({"name": "daytona.observed_admission_limit", "required": True,
                "status": "BLOCKED" if admission_blocked else "PASS",
                "detail": {"maximum": admission_limit, "required": resources["gpu"],
                           "evidence": cfg.get("observed_allocation_limit_evidence")}})
        if any(c.status != "PASS" for c in checks) or admission_blocked:
            result["status"] = "BLOCKED"
            return
        phase("allocation")
        client = daytona_client()
        sandbox = client.create(CreateSandboxFromImageParams(
            name="okc-" + result["candidate"].lower()[:10] + "-" + run_id,
            image=Image.base(cfg["image"]), resources=Resources(**resources, gpu_type=GpuType.H200),
            labels={"okc-purpose": "serving-component-experiment", "okc-run": run_id},
            env_vars={"MAX_JOBS": "4", "OMP_NUM_THREADS": "8", "PYTHONUNBUFFERED": "1"},
            auto_delete_interval=0, ttl_minutes=240), timeout=900)
        result.update(sandbox_id=sandbox.id, gpu_allocations_confirmed=resources["gpu"])
        device_probe = sandbox.process.exec(
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", timeout=30)
        devices = [line.strip() for line in device_probe.result.splitlines() if line.strip()]
        result["allocated_devices"] = devices
        if device_probe.exit_code or len(devices) != resources["gpu"] or any("H200" not in line for line in devices):
            raise RuntimeError("Allocated GPU does not satisfy the explicit H200 request")
        phase("setup")
        sandbox.process.exec("mkdir -p /tmp/okc", timeout=30)
        for path, remote in ((candidate / "patch.diff", "patch.diff"), (candidate / "manifest.json", "manifest.json"),
                             *((ROOT / name, name) for name in harness_files)):
            sandbox.fs.upload_file(path.read_bytes(), "/tmp/okc/" + remote, timeout=60)
        for model_fixture in model_fixtures:
            sandbox.fs.upload_file(model_fixture.read_bytes(), "/tmp/okc/" + model_fixture.name, timeout=60)
        if flags_path.is_file():
            sandbox.fs.upload_file(flags_path.read_bytes(), "/tmp/okc/flags", timeout=60)
        if manifest.get("comparison_parent"):
            parent = ROOT / "candidates" / manifest["comparison_parent"]["candidate"]
            parent_patch = (parent / "patch.diff").read_bytes()
            if hashlib.sha256(parent_patch).hexdigest() != manifest["comparison_parent"]["patch_sha256"]:
                raise RuntimeError("Comparison parent artifact changed")
            sandbox.fs.upload_file(parent_patch, "/tmp/okc/parent.patch.diff", timeout=60)
            sandbox.fs.upload_file((parent / "manifest.json").read_bytes(), "/tmp/okc/parent.manifest.json", timeout=60)
        setup = sandbox.process.exec("python /tmp/okc/setup_experiment.py", timeout=120)
        (artifacts / "setup.log").write_text(setup.result, encoding="utf-8")
        result["setup_exit_code"] = setup.exit_code
        if setup.exit_code:
            raise RuntimeError("Pinned source setup failed; see setup.log")
        phase("benchmark")
        for index in range(len(result["sessions"]), 2):
            # Refresh the SDK/proxy connection at each process boundary. This
            # reacquires only the existing sandbox; it never reallocates/restarts.
            client = daytona_client()
            sandbox = client.get(result["sandbox_id"])
            session = "bench-" + run_id + "-" + str(index + 1)
            sandbox.process.create_session(session)
            prefix = "/tmp/okc/session-" + str(index + 1)
            launcher = ["torchrun", "--standalone", "--nproc-per-node=2"] if resources["gpu"] == 2 else ["python"]
            reference_root = "/tmp/okc/reference" if manifest.get("comparison_parent") else "/tmp/okc/stock"
            command = launch_once_command(["timeout", "--kill-after=30s", str(process_timeout) + "s", *launcher, "/tmp/okc/" + script,
                                  "--stock-root", reference_root, "--family", family,
                                  "--seed", str(1301 + index), "--output", prefix + ".json"],
                                  lock_path=prefix + ".started", log_path=prefix + ".log",
                                  exit_path=prefix + ".exit")
            # The remote lock makes a response-loss retry idempotent. Never
            # apply this retry to an unguarded launch or sandbox allocation.
            retry_read(lambda: sandbox.process.execute_session_command(session,
                SessionExecuteRequest(command=command, run_async=True)))
            started = time.monotonic()
            result["active_session"] = index + 1
            write_json(output, result)
            while time.monotonic() - started < process_timeout + 100:
                try:
                    code = int(retry_read(lambda: sandbox.fs.download_file(prefix + ".exit", 30)).decode().strip())
                    break
                except Exception as exc:
                    if getattr(exc, "status_code", None) != 404:
                        raise
                time.sleep(15)
            else:
                raise TimeoutError("Benchmark process exceeded bounded runtime")
            (artifacts / ("session-" + str(index + 1) + ".log")).write_bytes(
                retry_read(lambda: sandbox.fs.download_file(prefix + ".log", 30)))
            try:
                data = json.loads(retry_read(lambda: sandbox.fs.download_file(prefix + ".json", 30)))
                write_json(artifacts / ("session-" + str(index + 1) + ".json"), data)
            except Exception as exc:
                data = {"status": "FAIL", "error": safe_error(exc)}
            result["sessions"].append({"index": index + 1, "exit_code": code, "status": data["status"],
                                       "cases": len(data.get("cases", []))})
            if collect_trace and data["status"] == "PASS":
                for suffix in trace_suffixes(family):
                    (artifacts / ("session-" + str(index + 1) + suffix)).write_bytes(
                        retry_read(lambda: sandbox.fs.download_file(prefix + suffix, 30)))
            write_json(output, result)
            if code or data["status"] != "PASS":
                raise RuntimeError("Benchmark failed; see saved session log")
        result["status"] = "PASS"
    except Exception as exc:
        result.update(status="FAIL", error=safe_error(exc))
        if type(exc).__name__ == "DaytonaBadRequestError":
            detail = str(exc)
            for key in ("api_key", "jwt_token"):
                credential = daytona_credentials().get(key)
                if credential:
                    detail = detail.replace(credential, "[redacted]")
            result["admission_error"] = re.sub(r"https?://\S+", "[URL]", detail)[:1200]
    finally:
        phase("cleanup")
        try:
            result["remaining_sandboxes"] = cleanup_run(daytona_client(), run_id)
            if result["remaining_sandboxes"]:
                result["status"] = "FAIL"
        except Exception as exc:
            result.update(status="FAIL", cleanup_error=safe_error(exc))
        phase("finished")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark-family", help="Declared subsystem of a composite artifact")
    parser.add_argument("--resume-from", type=Path, help="Preserve a completed first process and run only seed1302")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Preserve prior evidence: choose a new result path")
    manifest = json.loads((ROOT / "candidates" / args.candidate / "manifest.json").read_text())
    selected_benchmark(manifest, args.benchmark_family)
    run_id = uuid.uuid4().hex[:12]
    write_json(args.output, {"observed_at": now(), "status": "RUNNING", "run_id": run_id,
                            "candidate": args.candidate, "benchmark_family": args.benchmark_family,
                            "resume_from": str(args.resume_from.resolve()) if args.resume_from else None,
                            "gpu_allocations_confirmed": 0,
                            "official_quota_consumed": 0, "official_score": None})
    result = supervise(worker, args.output, run_id,
                       {"resources": 120, "allocation": 960, "setup": 600, "benchmark": 11200, "cleanup": 180},
                       total_seconds=240 * 60)
    print(json.dumps(result))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
