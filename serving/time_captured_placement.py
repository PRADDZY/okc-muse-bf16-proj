"""Time the placement A/B on the same private H200 as the native prefix capture."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

from daytona import SessionExecuteRequest
from serving.common import ROOT, daytona_client, now, write_json
from serving.storage_smoke import cleanup_run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capture-exit", default="exit-code", choices=("exit-code", "exit-operands"))
    args = parser.parse_args()
    report = json.loads(args.capture.read_bytes())
    dest = args.output.with_suffix("")
    if args.output.exists():
        raise SystemExit("Choose a new result path")
    dest.mkdir(parents=True, exist_ok=True)
    client = daytona_client()
    s = client.get(report["sandbox_id"])
    s041 = ROOT / "candidates/S041-skip-masked-remote-stores"
    manifest = json.loads((s041 / "manifest.json").read_bytes())
    parent = ROOT / "candidates" / manifest["comparison_parent"]["candidate"]
    elapsed = time.monotonic()
    def wait_for(path, limit):
        deadline = time.monotonic() + limit
        while time.monotonic() < deadline:
            result = s.process.exec("test -f " + path + " && cat " + path, timeout=30)
            if result.exit_code == 0:
                return int(result.result.strip())
            time.sleep(8)
        raise TimeoutError(path)
    result = {"status": "RUNNING", "started": now(), "run_id": report["run_id"],
              "sandbox_id": s.id, "source_patch_sha256": manifest["patch_sha256"],
              "checkpoint_revision": report["revision"], "device": report["device"],
              "official_quota_consumed": 0, "sessions": []}
    write_json(args.output, result)
    try:
        code = wait_for("/tmp/placement/" + args.capture_exit, 1200)
        if code:
            raise RuntimeError(f"Native prefix capture failed with exit {code}")
        data = s.fs.download_file("/tmp/placement/okc-text-routes.npz", 90)
        (dest / "text-routes.npz").write_bytes(data)
        result["route_fixture_sha256"] = sha256(data).hexdigest()
        main_dir = "/tmp/okc/"
        s.process.exec("mkdir -p /tmp/okc", timeout=30)
        harness = ("setup_experiment.py", "bench_expert_placement.py", "expert_placement.py",
                   "bench_workspace.py", "bench_moe.py", "bench_norm.py", "paired_timing.py",
                   "bench_ep8_critical_path.py", "ep8_critical_path.py", "bench_grouped_schedule_profile.py",
                   "bench_grouped_moe.py", "bench_ep_tiles_diagnostic.py", "bench_ep_tiles.py", "marlin_operand_reference.py")
        result["harness_sha256"] = {}
        for local, name in ([((ROOT / n), n) for n in harness] +
                            [(s041 / "manifest.json", "manifest.json"), (s041 / "patch.diff", "patch.diff"),
                             (parent / "manifest.json", "parent.manifest.json"), (parent / "patch.diff", "parent.patch.diff")]):
            content = local.read_bytes()
            s.fs.upload_file(content, main_dir + name, timeout=60)
            if name in harness:
                result["harness_sha256"][name] = sha256(content).hexdigest()
        setup = s.process.exec("python /tmp/okc/setup_experiment.py", timeout=120)
        (dest / "setup.log").write_text(setup.result)
        if setup.exit_code:
            raise RuntimeError("S041 source verification failed")
        for seed in (1301, 1302):
            name = "placement-" + str(seed)
            prefix = "/tmp/okc/" + name
            s.process.create_session(name)
            s.process.execute_session_command(name, SessionExecuteRequest(command=
                f"(python -u /tmp/okc/bench_expert_placement.py --stock-root /tmp/okc/reference "
                f"--seed {seed} --family expert_placement_text --output {prefix}.json > {prefix}.log 2>&1; "
                f"echo $? > {prefix}.exit)", run_async=True))
            code = wait_for(prefix + ".exit", 900)
            for ext in ("log", "json"):
                (dest / f"{name}.{ext}").write_bytes(s.fs.download_file(prefix + "." + ext, 45))
            detail = json.loads((dest / f"{name}.json").read_bytes())
            result["sessions"].append({"seed": seed, "status": detail["status"], "exit": code})
            write_json(args.output, result)
            if code or detail["status"] != "PASS":
                raise RuntimeError(f"Placement timing failed for seed {seed}")
        result["status"] = "PASS"
    except Exception as exc:
        result.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result["elapsed_seconds"] = round(time.monotonic() - elapsed)
        if result["status"] == "PASS":
            result["remaining_sandboxes"] = cleanup_run(client, report["run_id"])
            if result["remaining_sandboxes"]:
                result["status"] = "CLEANUP_REQUIRED"
            report.update(status="COMPLETE", remaining_sandboxes=result["remaining_sandboxes"])
            write_json(args.capture, report)
        write_json(args.output, result)


if __name__ == "__main__":
    main()
