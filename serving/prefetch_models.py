"""Stage models on a persistent volume using CPU compute, with a four-hour cap."""
import argparse
import json
import shlex
import time
import uuid
from daytona import CreateSandboxFromSnapshotParams, SessionExecuteRequest, VolumeMount
from huggingface_hub import get_token, get_hf_file_metadata, hf_hub_url
from serving.common import ROOT, daytona_client, now, safe_error, settings, write_json
from serving.storage_smoke import cleanup_run
from serving.supervisor import supervise


def worker(output, run_id):
    cfg = settings()
    models = json.loads((ROOT / "snapshots/models.json").read_text())["models"]
    # Fail before allocating when approval or token permissions are missing.
    token = get_token()
    result = {"observed_at": now(), "status": "RUNNING", "run_id": run_id,
              "gpu_allocations": 0, "official_quota_consumed": 0, "model_bytes": sum(m["bytes"] for m in models)}
    sandbox = client = None
    started = time.monotonic()
    def phase(name):
        result["phase"] = name
        write_json(output, result)

    phase("authentication")
    try:
        client = daytona_client()
        for model in models:
            for attempt in range(3):
                try:
                    get_hf_file_metadata(hf_hub_url(model["repository"], "config.json", revision=model["revision"]),
                                         token=token, timeout=60)
                    break
                except Exception as exc:
                    if attempt == 2 or not any(word in type(exc).__name__ for word in ("Timeout", "Connect", "Network")):
                        raise
                    time.sleep(2 ** attempt)
        phase("volume")
        volume = client.volume.get(cfg["volume"], create=True)
        phase("allocation")
        sandbox = client.create(CreateSandboxFromSnapshotParams(
            name="okc-model-cache-" + run_id,
            labels={"okc-purpose": "model-prefetch", "okc-run": run_id},
            volumes=[VolumeMount(volume_id=volume.id, mount_path=cfg["volume_mount"])],
            env_vars={"HF_TOKEN": token, "HF_HUB_DISABLE_XET": "1", "HF_HUB_DOWNLOAD_TIMEOUT": "120",
                      "HF_HOME": "/tmp/okc-hf-home"},
            auto_delete_interval=0, ttl_minutes=240), timeout=180)
        result["sandbox_id"] = sandbox.id
        phase("setup")
        print("CPU model-cache sandbox ready", flush=True)
        sandbox.fs.upload_file((ROOT / "model_cache.py").read_bytes(), "/tmp/okc-model-cache.py")
        sandbox.fs.upload_file((ROOT / "snapshots/models.json").read_bytes(), "/tmp/okc-models.json")
        setup = sandbox.process.exec("python3 -m venv /tmp/okc-hf && /tmp/okc-hf/bin/pip install huggingface-hub==2.4.0 requests==2.34.2", timeout=600)
        if setup.exit_code:
            raise RuntimeError("CPU Hugging Face environment setup failed")
        logdir = cfg["volume_mount"] + "/logs"
        sandbox.process.exec("mkdir -p " + logdir, timeout=30)
        log = logdir + "/prefetch-" + run_id + ".log"
        status = logdir + "/prefetch-" + run_id + ".exit"
        command = shlex.join(["/tmp/okc-hf/bin/python", "-u", "/tmp/okc-model-cache.py", "--manifest", "/tmp/okc-models.json",
                              "--root", cfg["volume_mount"] + "/models"])
        session = "cache-" + run_id
        sandbox.process.create_session(session)
        sandbox.process.execute_session_command(session, SessionExecuteRequest(
            command=command + " > " + shlex.quote(log) + " 2>&1; result=$?; echo $result > " + shlex.quote(status), run_async=True))
        result["private_log"] = log
        phase("download")
        print("Pinned model downloads started; logs stay on the volume", flush=True)
        while time.monotonic() - started < 230 * 60:
            try:
                code = int(sandbox.fs.download_file(status).decode().strip())
                result["exit_code"] = code
                result["status"] = "PASS" if code == 0 else "FAIL"
                private = ROOT / "private" / ("prefetch-" + run_id + ".log")
                private.parent.mkdir(exist_ok=True)
                private.write_bytes(sandbox.fs.download_file(log))
                break
            except Exception as exc:
                if getattr(exc, "status_code", None) != 404:
                    raise
            time.sleep(30)
        else:
            result["status"] = "BLOCKED"
            result["error"] = "CPU prefetch reached its 230-minute work limit; persistent partial files retained"
    except Exception as exc:
        result["status"] = "FAIL"
        result["error"] = safe_error(exc)
        # The creation body contains HF_TOKEN; never retain API body/error text.
    finally:
        phase("cleanup")
        try:
            result["remaining_sandboxes"] = cleanup_run(client or daytona_client(), run_id)
            if result["remaining_sandboxes"]:
                result["status"] = "FAIL"
        except Exception as exc:
            result["cleanup_error"] = safe_error(exc)
            result["status"] = "FAIL"
        result["finished_at"] = now()
        result["elapsed_seconds"] = time.monotonic() - started
        phase("finished")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "results/model-prefetch.json"))
    args = parser.parse_args()
    run_id = uuid.uuid4().hex[:12]
    write_json(args.output, {"observed_at": now(), "status": "RUNNING", "run_id": run_id,
                            "gpu_allocations": 0, "official_quota_consumed": 0})
    result = supervise(worker, args.output, run_id,
                       {"authentication": 240, "volume": 60, "allocation": 210, "setup": 660,
                        "download": 230 * 60, "cleanup": 180}, total_seconds=240 * 60)
    print(json.dumps(result))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
