"""Verify persistent storage across two short-lived CPU sandboxes; uses no GPUs."""
import argparse
import json
import secrets
import time
import uuid
from daytona import CreateSandboxFromSnapshotParams, ListSandboxesQuery, VolumeMount
from serving.common import ROOT, daytona_client, now, safe_error, settings, write_json


def cleanup_run(client, run_id):
    def active():
        live = []
        for entry in client.list(ListSandboxesQuery(labels={"okc-run": run_id}), request_timeout=30):
            if getattr(entry.state, "value", entry.state) == "destroyed":
                continue
            # List pages may briefly retain a deleted sandbox; verify by ID before counting it.
            try:
                sandbox = client.get(entry.id, request_timeout=30)
                if getattr(sandbox.state, "value", sandbox.state) != "destroyed":
                    live.append(sandbox)
            except Exception as exc:
                if getattr(exc, "status_code", None) != 404:
                    raise
        return live
    for sandbox in active():
        try:
            sandbox.delete(timeout=120, wait=True)
        except Exception as exc:
            if getattr(exc, "status_code", None) != 404:
                raise
    return len(active())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "results/storage-smoke.json"))
    args = parser.parse_args()
    cfg, client = settings(), daytona_client()
    run_id = uuid.uuid4().hex[:12]
    result = {"observed_at": now(), "status": "FAIL", "gpu_allocations": 0,
              "official_quota_consumed": 0, "run_id": run_id}
    sandbox = None
    try:
        volume = client.volume.get(cfg["volume"], create=True)
        nonce = secrets.token_hex(24)
        marker = cfg["volume_mount"] + "/storage-smoke-" + run_id
        for phase in ("write", "read"):
            print("storage phase=" + phase, flush=True)
            sandbox = client.create(CreateSandboxFromSnapshotParams(
                name="okc-storage-" + run_id + "-" + phase,
                labels={"okc-purpose": "storage-preflight", "okc-run": run_id},
                volumes=[VolumeMount(volume_id=volume.id, mount_path=cfg["volume_mount"])],
                auto_delete_interval=0, ttl_minutes=20), timeout=600)
            if phase == "write":
                sandbox.fs.upload_file(nonce.encode(), marker)
                response = sandbox.process.exec("sync", timeout=30)
                if response.exit_code != 0:
                    raise RuntimeError("Persistent marker sync failed")
            else:
                data = sandbox.fs.download_file(marker)
                if data.decode() != nonce:
                    raise RuntimeError("Persistent marker changed or was lost")
                result["marker_verified_after_writer_deletion"] = True
            sandbox.delete(timeout=120, wait=True)
            sandbox = None
        result["status"] = "PASS"
    except Exception as exc:
        result["error"] = safe_error(exc)
        # This operation sends no credentials in its sandbox body; retain API validation diagnostics.
        if getattr(exc, "status_code", None) in (400, 403):
            result["validation_error"] = getattr(exc, "message", "")[:1000]
            result["error_code"] = getattr(exc, "code", None)
    finally:
        if sandbox is not None:
            try:
                sandbox.delete(timeout=120, wait=True)
            except Exception as exc:
                result["cleanup_error"] = safe_error(exc)
                result["status"] = "FAIL"
        # A timed-out create can leave a pending build; reconcile only this run's labels.
        try:
            remaining = cleanup_run(client, run_id)
            result["remaining_sandboxes"] = remaining
            if remaining:
                result["status"] = "FAIL"
        except Exception as exc:
            result["reconciliation_error"] = safe_error(exc)
            result["status"] = "FAIL"
        write_json(args.output, result)
    print(json.dumps(result), flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
