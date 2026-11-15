"""Bounded one-H200 readiness check; does not load models or consume OKC quota."""
import argparse
import json
import uuid
from daytona import CreateSandboxFromImageParams, GpuType, Image, Resources
from serving.common import ROOT, daytona_client, daytona_credentials, daytona_get, now, safe_error, settings, write_json
from serving.gpu_runner import probe_existing
from serving.preflight import allocation_checks
from serving.storage_smoke import cleanup_run
from serving.supervisor import supervise


def worker(output, run_id):
    cfg = settings()
    result = {"observed_at": now(), "status": "RUNNING", "run_id": run_id,
              "scope": "single-H200 component readiness", "official_quota_consumed": 0,
              "gpu_allocations_confirmed": 0, "requested_base_image": cfg["image"]}
    def phase(name):
        result["phase"] = name
        write_json(output, result)
    phase("resource_check")
    client = None
    try:
        org = daytona_credentials()["organization_id"]
        checks = allocation_checks(daytona_get("/organizations/" + org + "/gpu-capacity"),
                                    daytona_get("/organizations/" + org + "/usage"), cfg["component_resources"],
                                    cfg.get("observed_total_gpu_limit"))
        result["resource_checks"] = [vars(c) for c in checks]
        if any(c.status != "PASS" for c in checks):
            result["status"] = "BLOCKED"
            return
        phase("client")
        client = daytona_client()
        phase("allocation")
        sandbox = client.create(CreateSandboxFromImageParams(
            name="okc-component-" + run_id, image=Image.base(cfg["image"]),
            resources=Resources(**cfg["component_resources"], gpu_type=GpuType.H200),
            labels={"okc-purpose": "component-preflight", "okc-run": run_id},
            auto_delete_interval=0, ttl_minutes=30), timeout=900)
        result.update(sandbox_id=sandbox.id, gpu_allocations_confirmed=1)
        phase("probe")
        result["probe"] = probe_existing(sandbox.id, component=True)
        result["status"] = "PASS" if all(c["status"] == "PASS" for c in result["probe"]["checks"] if c["required"]) else "FAIL"
    except Exception as exc:
        result.update(status="FAIL", error=safe_error(exc))
    finally:
        phase("cleanup")
        try:
            result["remaining_sandboxes"] = cleanup_run(client or daytona_client(), run_id)
            if result["remaining_sandboxes"]:
                result["status"] = "FAIL"
        except Exception as exc:
            result.update(status="FAIL", cleanup_error=safe_error(exc))
        result["finished_at"] = now()
        phase("finished")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "results/component-smoke.json"))
    args = parser.parse_args()
    run_id = uuid.uuid4().hex[:12]
    write_json(args.output, {"observed_at": now(), "status": "RUNNING", "run_id": run_id, "official_quota_consumed": 0})
    result = supervise(worker, args.output, run_id,
                       {"resource_check": 120, "client": 60, "allocation": 930, "probe": 660, "cleanup": 180},
                       total_seconds=30 * 60)
    print(json.dumps(result))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
