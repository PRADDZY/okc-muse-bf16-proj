"""Read-only preflight. Never creates sandboxes or submits/checks an OKC entry."""
from __future__ import annotations
import argparse
from dataclasses import asdict, dataclass
import importlib.metadata
import json
from pathlib import Path
import shlex
import subprocess

from serving.common import (ROOT, API, contract_identity, daytona_credentials, daytona_get,
                            daytona_client, digest, get_json, now, remote, remote_okc,
                            run, safe_error, settings, version, write_json)
from serving.validate import parse_flags, validate_flags, validate_patch


@dataclass
class Check:
    name: str
    status: str
    detail: object
    required: bool = True


class Report:
    def __init__(self, stage):
        self.stage, self.checks = stage, []

    def add(self, name, status, detail, required=True):
        assert status in ("PASS", "FAIL", "BLOCKED", "UNTESTED")
        self.checks.append(Check(name, status, detail, required))

    def probe(self, name, fn, required=True):
        try:
            self.add(name, "PASS", fn(), required)
        except Exception as exc:
            self.add(name, "BLOCKED", safe_error(exc), required)

    def result(self):
        required = [c for c in self.checks if c.required]
        status = ("FAIL" if any(c.status == "FAIL" for c in required) else
                  "BLOCKED" if any(c.status == "BLOCKED" for c in required) else
                  "UNTESTED" if any(c.status == "UNTESTED" for c in required) else "PASS")
        return {"observed_at": now(), "stage": self.stage, "status": status,
                "official_quota_consumed": 0, "gpu_allocations": 0,
                "checks": [asdict(c) for c in self.checks]}


def allocation_checks(capacity, usage, resources, observed_total_gpu_limit=None):
    """Capacity is fragmented: total available GPU units cannot prove an 8-GPU slot."""
    count = resources["gpu"]
    h200 = next((x for x in capacity.get("capacity", []) if x["gpuType"] == "H200"), {})
    slot = next((x for x in h200.get("availableSandboxes", []) if x["gpuCount"] == count), None)
    quota = next((x for x in usage.get("regionUsage", [])
                  if x["regionId"] == "earth" and x.get("sandboxClass") == "container"), None)
    checks = []
    if quota is None:
        checks.append(Check("daytona.gpu_quota", "UNTESTED", "No earth quota in response"))
    else:
        effective_limit = quota.get("totalGpuQuota", 0)
        if observed_total_gpu_limit is not None:
            effective_limit = min(effective_limit, observed_total_gpu_limit)
        remaining = max(0, effective_limit - quota.get("currentGpuUsage", 0))
        checks.append(Check("daytona.gpu_quota", "PASS" if remaining >= count else "BLOCKED",
                            {"required": count, "remaining": remaining,
                             "reported_limit": quota.get("totalGpuQuota", 0),
                             "observed_total_limit": observed_total_gpu_limit}))
        for resource in ("cpu", "memory", "disk"):
            limit = quota.get("max" + resource.capitalize() + "PerGpu")
            checks.append(Check("daytona." + resource + "_limit",
                                "UNTESTED" if limit is None else "PASS" if resources[resource] <= limit * count else "BLOCKED",
                                {"requested": resources[resource], "maximum": limit * count if limit is not None else None}))
    checks.append(Check("daytona.h200_node_capacity",
                        "UNTESTED" if slot is None else "PASS" if slot.get("onDemand", 0) > 0 else "BLOCKED",
                        {"observed_at": capacity.get("observedAt"), "gpu_count": count,
                         "on_demand_nodes": slot.get("onDemand") if slot else None,
                         "total_h200_units": h200.get("availableOnDemand")}))
    return checks


def static_checks(report, args):
    cfg = settings()
    contract = json.loads((ROOT / "snapshots/contract.json").read_text(encoding="utf-8"))["contract"]
    try:
        live = get_json(API + "/serving")
        matched = contract_identity(live) == contract_identity(contract)
        report.add("official.contract", "PASS" if matched else "FAIL",
                   {"matching_snapshot": matched, "critical_sha256": digest(contract_identity(live))})
        report.add("official.schedule", "PASS", live["tracks"], required=False)
    except Exception as exc:
        report.add("official.contract", "BLOCKED", safe_error(exc))

    try:
        cli = remote_okc("version")
        installed = version(cli.stdout + cli.stderr)
        report.add("okc.version", "PASS" if cli.returncode == 0 and installed >= version(contract["min_cli"]) else "BLOCKED",
                   {"installed": ".".join(map(str, installed)), "minimum": contract["min_cli"]})
        response = remote_okc("serve", "status", "--json")
        if response.returncode:
            raise RuntimeError("OKC account read failed")
        status = json.loads(response.stdout)
        report.add("okc.authentication", "PASS", {k: status.get(k) for k in ("limits", "serving_priority", "resets_at")})
        checkout = cfg["remote_workspace"] + "/sglang"
        head = remote(shlex.join(["git", "-C", checkout, "rev-parse", "HEAD"]))
        report.add("sglang.base_commit", "PASS" if head.returncode == 0 and head.stdout.strip() == cfg["base_commit"] else "FAIL",
                   {"expected": cfg["base_commit"], "actual": head.stdout.strip()})
        status = remote(shlex.join(["git", "-C", checkout, "status", "--porcelain"]))
        report.add("sglang.checkout_clean", "PASS" if status.returncode == 0 and not status.stdout.strip() else "FAIL",
                   "Clean pinned checkout required for applying candidate patches")
        docker = remote("docker info --format={{.ServerVersion}}")
        report.add("instabox.docker", "PASS" if docker.returncode == 0 else "BLOCKED", docker.stdout.strip())
    except Exception as exc:
        report.add("instabox.connection", "BLOCKED", safe_error(exc))

    try:
        cli = run(["daytona", "--version"])
        installed = version(cli.stdout + cli.stderr)
        report.add("daytona.cli", "PASS" if cli.returncode == 0 and installed >= version(cfg["daytona_version"]) else "BLOCKED",
                   {"installed": ".".join(map(str, installed)), "required": cfg["daytona_version"]})
        sdk = importlib.metadata.version("daytona")
        report.add("daytona.sdk", "PASS" if sdk == cfg["daytona_version"] else "FAIL", sdk)
        credentials = daytona_credentials()
        org = credentials["organization_id"]
        metadata = daytona_get("/organizations/" + org)
        report.add("daytona.authentication", "BLOCKED" if metadata.get("suspended") else "PASS",
                   {"authenticated": True, "suspended": metadata.get("suspended", False)})
        capacity = daytona_get("/organizations/" + org + "/gpu-capacity")
        usage = daytona_get("/organizations/" + org + "/usage")
        report.checks.extend(allocation_checks(capacity, usage, cfg["gpu_resources"],
            cfg.get("observed_total_gpu_limit")))
        report.add("daytona.credit_balance", "UNTESTED", "Check existing GPU-credit balance in Wallet before allocation; no top-ups")
    except Exception as exc:
        report.add("daytona.authentication", "BLOCKED", safe_error(exc))

    from huggingface_hub import get_hf_file_metadata, get_token, hf_hub_url
    token = get_token()
    report.add("huggingface.login", "PASS" if token else "BLOCKED", "Credential available" if token else "Run hf auth login")
    models = json.loads((ROOT / "snapshots/models.json").read_text(encoding="utf-8"))["models"]
    for model in models:
        try:
            metadata = get_hf_file_metadata(hf_hub_url(model["repository"], "config.json", revision=model["revision"]), token=token, timeout=60)
            report.add("model_access." + model["repository"], "PASS", {"revision": metadata.commit_hash, "config_bytes": metadata.size})
        except Exception as exc:
            report.add("model_access." + model["repository"], "BLOCKED",
                       {"error": safe_error(exc), "action": "Confirm model access and token permissions on Hugging Face"})

    try:
        flags = parse_flags(args.flags.read_text(encoding="utf-8"))
        errors = validate_flags(flags, contract)
        report.add("candidate.flags", "FAIL" if errors else "PASS", errors or {"overrides": flags})
    except Exception as exc:
        report.add("candidate.flags", "FAIL", safe_error(exc))
    if args.patch:
        data = args.patch.read_bytes()
        errors = validate_patch(data, contract["rules"])
        report.add("candidate.patch_rules", "FAIL" if errors else "PASS", errors or {"bytes": len(data)})
        if not errors:
            checkout = cfg["remote_workspace"] + "/sglang"
            proc = remote(shlex.join(["git", "-C", checkout, "apply", "--check", "-"]), input=data.decode("utf-8"))
            report.add("candidate.patch_applies", "PASS" if proc.returncode == 0 else "FAIL", proc.stderr.strip())
        report.add("candidate.semantic_review", "UNTESTED", "Losslessness, readable source, upstream suitability and numerical tests need review")
    else:
        report.add("candidate.patch", "UNTESTED", "No candidate requested; stock preparation only", required=False)
    report.add("stock.full_model_validation", "UNTESTED", "Run GPU stage, startup smoke and stock A/A benchmark")
    storage = ROOT / "results/storage-smoke-20261112-final.json"
    if storage.exists():
        result = json.loads(storage.read_text(encoding="utf-8"))
        report.add("storage.lifecycle", result["status"],
                   {k: result.get(k) for k in ("observed_at", "marker_verified_after_writer_deletion", "remaining_sandboxes")})
    else:
        report.add("storage.lifecycle", "UNTESTED", "Run the CPU storage persistence smoke test")
    cache = ROOT / cfg.get("cache_report", "results/model-prefetch.json")
    if cache.exists():
        result = json.loads(cache.read_text(encoding="utf-8"))
        status = result["status"] if result["status"] in ("PASS", "FAIL", "BLOCKED") else "UNTESTED"
        report.add("storage.model_cache", status, {"prefetch_status": result["status"], "observed_at": result["observed_at"]})
    else:
        report.add("storage.model_cache", "UNTESTED", "Pinned model files have not been staged and verified")


def gpu_checks(report, args):
    if not args.sandbox_id:
        raise SystemExit("GPU stage requires --sandbox-id; this checker never allocates hardware")
    from serving.gpu_runner import probe_existing
    result = probe_existing(args.sandbox_id)
    report.checks.extend(Check(**item) for item in result["checks"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("static", "gpu"), default="static")
    parser.add_argument("--sandbox-id")
    parser.add_argument("--patch", type=Path)
    parser.add_argument("--flags", type=Path, default=ROOT / "flags")
    parser.add_argument("--output", type=Path, default=ROOT / "results/preflight.json")
    args = parser.parse_args()
    report = Report(args.stage)
    if args.stage == "static":
        static_checks(report, args)
    else:
        gpu_checks(report, args)
    result = report.result()
    write_json(args.output, result)
    for check in report.checks:
        print(f"{check.status:8} {check.name}: {json.dumps(check.detail, ensure_ascii=True)}")
    print(f"Overall: {result['status']}; report: {args.output}")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
