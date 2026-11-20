"""Start a private Daytona H200 prefix capture. Upload only short-lived file-specific download links."""
import argparse
import json
import os
from pathlib import Path
import uuid

from daytona import CreateSandboxFromImageParams, GpuType, Image, Resources, SessionExecuteRequest
import requests

from serving.common import ROOT, daytona_client, now, settings, write_json
from serving.prepare_placement_routes import REPO, REVISION
from serving.capture_placement_routes import SHARDS
from serving.storage_smoke import cleanup_run


def start(output):
    cfg = settings()
    public = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
    token_file = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "token"
    token = os.environ.get("HF_TOKEN") or (token_file.read_text().strip() if token_file.exists() else None)
    http = requests.Session()
    if token:
        http.headers["Authorization"] = "Bearer " + token
    links = {}
    for number in SHARDS:
        name = f"model-{number:05}-of-00127.safetensors"
        # No Range at signing. The sandbox asks for only the selected tensor byte ranges.
        r = http.get(public + name, params={"download": "true"}, allow_redirects=False, stream=True, timeout=30)
        with r:
            target = r.headers.get("Location", "")
            if r.status_code not in (302, 307) or not target.startswith("https://"):
                raise RuntimeError(f"Missing signed source for shard {number}")
            links[number] = target
    small = {}
    for src, dst in [("config.json", "full-config.json"), ("model.safetensors.index.json", "full-index.json"),
                     ("hf_quant_config.json", "model/hf_quant_config.json"), ("tokenizer.json", "model/tokenizer.json"),
                     ("tokenizer_config.json", "model/tokenizer_config.json"), ("processor_config.json", "model/processor_config.json"),
                     ("special_tokens_map.json", "model/special_tokens_map.json")]:
        r = http.get(public + src, timeout=60)
        r.raise_for_status()
        small[dst] = r.content
    run_id = uuid.uuid4().hex[:12]
    report = {"status": "STARTING", "run_id": run_id, "revision": REVISION, "observed_at": now()}
    write_json(output, report)
    client = daytona_client()
    try:
        s = client.create(CreateSandboxFromImageParams(name="okc-placement-text-" + run_id,
            image=Image.base(cfg["image"]), resources=Resources(**cfg["component_resources"], gpu_type=GpuType.H200),
            labels={"okc-purpose": "serving-component-experiment", "okc-run": run_id},
            ttl_minutes=90, auto_delete_interval=0), timeout=600)
        report.update(sandbox_id=s.id)
        write_json(output, report)
        probe = s.process.exec("nvidia-smi --query-gpu=name --format=csv,noheader", timeout=30)
        assert probe.exit_code == 0 and probe.result.strip() == "NVIDIA H200"
        s.process.exec("mkdir -p /tmp/placement/model", timeout=30)
        for name, body in small.items():
            s.fs.upload_file(body, "/tmp/placement/" + name, timeout=90)
        s.fs.upload_file(json.dumps(links).encode(), "/tmp/placement/signed-sources.json", timeout=30)
        s.fs.upload_file((ROOT / "capture_placement_routes.py").read_bytes(), "/tmp/placement/collect.py")
        session = "placement-prefix"
        s.process.create_session(session)
        s.process.execute_session_command(session, SessionExecuteRequest(
            command="cd /tmp/placement && (python -u collect.py > capture.log 2>&1; echo $? > exit-code)",
            run_async=True))
        report.update(status="RUNNING", device=probe.result.strip())
        write_json(output, report)
    except Exception:
        report.update(status="FAILED", remaining_sandboxes=cleanup_run(client, run_id))
        write_json(output, report)
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit("Choose a new capture report")
    start(args.output)
