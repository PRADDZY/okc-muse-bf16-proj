"""Execute diagnostics on an existing sandbox. Allocation stays a separate action."""
import json
from serving.common import ROOT, daytona_client


def probe_existing(sandbox_id, component=False):
    client = daytona_client()
    sandbox = client.get(sandbox_id, request_timeout=30)
    path = "/tmp/okc-serving-gpu-probe.py"
    sandbox.fs.upload_file((ROOT / "gpu_probe.py").read_bytes(), path)
    response = sandbox.process.exec("python /tmp/okc-serving-gpu-probe.py" + (" --component" if component else ""), timeout=600)
    for line in reversed(response.result.splitlines()):
        if line.startswith("OKC_PREFLIGHT_JSON="):
            return json.loads(line.split("=", 1)[1])
    raise RuntimeError("GPU probe returned no structured result")
