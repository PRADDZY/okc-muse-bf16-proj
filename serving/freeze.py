"""Capture public rules and model manifests; no allocation or OKC quota use."""
import argparse
import json
import requests
from serving.common import ROOT, API, contract_identity, digest, get_json, now, settings, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Explicitly replace an existing contract snapshot")
    args = parser.parse_args()
    output = ROOT / "snapshots/contract.json"
    live = get_json(API + "/serving")
    if output.exists():
        old = json.loads(output.read_text(encoding="utf-8"))["contract"]
        if digest(contract_identity(old)) != digest(contract_identity(live)) and not args.refresh:
            raise SystemExit("Contract changed. Review the live rules before using --refresh.")
    if live["base"]["commit"] != settings()["base_commit"] or live["base"]["image"] != settings()["image"]:
        raise SystemExit("Configured base/image differs from official base. Rebase preparation explicitly.")
    write_json(output, {"observed_at": now(), "source": API + "/serving",
                        "critical_sha256": digest(contract_identity(live)), "contract": live})
    models = []
    for name in settings()["model_repositories"]:
        data = get_json("https://huggingface.co/api/models/" + name, params={"blobs": "true"})
        files = [{"path": f["rfilename"], "size": f.get("size"),
                  "sha256": f.get("lfs", {}).get("sha256")} for f in data["siblings"]]
        models.append({"repository": name, "revision": data["sha"], "gated": data.get("gated"),
                       "bytes": sum(f.get("size") or 0 for f in files), "files": files})
    write_json(ROOT / "snapshots/models.json", {"observed_at": now(), "models": models})
    response = requests.get("https://openkernelchallenge.dev/llms.txt", timeout=45)
    response.raise_for_status()
    (ROOT / "snapshots/llms.txt").write_text(response.content.decode("utf-8"), encoding="utf-8")
    print(json.dumps({"contract": str(output), "critical_sha256": digest(contract_identity(live)),
                      "model_repository_bytes": sum(m["bytes"] for m in models)}))


if __name__ == "__main__":
    main()
