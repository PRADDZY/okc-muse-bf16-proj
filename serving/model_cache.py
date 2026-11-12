"""Download pinned model files on a CPU sandbox and verify hashes on its volume.

Run in the sandbox with a private HF_TOKEN and the persistent volume mounted.
Authentication is checked for both models before any large download starts.
"""
import argparse
import hashlib
import json
from pathlib import Path
import os
from datetime import datetime, timezone


def verify_files(directory, model):
    checked = 0
    for entry in model["files"]:
        file = directory / entry["path"]
        if not file.is_file() or (entry.get("size") is not None and file.stat().st_size != entry["size"]):
            raise RuntimeError("Missing or incomplete file: " + entry["path"])
        if entry.get("sha256"):
            checksum = hashlib.sha256()
            with file.open("rb") as stream:
                while chunk := stream.read(8 * 1024**2):
                    checksum.update(chunk)
            if checksum.hexdigest() != entry["sha256"]:
                raise RuntimeError("Checksum mismatch: " + entry["path"])
        checked += 1
    return checked


def main():
    from huggingface_hub import snapshot_download, get_hf_file_metadata, hf_hub_url, get_token
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("/mnt/okc/models"))
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 5))
    args = parser.parse_args()
    models = json.loads(args.manifest.read_text())["models"]
    if not args.verify_only:
        for model in models:
            get_hf_file_metadata(hf_hub_url(model["repository"], "config.json", revision=model["revision"]), token=get_token())
    for model in models:
        directory = args.root / model["repository"] / model["revision"]
        marker = directory / "OKC_CACHE_VERIFIED.json"
        if marker.exists():
            marker.unlink()
        if not args.verify_only:
            snapshot_download(model["repository"], revision=model["revision"], local_dir=directory,
                              max_workers=args.workers, token=get_token())
        count = verify_files(directory, model)
        marker.write_text(json.dumps({"repository": model["repository"], "revision": model["revision"],
                                     "files_verified": count, "verified_at": datetime.now(timezone.utc).isoformat()}))
        print(json.dumps({"model": model["repository"], "files_verified": count}), flush=True)


if __name__ == "__main__":
    main()
