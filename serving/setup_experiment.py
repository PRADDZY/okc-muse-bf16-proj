"""Run inside the disposable GPU sandbox before benchmark imports."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sglang


def main():
    directory = Path("/tmp/okc")
    manifest = json.loads((directory / "manifest.json").read_text())
    root = Path(sglang.__file__).resolve().parents[2]
    stock = directory / "stock"
    extra = ["python/sglang/srt/layers/moe/token_dispatcher/standard.py",
             "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py"]
    for entry in manifest["files"]:
        target = root / entry["path"]
        if entry["stock_sha256"] is None:
            if target.exists():
                raise RuntimeError("Expected new file already exists: " + entry["path"])
        elif hashlib.sha256(target.read_bytes()).hexdigest() != entry["stock_sha256"]:
            raise RuntimeError("Pinned stock source mismatch: " + entry["path"])
    for relative in set(extra + [e["path"] for e in manifest["files"] if e["stock_sha256"]]):
        destination = stock / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / relative, destination)
    patch = str(directory / "patch.diff")
    subprocess.run(["git", "apply", "--check", patch], cwd=root, check=True)
    subprocess.run(["git", "apply", patch], cwd=root, check=True)
    for entry in manifest["files"]:
        actual = hashlib.sha256((root / entry["path"]).read_bytes()).hexdigest()
        if actual != entry["candidate_sha256"]:
            raise RuntimeError("Applied candidate source mismatch: " + entry["path"])
    print(json.dumps({"source_verified": True, "root": str(root), "patch_sha256": manifest["patch_sha256"]}))


if __name__ == "__main__":
    main()
