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
    for entry in manifest.get("benchmark_reference_files", []):
        if hashlib.sha256((root / entry["path"]).read_bytes()).hexdigest() != entry["stock_sha256"]:
            raise RuntimeError("Benchmark reference source mismatch: " + entry["path"])
        extra.append(entry["path"])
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
    comparison = manifest.get("comparison_parent")
    if comparison:
        parent_patch = directory / "parent.patch.diff"
        parent_manifest = json.loads((directory / "parent.manifest.json").read_text())
        if hashlib.sha256(parent_patch.read_bytes()).hexdigest() != comparison["patch_sha256"]:
            raise RuntimeError("Comparison parent patch hash mismatch")
        if (parent_manifest["name"] != comparison["candidate"]
                or parent_manifest["patch_sha256"] != comparison["patch_sha256"]
                or parent_manifest["base"] != manifest["base"]):
            raise RuntimeError("Comparison parent manifest identity mismatch")
        reference = directory / "reference"
        for relative in set(extra + [e["path"] for e in manifest["files"] if e["stock_sha256"]]):
            destination = reference / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(stock / relative, destination)
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", str(parent_patch)],
                       cwd=reference, check=True)
        for entry in parent_manifest["files"]:
            actual = hashlib.sha256((reference / entry["path"]).read_bytes()).hexdigest()
            if actual != entry["candidate_sha256"]:
                raise RuntimeError("Comparison parent source mismatch: " + entry["path"])
    subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--check", patch], cwd=root, check=True)
    subprocess.run(["git", "-c", "core.autocrlf=false", "apply", patch], cwd=root, check=True)
    for entry in manifest["files"]:
        actual = hashlib.sha256((root / entry["path"]).read_bytes()).hexdigest()
        if actual != entry["candidate_sha256"]:
            raise RuntimeError("Applied candidate source mismatch: " + entry["path"])
    print(json.dumps({"source_verified": True, "root": str(root), "patch_sha256": manifest["patch_sha256"],
                      "comparison_parent": comparison,
                      "reference_root": str(directory / "reference" if comparison else stock)}))


if __name__ == "__main__":
    main()
