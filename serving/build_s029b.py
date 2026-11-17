"""One identified repair for S029: pinned-base host TMA dependency closure."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from serving import build_s029 as previous
from serving import build_candidates as build
from serving.common import ROOT, write_json

NAME = "S029b-hopper-grouped-deps"
PARENT = previous.NAME
EXPECTED_PARENT_SHA = "2cfd1df5185727afa62669b2394cf5cdda7f8b39f5a5a21bbc6d1dec244783a0"
ASYNC = "python/sglang/kernels/jit/include/sgl_kernel/ptx/async.cuh"
HEADER = "python/sglang/kernels/jit/include/sgl_kernel/nvfp4_sm90_tma.cuh"
STAGED = ROOT / "private/s029b-source"


def source_updates():
    original = ROOT / "candidates" / PARENT
    manifest = json.loads((original / "manifest.json").read_text())
    patch = (original / "patch.diff").read_bytes()
    assert hashlib.sha256(patch).hexdigest() == EXPECTED_PARENT_SHA
    updates = {}
    with tempfile.TemporaryDirectory(prefix="s029b-parent-") as temp:
        temp = Path(temp)
        for row in manifest["files"]:
            if row["stock_sha256"]:
                path = temp / row["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                data = build.stock(row["path"]).encode()
                assert hashlib.sha256(data).hexdigest() == row["stock_sha256"]
                path.write_bytes(data)
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "-"],
                       cwd=temp, input=patch, check=True, capture_output=True)
        for row in manifest["files"]:
            data = (temp / row["path"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == row["candidate_sha256"]
            updates[row["path"]] = data.decode()
    return updates, manifest


def host_tma_source():
    path = previous.UPSTREAM / ASYNC
    if not path.exists():
        raw = subprocess.check_output([
            "gh", "api", f"repos/sgl-project/sglang/contents/{ASYNC}?ref={previous.HEAD}",
            "-H", "Accept: application/vnd.github.raw+json"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == "051daa6886e59a3d50b419c586440839f46730e9cbd3f492b1c349673f9264bc"
    # The manifest records this separately from the unchanged MoE core.
    source = raw.decode()
    start = source.index("namespace sglang::host::tma {")
    body = source[start:].replace("sglang::host::tma", "sglang::host::s029_tma")
    header = '''// Host-only TMA descriptor builder adapted from SGLang PR50801,
// integration head2d4eeef6a4b9692dd2c24ccc379bce31ac56cc86, Apache-2.0.
// The pinned base lacks ptx/async.cuh; none of its device wrappers is used here.
#pragma once

#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <initializer_list>

'''
    return header + body, hashlib.sha256(raw).hexdigest()


def audit_headers(updates):
    """Resolve the complete in-tree include closure against the exact pin."""
    queue = [previous.KERNEL]
    visited = {}
    while queue:
        path = queue.pop()
        if path in visited:
            continue
        source = updates[path] if path in updates else build.stock(path)
        visited[path] = hashlib.sha256(source.encode()).hexdigest()
        for header in re.findall(r"#include\s*[<\"](sgl_kernel/[^>\"]+)[>\"]", source):
            queue.append("python/sglang/kernels/jit/include/" + header)
    return visited


def main():
    updates, parent_manifest = source_updates()
    header, upstream_sha = host_tma_source()
    updates[HEADER] = header
    updates[previous.KERNEL] = build.replace_once(updates[previous.KERNEL],
        "#include <sgl_kernel/ptx/async.cuh>", "#include <sgl_kernel/nvfp4_sm90_tma.cuh>")
    updates[previous.KERNEL] = updates[previous.KERNEL].replace("host::tma::make_map", "host::s029_tma::make_map")
    updates[previous.OP] = build.replace_once(updates[previous.OP],
        '"nvfp4_w4a16_sm90_marlin_v1",', '"nvfp4_w4a16_sm90_marlin_v1_deps1",')
    headers = audit_headers(updates)
    for path, source in updates.items():
        destination = STAGED / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.encode())
        if path.endswith(".py"):
            compile(source, path, "exec")
    build.export(NAME, "hopper_grouped_moe", updates)
    target = ROOT / "candidates" / NAME
    manifest = json.loads((target / "manifest.json").read_text())
    for key in ("comparison_parent", "upstream", "numerical_policy", "memory_policy"):
        manifest[key] = parent_manifest[key]
    manifest.update(
        promotion_status="COMPILE_REPAIR_UNTESTED",
        promotion_eligible=False,
        repair_parent={"candidate": PARENT, "patch_sha256": EXPECTED_PARENT_SHA,
                       "run": "S029-run2", "failure": "missing post-pin ptx/async.cuh"},
        repair={"number": 1, "remaining": 0, "scope": "host TMA dependency only; no device arithmetic/schedule changes"},
        dependency_audit={"header_closure_sha256": headers, "upstream_async_sha256": upstream_sha,
                          "upstream_async_head": previous.HEAD,
                          "cuda_system_headers": ["cuda.h", "cuda_bf16.h", "cudaTypedefs.h"],
                          "matching_pinned_apis": ["LaunchKernel.resolve_device", "LaunchKernel.enable_pdl",
                            "LaunchKernel.enable_cluster", "runtime.get_sm_version", "runtime.get_sm_count",
                            "runtime.set_max_dynamic_smem_per_device", "TensorMatcher", "SymbolicDevice",
                            "SymbolicSize", "CHECK_HOST", "CHECK_CUDA", "RuntimeCheck"],
                          "validation_limit": "include closure and source API audit; CUDA compiler still required"},
    )
    write_json(target / "manifest.json", manifest)
    (target / "flags").write_bytes((ROOT / "candidates" / PARENT / "flags").read_bytes())
    write_json(target / "parents.json", {"comparison_parent": manifest["comparison_parent"],
        "repair_parent": manifest["repair_parent"]})


if __name__ == "__main__":
    main()
