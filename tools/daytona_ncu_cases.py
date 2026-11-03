"""Prepare and correctness-check scored routes before an external NCU attach."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

LOADS = (1, 16, 32, 8, 128, 256)
LAYER_SLUGS = {"qkv_gate": "qkv", "o": "o", "pooler": "pooler",
               "unpooler": "unpooler", "router": "router"}
CASES = {
    f"{slug}{m}": (m, layer)
    for m in LOADS
    for layer, slug in LAYER_SLUGS.items()
}


class ProfilingParams(ctypes.Structure):
    _fields_ = [("structSize", ctypes.c_size_t), ("pPriv", ctypes.c_void_p)]


def initialize_ncu_in_process():
    ncu_path = shutil.which("ncu")
    if not ncu_path:
        raise RuntimeError("ncu is not available on PATH")
    result = subprocess.run(
        [ncu_path, "--list-injection-path-64"],
        check=True, capture_output=True, text=True, timeout=60)
    lines = result.stdout.splitlines()
    if not lines:
        raise RuntimeError("ncu returned no injection-library path")
    injection_dir = lines[0].strip()
    injection_path = os.path.join(injection_dir, "libcuda-injection.so")
    if not os.path.isfile(injection_path):
        raise RuntimeError(f"Nsight injection library is missing: {injection_path}")
    os.environ["NVTX_INJECTION64_PATH"] = injection_path
    os.environ["NV_COMPUTE_PROFILER_PERFWORKS_DIR"] = injection_dir
    os.environ["NV_COMPUTE_PROFILER_IN_PROCESS"] = "1"
    library = ctypes.CDLL(injection_path)
    begin = getattr(library, "nvInjBeginProfiling")
    end = getattr(library, "nvInjEndProfiling")
    begin.argtypes = [ctypes.POINTER(ProfilingParams)]
    begin.restype = ctypes.c_int
    end.argtypes = [ctypes.POINTER(ProfilingParams)]
    end.restype = ctypes.c_int
    params = ProfilingParams(ctypes.sizeof(ProfilingParams), None)
    return library, begin, end, params


# NVIDIA's Nsight Python initializes the injection library when the profiler is
# activated, before user code initializes CUDA. Begin/end bracket only the
# captured graph replays after preparation is complete.
NCU_INJECTION = initialize_ncu_in_process()

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import reference


def import_file(path: pathlib.Path):
    spec = importlib.util.spec_from_file_location("ncu_subject", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_graph(module, state, data, weights, m, layer):
    value = module.kernel_fn(data, state)
    torch.cuda.synchronize()
    passed, detail = reference.check_implementation(data, value, weights)
    if not passed:
        raise RuntimeError(f"eager correctness failed: m={m} {layer}: {detail}")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_output = module.kernel_fn(data, state)
    graph.replay()
    torch.cuda.synchronize()
    passed, detail = reference.check_implementation(data, captured_output, weights)
    if not passed:
        raise RuntimeError(f"graph correctness failed: m={m} {layer}: {detail}")
    graph.replay()
    torch.cuda.synchronize()
    return graph, captured_output, detail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", default="submission.keell0renz_standalone.py")
    parser.add_argument("--case", choices=CASES, action="append", default=None)
    parser.add_argument("--ready-file", required=True,
                        help="created after preparation, correctness, and graph capture")
    parser.add_argument("--trigger-file", required=True,
                        help="profiling starts only after the external NCU process attaches")
    parser.add_argument("--attach-timeout", type=int, default=180)
    args = parser.parse_args()

    source = ROOT / args.candidate
    module = import_file(source)
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    state = module.prepare(weights)
    selected_names = args.case or ["pooler128", "qkv128", "unpooler128"]
    selected = [(name, *CASES[name]) for name in selected_names]
    graphs = []
    for index, (name, m, layer) in enumerate(selected):
        data = reference.generate_input(
            m, layer, seed=20261103 + index, dist="normal", device="cuda")
        graph, output, detail = make_graph(module, state, data, weights, m, layer)
        graphs.append((name, m, layer, graph, output, data))
        print(json.dumps({"event": "prepared_case", "case": name, "m": m,
                          "layer": layer, "correctness": "pass", "detail": detail}),
              flush=True)

    torch.cuda.synchronize()
    ready = pathlib.Path(args.ready_file)
    trigger = pathlib.Path(args.trigger_file)
    injection_library, begin_profiling, end_profiling, profiling_params = NCU_INJECTION
    status = begin_profiling(ctypes.byref(profiling_params))
    if status != 0:
        names = {1: "NV_INJ_ERROR_UNKNOWN", 2: "NV_INJ_ERROR_INVALID_PARAMS",
                 3: "NV_INJ_ERROR_NOT_INITIALIZED"}
        name = names.get(status, "unknown")
        raise RuntimeError(f"nvInjBeginProfiling failed: {name} (code {status})")
    profiled = []
    try:
        ready_metadata = {
            "pid": os.getpid(),
            "source": source.name,
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "cases": selected_names,
            "cuda_graphs_captured": len(graphs),
        }
        ready.write_text(json.dumps(ready_metadata) + "\n", encoding="utf-8")
        print(json.dumps({"event": "awaiting_ncu_attach", **ready_metadata}), flush=True)

        deadline = time.monotonic() + args.attach_timeout
        while not trigger.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("timed out waiting for NCU attach trigger")
            time.sleep(0.1)

        for name, m, layer, graph, output, data in graphs:
            print(json.dumps({"event": "profile_start", "case": name,
                              "m": m, "layer": layer}), flush=True)
            graph.replay()
            torch.cuda.synchronize()
            profiled.append({"case": name, "m": m, "layer": layer,
                             "correctness": "pass"})
    finally:
        status = end_profiling(ctypes.byref(profiling_params))
        if status != 0:
            raise RuntimeError(f"nvInjEndProfiling failed with code {status}")
    del injection_library
    for name, m, layer, graph, output, data in graphs:
        passed, detail = reference.check_implementation(data, output, weights)
        if not passed:
            raise RuntimeError(f"profiled graph correctness failed: m={m} {layer}: {detail}")
    print(json.dumps({"profiled_cases": profiled}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
