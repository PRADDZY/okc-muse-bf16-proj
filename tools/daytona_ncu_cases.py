"""Profile the incumbent's largest verify kernels under Nsight Compute."""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import reference

CASES = {"qkv1": (1, "qkv_gate"), "o1": (1, "o"), "pooler1": (1, "pooler"),
         "unpooler1": (1, "unpooler"), "qkv8": (8, "qkv_gate"), "o8": (8, "o"),
         "pooler8": (8, "pooler"), "unpooler8": (8, "unpooler"),
         "qkv16": (16, "qkv_gate"), "o16": (16, "o"), "pooler16": (16, "pooler"),
         "unpooler16": (16, "unpooler"), "router16": (16, "router"),
         "qkv32": (32, "qkv_gate"), "o32": (32, "o"), "pooler32": (32, "pooler"),
         "unpooler32": (32, "unpooler"), "router32": (32, "router"),
         "pooler128": (128, "pooler"), "pooler256": (256, "pooler"),
         "unpooler256": (256, "unpooler"), "qkv256": (256, "qkv_gate")}


def import_file(path: pathlib.Path):
    spec = importlib.util.spec_from_file_location("ncu_subject", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", default="submission.py")
    parser.add_argument("--case", choices=CASES, action="append", default=None)
    args = parser.parse_args()
    module = import_file(ROOT / args.candidate)
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    state = module.prepare(weights)
    summary = []
    selected = tuple(CASES[name] for name in (args.case or ["pooler256"]))
    for index, (m, layer) in enumerate(selected):
        data = reference.generate_input(m, layer, seed=20261031 + index,
                                       dist="normal", device="cuda")
        output = module.kernel_fn(data, state)
        torch.cuda.synchronize()
        passed, detail = reference.check_implementation(data, output, weights)
        if not passed:
            raise RuntimeError(f"correctness failed before NCU: m={m} {layer}: {detail}")
        # Warm the selected route and its code before enabling hardware counters.
        module.kernel_fn(data, state)
        torch.cuda.synchronize()
        print(json.dumps({"event": "profile_start", "m": m, "layer": layer,
                          "correctness": "pass", "detail": detail}), flush=True)
        torch.cuda.profiler.start()
        output = module.kernel_fn(data, state)
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        summary.append({"m": m, "layer": layer, "correctness": "pass"})
    print(json.dumps({"profiled_cases": summary}), flush=True)


if __name__ == "__main__":
    main()
