"""Run one deterministic correctness probe for the fused ANS unpooler route."""

from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import reference


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    args = parser.parse_args()
    path = (ROOT / args.candidate).resolve()
    if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
        raise RuntimeError("candidate must be an existing file inside the repository root")
    spec = importlib.util.spec_from_file_location("okc_ans_probe_candidate", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if "H200" not in torch.cuda.get_device_name(0):
        raise RuntimeError("refusing to run: this is not an H200")
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    state = module.prepare(weights)
    data = reference.generate_input(256, "unpooler", seed=20261101, device="cuda")
    output = module.kernel_fn(data, state)
    torch.cuda.synchronize()
    passed, detail = reference.check_implementation(data, output, weights)
    print({"case": "unpooler:m256", "passed": passed, "detail": detail}, flush=True)
    if not passed:
        raise RuntimeError(detail)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
