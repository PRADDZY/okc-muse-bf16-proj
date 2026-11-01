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
    # The candidate's public prepare() intentionally initializes and self-tests
    # its entire inherited route portfolio. That is unrelated to this probe
    # and launches several TMA kernels before the ANS route. Build only the
    # target route here so Compute Sanitizer reports on the fused ANS kernel,
    # rather than failing in an unrelated inherited self-test.
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    packed = module._ans_encode_unpooler(weights["unpooler"])
    state = {
        "unpooler256_ans": dict(zip(
            ("low", "offsets", "states", "lengths", "maxlen", "streams", "lut"),
            packed,
        )),
    }
    data = reference.generate_input(256, "unpooler", seed=20261101, device="cuda")
    output = module._ans_run_gqx(
        data["x"], "unpooler", 256, data["config"]["n"], data["x"].shape[1], state
    )
    torch.cuda.synchronize()
    passed, detail = reference.check_implementation(data, output, weights)
    print({"case": "unpooler:m256", "passed": passed, "detail": detail}, flush=True)
    if not passed:
        raise RuntimeError(detail)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
