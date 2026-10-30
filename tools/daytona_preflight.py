"""Run one off-board H200 preflight for the Muse BF16 projection candidate."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import platform
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import reference

CANDIDATE = ROOT / "submission.route_grid.py"
CASES = (
    (1, "qkv_gate", "normal"),
    (7, "pooler", "normal"),
    (33, "o", "normal"),
    (130, "unpooler", "normal"),
    (5, "unpooler", "normal"),
    (8, "router", "normal"),
    (9, "router", "outliers"),
    (512, "qkv_gate", "outliers"),
    (1000, "unpooler", "outliers"),
)


def main() -> int:
    print(
        json.dumps(
            {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "torch": torch.__version__,
                "torch_cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0),
                "capability": torch.cuda.get_device_capability(0),
            },
            default=str,
        ),
        flush=True,
    )
    spec = importlib.util.spec_from_file_location("okc_route_grid_candidate", CANDIDATE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import candidate: {CANDIDATE}")
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)

    started = time.monotonic()
    weights = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    print("weights_ready_seconds:", round(time.monotonic() - started, 2), flush=True)
    state = candidate.prepare(weights)
    prepare_seconds = time.monotonic() - started

    results = []
    for index, (m, layer, dist) in enumerate(CASES):
        data = reference.generate_input(
            m,
            layer,
            seed=20261030 + index,
            dist=dist,
            device="cuda",
        )
        output = candidate.kernel_fn(data, state)
        passed, detail = reference.check_implementation(data, output, weights)
        item = {"m": m, "layer": layer, "dist": dist, "passed": passed, "detail": detail}
        results.append(item)
        print("correctness:", json.dumps(item), flush=True)

    summary = {
        "prepare_seconds": round(prepare_seconds, 2),
        "correctness_passed": sum(item["passed"] for item in results),
        "correctness_total": len(results),
        "route_choices": state.get("combo_route_choices", {}),
        "official_score": None,
        "official_okc_run": False,
    }
    print("summary:", json.dumps(summary, default=str), flush=True)
    return 0 if all(item["passed"] for item in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
