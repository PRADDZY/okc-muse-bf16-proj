"""Create disjoint calibration and evaluation routes from pinned Muse routers and synthetic inputs."""
import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import struct

import numpy as np
import requests


REPO = "meta-models/Muse-Spark-Open-816B-A42B-NVFP4"
REVISION = "4239e4db19376904f2e82c167e78f70abb5455fe"
LAYERS = (1, 30, 60)


def create(output):
    session = requests.Session()
    token_file = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "token"
    token = os.environ.get("HF_TOKEN") or (token_file.read_text().strip() if token_file.exists() else None)
    if token:
        session.headers["Authorization"] = "Bearer " + token
    base = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"
    index = session.get(base + "model.safetensors.index.json", timeout=45)
    index.raise_for_status()
    weights = index.json()["weight_map"]

    def read_range(shard, start, size):
        end = start + size - 1
        # A distinct resolve URL also separates signed CDN redirects for each range.
        with session.get(base + shard, params={"range_start": start, "range_end": end},
                         headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=90) as response:
            if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
                raise ValueError(f"Shard byte range was not honored (HTTP {response.status_code})")
            data = response.content
        if len(data) != size:
            raise ValueError("Incomplete tensor byte range")
        return data

    @lru_cache(None)
    def header(shard):
        size = struct.unpack("<Q", read_range(shard, 0, 8))[0]
        return json.loads(read_range(shard, 8, size)), 8 + size

    def tensor(name):
        shard = weights[name]
        entries, offset = header(shard)
        t = entries[name]
        start, end = t["data_offsets"]
        data = read_range(shard, offset + start, end - start)
        if t["dtype"] == "BF16":
            a = (np.frombuffer(data, "<u2").astype("<u4") << 16).view("<f4")
        elif t["dtype"] == "F32":
            a = np.frombuffer(data, "<f4")
        else:
            raise ValueError(f"Unexpected router dtype {t['dtype']}")
        return a.reshape(t["shape"])

    result = {}
    for layer in LAYERS:
        prefix = f"model.language_model.layers.{layer}.mlp.gate."
        w, bias = tensor(prefix + "weight"), tensor(prefix + "e_score_correction_bias")
        assert w.shape == (256, 8192) and bias.shape == (256,)
        for seed, rows in ((101, 8192), (1301, 16384), (1302, 16384)):
            rng = np.random.default_rng(seed + layer * 997)
            batches = []
            for _ in range(rows // 512):
                x = rng.standard_normal((512, 8192), dtype=np.float32)
                logits = (x @ w.T) * np.float32(0.17677669529663687)
                scores = 1 / (1 + np.exp(-np.clip(logits, -80, 80))) + bias
                ids = np.argsort(-scores, axis=1, kind="stable")[:, :8].astype("uint8")
                batches.append(ids)
            result[f"layer{layer}_seed{seed}"] = np.concatenate(batches)
        print(f"Prepared layer {layer}", flush=True)
    np.savez_compressed(output, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    create(parser.parse_args().output)
