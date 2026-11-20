"""Collect first-NVFP4-layer route IDs for disjoint source files with a native two-layer Muse prefix."""
import base64
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import sysconfig
import time

import numpy as np
import requests


ROOT = Path("/tmp/placement")
MODEL = ROOT / "model"
SHARDS = (1, 2, 3, 4, 5, 6, 126)
GROUPS = {
    101: ("argparse", "pathlib", "ipaddress", "statistics", "ast", "inspect"),
    1301: ("dataclasses", "tarfile", "fractions", "pprint", "enum", "dis"),
    1302: ("zipfile", "configparser", "difflib", "shutil", "doctest", "pickle"),
}


def keep(name):
    return (name in {"lm_head.weight", "model.language_model.embed_tokens.weight", "model.language_model.norm.weight"}
            or name.startswith(("model.language_model.layers.0.", "model.language_model.layers.1.")))


def fetch_shard(item):
    """Copy just the selected tensors; track offsets even for non-consecutive source ranges."""
    number, url = item
    target = MODEL / f"prefix-{number}.safetensors"
    if target.exists():
        return
    def read(start, end):
        for attempt in range(4):
            try:
                with requests.get(url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=(20, 90)) as r:
                    if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-{end}/"):
                        raise RuntimeError(f"Unexpected response for shard {number}, HTTP {r.status_code}")
                    data = r.content
                if len(data) != end + 1 - start:
                    raise RuntimeError("Short shard slice")
                return data
            except (requests.RequestException, RuntimeError):
                if attempt == 3:
                    raise RuntimeError(f"Could not retrieve shard {number}, range {start}-{end}") from None
                time.sleep(2 + attempt)
    header_len = struct.unpack("<Q", read(0, 7))[0]
    source = json.loads(read(8, header_len + 7))
    items = sorted(((k, v) for k, v in source.items() if keep(k)), key=lambda i: i[1]["data_offsets"][0])
    assert items
    desc = {"__metadata__": {"format": "pt"}}
    segments = []
    dest = 0
    for name, v in items:
        start, end = v["data_offsets"]
        n = end - start
        desc[name] = {**v, "data_offsets": [dest, dest + n]}
        for i in range(0, n, 32 * 1024**2):
            segments.append((header_len + 8 + start + i, min(32 * 1024**2, n - i), dest + i))
        dest += n
    header = json.dumps(desc, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    tmp = target.with_suffix(".part")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(header)) + header)
        f.truncate(8 + len(header) + dest)
        def copy(segment):
            start, count, offset = segment
            value = read(start, start + count - 1)
            assert os.pwrite(f.fileno(), value, 8 + len(header) + offset) == count
        f.flush()
        with ThreadPoolExecutor(3) as pool:
            for _ in pool.map(copy, segments):
                pass
    tmp.replace(target)
    print(f"Ready shard {number}, {dest:,} tensor bytes", flush=True)


def prepare():
    src = json.loads((ROOT / "signed-sources.json").read_bytes())
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch_shard, src.items()))
    config = json.loads((ROOT / "full-config.json").read_bytes())
    text = config["text_config"]
    text["num_hidden_layers"] = 2
    for key in ("layer_types", "layer_rope_theta", "mlp_layer_types"):
        text[key] = text[key][:2]
    (MODEL / "config.json").write_text(json.dumps(config))
    from safetensors import safe_open
    mapping = {}
    for f in MODEL.glob("*.safetensors"):
        with safe_open(f, framework="pt") as tensors:
            for k in tensors.keys():
                assert k not in mapping
                mapping[k] = f.name
    expected = {k for k in json.loads((ROOT / "full-index.json").read_bytes())["weight_map"] if keep(k)}
    assert set(mapping) == expected, sorted(set(mapping) ^ expected)
    (MODEL / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))


@contextmanager
def capture_operands():
    """Diagnostic only. Restore exact stock source before any timed experiment."""
    from hashlib import sha256
    import sglang
    path = Path(sglang.__file__).parent / "srt/layers/muse_spark/muse_spark_fp4_moe.py"
    stock = path.read_bytes()
    assert sha256(stock).hexdigest() == "145f49706a272e388e069eb13039c96805b35ab71dd5aa71c7b2b44cef9b0be1"
    pos = stock.index(b"        if post_expert_norm is None:", stock.index(b"    def _forward_marlin("))
    probe = b"""        if hidden_states.shape[0] == 512:
            torch.save((hidden_states.cpu(), topk_scores.cpu(), topk_ids.cpu()), "/tmp/placement/latest-operands.pt")
"""
    try:
        path.write_bytes(stock[:pos] + probe + stock[pos:])
        yield
    finally:
        path.write_bytes(stock)
        assert path.read_bytes() == stock


def collect():
    from tokenizers import Tokenizer
    import torch
    operands_dir = ROOT / "operands"
    operands_dir.mkdir(exist_ok=True)
    tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1"}
    command = [sys.executable, "-m", "sglang.launch_server", "--model-path", str(MODEL),
               "--host", "127.0.0.1", "--port", "30355", "--tp-size", "1", "--ep-size", "1",
               "--moe-runner-backend", "marlin", "--attention-backend", "fa3", "--context-length", "4096",
               "--mem-fraction-static", "0.75", "--max-total-tokens", "4096", "--max-running-requests", "2",
               "--mm-feature-transport", "cpu", "--disable-cuda-graph", "--enable-return-routed-experts",
               "--skip-tokenizer-init", "--disable-radix-cache", "--skip-server-warmup"]
    traces = {}
    with (ROOT / "server.log").open("w") as log:
        p = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            until = time.monotonic() + 650
            while time.monotonic() < until:
                if p.poll() is not None:
                    raise RuntimeError(f"Prefix server exited with {p.returncode}; consult server.log")
                try:
                    if requests.get("http://127.0.0.1:30355/get_model_info", timeout=3).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(3)
            else:
                raise RuntimeError("Prefix server readiness timeout")
            for seed, names in GROUPS.items():
                rows = []
                for name in names:
                    f = Path(sysconfig.get_path("stdlib")) / (name + ".py")
                    if not f.exists():
                        f = f.with_suffix("") / "__init__.py"
                    ids = tok.encode(f.read_text(), add_special_tokens=False).ids
                    for offset in range(0, min(len(ids), 4096) - 511, 512):
                        chunk = ids[offset:offset + 512]
                        snap = ROOT / "latest-operands.pt"
                        snap.unlink(missing_ok=True)
                        resp = requests.post("http://127.0.0.1:30355/generate", json={
                            "input_ids": chunk, "return_routed_experts": True,
                            "sampling_params": {"temperature": 0, "max_new_tokens": 1}}, timeout=480)
                        resp.raise_for_status()
                        value = resp.json()["meta_info"]["routed_experts"]
                        routes = np.frombuffer(base64.b64decode(value), dtype=np.int32).reshape(-1, 2, 8)
                        assert len(routes) in (len(chunk)-1, len(chunk)), routes.shape
                        active = routes[:, 1, :]
                        assert (active >= 0).all() and (active < 256).all()
                        assert np.all(np.diff(np.sort(active, axis=1), axis=1) != 0)
                        x, scores, native_ids = torch.load(snap, weights_only=True, map_location="cpu")
                        assert x.shape == (512, 4096) and scores.shape == native_ids.shape == (512, 8)
                        assert np.array_equal(native_ids[:len(active)].numpy(), active)
                        assert torch.isfinite(x).all() and torch.isfinite(scores).all()
                        torch.save((x[:len(active)].contiguous(), scores[:len(active)].contiguous()),
                                   operands_dir / f"{seed}-{len(rows)}.pt")
                        rows.append(active.astype(np.uint8))
                trace = np.stack(rows)
                traces[f"text_seed{seed}"] = trace
                print(f"Native first-NVFP4-layer routes, split {seed}: {trace.shape}", flush=True)
                assert trace.shape[0] >= 32 and trace.shape[1] >= 511
            np.savez_compressed(ROOT / "okc-text-routes.npz", **traces)
        finally:
            import signal
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()


if __name__ == "__main__":
    prepare()
    with capture_operands():
        collect()
