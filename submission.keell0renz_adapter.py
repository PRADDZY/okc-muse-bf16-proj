"""Benchmark adapter for the pinned keell0renz composite; leaves its source intact."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import torch.utils.cpp_extension as _cpp_extension


_ROOT = Path(__file__).resolve().parent
_MANIFEST = json.loads(
    (_ROOT / "third_party" / "keell0renz" / "route_manifest.json").read_text(
        encoding="utf-8"))
_SOURCE_PATH = _ROOT / "third_party" / "keell0renz" / "muse_bf16_proj.py"
_ACTUAL_SOURCE_SHA256 = hashlib.sha256(_SOURCE_PATH.read_bytes()).hexdigest()
if _ACTUAL_SOURCE_SHA256 != _MANIFEST["source_sha256"]:
    raise RuntimeError("pinned keell0renz source hash does not match its route manifest")

# The incumbent and the public composite both export generic global host
# symbols for the O128 TMA/WGMMA extension (ol_map, ol_launch_t, and
# ol_launch). CUDA extensions are loaded into one process, so relying on each
# shared object to isolate those symbols is unsafe. Give only this extension's
# O-layer symbols private names before the public module builds it. Keep the
# source file itself byte-for-byte pinned and make the Python binding alias
# explicit so its unchanged wrapper still calls ol_launch.
_ORIGINAL_LOAD_INLINE = _cpp_extension.load_inline
_OLAYER_SYMBOLS = (
    "OLEncode",
    "ol_map",
    "ol_launch_t",
    "ol_projection",
    "ol_launch",
)
_OLAYER_PREFIX = "okc_keell0renz_"


def _isolated_load_inline(name, cpp_sources=None, cuda_sources=None, functions=None, **kwargs):
    cpp_text = cpp_sources if isinstance(cpp_sources, str) else "\n".join(cpp_sources or ())
    cuda_text = cuda_sources if isinstance(cuda_sources, str) else "\n".join(cuda_sources or ())
    if "ol_projection" not in cuda_text or "ol_launch" not in cpp_text:
        return _ORIGINAL_LOAD_INLINE(
            name,
            cpp_sources=cpp_sources,
            cuda_sources=cuda_sources,
            functions=functions,
            **kwargs,
        )

    def rename(source):
        if isinstance(source, str):
            for symbol in _OLAYER_SYMBOLS:
                source = re.sub(
                    rf"\b{re.escape(symbol)}\b",
                    _OLAYER_PREFIX + symbol,
                    source,
                )
            return source
        return [rename(item) for item in source]

    renamed_functions = [
        _OLAYER_PREFIX + symbol if symbol in _OLAYER_SYMBOLS else symbol
        for symbol in (functions or ())
    ]
    extension = _ORIGINAL_LOAD_INLINE(
        name + "_isolated_olayer",
        cpp_sources=rename(cpp_sources),
        cuda_sources=rename(cuda_sources),
        functions=renamed_functions,
        **kwargs,
    )
    setattr(
        extension,
        "ol_launch",
        getattr(extension, _OLAYER_PREFIX + "ol_launch"),
    )
    return extension


_cpp_extension.load_inline = _isolated_load_inline
try:
    from third_party.keell0renz import muse_bf16_proj as upstream
finally:
    _cpp_extension.load_inline = _ORIGINAL_LOAD_INLINE

if dict(upstream._TABLE) != _MANIFEST["scored_routes"]:
    raise RuntimeError("pinned upstream scored route table differs from its manifest")

EXTERNAL_COMPOSITE_ID = "keell0renz@8e30e1be994db4310794b8d04e90d18d895deb84"
UPSTREAM_SOURCE_SHA256 = _ACTUAL_SOURCE_SHA256
SCORING_ROUTE_TABLE = dict(upstream._TABLE)
_LAST_ROUTE = None


def prepare(weights):
    # V6 only tunes non-scored token counts. Disable that search to reduce setup
    # time; all pinned scored rows continue through the unmodified _TABLE.
    upstream.V6_ON = False
    state = upstream.prepare(weights)
    if not isinstance(state, dict):
        raise RuntimeError("upstream prepare() returned a non-dictionary state")
    state["dispatch_treatments"] = {
        key: {"backend": "external_composite", "config": {"route": route}}
        for key, route in sorted(SCORING_ROUTE_TABLE.items())
    }
    return state


def _selected_route(data, state):
    layer = data["config"]["layer"]
    m = int(data["x"].shape[0])
    name = upstream._TABLE.get(f"{layer}:{m}")
    if name is None:
        route = state.get("routes", {}).get((layer, m))
        if route is not None:
            name = route[1] if route[0] == "pin" else route[0]
        else:
            name = upstream._DEFAULT
    if name == "ag" and not upstream._K["ag"]["has"](state["ag"], (layer, m)):
        name = upstream._DEFAULT
    return {"layer": layer, "m": m, "route": name}


def kernel_fn(data, state):
    global _LAST_ROUTE
    _LAST_ROUTE = _selected_route(data, state)
    return upstream.kernel_fn(data, state)


def last_dispatch_route():
    return None if _LAST_ROUTE is None else dict(_LAST_ROUTE)


def dispatch_attestation(state, dispatch_trace):
    observed = {}
    for test_key, entry in dispatch_trace.items():
        route = entry.get("source_route") if isinstance(entry, dict) else None
        if route is not None:
            observed[test_key] = route
    return {
        "composite_id": EXTERNAL_COMPOSITE_ID,
        "upstream_source_sha256": _ACTUAL_SOURCE_SHA256,
        "scored_route_table": SCORING_ROUTE_TABLE,
        "v6_non_scored_search_disabled": not upstream.V6_ON,
        "observed_source_routes": observed,
    }
