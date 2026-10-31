"""Torch-free helpers for auditing the off-board Daytona benchmark."""

from __future__ import annotations

import math
from collections.abc import Mapping


DISPATCH_STATE_KEYS = frozenset({
    "choice",
    "choice_alt",
    "combo_route_choices",
    "disabled",
    "routes",
    "iv_cg_choice",
    "iv_router24",
})
DECLARED_TREATMENT_STATE_KEYS = frozenset({"rs128_dispatch"})
PRESERVED_TREATMENT_STATE_KEYS = frozenset({"rs128_routes", "rs128_dispatch"})


def _is_dispatch_key(key):
    return isinstance(key, str) and (
        key in DISPATCH_STATE_KEYS
        or "choice" in key.lower()
        or "route" in key.lower()
        or "dispatch" in key.lower()
    )

def _copy_selection(value):
    """Copy containers of selection values without cloning module-owned objects."""
    if isinstance(value, dict):
        return {key: _copy_selection(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_selection(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_selection(item) for item in value)
    if isinstance(value, set):
        return set(value)
    if isinstance(value, frozenset):
        return frozenset(value)
    return value


def freeze_dispatch_state(reference_state, target_state,
                          preserve_keys=PRESERVED_TREATMENT_STATE_KEYS):
    """Make target use reference route selections while retaining its own resources.

    Only dispatch-selection fields are copied. cuBLASLt handles, plans, CUDA
    extensions, packed weights, and other module-local state remain untouched.
    Candidate-only selection fields are removed so wrappers fall back to the
    reference route state instead of silently retaining candidate choices.
    """
    keys = {key for key in reference_state if _is_dispatch_key(key)}
    keys.update(key for key in target_state if _is_dispatch_key(key))
    keys.difference_update(preserve_keys)
    # Disabled-route masks determine static fallback selection even though the
    # key itself does not contain "route" or "choice".
    if "disabled" in reference_state or "disabled" in target_state:
        keys.add("disabled")

    copied = []
    removed = []
    for key in sorted(keys):
        if key in reference_state:
            target_state[key] = _copy_selection(reference_state[key])
            copied.append(key)
        elif key in target_state:
            del target_state[key]
            removed.append(key)
    preserved = sorted(key for key in preserve_keys if key in target_state)
    return {"copied": copied, "removed": removed, "preserved": preserved}


def jsonable(value):
    """Convert ordinary dispatch values and tuple-keyed maps to JSON values."""
    if isinstance(value, Mapping):
        return {
            _manifest_key(key): jsonable(item)
            for key, item in sorted(value.items(), key=lambda pair: _manifest_key(pair[0]))
        }
    if isinstance(value, (set, frozenset)):
        return sorted((jsonable(item) for item in value), key=repr)
    if isinstance(value, (tuple, list)):
        return [jsonable(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {"type": f"{type(value).__module__}.{type(value).__qualname__}"}


def dispatch_state_snapshot(state):
    """Return only state entries that can affect final route selection."""
    return {
        key: _copy_selection(value)
        for key, value in state.items()
        if (key != "rs128_routes" and (_is_dispatch_key(key) or key == "disabled"))
    }


def _manifest_key(key):
    if isinstance(key, tuple):
        return ":".join(str(part) for part in key)
    return str(key)


def effective_manifest(source, wrapper, dispatch_state, plan_configs, dispatch_trace):
    """Create a stable, JSON-safe per-arm manifest.

    Source identity and wrapper details are retained for audit. The effective
    section is the portion compared between arms; it excludes source identity
    so distinct implementation files can still be compared when their actual
    route/config dispatch is the same.
    """
    snapshot = jsonable(dispatch_state)
    declared_treatments = {
        key: snapshot[key]
        for key in sorted(DECLARED_TREATMENT_STATE_KEYS)
        if key in snapshot
    }
    effective = {
        "dispatch_state": snapshot,
        "plan_configs": jsonable(plan_configs),
        "unknown_plan_configs": sorted(
            key for key, value in plan_configs.items()
            if isinstance(value, Mapping) and value.get("introspectable") is False
        ),
        "per_shape_dispatch": jsonable(dispatch_trace),
        "declared_treatments": declared_treatments,
    }
    return {
        "source": jsonable(source),
        "kernel_wrapper": jsonable(wrapper),
        "effective": effective,
    }


def compare_effective_manifests(left, right, allow_declared_treatments=False):
    """Return equality and leaf-level differences for two effective manifests."""
    differences = []

    def walk(path, a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            for key in sorted(set(a) | set(b)):
                if key not in a:
                    differences.append({"path": f"{path}.{key}", "left": None, "right": b[key]})
                elif key not in b:
                    differences.append({"path": f"{path}.{key}", "left": a[key], "right": None})
                else:
                    walk(f"{path}.{key}" if path else key, a[key], b[key])
            return
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                differences.append({"path": path, "left": a, "right": b})
                return
            for index, (item_a, item_b) in enumerate(zip(a, b)):
                walk(f"{path}[{index}]", item_a, item_b)
            return
        if a != b:
            differences.append({"path": path, "left": a, "right": b})

    walk("effective", left.get("effective", {}), right.get("effective", {}))
    left_unknown = left.get("effective", {}).get("unknown_plan_configs", [])
    right_unknown = right.get("effective", {}).get("unknown_plan_configs", [])
    if left_unknown or right_unknown:
        differences.append({
            "path": "effective.plan_config_introspection",
            "left": left_unknown,
            "right": right_unknown,
        })
    declared_routes = {}
    if allow_declared_treatments:
        declared_routes = (
            right.get("effective", {}).get("declared_treatments", {}).get("rs128_dispatch", {})
            or left.get("effective", {}).get("declared_treatments", {}).get("rs128_dispatch", {})
        )

    def is_declared_difference(difference):
        path = difference["path"]
        if not declared_routes:
            return False
        route_keys = set(declared_routes)
        if path in {
            "effective.dispatch_state.rs128_dispatch",
            "effective.declared_treatments.rs128_dispatch",
        }:
            return bool(route_keys) and all(key.endswith(":128") for key in route_keys)
        if path.startswith("effective.dispatch_state.rs128_dispatch."):
            suffix = path.removeprefix("effective.dispatch_state.rs128_dispatch.")
            return any(suffix == key or suffix.startswith(key + ".") or suffix.startswith(key + "[")
                       for key in route_keys if key.endswith(":128"))
        if path.startswith("effective.declared_treatments.rs128_dispatch."):
            suffix = path.removeprefix("effective.declared_treatments.rs128_dispatch.")
            return any(suffix == key or suffix.startswith(key + ".") or suffix.startswith(key + "[")
                       for key in route_keys if key.endswith(":128"))
        prefix = "effective.per_shape_dispatch.scored:128:"
        if path.startswith(prefix):
            shape = path[len(prefix):].split(":", 1)[0]
            return f"{shape}:128" in route_keys
        return False

    declared = [item for item in differences if is_declared_difference(item)]
    undeclared = [item for item in differences if not is_declared_difference(item)]
    return {
        "equal": not differences,
        "undeclared_equal": not undeclared,
        "differences": differences,
        "declared_differences": declared,
        "undeclared_differences": undeclared,
    }


def project_overhead_samples(raw_samples, overhead_us):
    """Subtract archived overhead without clamping invalid/nonpositive values."""
    projected = []
    invalid_indices = []
    for index, raw in enumerate(raw_samples):
        value = float(raw) - float(overhead_us)
        if not math.isfinite(value) or value <= 0:
            projected.append(None)
            invalid_indices.append(index)
        else:
            projected.append(value)
    valid = not invalid_indices
    reason = None if valid else (
        "archived overhead subtraction produced nonpositive or nonfinite values "
        f"at sample indices {invalid_indices}"
    )
    return {
        "valid": valid,
        "reason": reason,
        "samples_us": projected,
        "invalid_sample_indices": invalid_indices,
    }


def validity_summary(validity_by_arm):
    """Summarize baseline/arm projection validity for one scored shape."""
    invalid = [
        {"arm": arm, "reason": result.get("reason")}
        for arm, result in validity_by_arm.items()
        if not result.get("valid", False)
    ]
    return {"valid": not invalid, "reason": None if not invalid else invalid}


def scored_samples_valid(shape_rows, sample_validity_key="adjusted_validity"):
    """Check whether all scored rows/samples have a valid projection."""
    invalid = []
    for row in shape_rows:
        validity = row.get(sample_validity_key, {})
        if not validity.get("valid", False):
            invalid.append({
                "m": row.get("m"),
                "layer": row.get("layer"),
                "reason": validity.get("reason"),
            })
    return {"valid": not invalid, "invalid_shapes": invalid}


def confidence_interval_within_bounds(interval, lower, upper):
    """Whether a complete confidence interval is contained in [lower, upper]."""
    if not isinstance(interval, Mapping):
        return False
    low = interval.get("low_95")
    high = interval.get("high_95")
    return (
        isinstance(low, (int, float))
        and isinstance(high, (int, float))
        and math.isfinite(low)
        and math.isfinite(high)
        and lower <= low <= high <= upper
    )
