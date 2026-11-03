"""Torch-free helpers for auditing the off-board Daytona benchmark."""

from __future__ import annotations

import math
import itertools
import random
import statistics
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
FREEZABLE_ROUTE_STATE_KEYS = frozenset({
    # Static fallback dispatch in submission.router_cluster8.py.
    "sm90",
    "old_paths",
    "nsm",
    "cut_layers",
})
ROUTE_SELECTOR_SCALAR_KEYS = frozenset({"sm90", "old_paths", "nsm"})
ROUTE_SELECTOR_MEMBERSHIP_KEYS = frozenset({
    "cut_layers",
    "sk2",
    "cg",
    "rawT",
    "routes",
    "klarge_plans",
})
ROUTE_SELECTOR_PRESENCE_KEYS = frozenset({
    "router_f32",
    "rk_zc",
    "router_small",
    "u32",
    "klarge_lt",
    "nathen_pooler8",
    "nathen_pool16",
    "v18o",
})
ROUTE_SELECTOR_VALUE_KEYS = frozenset({"iv_router24"})
MODULE_ROUTE_SELECTOR_KEYS = frozenset({
    "ROUTE_BF16",
    "ROUTE_ROUTER",
    "WIDE_SM80_TEST",
    "WGM_SM80_TEST",
    "WIDE_CONFIGS",
    "GEMM_CONFIGS",
    "SK2_CONFIGS",
    "CG_CONFIGS",
    "USE_WGM",
    "USE_SK2",
    "USE_GQ",
    "USE_GQX",
    "USE_RK",
    "WIDE_BF16",
    "TORCHT_LAYERS",
    "CUTLASS_LAYERS",
    "TMA_CONFIGS",
    "TMA_ALT",
    "GQ_CONFIGS",
    "GQX_CONFIGS",
    "_KLARGE_CONFIGS",
    "_IV_CG_CONFIGS",
    "_IV_R24_CONFIGS",
    "_NP_SMALLM2_ROUTES",
    "_NU_SMTRACE_ROUTES",
    "_NDD_tt_mw_CONFIGS",
    "dd_DECODEDIET_ROUTES",
    "ROUTER_CONFIGS",
})
DECLARED_TREATMENT_STATE_KEYS = frozenset({"rs128_dispatch", "dispatch_treatments"})
PRESERVED_ROUTE_STATE_KEYS = frozenset({
    "rs128_routes",
    "rs128_dispatch",
    "dispatch_treatments",
})


def _is_dispatch_key(key):
    if not isinstance(key, str):
        return False
    lowered = key.lower()
    return (
        key in DISPATCH_STATE_KEYS
        or "choice" in lowered
        or "dispatch" in lowered
        or lowered == "route"
        or lowered == "routes"
        or lowered.endswith("_routes")
        or "_route_" in lowered
    )

def _copy_selection(value):
    """Copy selector containers while sharing immutable module-owned objects."""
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


def freeze_dispatch_state(reference_state, target_state, preserve_keys=None):
    """Make target use reference route selections while retaining its own resources.

    Only dispatch-selection fields are copied. cuBLASLt handles, plans, CUDA
    extensions, packed weights, and other module-local state remain untouched.
    Container-valued selectors such as ``iv_router24`` are copied to match the
    reference, while opaque compressed tensor objects inside them remain shared.
    Candidate-only selection fields are removed so wrappers fall back to the
    reference route state instead of silently retaining candidate choices.
    """
    # Nested composite plans cannot safely be transplanted: their tensors and
    # cuBLAS descriptors belong to the preparation that created them. Refuse
    # to claim an arm is frozen when independently prepared selections differ.
    left_snapshot = dispatch_state_snapshot(reference_state)
    right_snapshot = dispatch_state_snapshot(target_state)
    for field in ("__chen_selectors__", "__ag_plans__"):
        if left_snapshot.get(field) != right_snapshot.get(field):
            raise ValueError(f"cannot safely freeze mismatched composite state: {field}")
    preserve_keys = (set(PRESERVED_ROUTE_STATE_KEYS) if preserve_keys is None
                     else set(PRESERVED_ROUTE_STATE_KEYS) | set(preserve_keys))
    keys = {key for key in reference_state if _is_dispatch_key(key)}
    keys.update(key for key in target_state if _is_dispatch_key(key))
    keys.update(key for key in reference_state if key in FREEZABLE_ROUTE_STATE_KEYS)
    keys.update(key for key in target_state if key in FREEZABLE_ROUTE_STATE_KEYS)
    keys.difference_update(preserve_keys)
    # Some route selectors do not include "route" or "choice" in their names.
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
    # The public composite nests vjeux's independently autotuned selectors.
    # Copy only selector fields; module-local plans, tensors and handles stay local.
    nested = {}
    for key in ("vjeux",):
        left, right = reference_state.get(key), target_state.get(key)
        if isinstance(left, dict) and isinstance(right, dict):
            nested[key] = freeze_dispatch_state(left, right)
    preserved = sorted(key for key in preserve_keys if key in target_state)
    return {"copied": copied, "removed": removed, "preserved": preserved, "nested": nested}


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
    if isinstance(value, float) and not math.isfinite(value):
        return {"nonfinite_float": repr(value)}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {"type": f"{type(value).__module__}.{type(value).__qualname__}"}


def _selector_members(value):
    if isinstance(value, Mapping):
        members = value.keys()
    elif isinstance(value, (set, frozenset, tuple, list)):
        members = value
    else:
        return []
    return sorted((_manifest_key(member) for member in members))


def _route_selector_snapshot(state):
    """Summarize top-level route selectors without retaining device objects."""
    result = {}
    for key in sorted(ROUTE_SELECTOR_SCALAR_KEYS):
        if key in state:
            result[key] = jsonable(state[key])
    for key in sorted(ROUTE_SELECTOR_MEMBERSHIP_KEYS):
        if key in state:
            result[key] = {"members": _selector_members(state[key])}
    for key in sorted(ROUTE_SELECTOR_PRESENCE_KEYS):
        if key in state:
            result[key] = {
                "present": True,
                "non_null": state[key] is not None,
            }
    for key in sorted(ROUTE_SELECTOR_VALUE_KEYS):
        if key in state:
            result[key] = jsonable(state[key])
    return result


def dispatch_state_snapshot(state):
    """Return only state entries that can affect final route selection."""
    snapshot = {
        key: _copy_selection(value)
        for key, value in state.items()
        if (key != "rs128_routes" and (_is_dispatch_key(key) or key == "disabled"))
    }
    snapshot.update(_route_selector_snapshot(state))
    # Composite backends own their plans and tensors. Record only semantic
    # selectors here; never copy GPU resources between independently prepared arms.
    chen = state.get("chenwainuo")
    if isinstance(chen, Mapping):
        snapshot["__chen_selectors__"] = {
            "sel": {_manifest_key(k): jsonable(v[:1] + v[2:5])
                    for k, v in chen.get("sel", {}).items()
                    if isinstance(v, (tuple, list))},
            "rq": {_manifest_key(k): {field: jsonable(v.get(field))
                    for field in ("i", "KS", "n", "tab") if field in v and field != "tab"}
                   for k, v in chen.get("rq", {}).items() if isinstance(v, Mapping)},
        }
    ag = state.get("ag")
    if isinstance(ag, Mapping):
        plans = {}
        for key, plan in ag.get("plans", {}).items():
            try:
                plans[_manifest_key(key)] = {"mode": plan[0], "algorithm": list(plan[2].data)}
            except (AttributeError, IndexError, TypeError):
                plans[_manifest_key(key)] = {"unavailable": True}
        snapshot["__ag_plans__"] = plans
    return snapshot


def module_route_selector_snapshot(module):
    """Capture module-level routing ranges, flags, and config tables."""
    return {
        key: jsonable(getattr(module, key))
        for key in sorted(MODULE_ROUTE_SELECTOR_KEYS)
        if hasattr(module, key)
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
    declared_dispatch_treatments = {}
    if allow_declared_treatments:
        right_treatments = right.get("effective", {}).get("declared_treatments", {})
        left_treatments = left.get("effective", {}).get("declared_treatments", {})
        declared_routes = (right_treatments.get("rs128_dispatch", {})
                           or left_treatments.get("rs128_dispatch", {}))
        declared_dispatch_treatments = (
            right_treatments.get("dispatch_treatments", {})
            or left_treatments.get("dispatch_treatments", {})
        )
        declared_dispatch_side = (
            "right" if right_treatments.get("dispatch_treatments") else "left"
        )

    def is_declared_difference(difference):
        path = difference["path"]
        if not declared_routes and not declared_dispatch_treatments:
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
        if path.startswith(prefix) and route_keys:
            shape = path[len(prefix):].split(":", 1)[0]
            return f"{shape}:128" in route_keys
        if isinstance(declared_dispatch_treatments, Mapping):
            treatment_keys = set(declared_dispatch_treatments)
            if treatment_keys == {"o:32"} and declared_dispatch_treatments["o:32"] == {"kind": "o32_tma"}:
                if path in ("effective.dispatch_state.dispatch_treatments", "effective.declared_treatments.dispatch_treatments") or path.startswith("effective.dispatch_state.dispatch_treatments.") or path.startswith("effective.declared_treatments.dispatch_treatments."):
                    return True
                if path == "effective.per_shape_dispatch.scored:32:o:normal":
                    treatment_trace = difference.get(declared_dispatch_side) or []
                    return any(call.get("function") == "_o32_run" for call in treatment_trace)
            portfolio_keys = {
                key for key, treatment in declared_dispatch_treatments.items()
                if isinstance(key, str) and isinstance(treatment, Mapping)
                and treatment.get("backend") == "route_portfolio"
            }
            if treatment_keys and portfolio_keys == treatment_keys:
                allowed_layers = {"qkv_gate", "o", "pooler", "unpooler"}

                def portfolio_config(key):
                    treatment = declared_dispatch_treatments.get(key)
                    config = treatment.get("config") if isinstance(treatment, Mapping) else None
                    if not isinstance(config, Mapping):
                        return None
                    layer, sep, m = key.rpartition(":")
                    if not sep or layer not in allowed_layers or not m.isdigit():
                        return None
                    routes = config.get("routes")
                    if not isinstance(routes, (list, tuple)) or not routes:
                        return None
                    if any(route not in {"gq", "gqx", "gemm", "wide", "torchT", "torch"}
                           for route in routes):
                        return None
                    return config

                valid_treatments = all(portfolio_config(key) is not None
                                       for key in portfolio_keys)
                if valid_treatments:
                    treatment_roots = (
                        "effective.dispatch_state.dispatch_treatments",
                        "effective.declared_treatments.dispatch_treatments",
                    )
                    if path in treatment_roots:
                        return True
                    for root in treatment_roots:
                        if path.startswith(root + "."):
                            suffix = path[len(root) + 1:]
                            key = suffix.split(".", 1)[0].split("[", 1)[0]
                            return key in portfolio_keys

                    selector_root = "effective.dispatch_state.__module_route_selectors__."
                    for selector, field in (("GQ_CONFIGS", "gq"),
                                            ("GQX_CONFIGS", "gqx")):
                        prefix = selector_root + selector + "."
                        if path.startswith(prefix):
                            selector_path = path[len(prefix):].split(".", 1)[0]
                            selector_key = selector_path
                            element_index = None
                            if selector_path.endswith("]") and "[" in selector_path:
                                selector_key, index_text = selector_path[:-1].rsplit("[", 1)
                                if index_text.isdigit():
                                    element_index = int(index_text)
                            config = portfolio_config(selector_key)
                            expected = config.get(field) if config else None
                            if not isinstance(expected, (list, tuple)):
                                return False
                            declared_value = difference.get(declared_dispatch_side)
                            if element_index is not None:
                                return (element_index < len(expected)
                                        and expected[element_index] == declared_value)
                            return expected == declared_value

                    for selector_path in (
                            selector_root + "TORCHT_LAYERS",
                            "effective.dispatch_state.rawT.members"):
                        if path == selector_path:
                            before = set(difference.get("left") or [])
                            after = set(difference.get("right") or [])
                            added_layers = before ^ after
                            return bool(added_layers) and all(
                                any(key.startswith(layer + ":")
                                    and portfolio_config(key).get("layout") == "torchT"
                                    for key in portfolio_keys if portfolio_config(key))
                                for layer in added_layers)

                    choice_root = "effective.dispatch_state.combo_route_choices"

                    def route_allowed(key, value):
                        config = portfolio_config(key)
                        if value is None:
                            return True
                        if not config:
                            return False
                        route = list(value) if isinstance(value, (list, tuple)) else [value]
                        return len(route) == 1 and route[0] in config["routes"]

                    def choice_map_allowed(value):
                        if value is None:
                            return True
                        if not isinstance(value, Mapping):
                            return False
                        return all(route_allowed(str(key), route)
                                   for key, route in value.items())

                    if path == choice_root:
                        return (choice_map_allowed(difference.get("left"))
                                and choice_map_allowed(difference.get("right")))
                    if path.startswith(choice_root + "."):
                        key = path[len(choice_root) + 1:].split(".", 1)[0].split("[", 1)[0]
                        return (key in portfolio_keys
                                and route_allowed(key, difference.get("left"))
                                and route_allowed(key, difference.get("right")))

                    trace_root = "effective.per_shape_dispatch.scored:"
                    if path.startswith(trace_root):
                        parts = path[len(trace_root):].split(":")
                        if len(parts) >= 2 and parts[0].isdigit():
                            key = parts[1] + ":" + parts[0]
                            return key in portfolio_keys

            if treatment_keys == {"pooler:256"}:
                if path in {
                    "effective.dispatch_state.dispatch_treatments",
                    "effective.declared_treatments.dispatch_treatments",
                }:
                    return True
                state_prefixes = (
                    "effective.dispatch_state.dispatch_treatments.",
                    "effective.declared_treatments.dispatch_treatments.",
                )
                for treatment_prefix in state_prefixes:
                    if path.startswith(treatment_prefix):
                        suffix = path.removeprefix(treatment_prefix)
                        return (suffix == "pooler:256"
                                or suffix.startswith("pooler:256.")
                                or suffix.startswith("pooler:256["))
                trace_prefix = "effective.per_shape_dispatch.scored:256:pooler:normal"
                return (path == trace_prefix or path.startswith(trace_prefix + "[")
                        or path.startswith(trace_prefix + "."))
            if treatment_keys == {"qkv_gate:256"}:
                if path in {
                    "effective.dispatch_state.dispatch_treatments",
                    "effective.declared_treatments.dispatch_treatments",
                }:
                    return True
                treatment_prefixes = (
                    "effective.dispatch_state.dispatch_treatments.qkv_gate:256",
                    "effective.declared_treatments.dispatch_treatments.qkv_gate:256",
                    "effective.dispatch_state.__module_route_selectors__.GQX_CONFIGS.qkv_gate:256",
                )
                if any(path == prefix or path.startswith(prefix + ".")
                       or path.startswith(prefix + "[") for prefix in treatment_prefixes):
                    return True
                trace_prefix = "effective.per_shape_dispatch.scored:256:qkv_gate:normal"
                return (path == trace_prefix or path.startswith(trace_prefix + "[")
                        or path.startswith(trace_prefix + "."))
            if treatment_keys == {"pooler:128"}:
                if path in {
                    "effective.dispatch_state.dispatch_treatments",
                    "effective.declared_treatments.dispatch_treatments",
                }:
                    return True
                treatment_prefixes = (
                    "effective.dispatch_state.dispatch_treatments.pooler:128",
                    "effective.declared_treatments.dispatch_treatments.pooler:128",
                    "effective.dispatch_state.__module_route_selectors__.GQ_CONFIGS.pooler:128",
                )
                if any(path == prefix or path.startswith(prefix + ".")
                       or path.startswith(prefix + "[") for prefix in treatment_prefixes):
                    return True
                trace_prefix = "effective.per_shape_dispatch.scored:128:pooler:normal"
                return (path == trace_prefix or path.startswith(trace_prefix + "[")
                        or path.startswith(trace_prefix + "."))
            if treatment_keys == {"qkv_gate:128"}:
                if path in {
                    "effective.dispatch_state.dispatch_treatments",
                    "effective.declared_treatments.dispatch_treatments",
                }:
                    return True
                treatment_prefixes = (
                    "effective.dispatch_state.dispatch_treatments.qkv_gate:128",
                    "effective.declared_treatments.dispatch_treatments.qkv_gate:128",
                    "effective.dispatch_state.__module_route_selectors__.GQX_CONFIGS.qkv_gate:128",
                )
                if any(path == prefix or path.startswith(prefix + ".")
                       or path.startswith(prefix + "[") for prefix in treatment_prefixes):
                    return True
                trace_prefix = "effective.per_shape_dispatch.scored:128:qkv_gate:normal"
                return (path == trace_prefix or path.startswith(trace_prefix + "[")
                        or path.startswith(trace_prefix + "."))
            if treatment_keys == {"unpooler:256"}:
                if path in {
                    "effective.dispatch_state.dispatch_treatments",
                    "effective.declared_treatments.dispatch_treatments",
                }:
                    return True
                treatment_prefixes = (
                    "effective.dispatch_state.dispatch_treatments.unpooler:256",
                    "effective.declared_treatments.dispatch_treatments.unpooler:256",
                )
                if any(path == prefix or path.startswith(prefix + ".")
                       or path.startswith(prefix + "[") for prefix in treatment_prefixes):
                    return True
                trace_prefix = "effective.per_shape_dispatch.scored:256:unpooler:normal"
                return (path == trace_prefix or path.startswith(trace_prefix + "[")
                        or path.startswith(trace_prefix + "."))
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


def compare_manifest_arms(manifests, left_name, right_name, required,
                          allow_declared_treatments=False):
    """Compare two arms, explicitly representing missing required manifests."""
    missing = [
        name for name in (left_name, right_name)
        if (name not in manifests
            or not isinstance(manifests[name], Mapping)
            or not isinstance(manifests[name].get("effective"), Mapping))
    ]
    if missing:
        return {
            "arms": [left_name, right_name],
            "required_equal": bool(required),
            "manifest_missing": missing,
            "blocked": bool(required),
            "equal": False if required else None,
            "undeclared_equal": False if required else None,
            "differences": [],
            "declared_differences": [],
            "undeclared_differences": [],
        }
    result = compare_effective_manifests(
        manifests[left_name], manifests[right_name],
        allow_declared_treatments=allow_declared_treatments)
    result.update({
        "arms": [left_name, right_name],
        "required_equal": bool(required),
        "manifest_missing": [],
        "blocked": bool(required and not result["undeclared_equal"]),
    })
    return result


def required_enabled_arm(arm_name, enabled_arms, required):
    """Fail a required-arm gate when correctness did not enable that arm."""
    enabled = arm_name in enabled_arms
    passed = not required or enabled
    return {
        "arm": arm_name,
        "required": bool(required),
        "enabled_after_correctness": enabled,
        "passed": passed,
        "reason": None if passed else f"required arm {arm_name} did not pass correctness",
    }


def required_enabled_arms(required_arm_names, enabled_arms):
    """Fail closed if any arm required by the requested comparisons failed correctness."""
    required = list(dict.fromkeys(required_arm_names))
    gates = {
        name: required_enabled_arm(name, enabled_arms, required=True)
        for name in required
    }
    failures = [name for name in required if not gates[name]["passed"]]
    return {
        "required_arms": required,
        "arms": gates,
        "failures": failures,
        "passed": not failures,
    }


def validate_rs128_runner_options(require_rs128_routes, aa_control,
                                  freeze_to_incumbent):
    """Require the planned A/A and incumbent controls for RS128 measurements."""
    if not require_rs128_routes:
        return
    missing = []
    if not aa_control:
        missing.append("--aa-control")
    if not freeze_to_incumbent:
        missing.append("--freeze-to-incumbent")
    if missing:
        raise ValueError(
            "--require-rs128-routes requires " + " and ".join(missing))


def validate_screening_runner_options(require_rs128_routes,
                                      require_cutlass_pooler256,
                                      aa_control, freeze_to_incumbent,
                                      diagnostic_mode=False,
                                      require_qkv256_gqx=False,
                                      require_pooler128_gq=False,
                                      require_qkv128_gqx=False,
                                      require_unpooler256_ans=False):
    """Validate opt-in route gates before the Daytona client can allocate."""
    if sum(bool(value) for value in (
            require_rs128_routes, require_cutlass_pooler256, require_qkv256_gqx,
            require_pooler128_gq, require_qkv128_gqx, require_unpooler256_ans)) > 1:
        raise ValueError("select only one specialized route screening gate")
    if diagnostic_mode and (require_rs128_routes or require_cutlass_pooler256
                            or require_qkv256_gqx or require_pooler128_gq
                            or require_qkv128_gqx or require_unpooler256_ans):
        raise ValueError("specialized route screening gates require the full benchmark mode")
    validate_rs128_runner_options(
        require_rs128_routes, aa_control, freeze_to_incumbent)
    if require_cutlass_pooler256:
        missing = []
        if not aa_control:
            missing.append("--aa-control")
        if not freeze_to_incumbent:
            missing.append("--freeze-to-incumbent")
        if missing:
            raise ValueError(
                "--require-cutlass-pooler256 requires " + " and ".join(missing))
    if require_qkv256_gqx:
        missing = []
        if not aa_control:
            missing.append("--aa-control")
        if not freeze_to_incumbent:
            missing.append("--freeze-to-incumbent")
        if missing:
            raise ValueError(
                "--require-qkv256-gqx requires " + " and ".join(missing))
    if require_pooler128_gq:
        missing = []
        if not aa_control:
            missing.append("--aa-control")
        if not freeze_to_incumbent:
            missing.append("--freeze-to-incumbent")
        if missing:
            raise ValueError(
                "--require-pooler128-gq requires " + " and ".join(missing))
    if require_qkv128_gqx:
        missing = []
        if not aa_control:
            missing.append("--aa-control")
        if not freeze_to_incumbent:
            missing.append("--freeze-to-incumbent")
        if missing:
            raise ValueError(
                "--require-qkv128-gqx requires " + " and ".join(missing))
    if require_unpooler256_ans:
        missing = []
        if not aa_control:
            missing.append("--aa-control")
        if not freeze_to_incumbent:
            missing.append("--freeze-to-incumbent")
        if missing:
            raise ValueError(
                "--require-unpooler256-ans requires " + " and ".join(missing))


RS128_REQUIRED_ROUTE_KEYS = ("qkv_gate:128", "pooler:128", "unpooler:128")


def rs128_activation_gate(manifest, required=True,
                          required_routes=RS128_REQUIRED_ROUTE_KEYS,
                          kernel_call="_rs128_run"):
    """Require declared RS128 routes and observed per-shape kernel call hits.

    The benchmark runner calls this only when its RS128-specific CLI gate is
    enabled. A route registration alone is insufficient: correctness tracing
    must show that the corresponding scored shape actually invoked the kernel.
    """
    if not required:
        return {
            "required": False,
            "passed": True,
            "routes": [],
            "failures": [],
            "reason": None,
        }
    effective = manifest.get("effective", {}) if isinstance(manifest, Mapping) else {}
    if not isinstance(effective, Mapping):
        effective = {}
    declared = effective.get("declared_treatments", {})
    routes = declared.get("rs128_dispatch", {}) if isinstance(declared, Mapping) else {}
    traces = effective.get("per_shape_dispatch", {})
    if not isinstance(routes, Mapping):
        routes = {}
    if not isinstance(traces, Mapping):
        traces = {}

    normalized_routes = {_manifest_key(key): value for key, value in routes.items()}
    expected_route_keys = set(required_routes)
    registered_route_keys = set(normalized_routes)
    missing_route_keys = sorted(expected_route_keys - registered_route_keys)
    unexpected_route_keys = sorted(registered_route_keys - expected_route_keys)

    results = []
    for route_key in required_routes:
        layer, m_text = route_key.rsplit(":", 1)
        m = int(m_text)
        trace_key = f"scored:{m}:{layer}:normal"
        registered = isinstance(normalized_routes.get(route_key), Mapping)
        calls = traces.get(trace_key, [])
        if not isinstance(calls, list):
            calls = []
        hit_count = sum(
            isinstance(call, Mapping) and call.get("function") == kernel_call
            for call in calls
        )
        reasons = []
        if not registered:
            reasons.append("route_not_registered")
        if hit_count == 0:
            reasons.append("kernel_call_not_observed")
        results.append({
            "route": route_key,
            "trace_key": trace_key,
            "registered": registered,
            "kernel_call": kernel_call,
            "kernel_call_hits": hit_count,
            "passed": not reasons,
            "reasons": reasons,
        })

    failures = [item["route"] for item in results if not item["passed"]]
    failures.extend(f"unexpected:{key}" for key in unexpected_route_keys)
    passed = not failures
    return {
        "required": bool(required),
        "passed": passed,
        "expected_route_keys": sorted(expected_route_keys),
        "registered_route_keys": sorted(registered_route_keys),
        "missing_route_keys": missing_route_keys,
        "unexpected_route_keys": unexpected_route_keys,
        "routes": results,
        "failures": failures,
        "reason": None if passed else (
            "required RS128 M=128 routes were not all registered and observed"
        ),
    }


def cutlass_pooler256_activation_gate(manifest, required=True,
                                      route_key="pooler:256",
                                      kernel_call="_run"):
    """Require the declared CUTLASS treatment and its scored per-shape call."""
    if not required:
        return {
            "required": False,
            "passed": True,
            "route": route_key,
            "registered": False,
            "kernel_call_hits": 0,
            "unexpected_route_keys": [],
            "failures": [],
            "reason": None,
        }
    effective = manifest.get("effective", {}) if isinstance(manifest, Mapping) else {}
    if not isinstance(effective, Mapping):
        effective = {}
    declared = effective.get("declared_treatments", {})
    treatments = (declared.get("dispatch_treatments", {})
                  if isinstance(declared, Mapping) else {})
    if not isinstance(treatments, Mapping):
        treatments = {}
    normalized = {_manifest_key(key): value for key, value in treatments.items()}
    treatment = normalized.get(route_key)
    registered = isinstance(treatment, Mapping) and treatment.get("backend") == "cutlass"
    unexpected = sorted(set(normalized) - {route_key})

    trace_key = "scored:256:pooler:normal"
    traces = effective.get("per_shape_dispatch", {})
    calls = traces.get(trace_key, []) if isinstance(traces, Mapping) else []
    if not isinstance(calls, list):
        calls = []
    hit_count = sum(
        isinstance(call, Mapping)
        and call.get("function") == kernel_call
        and isinstance(call.get("arguments"), Mapping)
        and call["arguments"].get("choice") == ["cutlass"]
        and call["arguments"].get("layer") == "pooler"
        and call["arguments"].get("m") == 256
        for call in calls
    )
    failures = []
    if not registered:
        failures.append("cutlass_treatment_not_registered")
    if unexpected:
        failures.extend(f"unexpected:{key}" for key in unexpected)
    if hit_count == 0:
        failures.append("cutlass_kernel_call_not_observed")
    passed = not failures
    return {
        "required": True,
        "passed": passed,
        "route": route_key,
        "registered": registered,
        "backend": treatment.get("backend") if isinstance(treatment, Mapping) else None,
        "trace_key": trace_key,
        "kernel_call": kernel_call,
        "kernel_call_hits": hit_count,
        "expected_route_keys": [route_key],
        "registered_route_keys": sorted(normalized),
        "unexpected_route_keys": unexpected,
        "failures": failures,
        "reason": None if passed else (
            "required CUTLASS pooler M=256 treatment was not registered and observed"
        ),
    }


def qkv256_gqx_activation_gate(manifest, required=True,
                               route_key="qkv_gate:256",
                               config=(2, 8, 2)):
    """Require the declared GQX config and Python route for scored QKV M=256."""
    if not required:
        return {
            "required": False,
            "passed": True,
            "route": route_key,
            "registered": False,
            "kernel_call_hits": 0,
            "unexpected_route_keys": [],
            "failures": [],
            "reason": None,
        }
    effective = manifest.get("effective", {}) if isinstance(manifest, Mapping) else {}
    if not isinstance(effective, Mapping):
        effective = {}
    declared = effective.get("declared_treatments", {})
    treatments = (declared.get("dispatch_treatments", {})
                  if isinstance(declared, Mapping) else {})
    if not isinstance(treatments, Mapping):
        treatments = {}
    normalized = {_manifest_key(key): value for key, value in treatments.items()}
    treatment = normalized.get(route_key)
    expected_config = {"nwg": config[0], "cl": config[1], "stages": config[2]}
    registered = (isinstance(treatment, Mapping)
                  and treatment.get("backend") == "gqx"
                  and treatment.get("config") == expected_config)
    unexpected = sorted(set(normalized) - {route_key})

    selectors = (effective.get("dispatch_state", {}) or {}).get(
        "__module_route_selectors__", {})
    gqx_configs = selectors.get("GQX_CONFIGS", {}) if isinstance(selectors, Mapping) else {}
    config_registered = (isinstance(gqx_configs, Mapping)
                         and gqx_configs.get(route_key) == list(config))
    trace_key = "scored:256:qkv_gate:normal"
    traces = effective.get("per_shape_dispatch", {})
    calls = traces.get(trace_key, []) if isinstance(traces, Mapping) else []
    if not isinstance(calls, list):
        calls = []
    gqx_hits = sum(
        isinstance(call, Mapping)
        and call.get("function") == "_run_gqx"
        and isinstance(call.get("arguments"), Mapping)
        and call["arguments"].get("layer") == "qkv_gate"
        and call["arguments"].get("m") == 256
        for call in calls
    )
    family_hits = sum(
        isinstance(call, Mapping)
        and call.get("function") == "_run_gq_family"
        and isinstance(call.get("arguments"), Mapping)
        and call["arguments"].get("layer") == "qkv_gate"
        and call["arguments"].get("m") == 256
        and call["arguments"].get("method") == "gqx"
        for call in calls
    )
    failures = []
    if not registered:
        failures.append("gqx_treatment_not_registered")
    if not config_registered:
        failures.append("gqx_config_mismatch")
    if unexpected:
        failures.extend(f"unexpected:{key}" for key in unexpected)
    if not gqx_hits or not family_hits:
        failures.append("gqx_qkv256_kernel_call_not_observed")
    passed = not failures
    return {
        "required": True,
        "passed": passed,
        "route": route_key,
        "registered": registered,
        "backend": treatment.get("backend") if isinstance(treatment, Mapping) else None,
        "config": treatment.get("config") if isinstance(treatment, Mapping) else None,
        "module_config_registered": config_registered,
        "trace_key": trace_key,
        "gqx_call_hits": gqx_hits,
        "gqx_family_call_hits": family_hits,
        "expected_route_keys": [route_key],
        "registered_route_keys": sorted(normalized),
        "unexpected_route_keys": unexpected,
        "failures": failures,
        "reason": None if passed else (
            "required GQX qkv_gate M=256 treatment was not registered and observed"
        ),
    }


def pooler128_gq_activation_gate(manifest, required=True,
                                 route_key="pooler:128",
                                 config=(1, 2, 3)):
    """Require the declared GQ config and Python route for scored pooler M=128."""
    if not required:
        return {
            "required": False,
            "passed": True,
            "route": route_key,
            "registered": False,
            "kernel_call_hits": 0,
            "failures": [],
            "reason": None,
        }
    effective = manifest.get("effective", {}) if isinstance(manifest, Mapping) else {}
    if not isinstance(effective, Mapping):
        effective = {}
    declared = effective.get("declared_treatments", {})
    treatments = (declared.get("dispatch_treatments", {})
                  if isinstance(declared, Mapping) else {})
    if not isinstance(treatments, Mapping):
        treatments = {}
    normalized = {_manifest_key(key): value for key, value in treatments.items()}
    treatment = normalized.get(route_key)
    expected_config = {"nwg": config[0], "cl": config[1], "stages": config[2]}
    registered = (isinstance(treatment, Mapping)
                  and treatment.get("backend") == "gq"
                  and treatment.get("config") == expected_config)
    unexpected = sorted(set(normalized) - {route_key})

    selectors = (effective.get("dispatch_state", {}) or {}).get(
        "__module_route_selectors__", {})
    gq_configs = selectors.get("GQ_CONFIGS", {}) if isinstance(selectors, Mapping) else {}
    config_registered = (isinstance(gq_configs, Mapping)
                         and gq_configs.get(route_key) == list(config))
    trace_key = "scored:128:pooler:normal"
    traces = effective.get("per_shape_dispatch", {})
    calls = traces.get(trace_key, []) if isinstance(traces, Mapping) else []
    if not isinstance(calls, list):
        calls = []
    gq_hits = sum(
        isinstance(call, Mapping)
        and call.get("function") == "_run_gq"
        and isinstance(call.get("arguments"), Mapping)
        and call["arguments"].get("layer") == "pooler"
        and call["arguments"].get("m") == 128
        for call in calls
    )
    family_hits = sum(
        isinstance(call, Mapping)
        and call.get("function") == "_run_gq_family"
        and isinstance(call.get("arguments"), Mapping)
        and call["arguments"].get("layer") == "pooler"
        and call["arguments"].get("m") == 128
        and call["arguments"].get("method") == "gq"
        for call in calls
    )
    failures = []
    if not registered:
        failures.append("gq_treatment_not_registered")
    if not config_registered:
        failures.append("gq_config_mismatch")
    if unexpected:
        failures.extend(f"unexpected:{key}" for key in unexpected)
    if not gq_hits or not family_hits:
        failures.append("gq_pooler128_kernel_call_not_observed")
    passed = not failures
    return {
        "required": True,
        "passed": passed,
        "route": route_key,
        "registered": registered,
        "backend": treatment.get("backend") if isinstance(treatment, Mapping) else None,
        "config": treatment.get("config") if isinstance(treatment, Mapping) else None,
        "module_config_registered": config_registered,
        "trace_key": trace_key,
        "gq_call_hits": gq_hits,
        "gq_family_call_hits": family_hits,
        "expected_route_keys": [route_key],
        "registered_route_keys": sorted(normalized),
        "unexpected_route_keys": unexpected,
        "failures": failures,
        "reason": None if passed else (
            "required GQ pooler M=128 treatment was not registered and observed"
        ),
    }


def qkv128_gqx_activation_gate(manifest, required=True,
                               route_key="qkv_gate:128",
                               config=(1, 4, 8)):
    """Require the declared GQX config and Python route for scored QKV M=128."""
    if not required:
        return {
            "required": False,
            "passed": True,
            "route": route_key,
            "registered": False,
            "kernel_call_hits": 0,
            "failures": [],
            "reason": None,
        }
    effective = manifest.get("effective", {}) if isinstance(manifest, Mapping) else {}
    if not isinstance(effective, Mapping):
        effective = {}
    declared = effective.get("declared_treatments", {})
    treatments = (declared.get("dispatch_treatments", {})
                  if isinstance(declared, Mapping) else {})
    if not isinstance(treatments, Mapping):
        treatments = {}
    normalized = {_manifest_key(key): value for key, value in treatments.items()}
    treatment = normalized.get(route_key)
    expected_config = {"nwg": config[0], "cl": config[1], "stages": config[2]}
    registered = (isinstance(treatment, Mapping)
                  and treatment.get("backend") == "gqx"
                  and treatment.get("config") == expected_config)
    unexpected = sorted(set(normalized) - {route_key})

    selectors = (effective.get("dispatch_state", {}) or {}).get(
        "__module_route_selectors__", {})
    gqx_configs = selectors.get("GQX_CONFIGS", {}) if isinstance(selectors, Mapping) else {}
    config_registered = (isinstance(gqx_configs, Mapping)
                         and gqx_configs.get(route_key) == list(config))
    trace_key = "scored:128:qkv_gate:normal"
    traces = effective.get("per_shape_dispatch", {})
    calls = traces.get(trace_key, []) if isinstance(traces, Mapping) else []
    if not isinstance(calls, list):
        calls = []
    gqx_hits = sum(
        isinstance(call, Mapping)
        and call.get("function") == "_run_gqx"
        and isinstance(call.get("arguments"), Mapping)
        and call["arguments"].get("layer") == "qkv_gate"
        and call["arguments"].get("m") == 128
        for call in calls
    )
    family_hits = sum(
        isinstance(call, Mapping)
        and call.get("function") == "_run_gq_family"
        and isinstance(call.get("arguments"), Mapping)
        and call["arguments"].get("layer") == "qkv_gate"
        and call["arguments"].get("m") == 128
        and call["arguments"].get("method") == "gqx"
        for call in calls
    )
    failures = []
    if not registered:
        failures.append("gqx_treatment_not_registered")
    if not config_registered:
        failures.append("gqx_config_mismatch")
    if unexpected:
        failures.extend(f"unexpected:{key}" for key in unexpected)
    if not gqx_hits or not family_hits:
        failures.append("gqx_qkv128_kernel_call_not_observed")
    passed = not failures
    return {
        "required": True,
        "passed": passed,
        "route": route_key,
        "registered": registered,
        "backend": treatment.get("backend") if isinstance(treatment, Mapping) else None,
        "config": treatment.get("config") if isinstance(treatment, Mapping) else None,
        "module_config_registered": config_registered,
        "trace_key": trace_key,
        "gqx_call_hits": gqx_hits,
        "gqx_family_call_hits": family_hits,
        "expected_route_keys": [route_key],
        "registered_route_keys": sorted(normalized),
        "unexpected_route_keys": unexpected,
        "failures": failures,
        "reason": None if passed else (
            "required GQX qkv_gate M=128 treatment was not registered and observed"
        ),
    }


def unpooler256_ans_activation_gate(manifest, required=True,
                                    route_key="unpooler:256",
                                    config=None,
                                    kernel_call="_ans_run_gqx"):
    """Require the declared fused ANS route and its scored per-shape call."""
    if config is None:
        config = {
            "tile_m": 64, "tile_k": 64, "ans_prob_bits": 10,
            "decoder_warps": 1, "pipeline_stages": 3, "cluster_k": 2,
        }
    if not required:
        return {
            "required": False, "passed": True, "route": route_key,
            "registered": False, "kernel_call_hits": 0, "failures": [],
            "reason": None,
        }
    effective = manifest.get("effective", {}) if isinstance(manifest, Mapping) else {}
    if not isinstance(effective, Mapping):
        effective = {}
    declared = effective.get("declared_treatments", {})
    treatments = declared.get("dispatch_treatments", {}) if isinstance(declared, Mapping) else {}
    if not isinstance(treatments, Mapping):
        treatments = {}
    normalized = {_manifest_key(key): value for key, value in treatments.items()}
    treatment = normalized.get(route_key)
    registered = (isinstance(treatment, Mapping)
                  and treatment.get("backend") == "fused_ans_gqx"
                  and treatment.get("config") == config)
    unexpected = sorted(set(normalized) - {route_key})
    trace_key = "scored:256:unpooler:normal"
    traces = effective.get("per_shape_dispatch", {})
    calls = traces.get(trace_key, []) if isinstance(traces, Mapping) else []
    if not isinstance(calls, list):
        calls = []
    hits = sum(
        isinstance(call, Mapping)
        and call.get("function") == kernel_call
        and isinstance(call.get("arguments"), Mapping)
        and call["arguments"].get("layer") == "unpooler"
        and call["arguments"].get("m") == 256
        for call in calls
    )
    failures = []
    if not registered:
        failures.append("ans_treatment_not_registered")
    if unexpected:
        failures.extend(f"unexpected:{key}" for key in unexpected)
    if not hits:
        failures.append("ans_unpooler256_kernel_call_not_observed")
    return {
        "required": True, "passed": not failures, "route": route_key,
        "registered": registered,
        "backend": treatment.get("backend") if isinstance(treatment, Mapping) else None,
        "config": treatment.get("config") if isinstance(treatment, Mapping) else None,
        "trace_key": trace_key, "kernel_call": kernel_call,
        "kernel_call_hits": hits, "unexpected_route_keys": unexpected,
        "failures": failures,
        "reason": None if not failures else
            "required fused ANS unpooler M=256 treatment was not registered and observed",
    }


def ensure_workspace_capacity(plan, allocate_workspace):
    """Replace an undersized plan workspace through a caller-provided allocator."""
    required = int(plan.required_workspace)
    if required < 0:
        raise ValueError("required workspace size must be nonnegative")
    workspace = getattr(plan, "workspace", None)
    current = int(workspace.numel()) if workspace is not None else 0
    if current >= required:
        return {
            "required_numel": required,
            "previous_numel": current,
            "allocated_numel": current,
            "replaced": False,
        }
    replacement = allocate_workspace(required, workspace)
    allocated = int(replacement.numel())
    if allocated < required:
        raise ValueError(
            f"allocated workspace has {allocated} elements; {required} required")
    plan.workspace = replacement
    return {
        "required_numel": required,
        "previous_numel": current,
        "allocated_numel": allocated,
        "replaced": True,
    }


def _safe_primitive(value, depth=0):
    """Return bounded JSON primitives, or None when a value is not safe to record."""
    if depth > 4:
        return None
    if value is None or type(value) in (str, bool, int):
        if isinstance(value, str) and len(value) > 128:
            return None
        return value
    if type(value) is float:
        return value if math.isfinite(value) else {"nonfinite_float": repr(value)}
    if isinstance(value, Mapping) and len(value) <= 16:
        if any(type(key) is not str for key in value):
            return None
        converted = {}
        for key in sorted(value):
            item = value[key]
            safe_item = _safe_primitive(item, depth + 1)
            if safe_item is None and item is not None:
                return None
            converted[key] = safe_item
        return converted
    if isinstance(value, (tuple, list)) and len(value) <= 16:
        converted = []
        for item in value:
            safe_item = _safe_primitive(item, depth + 1)
            if safe_item is None and item is not None:
                return None
            converted.append(safe_item)
        return converted
    return None


def primitive_call_arguments(local_values):
    """Keep only small primitive-only call arguments from a profiled frame."""
    result = {}
    for name, value in sorted(local_values.items()):
        if name in {"self", "cls", "state"}:
            continue
        safe = _safe_primitive(value)
        if safe is not None or value is None:
            result[name] = safe
    return result


def classify_raw_comparison(interval, aa_noise_gate_passed=True):
    """Classify a raw ratio interval; projection validity is intentionally separate."""
    low = interval.get("low_95") if isinstance(interval, Mapping) else None
    high = interval.get("high_95") if isinstance(interval, Mapping) else None
    if not all(isinstance(value, (int, float)) and math.isfinite(value)
               for value in (low, high)) or low > high:
        classification = "inconclusive_invalid_raw_interval"
    elif not aa_noise_gate_passed:
        classification = "inconclusive_a_a_noise_gate_failed"
    elif low > 1.0:
        classification = "candidate_gain"
    elif high < 1.0:
        classification = "candidate_regression"
    else:
        classification = "inconclusive_candidate_interval_overlaps_one"
    conclusive = classification in ("candidate_gain", "candidate_regression")
    gain = True if classification == "candidate_gain" else (
        False if classification == "candidate_regression" else None)
    reasons = {
        "inconclusive_invalid_raw_interval": "candidate/reference raw 95% interval is invalid",
        "inconclusive_a_a_noise_gate_failed": "A/A 95% confidence interval did not pass the noise gate",
        "inconclusive_candidate_interval_overlaps_one": "candidate/reference raw 95% interval overlaps 1.0",
    }
    return {
        "classification": classification,
        "conclusive": conclusive,
        "gain": gain,
        "conclusion_reason": reasons.get(classification),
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
        "configured replay-overhead subtraction produced nonpositive or nonfinite values "
        f"at sample indices {invalid_indices}"
    )
    return {
        "valid": valid,
        "reason": reason,
        "samples_us": projected,
        "invalid_sample_indices": invalid_indices,
    }


def ag_plan_activation_gate(state, manifest, requirement):
    """Require a prepared AG plan, selected AG route, and observed call."""
    if not requirement:
        return {"required": False, "passed": True, "reason": None}
    layer, m_text, mode = requirement.split(":")
    m = int(m_text)
    ag = state.get("ag", {}) if isinstance(state, dict) else {}
    plan = ag.get("plans", {}).get((layer, m))
    trace = (manifest or {}).get("effective", {}).get("per_shape_dispatch", {}).get(
        f"scored:{m}:{layer}:normal", [])
    observed = any(item.get("function") == "run" for item in trace)
    passed = bool(plan and plan[0] == mode and observed)
    return {"required": True, "passed": passed,
            "reason": None if passed else f"AG {requirement} plan absent, wrong mode, or not observed"}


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


def balanced_arm_orders(arms, repetitions, seed):
    """Return randomized arm orders with balanced position counts."""
    permutations = list(itertools.permutations(arms))
    rng = random.Random(seed)
    full_cycles, remainder = divmod(repetitions, len(permutations))
    orders = []
    counts = {arm: [0] * len(arms) for arm in arms}
    for _ in range(full_cycles):
        cycle = permutations[:]
        rng.shuffle(cycle)
        orders.extend(cycle)
        for order in cycle:
            for position, arm in enumerate(order):
                counts[arm][position] += 1
    if remainder:
        choices = list(itertools.combinations(permutations, remainder))

        def imbalance(choice):
            trial = {arm: row[:] for arm, row in counts.items()}
            for order in choice:
                for position, arm in enumerate(order):
                    trial[arm][position] += 1
            values = [value for row in trial.values() for value in row]
            mean = sum(values) / len(values)
            return sum((value - mean) ** 2 for value in values)

        best = min(imbalance(choice) for choice in choices)
        choices = [choice for choice in choices if imbalance(choice) == best]
        tail = list(rng.choice(choices))
        rng.shuffle(tail)
        orders.extend(tail)
    return orders[:repetitions]


def paired_ratio_summary(numerator_samples, denominator_samples, seed, resamples=4000):
    """Bootstrap the median of paired ratios; ratios above one favor numerator."""
    if len(numerator_samples) != len(denominator_samples) or not numerator_samples:
        raise ValueError("paired comparison requires equally sized, non-empty samples")
    ratios = [float(numerator) / float(denominator)
              for numerator, denominator in zip(numerator_samples, denominator_samples)]
    point = statistics.median(ratios)
    rng = random.Random(seed)
    estimates = []
    for _ in range(resamples):
        estimates.append(statistics.median(
            ratios[rng.randrange(len(ratios))] for _ in ratios))
    estimates.sort()
    return {
        "median_ratio": point,
        "bootstrap_95": {
            "low_95": estimates[int(0.025 * (resamples - 1))],
            "high_95": estimates[int(0.975 * (resamples - 1))],
            "resamples": resamples,
        },
        "paired_ratios": ratios,
    }


def classify_target_screen(speedup_interval, aa_interval, regression_limit=1.05):
    """Gate a target-cell screen on A/A noise and a reciprocal latency bound."""
    aa_passed = confidence_interval_within_bounds(aa_interval, 0.995, 1.005)
    low = speedup_interval.get("low_95") if isinstance(speedup_interval, Mapping) else None
    high = speedup_interval.get("high_95") if isinstance(speedup_interval, Mapping) else None
    valid = (isinstance(low, (int, float)) and isinstance(high, (int, float))
             and math.isfinite(low) and math.isfinite(high) and 0 < low <= high)
    if not valid:
        return {"passed": False, "decision": "inconclusive_invalid_speedup_interval",
                "a_a_passed": aa_passed, "candidate_latency_interval": None}
    latency = {"low_95": 1.0 / high, "high_95": 1.0 / low}
    if not aa_passed:
        decision = "inconclusive_a_a_noise_gate_failed"
    elif latency["low_95"] > regression_limit:
        decision = "reject_candidate_latency_over_1_05x"
    elif low > 1.0:
        decision = "advance_to_full_30_shape_gate"
    else:
        decision = "do_not_advance_candidate_gain_not_established"
    return {"passed": decision == "advance_to_full_30_shape_gate", "decision": decision,
            "a_a_passed": aa_passed, "candidate_latency_interval": latency}


def record_replay_correctness(gate, passed, arm, m, layer, repetition, detail):
    """Update the fail-closed captured-graph correctness record."""
    gate["checked"] = int(gate.get("checked", 0)) + 1
    if not passed:
        gate["passed"] = False
        gate.setdefault("failures", []).append({
            "arm": arm, "m": m, "layer": layer,
            "repetition": repetition, "detail": str(detail),
        })
    return gate


def rq_variant_names(module):
    """Resolve the ordered compiled RQ variants from the backend's closure."""
    try:
        prepare = module._K["chenwainuo"]["prepare"]
        prepare_vars = dict(zip(prepare.__code__.co_freevars, (c.cell_contents for c in prepare.__closure__)))
        bake = prepare_vars["_rqbake"]
        bake_vars = dict(zip(bake.__code__.co_freevars, (c.cell_contents for c in bake.__closure__)))
        return list(bake_vars["RQPROD"])
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def unchanged_rq128_gate(incumbent, candidate, required=False, manifest=None, incumbent_names=None, candidate_names=None):
    """Check stable RQ selections without copying device-owned plan state."""
    if not required:
        return {"required": False, "passed": True, "failures": []}
    failures = []
    keys = [(layer, 128) for layer in ("qkv_gate", "pooler", "unpooler")]
    def plans(state):
        return state.get("chenwainuo", {}).get("rq", {}) if isinstance(state, dict) else {}
    left, right = plans(incumbent), plans(candidate)
    for key in keys:
        a, b = left.get(key), right.get(key)
        if not isinstance(a, dict) or not isinstance(b, dict):
            failures.append(f"{key}: missing prepared route")
        else:
            try:
                ai, bi = a["i"], b["i"]
                if not isinstance(ai, int) or not isinstance(bi, int) or ai < 0 or bi < 0:
                    raise ValueError("invalid variant index")
                variants = (incumbent_names[ai], candidate_names[bi])
            except (TypeError, IndexError, KeyError, ValueError):
                failures.append(f"{key}: cannot resolve variant identity")
                continue
            if variants[0] != variants[1] or any(a.get(k) != b.get(k) for k in ("KS", "n")):
                failures.append(f"{key}: prepared route differs")
    traces = (manifest or {}).get("effective", {}).get("per_shape_dispatch", {})
    for layer, m in keys:
        calls = traces.get(f"scored:{m}:{layer}:normal", [])
        if isinstance(calls, dict):
            calls = calls.get("python_calls", [])
        if not any(c.get("function") == "_rqcall" for c in calls if isinstance(c, dict)):
            failures.append(f"{(layer, m)}: RQ call not observed")
    return {"required": True, "passed": not failures, "failures": failures}
