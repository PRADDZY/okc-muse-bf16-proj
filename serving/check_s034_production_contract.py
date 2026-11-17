"""CPU source-contract audit for S034; does not instantiate a model/GPU runner.

Configuration values come from pinned field declarations, the cached judge
argv and actual extracted resolution functions. Hardware and native callable
identity remain runtime conditions, never replaced by fake passing values.
"""
from __future__ import annotations

import argparse
import ast
import copy
from functools import lru_cache
import json
import logging
from pathlib import Path
from types import SimpleNamespace

from serving import build_s034 as build
from serving import compose_foundations as compose
from serving.common import ROOT, contract_identity, digest, write_json

PREFIX = "python/sglang/srt/"
FIELDS = ("enable_tf32_matmul", "mm_enable_dp_encoder", "kv_cache_dtype",
    "attention_backend", "prefill_attention_backend", "decode_attention_backend",
    "enable_two_batch_overlap", "enable_torch_compile", "enable_pdmux", "enable_prefill_cp",
    "attn_dp_size", "attn_cp_size", "ep_join_mode", "enable_kv_cache_sharding",
    "speculative_algorithm", "speculative_eagle_topk", "speculative_num_draft_tokens",
    "page_size", "tp_size", "ep_size", "speculative_draft_attention_backend")


def function(source, name, namespace):
    """Execute only an unchanged pure source function, without its decorators."""
    node = copy.deepcopy(next(n for n in ast.parse(source).body
                              if isinstance(n, ast.FunctionDef) and n.name == name))
    node.decorator_list = []
    tree = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                           node], type_ignores=[])
    exec(compile(ast.fix_missing_locations(tree), name, "exec"), namespace)
    return namespace[name]


def launch_values(argv, defaults):
    values = dict(defaults)
    index = 0
    while index < len(argv):
        flag = argv[index]
        if not flag.startswith("--"):
            raise ValueError("Unexpected launch token: " + flag)
        key = flag[2:].replace("-", "_")
        index += 1
        value = True
        if index < len(argv) and not argv[index].startswith("--"):
            value = argv[index]
            index += 1
            if key in ("attn_dp_size", "attn_cp_size", "tp_size", "ep_size", "page_size",
                       "speculative_eagle_topk", "speculative_num_draft_tokens"):
                value = int(value)
        if key in values:
            values[key] = value
    return values


def check(*, extra_launch_args=()):
    sources = {}
    @lru_cache(None)
    def source(path):
        text = compose.read_base_source(path)
        if text is not None:  # Artifact reconstruction also asks about new files.
            sources[path] = text
        return text

    snapshot_path = ROOT / "snapshots/contract.json"
    snapshot = json.loads(snapshot_path.read_bytes())
    contract = snapshot["contract"]
    if snapshot["critical_sha256"] != digest(contract_identity(contract)):
        raise ValueError("Cached contract identity changed")
    directory = ROOT / "candidates" / build.NAME
    artifact = compose.load_artifact(directory, source)
    if artifact.manifest["comparison_parent"] != {"candidate": build.PARENT, "patch_sha256": build.PARENT_SHA}:
        raise ValueError("S034 parent differs")
    if any(line.strip() and not line.lstrip().startswith("#") for line in artifact.flags.decode().splitlines()):
        raise ValueError("This audit requires the exact no-override S034 flags")
    config_bytes = (directory / build.CONFIG_NAME).read_bytes()
    if compose.sha256(config_bytes) != build.CONFIG_SHA:
        raise ValueError("Target config changed")
    model = json.loads(config_bytes)
    if model["architectures"] != ["MuseSparkForConditionalGeneration"]:
        raise ValueError("Wrong target architecture")
    defaults, declarations = {}, {}
    for path in sorted((ROOT / "sglang/python/sglang/srt/arg_groups/fields").glob("*.py")):
        relative = PREFIX + "arg_groups/fields/" + path.name
        for node in ast.walk(ast.parse(source(relative))):
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in FIELDS:
                name = node.target.id
                value = ast.literal_eval(node.value)
                if name in defaults:
                    raise ValueError("Ambiguous field declaration: " + name)
                defaults[name], declarations[name] = value, {"path": relative, "line": node.lineno}
    if set(defaults) != set(FIELDS):
        raise ValueError("Missing field defaults: " + repr(set(FIELDS) - set(defaults)))
    argv = contract["launch"]["args"] + list(extra_launch_args)
    cfg = SimpleNamespace(**launch_values(argv, defaults))
    raw = vars(cfg).copy()
    namespace = {"resolving_view": lambda value: value, "logger": logging.getLogger(__name__)}
    overrides = function(source(PREFIX + "arg_groups/overrides.py"), "_muse_spark_overrides", namespace)(cfg, model)
    vars(cfg).update(overrides)
    if cfg.speculative_algorithm == "DFLASH":
        tree = ast.parse(source(PREFIX + "arg_groups/speculative_hook.py"))
        handler = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_handle_dflash")
        topk = next(n for n in handler.body if isinstance(n, ast.If)
                    and ast.unparse(n.test) == "cfg.speculative_eagle_topk is None")
        block = ast.Module(body=[copy.deepcopy(topk)], type_ignores=[])
        def declare_resolution(server_args, reason, **changes):
            vars(server_args).update(changes)
        exec(compile(ast.fix_missing_locations(block), "_handle_dflash.topk", "exec"),
             {"cfg": cfg, "server_args": cfg, "declare_resolution": declare_resolution,
              "logger": logging.getLogger(__name__)})
    no_spec_or_topk_one = function(source(PREFIX + "utils/common.py"),
                                   "is_no_spec_infer_or_topk_one", {})(cfg)
    scale_joiner = function(source(PREFIX + "arg_groups/model_override_base.py"), "ep_scale_joiner_of", {})(cfg)
    # The exact derived expression is checked before evaluating its two inputs;
    # importing runtime_context would require unavailable CUDA/Triton packages.
    runtime = ast.parse(source(PREFIX + "runtime_context.py"))
    dp = next(n for n in runtime.body if isinstance(n, ast.FunctionDef) and n.name == "attn_dp_enabled_of")
    expression = next(n.value for n in dp.body if isinstance(n, ast.Return))
    cfg.attn_dp_enabled = eval(compile(ast.Expression(expression), "attn_dp_enabled_of", "eval"),
                              {"cfg": cfg, "ep_scale_joiner_of": lambda _: scale_joiner})
    backend_source = artifact.sources[build.BACKEND]
    disabled = function(backend_source, "_should_disable_scheduler_metadata_precompute",
                        {"get_parallel": lambda: cfg})()
    env_tree = ast.parse(source(PREFIX + "environ.py"))
    provider = next(n.value for n in ast.walk(env_tree) if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "SGLANG_USE_SGL_FA3_KERNEL" for t in n.targets))
    if not isinstance(provider, ast.Call) or ast.unparse(provider.func) != "EnvBool":
        raise ValueError("Native-provider environment declaration changed")
    provider_default = ast.literal_eval(provider.args[0])
    contract_env = contract["launch"].get("env", {})
    provider_declared = contract_env.get("SGLANG_USE_SGL_FA3_KERNEL")
    provider_choice = provider_default if provider_declared is None else provider_declared.lower() in ("1", "true", "yes")
    checks = {
        "target_backend_unset_or_fa3": all(getattr(cfg, key) in (None, "fa3") for key in
            ("attention_backend", "prefill_attention_backend", "decode_attention_backend")),
        "Hopper_default_backend_spec_predicate": bool(no_spec_or_topk_one),
        "target_kv_fp8_e4m3": cfg.kv_cache_dtype == "fp8_e4m3",
        "DFLASH_topk_one": cfg.speculative_algorithm == "DFLASH" and cfg.speculative_eagle_topk == 1,
        "scheduler_precompute_enabled_by_parallel_config": not disabled,
        "two_batch_overlap_disabled": not cfg.enable_two_batch_overlap,
        "torch_compile_disabled": not cfg.enable_torch_compile,
        "pdmux_disabled": not cfg.enable_pdmux,
        "kv_sharding_disabled": not cfg.enable_kv_cache_sharding,
        "native_provider_default_or_explicit_launch_choice": bool(provider_choice),
    }
    guard_tree = ast.parse(backend_source)
    guard = next(n.value for n in ast.walk(guard_tree) if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Attribute) and t.attr == "_fa3_verify_reuse_enabled" for t in n.targets))
    return {"status": "STATIC_CONFIG_ELIGIBLE_RUNTIME_UNVERIFIED" if all(checks.values()) else "STATIC_CONFIG_BLOCKED",
        "candidate": build.NAME, "patch_sha256": artifact.manifest["patch_sha256"],
        "contract_snapshot_sha256": compose.sha256(snapshot_path.read_bytes()),
        "contract_observed_at": snapshot["observed_at"], "critical_contract_sha256": snapshot["critical_sha256"],
        "target_config_sha256": build.CONFIG_SHA, "launch_argv": argv, "raw_fields": raw,
        "resolved_selected_fields": vars(cfg), "field_declarations": declarations,
        "muse_overrides": overrides, "constructor_guard_expression": ast.unparse(guard), "checks": checks,
        "source_sha256": {p: compose.sha256(s.encode()) for p, s in sorted(sources.items())},
        "provider_source_default": provider_default, "provider_contract_env_override": provider_declared,
        "actual_model_runner_instantiated": False, "actual_runtime_enabled": None,
        "limitations": ["Selected real source resolution blocks only; not the complete ServerArgs pipeline or model runner.",
            "Target auto-selection still requires SM90 with CUDA >=12.3 on the actual worker.",
            "Inherited container environment/provider identity and live tensor strides must be observed at runtime.",
            "Model-source audit establishes causal MHA, no local-attention builder, no cross attention, logit_cap 0, dense DFLASH verify; this CPU check does not execute attention.",
            "A separate diagnostic must inspect a normally initialized backend and verify schedules are supplied before treating enablement as observed."],
        "test_launch_override": bool(extra_launch_args), "gpu_allocated": False, "official_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = check()
    write_json(args.output, result)
    print(result["status"])


if __name__ == "__main__":
    main()
