"""Supplemental S029/S029b production loading, ownership and replay gates.

Run only after the frozen numerical screen passes. This is not a speed benchmark
or a full-model memory/correctness test. It instantiates the real Muse expert
module and invokes the real DefaultModelLoader postprocess/restore callbacks.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from unittest.mock import patch

import torch


CHECKPOINT = (
    "gate_up_proj", "gate_up_proj_weight_scale",
    "down_proj", "down_proj_weight_scale",
)
LIMIT = 2 * 1024**3


def new_layer(h=256, i=128, e=3, *, dtype=torch.bfloat16, group=16, capability=None):
    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as module
    from sglang.srt.layers.moe import MoeRunnerBackend
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
    config = ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True,
                              group_size=group, use_per_token_activation=False)
    # Keep the same Marlin launch choice used by the serving baseline. A mocked
    # capability is only used to test constructor dispatch before any packing.
    actual = torch.cuda.get_device_capability()
    with torch.device("cuda"), \
         patch.object(module, "_resolve_moe_runner_backend", return_value=MoeRunnerBackend.MARLIN), \
         patch.object(module, "get_device_capability", return_value=capability or actual):
        return module.MuseSpark1xFp4Experts(
            num_experts=256 if e == 32 else e, num_local_experts=e,
            local_expert_offset=64 if e == 32 else 0,
            hidden_size=h, intermediate_size=i, top_k=2,
            quant_config=config, params_dtype=dtype,
        )


def fill_checkpoint(layer, seed, *, zero_scales=False):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    for name in ("gate_up_proj", "down_proj"):
        getattr(layer, name).random_(0, 256, generator=generator)
    for name in ("gate_up_proj_weight_scale", "down_proj_weight_scale"):
        value = getattr(layer, name)
        for expert in range(value.shape[0]):
            value[expert].fill_(0 if zero_scales else (0.03125, 0.0625, 0.125)[expert % 3])
    for expert in range(layer.num_local_experts):
        gate = 0.75 + 0.125 * (expert % 5)
        layer.gate_up_proj_weight_scale_2[expert, 0] = gate
        layer.gate_up_proj_weight_scale_2[expert, 1] = gate * 1.25
        layer.down_proj_weight_scale_2[expert] = 0.875 + 0.125 * (expert % 3)
    layer.gate_up_proj_input_scale.fill_(1)
    layer.down_proj_input_scale.fill_(1)


def packed_tensors(layer):
    e = layer._s029_experts
    return (e.w13, e.w2, e.gs13, e.gs2)


def packed_pointers(layer):
    return [value.data_ptr() for value in packed_tensors(layer)]


def storage_bytes(values):
    storages = {value.untyped_storage().data_ptr(): value.untyped_storage().nbytes()
                for value in values if value.numel()}
    return sum(storages.values())


def postprocess_measure(layer):
    from sglang.srt.model_loader.loader import DefaultModelLoader
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    DefaultModelLoader.postprocess_weights(layer, torch.device("cuda"))
    torch.cuda.synchronize()
    result = {"before_bytes": before, "after_bytes": torch.cuda.memory_allocated(),
              "extra_peak_bytes": torch.cuda.max_memory_allocated() - before}
    assert result["extra_peak_bytes"] <= LIMIT, result
    return result


def assert_single_copy(layer, checkpoint_bytes):
    for name in CHECKPOINT:
        assert getattr(layer, name).numel() == 0, ("retained checkpoint", name)
    assert not any(hasattr(layer, name) for name in
                   ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"))
    packed_bytes = storage_bytes(packed_tensors(layer)[:2])
    assert packed_bytes == checkpoint_bytes, (packed_bytes, checkpoint_bytes)
    return {"packed_codes_scale_bytes": packed_bytes,
            "retained_checkpoint_bytes": 0,
            "global_scale_bytes": storage_bytes(packed_tensors(layer)[2:]),
            "unique_packed_allocations": len(set(packed_pointers(layer)))}


def output(layer, x, scores, ids):
    return layer._marlin_expert_outputs(x, scores, ids)[0]


def loading_cycle(h, i, e, report, save):
    from sglang.srt.model_loader.loader import DefaultModelLoader
    layer = new_layer(h, i, e)
    assert layer._s029_use_grouped
    fill_checkpoint(layer, 29001)
    checkpoint_bytes = storage_bytes([getattr(layer, name) for name in CHECKPOINT])
    detail = {"shape": {"H": h, "I": i, "E": e}, "checkpoint_bytes": checkpoint_bytes}
    report["loading"].append(detail)
    detail["initial_conversion"] = postprocess_measure(layer)
    detail["ownership"] = assert_single_copy(layer, checkpoint_bytes)
    save()

    x = torch.randn((17, h), dtype=torch.bfloat16, device="cuda")
    ids = (torch.arange(34, device="cuda").reshape(17, 2) % e + layer.local_expert_offset).int()
    scores = torch.full((17, 2), 0.5, device="cuda")
    old = output(layer, x, scores, ids).clone()
    assert torch.isfinite(old).all()
    pointers = packed_pointers(layer)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            output(layer, x, scores, ids)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = output(layer, x, scores, ids)
    torch.cuda.current_stream().wait_stream(stream)

    DefaultModelLoader.restore_weights_before_loading(layer, torch.device("cuda"))
    for name in CHECKPOINT:
        value = getattr(layer, name)
        expected = layer._s029_experts.w13 if name.startswith("gate") else layer._s029_experts.w2
        assert value.untyped_storage().data_ptr() == expected.untyped_storage().data_ptr()
        assert tuple(value.shape) == tuple(layer._s029_checkpoint_layout[name][0])
    fill_checkpoint(layer, 29002)
    detail["reload_conversion"] = postprocess_measure(layer)
    assert packed_pointers(layer) == pointers, "reload changed graph-owned weight pointers"
    assert_single_copy(layer, checkpoint_bytes)
    graph.replay()
    torch.cuda.synchronize()
    reloaded = captured.clone()
    assert torch.isfinite(reloaded).all()
    assert not torch.equal(old, reloaded), "changed weights had no effect"

    reference = new_layer(h, i, e)
    fill_checkpoint(reference, 29002)
    DefaultModelLoader.postprocess_weights(reference, torch.device("cuda"))
    for left, right in zip(packed_tensors(layer), packed_tensors(reference)):
        assert torch.equal(left, right), "reload representation differs from a fresh load"
    expected = output(reference, x, scores, ids)
    assert torch.equal(expected, reloaded), "captured reload differs from fresh production load"
    assert torch.equal(output(layer, x, scores, ids), reloaded), "eager/replay mismatch after reload"

    ids.fill_(layer.local_expert_offset + e + 1)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.count_nonzero(captured) == 0, "all-remote graph replay did not zero output"
    detail.update(reload_same_pointers=True, reload_matches_fresh_pack=True,
                  reload_matches_fresh_output_exact=True, changed_weights_change_output=True,
                  eager_matches_replay=True, all_remote_replay_zero=True)
    save()
    del graph, captured, reference, layer, expected, reloaded, old
    gc.collect()
    torch.cuda.empty_cache()


def fallback_checks(report, save):
    from sglang.srt.model_loader.loader import DefaultModelLoader
    cases = [
        ({}, True), ({"capability": (8, 0)}, False), ({"capability": (10, 0)}, False),
        ({"dtype": torch.float16}, False), ({"h": 320}, False), ({"i": 192}, False),
        ({"group": 32}, False), ({"e": 1025}, False),
    ]
    for options, expected in cases:
        layer = new_layer(**options)
        assert bool(layer._s029_use_grouped) == expected, options
        record = {"arguments": {key: str(value) for key, value in options.items()},
                  "grouped": expected}
        if options == {"capability": (8, 0)}:
            fill_checkpoint(layer, 29003)
            DefaultModelLoader.postprocess_weights(layer, torch.device("cuda"))
            assert not hasattr(layer, "_s029_experts") and hasattr(layer, "w13_weight")
            x = torch.randn((3, 256), device="cuda", dtype=torch.bfloat16)
            ids = torch.tensor([[0, 1], [1, 2], [0, 2]], device="cuda", dtype=torch.int32)
            y = output(layer, x, torch.ones((3, 2), device="cuda"), ids)
            assert torch.isfinite(y).all()
            record["original_marlin_loading_and_execution"] = True
        report["fallbacks"].append(record)
        save()
        del layer
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-full-layer", action="store_true")
    args = parser.parse_args()
    report = {"status": "RUNNING", "loading": [], "fallbacks": [],
              "device": torch.cuda.get_device_name(), "full_model_validated": False,
              "scope": "production expert-module loading/reload and one-layer allocation peaks"}
    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    from sglang.srt.runtime_context import get_context
    context = get_context().override_server_args()
    context.install()
    save()
    try:
        assert "H200" in report["device"]
        fallback_checks(report, save)
        loading_cycle(256, 128, 3, report, save)
        if not args.skip_full_layer:
            loading_cycle(4096, 4096, 32, report, save)
        from sglang.srt.model_loader.loader import DefaultModelLoader
        layer = new_layer()
        fill_checkpoint(layer, 29004, zero_scales=True)
        DefaultModelLoader.postprocess_weights(layer, torch.device("cuda"))
        x = torch.randn((17, 256), device="cuda", dtype=torch.bfloat16)
        ids = (torch.arange(34, device="cuda").reshape(17, 2) % 3).int()
        y = output(layer, x, torch.ones((17, 2), device="cuda"), ids)
        assert torch.isfinite(y).all() and torch.count_nonzero(y) == 0
        report.update(status="PASS", zero_scales_zero_output=True,
                      full_layer_tested=not args.skip_full_layer)
    except Exception as error:
        report.update(status="FAIL", error=type(error).__name__ + ": " + str(error)[-5000:])
        raise
    finally:
        context.restore()
        save()


if __name__ == "__main__":
    main()
