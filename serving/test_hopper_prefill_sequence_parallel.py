"""CPU contracts for the actual S045 transformed prefill source."""

import ast
from bisect import bisect_left
from contextlib import nullcontext
from enum import Enum, auto
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from serving import build_candidates
from serving.build_s045 import plan
from serving.common import ROOT
from serving.compose_foundations import load_artifact, read_base_source
from serving.hopper_prefill_sequence_parallel import PREFILL_GRAPH_PATH
from serving.validate import parse_flags, validate_flags


MODEL = "python/sglang/srt/models/muse_spark.py"
SP = "python/sglang/srt/layers/layernorm_sp.py"
ROUTING = "python/sglang/kernels/ops/moe/muse_spark_routing.py"
MODE_MODULE = "sglang.srt.model_executor.forward_batch_info"
LAYERS_MODULE = "sglang.srt.layers"
WORLD = 8
TOKENS = 4096


class Mode(Enum):
    EXTEND = auto()
    MIXED = auto()
    DECODE = auto()
    TARGET_VERIFY = auto()

    def is_target_verify(self):
        return self == Mode.TARGET_VERIFY


class Rows:
    """Row sentinels for verifying ownership, shape, and dtype through collectives."""

    def __init__(self, values, dtype="bf16", width=4):
        self.values = tuple(values)
        self.dtype = dtype
        self.shape = (len(self.values), width)
        self.ndim = 2
        self.device = "cuda"
        self.is_cuda = True

    def tensor_split(self, count, dim=0):
        assert dim == 0 and len(self.values) % count == 0
        width = len(self.values) // count
        return [self[start:start + width] for start in range(0, len(self.values), width)]

    def narrow(self, dim, start, length):
        assert dim == 0
        return self[start:start + length]

    def __getitem__(self, key):
        return Rows(self.values[key], self.dtype, self.shape[1])

    def to(self, dtype):
        return Rows(self.values, dtype, self.shape[1])

    def float(self):
        return self.to("fp32")

    def contiguous(self):
        return self

    def is_contiguous(self):
        return True

    def record_stream(self, stream):
        stream.recorded.append(self.dtype)

    def new_empty(self, shape):
        return Rows([None] * shape[0], self.dtype, shape[1])


def compile_functions(source, names, namespace, *, class_name=None):
    tree = ast.parse(source)
    body = tree.body
    if class_name is not None:
        body = next(node.body for node in body if isinstance(node, ast.ClassDef) and node.name == class_name)
    functions = [node for node in body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in functions} != set(names):
        raise AssertionError(f"Missing transformed functions in {class_name}: {names}")
    imports = ast.parse("from __future__ import annotations").body
    exec(compile(ast.Module(body=imports + functions, type_ignores=[]), "<S045>", "exec"), namespace)


class HopperPrefillSequenceParallelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fallback = ROOT.parent.parent / "okc-serving-prefill-src"
        default = build_candidates.SOURCE if build_candidates.SOURCE.is_dir() else fallback
        source = Path(os.environ.get("OKC_SGLANG_SOURCE", default))
        with patch.object(build_candidates, "SOURCE", source):
            cls.sources, cls.candidate_flags, cls.changed = plan()
            cls.frozen_s045b = load_artifact(ROOT / "candidates" / "S045b-hopper-sequence-prefill").sources
            cls.routing_source = read_base_source(ROUTING)

    def setUp(self):
        self.calls = []
        self.flags = SimpleNamespace(sp=SimpleNamespace(enabled=True))
        self.group = SimpleNamespace(world_size=WORLD, rank_in_group=0)
        self.group.all_gather_into_tensor = self.all_gather
        self.group.reduce_scatter_tensor = self.reduce_scatter
        self.parallel = SimpleNamespace(tp_group=self.group, tp_size=WORLD, moe_ep_size=WORLD, moe_tp_size=1)
        self.active = []
        self.forward = SimpleNamespace(set=lambda name, enabled: self.active.append((name, enabled)))
        self.total_tokens = 0
        self.hopper = True
        self.torch = SimpleNamespace(bfloat16="bf16", float32="fp32", int32="int32")
        ns = {
            "torch": self.torch,
            "get_flags": lambda: self.flags,
            "get_forward": lambda: self.forward,
            "get_parallel": lambda: self.parallel,
            "hopper_marlin_sp_enabled": lambda: self.hopper,
            "set_sp_num_tokens": self.set_sp_num_tokens,
            "sp_num_tokens": lambda: self.total_tokens,
            "ceil_align": lambda size, divisor: (size + divisor - 1) // divisor * divisor,
        }
        compile_functions(self.sources[SP], {
            "runs_sp", "outputs_run_sp", "layernorm_sp_enabled", "sp_entry_scatter", "sp_exit_gather", "maybe_exit_gather",
        }, ns)
        self.sp = SimpleNamespace(**ns)
        modules = patch.dict(sys.modules, {MODE_MODULE: SimpleNamespace(ForwardMode=Mode)})
        modules.start()
        self.addCleanup(modules.stop)

    def set_sp_num_tokens(self, count):
        self.total_tokens = count

    def all_gather(self, output, local):
        full = self.gather_inputs[(local.dtype, local.shape[1])]
        self.assertEqual(local.values, full.tensor_split(WORLD)[self.group.rank_in_group].values)
        self.assertEqual((output.shape, output.dtype), (full.shape, full.dtype))
        self.calls.append(("all_gather", local.dtype, local.shape[0]))
        output.values = full.values

    def reduce_scatter(self, output, local_experts):
        rank = self.group.rank_in_group
        expected = self.expert_outputs[rank]
        self.assertEqual((local_experts.values, local_experts.dtype), (expected.values, expected.dtype))
        shards = [result.tensor_split(WORLD)[rank] for result in self.expert_outputs]
        self.assertEqual((output.shape, output.dtype), (shards[0].shape, "bf16"))
        self.calls.append(("reduce_scatter", output.dtype, output.shape[0]))
        output.values = tuple(map(sum, zip(*(shard.values for shard in shards))))

    def test_frozen_source_and_flag_contract(self):
        self.assertIn(MODEL, self.changed)
        self.assertIn(SP, self.changed)
        self.assertIn(PREFILL_GRAPH_PATH, self.changed)
        self.assertTrue(all(path.startswith("python/sglang/") and path.endswith(".py") for path in self.changed))
        parent = ROOT / "candidates" / "S041-skip-masked-remote-stores" / "flags"
        self.assertEqual(self.candidate_flags, parent.read_bytes() + b"--enable-layernorm-sp\n")
        contract = json.loads((ROOT / "snapshots" / "contract.json").read_bytes())["contract"]
        self.assertFalse(validate_flags(parse_flags(self.candidate_flags.decode()), contract))

    def test_all_eight_ranks_split_and_restore_in_token_order(self):
        full = Rows(range(TOKENS), "fp32")
        self.gather_inputs = {(full.dtype, full.shape[1]): full}
        shards = []
        for rank in range(WORLD):
            self.group.rank_in_group = rank
            local = self.sp.sp_entry_scatter(full)
            start = rank * (TOKENS // WORLD)
            self.assertEqual(local.values, tuple(range(start, start + TOKENS // WORLD)))
            self.assertEqual(local.dtype, "fp32")
            self.assertEqual(self.total_tokens, TOKENS)
            shards.extend(local.values)
            restored = self.sp.sp_exit_gather(local, TOKENS)
            self.assertEqual((restored.values, restored.dtype), (full.values, "fp32"))
        self.assertEqual(tuple(shards), full.values)

    def test_hopper_gate_only_accepts_large_aligned_bf16_extend(self):
        self.assertTrue(self.sp.runs_sp(Mode.EXTEND, num_tokens=TOKENS, dtype="bf16"))
        for mode, tokens, dtype in (
            (Mode.EXTEND, 256, "bf16"), (Mode.EXTEND, 4095, "bf16"),
            (Mode.EXTEND, 4097, "bf16"), (Mode.EXTEND, TOKENS, "fp32"),
            (Mode.MIXED, TOKENS, "bf16"), (Mode.DECODE, TOKENS, "bf16"),
            (Mode.TARGET_VERIFY, TOKENS, "bf16"),
        ):
            with self.subTest(mode=mode, tokens=tokens, dtype=dtype):
                self.assertFalse(self.sp.runs_sp(mode, num_tokens=tokens, dtype=dtype))
        self.flags.sp.enabled = False
        self.assertFalse(self.sp.runs_sp(Mode.EXTEND, num_tokens=TOKENS, dtype="bf16"))
        self.flags.sp.enabled = True
        self.hopper = False
        self.assertTrue(self.sp.runs_sp(Mode.EXTEND))

    def can_run_graph(self, sources):
        ns = {"torch": self.torch, "ForwardMode": Mode}
        compile_functions(sources[PREFILL_GRAPH_PATH], {"can_run_graph"}, ns, class_name="PrefillCudaGraphRunner")
        return ns["can_run_graph"]

    def replay_request(self, guard, tokens, *, full=False, mode=Mode.EXTEND, locally=True, **mode_fields):
        def pad(raw, buckets):
            self.calls.append(("bucket", raw))
            return buckets[bisect_left(buckets, raw)]

        runner = SimpleNamespace(_has_inactive_dp_rank=lambda batch: False, max_context_size=None,
                                 max_seq_len=None, can_replay_locally=lambda **kwargs: locally, enable_lora=False,
                                 _backend_can_run_prefill_cuda_graph=None, _is_full_backend=full,
                                 _pad_to_bucket=pad, capture_num_tokens=[1024, 4096, 8192])
        batch = SimpleNamespace(global_num_tokens_cpu=None, batch_size=1, input_ids=range(tokens),
                                input_embeds=None, replace_embeds=None, extend_prefix_lens_cpu=[0],
                                forward_mode=mode, capture_hidden_mode=None, return_logprob=False,
                                contains_mm_inputs=lambda: False, **mode_fields)
        with patch.dict(sys.modules, {LAYERS_MODULE: SimpleNamespace(layernorm_sp=self.sp)}):
            return guard(runner, batch)

    def test_prefill_graph_requires_same_live_and_captured_eligibility(self):
        for label, sources in (("frozen S045b", self.frozen_s045b), ("current", self.sources)):
            with self.subTest(source=label):
                guard = self.can_run_graph(sources)
                self.assertTrue(self.replay_request(guard, 512))
                self.assertTrue(self.replay_request(guard, 4096))
                self.assertFalse(self.replay_request(guard, 4095))
                self.assertFalse(self.replay_request(guard, 4096, mode=Mode.MIXED))
                self.assertFalse(self.replay_request(guard, 4096, global_forward_mode=Mode.MIXED))
                self.assertFalse(self.replay_request(guard, 4096, _original_forward_mode=Mode.MIXED))
                self.calls.clear()
                self.assertFalse(self.replay_request(guard, 16384, locally=False))
                self.assertEqual(self.calls, [])
                self.hopper = False
                self.assertTrue(self.replay_request(guard, 4095))
                self.assertEqual(self.calls, [])
                self.hopper = True

    def test_current_full_graph_requires_exact_shard_boundary(self):
        current = self.can_run_graph(self.sources)
        frozen = self.can_run_graph(self.frozen_s045b)
        self.assertTrue(self.replay_request(current, 4096, full=True))
        self.assertTrue(self.replay_request(current, 4104))
        self.assertTrue(self.replay_request(frozen, 4104, full=True))
        self.assertFalse(self.replay_request(current, 4104, full=True))

    def check_prepare_routes(self, sources, *, packed, supply_router_rows=False):
        self.group.rank_in_group = 3
        full = Rows(range(TOKENS), width=8)
        local = self.sp.sp_entry_scatter(full)
        expected_router_rows = full if packed else local
        self.gather_inputs = {(full.dtype, full.shape[1]): full}
        weight = object()
        calls = self.calls
        main = SimpleNamespace(wait_stream=lambda stream: calls.append("main joins route"), recorded=[])
        side = SimpleNamespace(wait_stream=lambda stream: calls.append("route waits for input"))

        def route(clean_input):
            self.assertEqual((clean_input.values, clean_input.dtype), (expected_router_rows.values, "bf16"))
            calls.append("router")
            return Rows(clean_input.values, "fp32", 8)

        def topk(logits, expert_bias, k, scale, *, want_packed, **kwargs):
            self.assertEqual((logits.dtype, k, want_packed), ("fp32", 8, packed))
            calls.append("topk")
            return Rows([0.125] * len(logits.values), "fp32", 8), Rows(logits.values, "int32", 8), None

        op = SimpleNamespace(sol_topk_out=None, expert_bias=None, route_scale=1.0,
                             router_output_multiplier=None, router_score_normalization=True,
                             router_score_division_eps=None, local_expert_mapping=None, num_valid_tokens=None)
        routing_ns = {"fused_muse_spark_routing": topk}
        compile_functions(self.routing_source, {"forward_triton"}, routing_ns, class_name="FusedMuseSparkRouting")

        def routing(*args, **kwargs):
            return routing_ns["forward_triton"](op, *args, **kwargs)

        def pool(x, supplied_weight, bias):
            self.assertIs(x, local)
            self.assertIs(supplied_weight, weight)
            self.assertIsNone(bias)
            calls.append("pool")
            return Rows([value + 1 for value in x.values])

        def norm(x):
            self.assertEqual(x.shape, (TOKENS // WORLD, 4))
            calls.append("expert norm")
            return Rows([2 * value for value in x.values])

        self.torch.cuda = SimpleNamespace(current_stream=lambda device: main, stream=lambda stream: nullcontext(),
                                          is_current_stream_capturing=lambda: False)
        moe = SimpleNamespace(_side_stream=lambda: side, gate=SimpleNamespace(forward_split2=route),
                              _routing_op=lambda: routing, top_k=8, pre_expert_norm=norm,
                              pre_expert_proj=SimpleNamespace(weight=weight))
        ns = {"torch": self.torch, "bf16_gemm_dispatch": pool, "layernorm_sp": self.sp}
        compile_functions(sources[MODEL], {"_prepare_prefill_sp_routes"}, ns, class_name="MuseSpark1xMoE")
        kwargs = {"router_input": full} if supply_router_rows else {}
        activations, scores, ids = ns["_prepare_prefill_sp_routes"](moe, local, **kwargs)
        self.assertEqual(activations.values, tuple(2 * (row + 1) for row in local.values))
        self.assertEqual((activations.dtype, scores.dtype, ids.dtype), ("bf16", "fp32", "int32"))
        self.assertEqual(ids.values, expected_router_rows.values)
        expected = [("all_gather", "bf16", TOKENS // WORLD)] if packed and not supply_router_rows else []
        expected += ["route waits for input", "router", "topk", "pool", "expert norm", "main joins route"]
        self.assertEqual(calls, expected)
        self.assertEqual(main.recorded, ["fp32", "int32"])

    def test_frozen_s045b_uses_the_two_result_unpacked_router_abi(self):
        self.check_prepare_routes(self.frozen_s045b, packed=False)

    def test_current_router_preserves_full_batch_shape_and_supports_input_override(self):
        for supplied in (False, True):
            with self.subTest(supplied=supplied):
                self.calls.clear()
                self.check_prepare_routes(self.sources, packed=True, supply_router_rows=supplied)

    def test_route_gathers_rank_order_and_reduces_experts_before_local_unpool(self):
        full_input = Rows(range(TOKENS))
        pooled = Rows([value + 100 for value in full_input.values])
        weights = Rows([value + 0.25 for value in full_input.values], "fp32", 8)
        ids = Rows([value % 256 for value in full_input.values], "int32", 8)
        self.gather_inputs = {(rows.dtype, rows.shape[1]): rows for rows in (pooled, weights, ids)}
        self.expert_outputs = [Rows(2 * value + rank for value in range(TOKENS)) for rank in range(WORLD)]
        self.forward.sp_active = True
        self.group.ca_comm = None

        def prepare(local):
            rank = self.group.rank_in_group
            self.assertEqual(local.values, full_input.tensor_split(WORLD)[rank].values)
            self.calls.append(("prepare", rank))
            return pooled.tensor_split(WORLD)[rank], weights, ids

        def expert_forward(x, scores, selected, *args, **kwargs):
            self.assertEqual([(row.dtype, row.values) for row in (x, scores, selected)],
                             [(row.dtype, row.values) for row in (pooled, weights, ids)])
            self.assertIsNone(kwargs.get("pre_expert_norm"))
            self.calls.append(("experts", x.shape[0]))
            return self.expert_outputs[self.group.rank_in_group]

        weight = object()

        def unpool(local, actual_weight, bias):
            self.assertIs(actual_weight, weight)
            self.assertIsNone(bias)
            self.assertEqual(local.shape[0], TOKENS // WORLD)
            self.calls.append(("unpool", local.dtype, local.shape[0]))
            return Rows([value + 11 for value in local.values], local.dtype, 8)

        expert_forward.post_expert_norm = object()
        moe = SimpleNamespace(_prepare_prefill_sp_routes=prepare, experts=expert_forward,
                              tp_size=WORLD, moe_tp_size=1,
                              post_expert_proj=SimpleNamespace(weight=weight))
        ns = {
            "torch": self.torch, "layernorm_sp": self.sp,
            "get_parallel": lambda: self.parallel, "get_forward": lambda: self.forward,
            "_is_cpu": False, "bf16_gemm_dispatch": unpool,
            "get_global_experts_capturer": lambda: None,
            "tensor_model_parallel_all_reduce": lambda *_: self.fail("Expert shards were reduced twice"),
        }
        compile_functions(self.sources[MODEL], {"_forward_tp", "_forward_hopper_sp_experts", "_reduce_and_unpool"},
                          ns, class_name="MuseSpark1xMoE")
        moe._forward_hopper_sp_experts = lambda local: ns["_forward_hopper_sp_experts"](moe, local)
        moe._reduce_and_unpool = lambda reduced: ns["_reduce_and_unpool"](moe, reduced)
        actual = []
        for rank in range(WORLD):
            self.group.rank_in_group = rank
            self.calls.clear()
            local = self.sp.sp_entry_scatter(full_input)
            result = ns["_forward_tp"](moe, local)
            self.assertEqual(self.calls, [
                ("prepare", rank),
                ("all_gather", "bf16", TOKENS // WORLD),
                ("experts", TOKENS),
                ("reduce_scatter", "bf16", TOKENS // WORLD),
                ("unpool", "bf16", TOKENS // WORLD),
            ])
            self.assertEqual((result.shape, result.dtype), ((TOKENS // WORLD, 8), "bf16"))
            actual.extend(result.values)
        self.assertEqual(actual, [2 * WORLD * value + sum(range(WORLD)) + 11 for value in range(TOKENS)])

    def model_forward(self, x, mode, expected_local_rows):
        delta = 2**-16

        def layer(positions, stream, attn, batch):
            self.assertEqual((stream.dtype, attn.dtype), ("fp32", "bf16"))
            self.assertEqual(stream.shape[0], expected_local_rows)
            self.assertEqual(attn.shape, stream.shape)
            self.calls.append(("layer", stream.dtype, stream.shape[0]))
            updated = Rows([value + delta for value in stream.values], "fp32", stream.shape[1])
            return updated, updated.to("bf16")

        layer.self_attn_input_norm = lambda stream: stream.to("bf16")
        model = SimpleNamespace(layers=[layer, layer], layers_to_capture=[0, 1],
                                residual_dtype="fp32", operator_dtype="bf16", norm=lambda rows: rows)
        ns = {"torch": self.torch, "layernorm_sp": self.sp, "get_forward": lambda: self.forward}
        compile_functions(self.sources[MODEL], {"forward"}, ns, class_name="MuseSpark1xModel")
        return ns["forward"](model, None, range(x.shape[0]), SimpleNamespace(forward_mode=mode), input_embeds=x)

    def test_fp32_local_residual_produces_full_order_bf16_logits_and_aux_features(self):
        full = Rows(range(TOKENS))
        delta = 2**-16
        expected_hidden = Rows([value + 2 * delta for value in full.values])
        expected_aux = Rows([(value + delta, value + 2 * delta) for value in full.values], width=8)
        self.gather_inputs = {(row.dtype, row.shape[1]): row for row in (expected_hidden, expected_aux)}

        def pack_aux(layers):
            self.assertTrue(all(layer.dtype == "bf16" and layer.shape[0] == TOKENS // WORLD for layer in layers))
            return Rows(zip(*(layer.values for layer in layers)), width=8)

        def logits(ids, features, head, batch, aux):
            features, _ = self.sp.maybe_exit_gather(hidden_states=features,
                                                    hidden_states_before_norm=None,
                                                    input_ids=ids, forward_mode=batch.forward_mode)
            return features, aux

        ns = {"torch": self.torch, "layernorm_sp": self.sp, "get_forward": lambda: self.forward,
              "pack_aux_hidden_states": pack_aux}
        compile_functions(self.sources[MODEL], {"forward"}, ns, class_name="MuseSparkTextForCausalLM")
        reconstructed = []
        for rank in range(WORLD):
            self.group.rank_in_group = rank
            self.calls.clear()
            local = self.model_forward(full, Mode.EXTEND, TOKENS // WORLD)
            reconstructed.extend(local[0].values)
            model = SimpleNamespace(capture_aux_hidden_states=True, model=lambda *a, **k: local,
                                    lm_head=object(), logits_processor=logits)
            batch = SimpleNamespace(forward_mode=Mode.EXTEND)
            input_ids = Rows(range(TOKENS), "int32", 1)
            for ids, embeds in ((input_ids, None), (None, full)):
                hidden, aux = ns["forward"](model, ids, range(TOKENS), batch, input_embeds=embeds)
                self.assertEqual((hidden.values, hidden.dtype), (expected_hidden.values, "bf16"))
                self.assertEqual((aux.values, aux.dtype), (expected_aux.values, "bf16"))
            self.assertEqual(self.calls[:2], [("layer", "fp32", TOKENS // WORLD)] * 2)
            self.assertEqual(self.calls[2:], [("all_gather", "bf16", TOKENS // WORLD)] * 4)
        self.assertEqual(tuple(reconstructed), expected_hidden.values)

    def test_short_and_verify_forward_keep_full_token_rows(self):
        for tokens, mode, dtype in (
            (256, Mode.EXTEND, "bf16"), (TOKENS, Mode.TARGET_VERIFY, "bf16"),
            (TOKENS, Mode.EXTEND, "fp32"), (TOKENS, Mode.MIXED, "bf16"),
        ):
            with self.subTest(tokens=tokens, mode=mode, dtype=dtype):
                self.calls.clear()
                self.active.clear()
                hidden, aux = self.model_forward(Rows(range(tokens), dtype), mode, tokens)
                self.assertEqual(hidden.shape[0], tokens)
                self.assertTrue(all(tensor.shape[0] == tokens for tensor in aux))
                self.assertEqual(self.active, [("sp_active", False)])
                self.assertEqual(self.calls, [("layer", "fp32", tokens)] * 2)


if __name__ == "__main__":
    unittest.main()
