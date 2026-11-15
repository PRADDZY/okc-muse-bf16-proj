"""CPU control-flow tests for opt-in projection collectives and shard ownership."""
import ast
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from serving import build_candidates as build
from serving.common import ROOT


HELPER = "python/sglang/srt/layers/communication/muse_spark_gemm_ag.py"
KERNEL = "python/sglang/kernels/ops/communication/muse_spark_all_gather.py"


@lru_cache(maxsize=1)
def candidate_sources():
    directory = ROOT / "candidates/S020-target-projection-shard"
    manifest = json.loads((directory / "manifest.json").read_text())
    data = (directory / "patch.diff").read_bytes()
    assert hashlib.sha256(data).hexdigest() == manifest["patch_sha256"]
    with tempfile.TemporaryDirectory(prefix="projection-source-test-") as name:
        root = Path(name)
        for entry in manifest["files"]:
            if entry["stock_sha256"]:
                target = root / entry["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(build.stock(entry["path"]).encode())
        subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "-"],
                       input=data, cwd=root, check=True, capture_output=True)
        result = {}
        for entry in manifest["files"]:
            raw = (root / entry["path"]).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == entry["candidate_sha256"]
            result[entry["path"]] = raw.decode()
        return result


def load_function(path, name, namespace, class_name=None):
    tree = ast.parse(candidate_sources()[path])
    nodes = tree.body
    if class_name:
        nodes = next(node for node in nodes if isinstance(node, ast.ClassDef) and node.name == class_name).body
    fn = next(node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias("annotations")], level=0), fn],
                        type_ignores=[])
    scope = dict(namespace)
    exec(compile(ast.fix_missing_locations(module), path, "exec"), scope)
    return scope[name]


def load_model_statements(method, predicate, arguments, namespace, return_name=None):
    tree = ast.parse(candidate_sources()[build.MODEL])
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MuseSpark1xMoE")
    fn = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method)
    statement = next(node for node in fn.body if predicate(node))
    wrapper = ast.parse("def selected(" + ", ".join(arguments) + "):\n    pass\n").body[0]
    wrapper.body = [statement]
    if return_name:
        wrapper.body.append(ast.Return(value=ast.Name(id=return_name, ctx=ast.Load())))
    namespace = dict(namespace)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])), build.MODEL, "exec"), namespace)
    return namespace["selected"]


class Flag:
    def __init__(self, value):
        self.value = value
    def get(self):
        return self.value


class Tensor:
    def __init__(self, shape, *, cuda=True, dtype="bf16", contiguous=True, device="cuda:0", row_start=0):
        self.shape = shape
        self.is_cuda = cuda
        self.dtype = dtype
        self.device = device
        self.contiguous_value = contiguous
        self.row_start = row_start
    def dim(self):
        return len(self.shape)
    def is_contiguous(self):
        return self.contiguous_value
    def contiguous(self):
        return self
    def __getitem__(self, value):
        assert isinstance(value, slice) and value.step is None
        return Tensor((value.stop - value.start, self.shape[1]), row_start=value.start)


def fake_env(enabled=True, multicast=False):
    return SimpleNamespace(SGLANG_ENABLE_MUSE_SPARK_PROJECTION_SHARD=Flag(enabled),
                           SGLANG_ENABLE_MUSE_SPARK_PROJECTION_SHARD_MULTICAST=Flag(multicast))


class ProjectionShardTests(unittest.TestCase):
    def test_opt_in_and_shape_safety(self):
        env = fake_env()
        supported = load_function(HELPER, "projection_shard_supported",
                                 {"envs": env, "torch": SimpleNamespace(bfloat16="bf16")})
        group = SimpleNamespace(world_size=8)
        self.assertTrue(supported(group, Tensor((16384, 8192)), Tensor((4096, 8192))))
        env.SGLANG_ENABLE_MUSE_SPARK_PROJECTION_SHARD.value = False
        self.assertFalse(supported(group, Tensor((16384, 8192)), Tensor((4096, 8192))))
        env.SGLANG_ENABLE_MUSE_SPARK_PROJECTION_SHARD.value = True
        for x, weight in ((Tensor((0, 8192)), Tensor((4096, 8192))),
                          (Tensor((17, 8192), cuda=False), Tensor((4096, 8192))),
                          (Tensor((17, 8192)), Tensor((4097, 8192))),
                          (Tensor((17, 8192)), Tensor((4096, 4096))),
                          (Tensor((17, 8192)), Tensor((4096, 8192), dtype="fp16")),
                          (Tensor((17, 8192)), Tensor((4096, 8192), contiguous=False)),
                          (Tensor((17, 8192)), Tensor((4096, 8192), device="cuda:1"))):
            self.assertFalse(supported(group, x, weight), (x.shape, weight.shape))
        self.assertFalse(supported(None, Tensor((17, 8192)), Tensor((4096, 8192))))
        self.assertFalse(supported(SimpleNamespace(world_size=1), Tensor((17, 8192)), Tensor((4096, 8192))))

    def test_every_rank_keeps_full_k_and_collects_last_dimension(self):
        calls = []
        def dispatch(x, weight, bias):
            calls.append((x.shape, weight.shape, weight.row_start, bias))
            return Tensor((x.shape[0], weight.shape[0]))
        def gather(local, dim):
            self.assertEqual(local.shape, (129, 512))
            self.assertEqual(dim, -1)
            return "full-row-order"
        fn = load_function(HELPER, "gemm_sharded", {"envs": fake_env(), "gemm_ag_supported": None})
        fake = SimpleNamespace(bf16_gemm_dispatch=dispatch)
        with patch.dict(sys.modules, {"sglang.srt.layers.quantization.unquant": fake}):
            for rank in range(8):
                group = SimpleNamespace(world_size=8, rank_in_group=rank, ca_comm=None, all_gather=gather)
                self.assertEqual(fn(group, Tensor((129, 8192)), Tensor((4096, 8192))), "full-row-order")
        self.assertEqual([call[2] for call in calls], list(range(0, 4096, 512)))
        self.assertTrue(all(call[0] == (129, 8192) and call[1] == (512, 8192) and call[3] is None for call in calls))

    def test_hopper_multicast_is_explicit_and_capacity_bounded(self):
        class Comm:
            disabled = False
            has_multicast = True
            world_size = 8
            max_push_size = 512 * 8192 * 2
            config = SimpleNamespace(num_push_blocks=2)
        fake_torch = SimpleNamespace(bfloat16="bf16", cuda=SimpleNamespace(get_device_capability=lambda device: (9, 0)))
        fn = load_function(KERNEL, "gemm_ag_supported", {"torch": fake_torch, "MAX_TOKENS": 512,
            "SMALL_PROJECTION_MAX_TOKENS": 8, "_VEC": 8})
        module = SimpleNamespace(CustomAllReduceV2=Comm)
        with patch.dict(sys.modules, {"sglang.srt.distributed.device_communicators.custom_all_reduce_v2": module}):
            comm = Comm()
            x, weight = Tensor((128, 8192)), Tensor((4096, 8192))
            self.assertFalse(fn(comm, x, weight))
            self.assertTrue(fn(comm, x, weight, allow_hopper=True))
            self.assertFalse(fn(comm, Tensor((513, 8192)), weight, allow_hopper=True))
            comm.max_push_size = 128 * 4096 * 2 - 1
            self.assertFalse(fn(comm, x, weight, allow_hopper=True))
            comm.max_push_size = 512 * 8192 * 2
            comm.config = SimpleNamespace(num_push_blocks=1)
            self.assertFalse(fn(comm, x, weight, allow_hopper=True))

    def test_unpool_falls_back_for_sequence_parallel_and_single_rank(self):
        choices = []
        forward = SimpleNamespace(sp_active=False)
        group = SimpleNamespace(ca_comm=None)
        namespace = {
            "_is_cpu": False, "get_forward": lambda: forward,
            "get_parallel": lambda: SimpleNamespace(tp_group=group),
            "tensor_model_parallel_all_reduce": lambda value: value,
            "gemm_ag_supported": lambda *args: False,
            "projection_shard_supported": lambda *args: True,
            "gemm_sharded": lambda *args: choices.append("shard"),
            "bf16_gemm_dispatch": lambda *args: choices.append("replicated"),
        }
        fn = load_function(build.MODEL, "_reduce_and_unpool", namespace, "MuseSpark1xMoE")
        model = SimpleNamespace(tp_size=8, moe_tp_size=1, post_expert_proj=SimpleNamespace(weight=object()))
        fn(model, Tensor((17, 4096)))
        forward.sp_active = True
        fn(model, Tensor((17, 4096)))
        forward.sp_active = False
        model.tp_size = 1
        fn(model, Tensor((17, 4096)))
        self.assertEqual(choices, ["shard", "replicated", "replicated"])

    def test_pooler_falls_back_for_sequence_parallel_and_single_rank(self):
        group = SimpleNamespace(ca_comm=None)
        namespace = {
            "_is_cpu": False, "get_parallel": lambda: SimpleNamespace(tp_group=group),
            "torch": SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda device: (9, 0))),
            "gemm_ag_supported": lambda *args: False,
            "projection_shard_supported": lambda *args: True,
            "gemm_sharded": lambda *args: "shard",
            "bf16_gemm_dispatch": lambda *args: "replicated",
        }
        def is_pooler(node):
            return isinstance(node, ast.If) and ast.unparse(node.test) == "self.pre_expert_proj is None"
        fn = load_model_statements("_forward_experts", is_pooler,
                                   ("self", "hidden_states", "sp_active"), namespace, "expert_input")
        model = SimpleNamespace(tp_size=8, pre_expert_proj=SimpleNamespace(weight=object()))
        x = Tensor((128, 8192))
        self.assertEqual(fn(model, x, False), "shard")
        self.assertEqual(fn(model, x, True), "replicated")
        model.tp_size = 1
        self.assertEqual(fn(model, x, False), "replicated")

    def test_multicast_workspace_reserved_during_construction_only_when_opted_in(self):
        reserved = []
        env = fake_env(enabled=False)
        namespace = {
            "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True,
                                                           get_device_capability=lambda: (9, 0))),
            "envs": env, "get_parallel": lambda: SimpleNamespace(tp_group=SimpleNamespace(ca_comm="comm")),
            "reserve_projection_workspace": lambda comm, width: reserved.append((comm, width)),
        }
        def reserves(node):
            return isinstance(node, ast.If) and any(isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name) and call.func.id == "reserve_projection_workspace"
                for call in ast.walk(node))
        fn = load_model_statements("__init__", reserves, ("self",), namespace)
        model = SimpleNamespace(pre_expert_proj=object(), tp_size=8, expert_hidden_size=4096, hidden_size=8192)
        fn(model)
        self.assertEqual(reserved, [])
        env.SGLANG_ENABLE_MUSE_SPARK_PROJECTION_SHARD.value = True
        fn(model)
        self.assertEqual(reserved, [])
        env.SGLANG_ENABLE_MUSE_SPARK_PROJECTION_SHARD_MULTICAST.value = True
        fn(model)
        self.assertEqual(reserved, [("comm", 8192)])

    def test_flags_remain_disabled_by_default(self):
        tree = ast.parse(candidate_sources()["python/sglang/srt/environ.py"])
        names = {"SGLANG_ENABLE_MUSE_SPARK_PROJECTION_SHARD", "SGLANG_ENABLE_MUSE_SPARK_PROJECTION_SHARD_MULTICAST"}
        found = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names:
                found[node.targets[0].id] = ast.literal_eval(node.value.args[0])
        self.assertEqual(found, {name: False for name in names})


if __name__ == "__main__":
    unittest.main()
