"""Check the prototype's collective order and fallbacks without a GPU."""
from __future__ import annotations

import ast
from types import SimpleNamespace
import unittest

from serving.build_s042 import METHOD


class FakeTensor:
    def __init__(self, shape, dtype="bf16", is_cuda=True, contiguous=True):
        self.shape, self.dtype, self.is_cuda = shape, dtype, is_cuda
        self.ndim = len(shape)
        self.device = "cuda"
        self.contiguous = contiguous

    def is_contiguous(self):
        return self.contiguous

    def new_empty(self, shape):
        return FakeTensor(shape, self.dtype)


class PrefillUnpool(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.moe = SimpleNamespace(tp_size=8, ep_size=8, moe_tp_size=1,
                                   post_expert_proj=SimpleNamespace(weight=object()))
        self.forward = SimpleNamespace(sp_active=False)
        self.deterministic = False
        self.capability = (9, 0)
        self.group = SimpleNamespace(world_size=8,
            reduce_scatter_tensor=lambda dst, src: self.calls.append(("reduce_scatter", dst.shape, src.shape)),
            all_gather_into_tensor=lambda dst, src: self.calls.append(("all_gather", dst.shape, src.shape)))

        def gemm(input_, weight, bias):
            self.assertIs(weight, self.moe.post_expert_proj.weight)
            self.assertIsNone(bias)
            self.calls.append(("gemm", input_.shape))
            return input_.new_empty((input_.shape[0], 8192))

        tree = ast.parse("from __future__ import annotations\nclass Model:\n" + METHOD)
        namespace = {
            "bf16_gemm_dispatch": gemm,
            "get_forward": lambda: self.forward,
            "get_parallel": lambda: SimpleNamespace(tp_group=self.group),
            "torch": SimpleNamespace(bfloat16="bf16",
                cuda=SimpleNamespace(get_device_capability=lambda device: self.capability)),
            "envs": SimpleNamespace(SGLANG_ENABLE_DETERMINISTIC_INFERENCE=SimpleNamespace(get=lambda: self.deterministic)),
        }
        exec(compile(tree, "<S042>", "exec"), namespace)
        self.apply = lambda tensor: namespace["Model"]._try_prefill_unpool_reduce_scatter(self.moe, tensor)

    def test_scatter_then_full_width_projection_then_gather(self):
        self.assertEqual(self.apply(FakeTensor((16384, 4096))).shape, (16384, 8192))
        self.assertEqual(self.calls, [
            ("reduce_scatter", (2048, 4096), (16384, 4096)),
            ("gemm", (2048, 4096)),
            ("all_gather", (16384, 8192), (2048, 8192)),
        ])

    def test_unsupported_inputs_do_not_launch_collectives(self):
        for tensor in (FakeTensor((256, 4096)), FakeTensor((4097, 4096)),
                       FakeTensor((4096, 4096), dtype="fp16"),
                       FakeTensor((4096, 4096), is_cuda=False),
                       FakeTensor((4096, 4096), contiguous=False)):
            self.assertIsNone(self.apply(tensor))
        exact_rows = FakeTensor((4096, 4096))
        self.forward.sp_active = True
        self.assertIsNone(self.apply(exact_rows))
        self.forward.sp_active = False
        self.deterministic = True
        self.assertIsNone(self.apply(exact_rows))
        self.deterministic = False
        self.capability = (10, 3)
        self.assertIsNone(self.apply(exact_rows))
        self.capability = (9, 0)
        self.group.world_size = 4
        self.assertIsNone(self.apply(exact_rows))
        self.assertEqual(self.calls, [])
