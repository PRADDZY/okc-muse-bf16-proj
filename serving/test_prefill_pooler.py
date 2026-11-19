"""Exercise the new pooler's tensor intervals and fallback without TP8 hardware."""

from types import SimpleNamespace
import unittest

from serving.build_s044 import METHOD
from serving.test_prefill_unpool import FakeTensor


class PrefillPooler(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.weight = SimpleNamespace(dtype="bf16")
        self.layer = SimpleNamespace(tp_size=8, ep_size=8, moe_tp_size=1,
                                     pre_expert_proj=SimpleNamespace(weight=self.weight))
        self.forward = SimpleNamespace(sp_active=False)
        self.capability = (9, 0)
        self.group = SimpleNamespace(world_size=8, rank_in_group=0,
            all_gather_into_tensor=lambda dst, src: self.calls.append(("gather", dst.shape, src.shape)))
        self.deterministic = False

        def gemm(x, weight, bias):
            self.assertIs(weight, self.weight)
            self.assertIsNone(bias)
            self.calls.append(("gemm", x.shape))
            return FakeTensor((x.shape[0], 4096))

        namespace = {
            "bf16_gemm_dispatch": gemm,
            "get_forward": lambda: self.forward,
            "get_parallel": lambda: SimpleNamespace(tp_group=self.group),
            "torch": SimpleNamespace(bfloat16="bf16",
                cuda=SimpleNamespace(get_device_capability=lambda device: self.capability)),
            "envs": SimpleNamespace(
                SGLANG_ENABLE_DETERMINISTIC_INFERENCE=SimpleNamespace(get=lambda: self.deterministic)),
        }
        exec("from __future__ import annotations\nclass Model:\n" + METHOD, namespace)
        self.apply = lambda tensor: namespace["Model"]._try_prefill_pooler_all_gather(self.layer, tensor)

    def test_all_ranks_project_disjoint_full_width_row_intervals(self):
        x = FakeTensor((4096, 8192))

        def narrow(dim, start, size):
            self.calls.append(("slice", dim, start, size))
            return FakeTensor((size, x.shape[1]))

        x.narrow = narrow
        for rank in range(8):
            with self.subTest(rank=rank):
                self.group.rank_in_group = rank
                self.calls.clear()
                self.assertEqual(self.apply(x).shape, (4096, 4096))
                self.assertEqual(self.calls, [
                    ("slice", 0, rank * 512, 512),
                    ("gemm", (512, 8192)),
                    ("gather", (4096, 4096), (512, 4096)),
                ])

    def test_unsupported_inputs_do_not_launch_collectives(self):
        for tensor in (FakeTensor((256, 8192)), FakeTensor((4097, 8192)),
                       FakeTensor((4096, 8192), dtype="fp16"),
                       FakeTensor((4096, 8192), is_cuda=False),
                       FakeTensor((4096, 8192), contiguous=False)):
            self.assertIsNone(self.apply(tensor))
        tensor = FakeTensor((4096, 8192))
        for object_, attribute, value in ((self.forward, "sp_active", True),
                (self, "deterministic", True), (self, "capability", (10, 3)),
                (self.group, "world_size", 4), (self.layer, "ep_size", 4),
                (self.weight, "dtype", "fp16")):
            with self.subTest(attribute=attribute):
                original = getattr(object_, attribute)
                setattr(object_, attribute, value)
                self.assertIsNone(self.apply(tensor))
                setattr(object_, attribute, original)
        self.assertEqual(self.calls, [])


if __name__ == "__main__":
    unittest.main()
