"""CPU contracts for exact S040 source, metadata fallbacks, and timing gates."""
import ast
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import unittest

from serving import build_s040 as candidate
from serving import compose_foundations as compose
from serving.host_count_support import (REGISTRY, FORWARD, function_from_source,
    metadata_trace_summary, assert_metadata_trace, qualify_local)


class Scalar:
    def __init__(self, value, log=None):
        self.value, self.log = value, log if log is not None else []

    def __sub__(self, value):
        self.log.append("sub")
        return Scalar(self.value - value, self.log)

    def copy_(self, other):
        self.log.append("copy")
        self.value = other.value
        return self

    def fill_(self, value):
        self.log.append("fill")
        if not isinstance(value, int):
            raise AssertionError("fill must receive a host integer")
        self.value = value
        return self


def clamp(value, low, high):
    value.log.append("clamp")
    return Scalar(min(max(value.value, low), high), value.log)


@lru_cache(None)
def forward_source():
    return compose.read_base_source(FORWARD)


def callbacks(source, rank, width, sharded, cp=False):
    namespace = {"torch": SimpleNamespace(clamp=clamp),
                 "get_parallel": lambda: SimpleNamespace(attn_tp_rank=rank, attn_tp_size=width)}
    forward = forward_source()
    for name in ("_attn_tp_local_shard_bounds", "compute_local_num_token_non_padded",
                 "compute_local_num_token_non_padded_cpu"):
        namespace[name] = function_from_source(forward, name, namespace)
    namespace.update(enable_prefill_cp=cp, attn_tp_sharded_fn=lambda n: sharded)
    return function_from_source(source, "_num_token_non_padded_post_fill", namespace, nested=True)


class HostCountTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent, cls.sources = candidate.plan()
        cls.before = compose.read_base_source(REGISTRY)
        cls.after = cls.sources[REGISTRY]

    def test_only_one_parent_source_addition_and_same_flags(self):
        self.assertEqual(set(self.sources) - set(self.parent.sources), {REGISTRY})
        self.assertEqual({k: v for k, v in self.sources.items() if k != REGISTRY}, self.parent.sources)
        self.assertEqual(self.parent.manifest["patch_sha256"], candidate.PARENT_SHA)

    def test_shape_rank_padding_and_changing_counts(self):
        for width in (1, 2, 8):
            for rank in range(width):
                for sharded, cp in ((False, False), (True, False), (True, True)):
                    old = callbacks(self.before, rank, width, sharded, cp)
                    new = callbacks(self.after, rank, width, sharded, cp)
                    a, b = Scalar(101), Scalar(102)
                    for padded in (0, 1, 8, 24, 80, 256):
                        for total in (padded, 0, 1, padded // 2, padded - 1, padded + 3, 0):
                            fb = SimpleNamespace(global_num_token_non_padded=Scalar(total),
                                global_num_token_non_padded_cpu=total, num_token_non_padded=None)
                            ctx = SimpleNamespace(padded_num_tokens=padded)
                            old(a, fb, ctx)
                            new(b, fb, ctx)
                            local = padded // width if sharded and not cp else padded
                            offset = local * rank if sharded and not cp else 0
                            expected = min(max(total - offset, 0), local)
                            self.assertEqual((a.value, b.value), (expected, expected))
                    self.assertEqual(set(b.log), {"fill"})

    def test_gpu_fallback_is_unchanged_without_host_count(self):
        for source in (self.before, self.after):
            log = []
            callback = callbacks(source, 2, 8, True)
            fb = SimpleNamespace(global_num_token_non_padded=Scalar(37, log),
                global_num_token_non_padded_cpu=None, num_token_non_padded=Scalar(99))
            out = Scalar(-1, log)
            callback(out, fb, SimpleNamespace(padded_num_tokens=80))
            self.assertEqual(out.value, 10)
            self.assertEqual(log, ["sub", "clamp", "copy"])

    def test_absent_global_preserves_local_copy_and_skip_even_if_host_present(self):
        for source in (self.before, self.after):
            callback = callbacks(source, 7, 8, True)
            for local in (None, Scalar(11)):
                out = Scalar(73)
                fb = SimpleNamespace(global_num_token_non_padded=None,
                    global_num_token_non_padded_cpu=999, num_token_non_padded=local)
                callback(out, fb, SimpleNamespace(padded_num_tokens=8))
                self.assertEqual(out.value, 73 if local is None else 11)
                self.assertEqual(out.log, [] if local is None else ["copy"])

    def test_host_zero_is_valid_and_no_gpu_read_is_used(self):
        class Unreadable:
            def __sub__(self, value):
                raise AssertionError("Candidate accessed GPU count")
        callback = callbacks(self.after, 0, 8, False)
        for total in (0, 8, 2, 0, 9):
            out = Scalar(99)
            fb = SimpleNamespace(global_num_token_non_padded=Unreadable(),
                global_num_token_non_padded_cpu=total, num_token_non_padded=None)
            callback(out, fb, SimpleNamespace(padded_num_tokens=8))
            self.assertEqual(out.value, min(total, 8))
            self.assertEqual(out.log, ["fill"])

    def test_edit_fails_if_applied_twice(self):
        with self.assertRaises(ValueError):
            candidate.registry_source(self.after)

    def test_trace_counts_kernel_or_memcpy_without_double_counting(self):
        events = [{"name": "old", "ts": 10, "dur": 20, "tid": 1},
                  {"name": "new", "ts": 40, "dur": 10, "tid": 1}]
        for i, name in enumerate(("aten::sub", "aten::clamp", "aten::copy_")):
            events.append({"name": name, "ts": 11 + i, "tid": 1, "cat": "cpu_op"})
        for i, name in enumerate(("cudaLaunchKernel", "cudaLaunchKernel", "cudaMemcpyAsync")):
            events.append({"name": name, "ts": 15 + i, "tid": 1, "cat": "cuda_runtime"})
        events += [{"name": "aten::fill_", "ts": 42, "tid": 1, "cat": "cpu_op"},
                   {"name": "cudaLaunchKernel", "ts": 43, "tid": 1, "cat": "cuda_runtime"},
                   {"name": "cudaLaunchKernel", "ts": 43, "tid": 9, "cat": "cuda_runtime"},
                   {"name": "gpu_kernel", "ts": 44, "tid": 0, "cat": "kernel"}]
        old, new = (metadata_trace_summary(events, name) for name in ("old", "new"))
        assert_metadata_trace(old, new)
        self.assertEqual((len(old["kernel_enqueues"]), len(old["memcpy_enqueues"])), (2, 1))
        bad = dict(new, gpu_enqueues=2)
        with self.assertRaises(AssertionError):
            assert_metadata_trace(old, bad)

    def test_noise_gate_cannot_qualify_without_controls_or_with_weak_or_negative_case(self):
        def case(low, high):
            return {"paired_bootstrap_95_percent": [low, high]}
        controls = [case(-.3, .4), case(-.5, .2)]
        self.assertTrue(qualify_local([case(.6, 1.1), case(.7, 1.0)], controls))
        self.assertFalse(qualify_local([case(.4, 1.0)], controls))
        self.assertFalse(qualify_local([case(-.1, .7)], controls))
        self.assertFalse(qualify_local([case(1., 2.)], []))

    def test_harness_keeps_actual_host_calls_and_only_consumption_is_captured(self):
        source = (Path(__file__).parent / "bench_host_count.py").read_text()
        tree = ast.parse(source)
        fixture = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Fixture")
        methods = {n.name: n for n in fixture.body if isinstance(n, ast.FunctionDef)}
        calls = lambda node: [ast.unparse(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)]
        self.assertIn("verify.prepare_for_verify", calls(methods["prepare"]))
        self.assertIn("self.load_batch", calls(methods["finish"]))
        self.assertIn("self.graphs[self.bs].replay", calls(methods["finish"]))
        self.assertIn("self.make_draft", calls(methods["finish"]))
        self.assertNotIn("bench.graph_of", calls(methods["run"]))
        self.assertIn("self.registry_source", [ast.unparse(n.targets[0]) for n in ast.walk(methods["__init__"])
                                               if isinstance(n, ast.Assign)])
        self.assertIn("time.perf_counter_ns", source)
        self.assertIn("inspect.getclosurevars(slot.post_fill).nonlocals", source)


if __name__ == "__main__":
    unittest.main()
