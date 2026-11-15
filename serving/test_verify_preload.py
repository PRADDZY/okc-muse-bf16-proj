"""CPU provenance/call-order tests; no torch or GPU imports required."""
import ast
from contextlib import nullcontext
from types import MethodType, SimpleNamespace
import unittest

from serving import build_s014 as candidate


class Tensor:
    next_pointer = 100

    def __init__(self, values, *, inference=False, state=None):
        self.values = list(values)
        self.shape = (len(values),)
        self.dtype = "int64"
        self.device = SimpleNamespace(type="cuda")
        self.inference = inference
        if state is None:
            Tensor.next_pointer += 100
            state = {"version": 0, "copies": 0, "pointer": Tensor.next_pointer}
        self.state = state

    @property
    def _version(self):
        if self.inference:
            raise RuntimeError("Inference tensors do not track version counter")
        return self.state["version"]

    def data_ptr(self):
        return self.state["pointer"]

    def stride(self):
        return (1,)

    def __getitem__(self, key):
        return Tensor(self.values[key], inference=self.inference, state=self.state)

    def copy_(self, other):
        self.state["copies"] += 1
        self.state["version"] += 1
        self.values[:] = other.values

    def mutate(self):
        self.state["version"] += 1
        self.values[:] = [value + 1 for value in self.values]


def method(source, name, namespace):
    tree = ast.parse(source)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "DecodeCudaGraphRunner")
    node = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                and node.name == name)
    scope = dict(namespace)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<candidate>", "exec"), scope)
    return scope[name]


class VerifyPreloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sources = candidate.updates()
        cls.helper = {}
        exec(cls.sources[candidate.HELPER], cls.helper)
        cls.stream = 11
        fake_torch = SimpleNamespace(cuda=SimpleNamespace(
            current_stream=lambda: SimpleNamespace(cuda_stream=cls.stream)))
        cls.copy_method = staticmethod(method(cls.sources[candidate.RUNNER],
            "_copy_replay_inputs", dict(cls.helper, ForwardBatch=object, torch=fake_torch)))

    def make(self, inference=False):
        batch = SimpleNamespace(input_ids=Tensor(range(8), inference=inference),
                                positions=Tensor(range(8, 16), inference=inference))
        runner = SimpleNamespace(bs=1, raw_bs=1, raw_num_token=8,
            _replay_graph_key=(1,), _dflash_preloaded_inputs=None,
            _prefilled_inputs=None, _note_prefilled_input_skip=lambda: None,
            buffers=SimpleNamespace(input_ids=Tensor(range(8), inference=inference),
                                    positions=Tensor(range(8), inference=inference)))
        runner._copy_replay_inputs = MethodType(self.copy_method, runner)
        return runner, batch

    def arm(self, runner, batch):
        # Mirrors registry fill -> mark, after initial copies have completed.
        self.helper["invalidate_shared_inputs"]()
        runner._dflash_preloaded_inputs = self.helper["DFlashPreload"](
            runner, batch, self.stream)

    def copies(self, runner):
        return sum(getattr(runner.buffers, key).state["copies"]
                   for key in ("input_ids", "positions"))

    def replay(self, runner, batch, paired=True):
        scope = self.helper["paired_replay"](runner, batch) if paired else nullcontext()
        with scope:
            runner._copy_replay_inputs(batch)

    def test_no_lease_keeps_both_copies(self):
        runner, batch = self.make()
        self.replay(runner, batch)
        self.assertEqual(self.copies(runner), 2)

    def test_same_sources_scoped_pair_skips_once(self):
        for inference in (False, True):
            runner, batch = self.make(inference)
            self.arm(runner, batch)
            self.replay(runner, batch)
            self.assertEqual(self.copies(runner), 0)
            self.replay(runner, batch)
            self.assertEqual(self.copies(runner), 2)

    def test_same_identity_outside_pair_is_not_admitted(self):
        runner, batch = self.make(True)
        self.arm(runner, batch)
        self.replay(runner, batch, paired=False)
        self.assertEqual(self.copies(runner), 2)

    def test_replaced_source_and_batch_fall_back(self):
        for field in ("input_ids", "positions", "batch"):
            runner, batch = self.make()
            self.arm(runner, batch)
            if field == "batch":
                batch = SimpleNamespace(**vars(batch))
            else:
                setattr(batch, field, Tensor(range(8)))
            self.replay(runner, batch)
            self.assertEqual(self.copies(runner), 2)

    def test_versioned_in_place_mutation_is_defensive_fallback(self):
        for owner, field in (("source", "input_ids"), ("source", "positions"),
                             ("destination", "input_ids"), ("destination", "positions")):
            runner, batch = self.make()
            self.arm(runner, batch)
            getattr(batch if owner == "source" else runner.buffers, field).mutate()
            self.replay(runner, batch)
            self.assertEqual(self.copies(runner), 2)

    def test_inference_mutation_between_iterations_is_freshly_preloaded(self):
        runner, batch = self.make(True)
        for _ in range(5):
            batch.input_ids.mutate()
            batch.positions.mutate()
            self.arm(runner, batch)
            self.replay(runner, batch)
        self.assertEqual(self.copies(runner), 0)

    def test_intervening_writer_invalidates(self):
        runner, batch = self.make(True)
        self.arm(runner, batch)
        self.helper["invalidate_shared_inputs"]()
        self.replay(runner, batch)
        self.assertEqual(self.copies(runner), 2)

    def test_intervening_preload_invalidates_other_runner(self):
        runner, batch = self.make(True)
        other, other_batch = self.make(True)
        self.arm(runner, batch)
        self.arm(other, other_batch)
        self.replay(runner, batch)
        self.assertEqual(self.copies(runner), 2)

    def test_planned_bucket_stream_and_buffer_changes_fall_back(self):
        for change in ("bs", "raw_bs", "raw_num_token", "key", "stream", "buffer"):
            runner, batch = self.make()
            self.arm(runner, batch)
            if change == "stream":
                runner._dflash_preloaded_inputs.stream = -1
            elif change == "key":
                runner._replay_graph_key = (2,)
            elif change == "buffer":
                runner.buffers.positions = Tensor(range(8))
            else:
                setattr(runner, change, getattr(runner, change) + 1)
            self.replay(runner, batch)
            self.assertEqual(self.copies(runner), 2)

    def test_eager_fallback_and_exception_clear(self):
        for fail in (False, True):
            runner, batch = self.make()
            self.arm(runner, batch)
            try:
                with self.helper["paired_replay"](runner, batch):
                    if fail:
                        raise ValueError("fixture")
                    # An eager forward does not consume a graph-input lease.
            except ValueError:
                pass
            self.assertIsNone(runner._dflash_preloaded_inputs)
            self.replay(runner, batch)
            self.assertEqual(self.copies(runner), 2)

    def test_generated_sources_compile_and_wire_real_writers(self):
        for path, source in self.sources.items():
            compile(source, path, "exec")
        registry = self.sources[candidate.REGISTRY]
        tree = ast.parse(registry)
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                   and node.name == "CudaGraphBufferRegistry")
        for name in ("fill_from", "copy_slots"):
            node = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                        and node.name == name)
            self.assertTrue(any(isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                                and call.func.id == "invalidate_shared_inputs"
                                for call in ast.walk(node)))
        self.assertIn("reuse_preloaded_inputs: bool = False", self.sources[candidate.INFO])
        self.assertEqual(self.sources[candidate.WORKER].count("reuse_preloaded_inputs=True"), 1)
        self.assertIn("with paired_replay(", self.sources[candidate.WORKER])


if __name__ == "__main__":
    unittest.main()
