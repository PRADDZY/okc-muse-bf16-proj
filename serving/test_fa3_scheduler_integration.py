"""CPU contracts for integration orchestration; no CUDA or torch import."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from serving import bench_fa3_scheduler_integration as integration


class IntegrationContracts(unittest.TestCase):
    def test_model_hook_runs_before_every_forward_and_capture(self):
        calls = []
        forward = object()
        backend = SimpleNamespace(init_forward_metadata_in_graph=lambda f: calls.append(("hook", f)))
        for _ in range(4):  # Three warmups and actual capture use the same callback.
            output = integration.model_callback(backend, forward, (0, 1),
                lambda layer: calls.append(("layer", layer)) or layer)
            self.assertEqual(output, (0, 1))
        self.assertEqual(calls, [("hook", forward), ("layer", 0), ("layer", 1)] * 4)

    def test_replay_stages_request_metadata_before_graph_execution(self):
        calls = []
        fixture = SimpleNamespace(prepare_graph=lambda side: calls.append(("metadata", side)))
        graph = SimpleNamespace(replay=lambda: calls.append(("graph", None)))
        replay = integration.BackendReplay(fixture, 1, graph)
        replay.replay()
        replay.replay()
        self.assertEqual(calls, [("metadata", 1), ("graph", None)] * 2)

    def test_parent_class_uses_original_future_annotations_and_shared_globals(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "backend.py"
            path.write_text('from __future__ import annotations\n'
                'raise RuntimeError("Module top level must not run")\n'
                'class FlashAttentionBackend(Base):\n'
                '    def method(self, value: MissingType) -> MissingType:\n'
                '        return helper(value)\n')
            cls = integration.source_class(path, {"Base": object, "helper": lambda x: x + 3})
            self.assertEqual(cls().method(4), 7)
            self.assertEqual(cls.method.__annotations__["value"], "MissingType")

    def test_constructor_guard_reads_shipped_expression_and_active_getters(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "backend.py"
            path.write_text('class FlashAttentionBackend:\n'
                '    def __init__(self):\n'
                '        unavailable_runner()\n'
                '        self._fa3_verify_reuse_enabled = (self.fa_impl_ver == 3 and '
                'device_capability[0] == 9 and not get_exec().graph.enable_torch_compile)\n')
            state = SimpleNamespace(graph=SimpleNamespace(enable_torch_compile=False))
            namespace = {"get_exec": lambda: state}
            instance = SimpleNamespace(fa_impl_ver=3)
            self.assertTrue(integration.constructor_guard(path, namespace, instance, (9, 0)))
            state.graph.enable_torch_compile = True
            self.assertFalse(integration.constructor_guard(path, namespace, instance, (9, 0)))
            state.graph.enable_torch_compile = False
            self.assertFalse(integration.constructor_guard(path, namespace, instance, (10, 0)))

    def test_captured_result_keeps_its_original_dictionary_and_tensor_references(self):
        tensor, lengths, cu_q = object(), object(), object()
        owner = {"window": tensor}
        result = integration.StageResult((object(),), tuple(owner.values()), owner, lengths, cu_q, 131072)
        metadata = SimpleNamespace(fa3_verify_scheduler_cache=owner)
        metadata.fa3_verify_scheduler_cache = {"new": object()}
        self.assertIs(result.owner, owner)
        self.assertIs(result.schedules[0], tensor)
        self.assertIs(result.lengths, lengths)
        self.assertIs(result.cu_q, cu_q)

    def test_retained_byte_accounting_deduplicates_actual_storage_addresses(self):
        def tensor(pointer, count):
            return SimpleNamespace(data_ptr=lambda: pointer, numel=lambda: count, element_size=lambda: 4)
        first, second = tensor(100, 17), tensor(200, 13)
        result = integration.retained_schedule_storage([
            {"full": first, "swa": second}, {"same_storage": first}, {}])
        self.assertEqual(result, {"captured_cache_owners": 3,
            "unique_schedule_allocations": 2, "retained_schedule_bytes": 120})


if __name__ == "__main__":
    unittest.main()
