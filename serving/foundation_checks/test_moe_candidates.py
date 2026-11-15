"""CPU-only source and ownership checks; CUDA validation belongs to H200 runs."""
import ast
from collections import Counter
from contextlib import ExitStack
from contextlib import contextmanager
import gc
from pathlib import Path
import sys
import textwrap
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

from serving.build_s013 import WORKSPACE_METHOD, updates
from serving import build_s016


def captured_input_lifetimes(source):
    """Execute the actual capture-setup loop with address-only fake graphs."""
    tree = ast.parse(source)
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == "alternating_graph_check")
    first_loop = next(index for index, node in enumerate(function.body) if isinstance(node, ast.For))
    function.body = function.body[:first_loop + 1] + [ast.Return(value=ast.Name(id="pairs", ctx=ast.Load()))]
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    references = []
    class Tensor:
        def clone(self):
            return Tensor()
    def make_inputs(*args):
        inputs = (Tensor(), Tensor(), Tensor())
        references.extend(weakref.ref(value) for value in inputs)
        return inputs
    @contextmanager
    def frozen():
        yield [None, 8]
    def capture(fn):
        # CUDA graph nodes hold raw addresses, not these external Python objects.
        return object(), fn()
    namespace = {"bench": SimpleNamespace(make_inputs=make_inputs),
                 "frozen_alignment": frozen, "graph_on_warmed_stream": capture}
    exec(compile(module, "capture_lifetime_reproducer", "exec"), namespace)
    pairs = namespace["alternating_graph_check"](lambda *args: object())
    gc.collect()
    alive = [reference() is not None for reference in references]
    return alive, pairs


class CaptureInputLifetimeTests(unittest.TestCase):
    def test_every_external_input_survives_capture_setup(self):
        alive, pairs = captured_input_lifetimes(Path("serving/bench_workspace.py").read_text())
        self.assertEqual(len(pairs), 3)
        self.assertEqual(alive, [True] * 9)


def extracted_parallel_context():
    """Run the pinned real context/validator without importing Torch or msgspec."""
    source_root = Path("serving/sglang/python/sglang/srt")
    declarations = ast.parse((source_root / "arg_groups/fields/parallel.py").read_text())
    declaration = next(node for node in declarations.body if isinstance(node, ast.ClassDef) and node.name == "Parallel")
    configured, derived = {}, {}
    for node in declaration.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            try:
                configured[node.target.id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                configured[node.target.id] = None
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "Derived":
            fields = {item.arg: ast.literal_eval(item.value) for item in node.value.keywords}
            derived[node.targets[0].id] = SimpleNamespace(fn=fields.get("fn"), doc=fields.get("doc", ""))
    runtime = ast.parse((source_root / "runtime_context.py").read_text())
    names = {"_RANK_AND_WIDTH", "_WIDTH_AND_GROUP", "_UNREADABLE", "_validate_parallel",
             "ParallelContext", "derive_attn_tp_size", "derive_parallel_widths"}
    nodes = [node for node in runtime.body
             if (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names)
             or (isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in names
                                                     for target in node.targets))]
    namespace = {"contextmanager": contextmanager,
                 "_parallel_fields": lambda: set(configured) | set(derived),
                 "_parallel_config_leaves": lambda: set(configured),
                 "_derived_widths": lambda: derived}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "pinned_runtime_context_extract", "exec"), namespace)
    values = {**configured, **namespace["derive_parallel_widths"](
        tp_size=1, attn_dp_size=1, attn_cp_size=1, moe_ep_size=1, moe_dp_size=1,
        dcp_size=1, dcp_enabled=False)}
    parallel = namespace["ParallelContext"]()
    parallel._config = SimpleNamespace(_fields=values, **values)
    return parallel


class LocalTopologyTests(unittest.TestCase):
    def topology(self):
        tree = ast.parse(Path("serving/bench_workspace.py").read_text())
        assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == "LOCAL_EP8_TOPOLOGY"
                                  for target in node.targets))
        return ast.literal_eval(assignment.value)

    def test_original_partial_override_fails_real_validator(self):
        parallel = extracted_parallel_context()
        with self.assertRaisesRegex(ValueError, "parallel topology is inconsistent"):
            with parallel.override(tp_size=8):
                pass
        self.assertEqual(parallel.tp_size, 1)

    def test_complete_ep8_override_validates_without_process_groups(self):
        parallel = extracted_parallel_context()
        topology = self.topology()
        with parallel.override(**topology):
            self.assertEqual(parallel.tp_size, parallel.attn_tp_size * parallel.attn_dp_size * parallel.attn_cp_size)
            self.assertEqual(parallel.tp_size, parallel.moe_ep_size * parallel.moe_dp_size * parallel.moe_tp_size)
            self.assertEqual(parallel.moe_ep_rank * (256 // parallel.moe_ep_size), 64)
            for name in ("tp_group", "attn_tp_group", "moe_ep_group"):
                with self.assertRaises(RuntimeError):
                    getattr(parallel, name)
            with parallel.override(**topology):
                self.assertEqual(parallel.tp_size, 8)
        self.assertEqual(parallel.tp_size, 1)
        self.assertEqual(parallel.attn_tp_size, 1)
        self.assertEqual(parallel.moe_ep_size, 1)


class WorkspaceOwnershipTests(unittest.TestCase):
    def setUp(self):
        self.capture = False
        self.stream = SimpleNamespace(cuda_stream=11)
        self.device = SimpleNamespace(index=0)
        self.overlap = SimpleNamespace(enable_two_batch_overlap=False, enable_single_batch_overlap=False)
        self.disagg = SimpleNamespace(enable_pdmux=False)
        self.allocations = []
        def allocate(device, max_blocks_per_sm):
            result = object()
            self.allocations.append(result)
            return result
        fake_torch = SimpleNamespace(device=object, Tensor=object, cuda=SimpleNamespace(
            current_stream=lambda device: self.stream,
            is_current_stream_capturing=lambda: self.capture))
        namespace = {"torch": fake_torch}
        exec(textwrap.dedent(WORKSPACE_METHOD), namespace)
        self.layer = SimpleNamespace()
        self.call = lambda: namespace["_marlin_workspace"](self.layer, self.device)
        marlin = ModuleType("sglang.srt.layers.quantization.marlin_utils")
        marlin.marlin_make_workspace = allocate
        self.runtime = ModuleType("sglang.srt.runtime_context")
        self.runtime.get_exec = lambda: SimpleNamespace(overlap=self.overlap)
        self.runtime.get_disagg = lambda: self.disagg
        self.stack = ExitStack()
        self.stack.enter_context(patch.dict(sys.modules, {
            marlin.__name__: marlin, self.runtime.__name__: self.runtime,
        }))
        self.addCleanup(self.stack.close)

    def test_warmed_capture_and_stream_isolation(self):
        first = self.call()
        self.assertIs(first, self.call())
        self.capture = True
        self.assertIs(first, self.call())
        self.capture = False
        self.stream = SimpleNamespace(cuda_stream=12)
        second = self.call()
        self.assertIsNot(first, second)
        self.assertEqual(len(self.allocations), 2)

    def test_cold_capture_does_not_cache(self):
        self.capture = True
        self.assertIsNot(self.call(), self.call())
        self.assertFalse(hasattr(self.layer, "_marlin_workspace_cache"))

    def test_overlap_and_optout_are_private(self):
        for owner, name in ((self.overlap, "enable_two_batch_overlap"),
                            (self.overlap, "enable_single_batch_overlap"),
                            (self.disagg, "enable_pdmux")):
            setattr(owner, name, True)
            self.assertIsNot(self.call(), self.call())
            setattr(owner, name, False)
        self.layer._marlin_workspace_reuse = False
        self.assertIsNot(self.call(), self.call())

    def test_unpublished_runtime_is_private(self):
        def unpublished():
            raise ValueError("not published")
        self.runtime.get_exec = unpublished
        self.assertIsNot(self.call(), self.call())

    def test_generated_python_parses(self):
        for name, source in updates().items():
            if name.endswith(".py"):
                ast.parse(source, filename=name)
        ast.parse(Path("serving/bench_workspace.py").read_text())


class IndexedActivationTests(unittest.TestCase):
    def test_padded_local_suffix_visits_every_live_route_once(self):
        for count in (8, 56, 136, 1032):
            for block in (8, 16, 32, 48, 64):
                for mode in ("remote", "local", "mixed", "concentrated"):
                    ids = [(-1 if mode == "remote" else i % 32 if mode == "local"
                            else 0 if mode == "concentrated" and i % 2 else
                            i % 32 if mode == "mixed" and i % 8 == 0 else -1)
                           for i in range(count)]
                    table, prefix = [], 0
                    for expert in range(-1, 32):
                        rows = [i for i, value in enumerate(ids) if value == expert]
                        rows += [count] * (-len(rows) % block)
                        table.extend(rows)
                        if expert == -1:
                            prefix = len(table)
                    visits = Counter()
                    tasks = (len(table) - prefix) * 2
                    grid = min(count * 2, 132 * 8)
                    for cta in range(grid):
                        for task in range(cta, tasks, grid):
                            row = table[prefix + task // 2]
                            if row < count:
                                visits[(row, task % 2)] += 1
                    expected = Counter((i, half) for i, expert in enumerate(ids)
                                       if expert >= 0 for half in (0, 1))
                    self.assertEqual(visits, expected, (count, block, mode))

    def test_source_keeps_parent_arithmetic_and_waits_for_all_writes(self):
        source = build_s016.CUDA_SOURCE
        self.assertIn('#include "activation.cuh"', source)
        self.assertIn("apply_activation_f32<ActivationKind::kSiLU>(gate_f32) * up_f32", source)
        self.assertIn("extra_cuda_cflags=get_activation_cuda_cflags()", build_s016.PYTHON_SOURCE)
        self.assertLess(source.index("PDLWaitPrimary<kUsePDL>();"), source.index("__ldg("))
        self.assertLess(source.index("device::store_as<vec_t>"), source.index("__syncthreads();"))
        self.assertLess(source.index("__syncthreads();"), source.index("PDLTriggerSecondary<kUsePDL>();"))

    def test_generated_python_parses(self):
        for name, source in build_s016.updates().items():
            if name.endswith(".py"):
                ast.parse(source, filename=name)
        ast.parse(Path("serving/bench_indexed_silu.py").read_text())


if __name__ == "__main__":
    unittest.main()
