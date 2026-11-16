"""CPU-only independent attention-domain and immutable-candidate contracts."""
import ast
from contextlib import contextmanager
from functools import cache
import hashlib
import json
from pathlib import Path
import random
import shlex
import subprocess
import tempfile
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).parent
PINNED_BASE = "297e54fd105e974cdf401e5b4d20253a22c16f90"


@cache
def pinned_bytes(path):
    """Git object bytes match the Linux image, independent of checkout CRLF/edits."""
    return subprocess.check_output(["git", "-C", str(ROOT / "sglang"),
                                    "show", PINNED_BASE + ":" + path])


def oracles():
    path = ROOT / "bench_draft_window.py"
    tree = ast.parse(path.read_text())
    names = {"compact_layout", "attended_physical_ids", "certified_compact_row",
             "configure_window_worker", "attest_flags", "PreparedReplay"}
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    window_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "WindowCase")
    nodes.append(next(node for node in window_class.body if isinstance(node, ast.FunctionDef) and node.name == "prepare"))
    scope = {"BLOCK": 8, "json": json, "hashlib": hashlib, "shlex": shlex}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
    return scope


ORACLE = oracles()


class DraftWindowTests(unittest.TestCase):
    def test_each_worker_consumes_resolved_runtime_and_restores_context(self):
        active = SimpleNamespace(speculative_draft_window_size="outer")
        requests, reads = [], []

        @contextmanager
        def override(**fields):
            requests.append(fields)
            previous = active.speculative_draft_window_size
            active.speculative_draft_window_size = fields["speculative_draft_window_size"]
            try:
                yield
            finally:
                active.speculative_draft_window_size = previous

        def get_spec():
            reads.append(active.speculative_draft_window_size)
            return active

        runtime = SimpleNamespace(get_context=lambda: SimpleNamespace(override_server_args=override),
                                  get_spec=get_spec)
        for window in (None, 2048, 1024):
            worker = SimpleNamespace()
            record = ORACLE["configure_window_worker"](worker, runtime, window)
            self.assertEqual(worker.draft_window_size, window)
            self.assertEqual(worker.use_compact_draft_cache, window is not None)
            self.assertEqual(record["resolved_window"], window)
            self.assertEqual(active.speculative_draft_window_size, "outer")
        self.assertEqual(reads, [None, 2048, 1024])
        self.assertEqual([entry["speculative_algorithm"] for entry in requests], ["DFLASH"] * 3)
        # The pinned production constructor must still consume these exact fields.
        source = pinned_bytes("python/sglang/srt/speculative/dflash_worker_v2.py").decode()
        self.assertIn("self.draft_window_size: Optional[int] = get_spec().speculative_draft_window_size", source)
        self.assertIn("self.use_compact_draft_cache = self.draft_window_size is not None", source)

    def test_prepare_branches_on_resolved_worker_flag_not_arm_index(self):
        events = []

        class HostLengths:
            def __init__(self):
                self.value = 0
            def copy_(self, value):
                self.value = value
            def add_(self, value):
                self.value += value
            def sum(self):
                return SimpleNamespace(item=lambda: self.value)

        def bound(**kwargs):
            events.append("host_bound")
            kwargs["out"].value = 2048

        compact = SimpleNamespace(use_compact_draft_cache=True,
            _compute_compact_draft_seq_lens=lambda prefix: "compact_lengths",
            _fill_compact_seq_lens_cpu_bound=bound,
            _rebuild_compact_draft_cache=lambda **kwargs: events.append("rebuild"))
        parent = SimpleNamespace(use_compact_draft_cache=False)
        forwards = [SimpleNamespace(seq_lens_cpu=HostLengths()) for _ in range(2)]
        backend = SimpleNamespace(init_forward_metadata_out_graph=lambda fb, **kwargs:
                                  events.append(("metadata", fb.seq_lens, kwargs["in_capture"])))
        fixture = SimpleNamespace(workers=[compact, parent], forwards=forwards,
            backends=[backend, backend], prefix="absolute_lengths", host_bound=8192,
            req="requests", verify="physical_writes", batch=1)
        ORACLE["prepare"](fixture, 0)
        self.assertEqual(events, ["host_bound", "rebuild", ("metadata", "compact_lengths", False)])
        events.clear()
        ORACLE["prepare"](fixture, 1)
        self.assertEqual(events, [("metadata", "absolute_lengths", False)])
        self.assertEqual(forwards[1].seq_lens_sum, 8200)

    def test_every_replay_prepares_current_inputs_before_model_graph(self):
        events, current = [], [2047]
        fixture = SimpleNamespace(prepare=lambda side: events.append(("prepare", side, current[0])))
        graph = SimpleNamespace(replay=lambda: events.append(("model", current[0])))
        replay = ORACLE["PreparedReplay"](fixture, 1, graph)
        replay.replay()
        current[0] = 2049
        replay.replay()
        self.assertEqual(events, [("prepare", 1, 2047), ("model", 2047),
                                  ("prepare", 1, 2049), ("model", 2049)])

    def test_boundaries_preserve_every_attended_physical_id(self):
        rng = random.Random(1301)
        for prefix in (0, 1, 2047, 2048, 2049, 2055, 4096, 8192, 65536):
            row = list(range(prefix + 8))
            rng.shuffle(row)
            compact, start, count = ORACLE["certified_compact_row"](row, prefix, row[prefix:])
            self.assertEqual(start + count, prefix)
            for query in range(8):
                self.assertEqual(ORACLE["attended_physical_ids"](row, prefix, query),
                                 ORACLE["attended_physical_ids"](compact, count, query))

    def test_page_alignment_preserves_domain_and_host_envelope(self):
        for page in (1, 16, 128):
            for prefix in range(2020, 2330):
                row = list(range(prefix + 8))
                compact, start, count = ORACLE["certified_compact_row"](row, prefix, row[prefix:], page=page)
                self.assertEqual(start % page, 0)
                self.assertLessEqual(count, min(prefix, 2048 + (page if page > 1 else 0)))
                for query in (0, 7):
                    self.assertEqual(ORACLE["attended_physical_ids"](row, prefix, query),
                                     ORACLE["attended_physical_ids"](compact, count, query))

    def test_shorter_window_and_rebased_query_are_detectable(self):
        prefix = 8192
        row = list(range(prefix + 8))
        compact, _, count = ORACLE["certified_compact_row"](row, prefix, row[prefix:], window=1024)
        self.assertNotEqual(ORACLE["attended_physical_ids"](row, prefix, 0),
                            ORACLE["attended_physical_ids"](compact, count, 0))
        self.assertNotEqual(list(range(2048, 2056)), list(range(prefix, prefix + 8)))

    def test_rebuild_replaces_rejected_and_prefix_hit_snapshots(self):
        row = [100000 + i for i in range(9000)]
        previous = None
        for prefix in (2047, 2048, 2055, 2050, 8192, 128):
            block = row[prefix:prefix + 8]
            compact, start, count = ORACLE["certified_compact_row"](row, prefix, block)
            self.assertEqual(compact[count:], block)
            self.assertEqual(compact[:count], row[start:prefix])
            if previous is not None:
                self.assertNotEqual(previous, compact)
            previous = compact

    def test_candidate_keeps_parent_source_and_existing_flag(self):
        directory = ROOT / "candidates/S025-draft-window"
        parent = ROOT / "candidates/S007-map-norm-prefix"
        patch = (directory / "patch.diff").read_bytes()
        self.assertEqual(patch, (parent / "patch.diff").read_bytes())
        manifest = json.loads((directory / "manifest.json").read_text())
        self.assertEqual(hashlib.sha256(patch).hexdigest(), manifest["patch_sha256"])
        self.assertEqual((directory / "flags").read_text().strip(), "--speculative-draft-window-size 2048")
        self.assertEqual(ORACLE["attest_flags"](directory)["requested_window"], 2048)
        self.assertEqual(manifest["changed_from_parent"], [])
        self.assertFalse(manifest["promotion_eligible"])
        for name, digest in manifest["harness_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest)

    def test_reference_hashes_attest_exact_pinned_git_blobs(self):
        manifest = json.loads((ROOT / "candidates/S025-draft-window/manifest.json").read_text())
        self.assertEqual(manifest["base"], PINNED_BASE)
        references = manifest["benchmark_reference_files"]
        self.assertEqual(len(references), 14)
        self.assertEqual(len({item["path"] for item in references}), 14)
        for item in references:
            with self.subTest(path=item["path"]):
                raw = pinned_bytes(item["path"])
                self.assertEqual(hashlib.sha256(raw).hexdigest(), item["stock_sha256"])
                # A CRLF checkout hash must not substitute for the image's blob hash.
                self.assertNotEqual(hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest(),
                                    item["stock_sha256"])
        policy = manifest["numerical_policy_source"]
        self.assertEqual(hashlib.sha256(pinned_bytes(policy["path"])).hexdigest(), policy["sha256"])

    def test_s007_reconstruction_preserves_every_benchmark_reference(self):
        directory = ROOT / "candidates/S025-draft-window"
        manifest = json.loads((directory / "manifest.json").read_text())
        parent = ROOT / "candidates/S007-map-norm-prefix"
        parent_manifest = json.loads((parent / "manifest.json").read_text())
        paths = {item["path"] for item in manifest["benchmark_reference_files"]}
        paths.update(item["path"] for item in parent_manifest["files"] if item["stock_sha256"])
        with tempfile.TemporaryDirectory(prefix="okc-s025-pinned-reference-") as temporary:
            reference = Path(temporary)
            for path in paths:
                target = reference / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(pinned_bytes(path))
            subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "-"],
                           input=(parent / "patch.diff").read_bytes(), cwd=reference,
                           check=True, capture_output=True)
            for item in manifest["benchmark_reference_files"]:
                with self.subTest(path=item["path"]):
                    self.assertEqual((reference / item["path"]).read_bytes(), pinned_bytes(item["path"]))
            for item in parent_manifest["files"]:
                self.assertEqual(hashlib.sha256((reference / item["path"]).read_bytes()).hexdigest(),
                                 item["candidate_sha256"])

    def test_fixture_all_five_layers_have_native_window(self):
        config = json.loads((ROOT / "snapshots/draft-config-46c90f4.raw.json").read_text())
        self.assertEqual(config["layer_types"], ["sliding_attention"] * 5)
        self.assertEqual(config["sliding_window"], 2048)
        self.assertFalse(config["is_causal"])

    def test_graph_context_capacity_matches_pinned_launch(self):
        contract = json.loads((ROOT / "snapshots/contract.json").read_text())
        args = contract["contract"]["launch"]["args"]
        capacity = int(args[args.index("--context-length") + 1])
        tree = ast.parse((ROOT / "bench_draft_window.py").read_text())
        configured = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == "CONTEXT_CAPACITY"
                                  for target in node.targets))
        self.assertEqual(ast.literal_eval(configured), capacity)
        manifest = json.loads((ROOT / "candidates/S025-draft-window/manifest.json").read_text())
        reference = manifest["launch_contract_source"]
        self.assertEqual(reference["context_length"], capacity)
        self.assertEqual(hashlib.sha256((ROOT / reference["path"]).read_bytes()).hexdigest(), reference["sha256"])

    def test_invalid_geometry_rejected(self):
        for args in ((-1, 2048, 1), (1, 0, 1), (1, 2048, 0)):
            with self.assertRaises(ValueError):
                ORACLE["compact_layout"](*args)


if __name__ == "__main__":
    unittest.main()
