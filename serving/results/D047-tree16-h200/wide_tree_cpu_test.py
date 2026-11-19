"""CPU contracts for the opt-in fixed-width packed DFlash verifier."""

import ast
from contextlib import nullcontext
from enum import Enum, auto
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch


SOURCE = Path(os.environ["SPEC_TREE_SOURCE"]).resolve()
SPEC = SOURCE / "python/sglang/srt/speculative"
from serving import spec_tree_oracle


def load_source(name):
    spec = importlib.util.spec_from_file_location(name, SPEC / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


tree_module = load_source("dflash_tree")
config_module = load_source("dflash_tree_config")


def load_function(source, name, namespace, *, parent=None):
    path = SPEC / source
    module = ast.parse(path.read_text(), filename=str(path))
    body = module.body if parent is None else next(
        node.body for node in module.body
        if isinstance(node, ast.ClassDef) and node.name == parent
    )
    function = next(
        node for node in body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def request_paths(tree):
    paths = []
    for row, parent in enumerate(tree.parents.tolist()):
        paths.append(() if parent < 0 else paths[parent] + (tree.tokens[row].item(),))
    return paths


def fixtures():
    shape = (3, 7, 4)
    ids = torch.arange(84).view(shape) + 50
    scores = torch.randn((*shape, 4), generator=torch.Generator().manual_seed(13))
    scores[1] = 0
    scores[2, :, :, 0] = 30
    return ids, scores, torch.tensor([11, 21, 31])


def build_wide_tree():
    return tree_module.build_packed_tree(
        *fixtures(), total_rows=48, max_nodes_per_request=16, fixed_budget=True
    )


class WideTreeContracts(unittest.TestCase):
    def test_stock_and_shared_budget_settings_remain_available(self):
        with patch.dict(os.environ, {}, clear=True):
            stock = config_module.dflash_tree_config(8)
            self.assertFalse(stock.enabled)
            with patch.dict(os.environ, {"SGLANG_ENABLE_DFLASH_TREE": "1"}):
                legacy = config_module.dflash_tree_config(8)
                self.assertTrue(legacy.enabled)
                self.assertFalse(legacy.fixed_budget)
                self.assertEqual((legacy.max_nodes, legacy.copy_fraction), (32, 0.5))
                self.assertEqual(legacy.allocation_length, 64)

    def test_wide_settings_derive_disjoint_scratch_and_scheduler_headroom(self):
        with patch.dict(
            os.environ,
            {
                "SGLANG_ENABLE_DFLASH_WIDE_TREE": "1",
                "SGLANG_ENABLE_DFLASH_TREE": "1",
                "SGLANG_DFLASH_TREE_COPY_FRACTION": "1.0",
            },
            clear=True,
        ):
            config = config_module.dflash_tree_config(8)
            self.assertTrue(config.enabled)
            self.assertTrue(config.fixed_budget)
            self.assertEqual((config.max_nodes, config.copy_fraction), (16, 0))
            self.assertEqual(config.scratch_offset, 8)
            self.assertEqual(config.allocation_length, 24)
            self.assertEqual(config.allocation_reserve, 48)
            self.assertFalse(config.has_output_headroom(16))
            self.assertTrue(config.has_output_headroom(17))
            with self.assertRaisesRegex(ValueError, "draft width of 8"):
                config_module.dflash_tree_config(16)

    def test_every_request_gets_16_prefix_closed_rows_independently(self):
        ids, scores, anchors = fixtures()
        tree = build_wide_tree()
        paths = request_paths(tree)
        self.assertEqual(tree.indptr.tolist(), [0, 16, 32, 48])
        self.assertEqual(tree.max_depth, 7)
        for req in range(3):
            expected = spec_tree_oracle.build_tree(
                ids[req : req + 1].tolist(),
                scores[req : req + 1].tolist(),
                anchors[req : req + 1].tolist(),
                total_rows=16,
                max_nodes_per_request=16,
            )
            start, stop = (req * 16, (req + 1) * 16)
            self.assertEqual(paths[start:stop], expected["paths"])
            self.assertEqual(tree.owners[start:stop].tolist(), [req] * 16)
            self.assertEqual(tree.tokens[start].item(), anchors[req].item())

    def test_greedy_branch_commit_preserves_eight_token_output_stride(self):
        tree = build_wide_tree()
        prefixes = torch.tensor([2, 9, 21])
        request_map = torch.arange(3 * 64).reshape(3, 64) + 100
        scratch_offsets = torch.arange(16).expand(3, -1) + prefixes[:, None] + 8
        scratch = request_map.gather(1, scratch_offsets).flatten()
        predictions = torch.full_like(tree.tokens, 777)
        for req, length in enumerate((1, 3, 8)):
            root = req * 16
            end = next(
                row
                for row in range(root, root + 16)
                if tree.depths[row] == length - 1
            )
            ancestors = tree.ancestors[end, :length]
            predictions[ancestors[:-1]] = tree.tokens[ancestors[1:]]
        acceptance = tree_module.accept_tree_greedy(tree, predictions)
        self.assertEqual(acceptance.tokens.shape, (3, 8))
        self.assertEqual(acceptance.lengths.tolist(), [1, 3, 8])
        for req, length in enumerate(acceptance.lengths.tolist()):
            self.assertEqual(acceptance.tokens[req, length - 1].item(), 777)
        src, dst, valid = tree_module.packed_commit_locations(
            tree, acceptance, scratch, request_map, prefixes
        )
        self.assertTrue(set(src[valid].tolist()).isdisjoint(dst[valid].tolist()))
        self.assertEqual(dst[valid].tolist(), [
            request_map[req, pos].item()
            for req, count in enumerate((1, 3, 8))
            for pos in range(prefixes[req], prefixes[req] + count)
        ])
        full = tree_module.tree_attention_metadata(tree, prefixes, request_map, scratch)
        swa = tree_module.tree_attention_metadata(
            tree, prefixes, request_map + 1000, scratch + 1000, window=4
        )
        for row, req in enumerate(tree.owners.tolist()):
            count = tree.depths[row].item() + 1
            ancestors = tree.ancestors[row, :count]
            expected = scratch[ancestors].tolist()
            self.assertEqual(full["ancestor_page_table"][row, :count].tolist(), expected)
            prefix = request_map[req, :prefixes[req]].tolist()
            window = (prefix + expected)[-4:]
            self.assertEqual(
                swa["page_table"][row, :len(window)].tolist(),
                [slot + 1000 for slot in window],
            )

    def test_decode_preparer_uses_wide_reserve(self):
        class AllocationReached(Exception):
            pass

        def allocation_lengths(reqs, *, reserve, page_size):
            self.assertEqual(len(reqs), 1)
            self.assertEqual(reserve, 48)
            self.assertEqual(page_size, 1)
            raise AllocationReached

        prepare = load_function(
            "dflash_info_v2.py", "prepare_for_decode",
            {
                "ScheduleBatch": SimpleNamespace,
                "get_spec": lambda: SimpleNamespace(speculative_num_draft_tokens=8),
                "torch": torch,
                "_get_overlap_plan_stream": lambda device: (None, nullcontext()),
                "page_aligned_decode_alloc_lens": allocation_lengths,
            },
            parent="DFlashDraftInputV2",
        )
        draft_input = SimpleNamespace(
            _ensure_prepare_length_buffers=lambda *_: None,
            **{
                f"_prepare_{name}_buf": torch.empty((1,), dtype=torch.int64)
                for name in (
                    "batch_seq_lens_cpu", "cur_kv_lens_cpu", "nxt_kv_lens_cpu",
                    "cur_kv_lens_gpu", "nxt_kv_lens_gpu",
                )
            },
        )
        batch = SimpleNamespace(
            device="cpu", batch_size=lambda: 1, maybe_evict_swa=lambda: None,
            reqs=[object()], token_to_kv_pool_allocator=SimpleNamespace(page_size=1),
        )
        with (
            patch.dict(os.environ, {"SGLANG_ENABLE_DFLASH_WIDE_TREE": "1"}, clear=True),
            patch.dict(sys.modules, {
                "sglang.srt.speculative.dflash_tree_config": config_module,
            }),
            self.assertRaises(AllocationReached),
        ):
            prepare(draft_input, batch)

    def test_worker_verifies_16_rows_and_publishes_8_with_full_and_swa_moves(self):
        ids, scores, anchors = fixtures()
        prefixes = torch.tensor([2, 9, 21])
        request_slots = torch.tensor([2, 0, 1])
        table = torch.arange(3 * 64, dtype=torch.int32).reshape(3, 64) + 100
        moves, published, materialized = [], [], []

        class IdSpaceKind(Enum):
            FULL = auto()
            SLIDING_WINDOW = auto()

        class Plan(SimpleNamespace):
            def write_ids(self, translator, *, kind):
                return self.write_virtual.long() + kind.value * 1000

        class VerifyInput(SimpleNamespace):
            def prepare_for_verify(self, batch, target_worker):
                self.num_actual_rows = batch.out_cache_loc.numel()
                return self, False

        def forward_target(*, batch, forward_batch, **kwargs):
            self.assertIsNone(batch)
            self.assertEqual(forward_batch.draft_token_num, 16)
            self.assertEqual(forward_batch.num_actual_rows, 48)
            packed_tree = forward_batch.packed_tree
            self.assertEqual(packed_tree.indptr.tolist(), [0, 16, 32, 48])
            predictions = torch.full_like(packed_tree.tokens, 210)
            for req, length in enumerate((1, 3, 8)):
                start, stop = (req * 16, (req + 1) * 16)
                leaf = next(
                    row for row in range(start, stop)
                    if packed_tree.depths[row] == length - 1
                )
                inputs = packed_tree.ancestors[leaf, :length]
                predictions[inputs[:-1]] = packed_tree.tokens[inputs[1:]]
            logits = torch.full((48, 256), -1.0)
            logits.scatter_(1, predictions[:, None], 1.0)
            return SimpleNamespace(
                logits_output=SimpleNamespace(
                    next_token_logits=logits,
                    hidden_states=torch.arange(48).reshape(48, 1),
                ),
                routed_experts_output=None,
                indexer_topk_output=None,
            )

        namespace = {
            "torch": torch,
            "IdSpaceKind": IdSpaceKind,
            "DFlashVerifyInput": VerifyInput,
            "GenerationBatchResult": SimpleNamespace,
            "SpecTpSyncSite": SimpleNamespace(DFLASH_ACCEPT_GREEDY=None),
            "CaptureHiddenMode": SimpleNamespace(FULL=None),
        }
        source = "dflash_worker_v2.py"
        for helper in ("_tree_commit_rows", "_move_tree_target_kv"):
            load_function(source, helper, namespace)
        worker_forward = load_function(
            source, "_forward_tree_verify", namespace, parent="DFlashWorkerV2"
        )
        pool = SimpleNamespace(
            full_kv_pool=SimpleNamespace(move_kv_cache=lambda dst, src: moves.append((dst, src))),
            swa_kv_pool=SimpleNamespace(move_kv_cache=lambda dst, src: moves.append((dst, src))),
        )
        translator = SimpleNamespace(plan=lambda **kwargs: Plan(**kwargs))
        worker = SimpleNamespace(
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    kv_index_translator=translator,
                    req_to_token_pool=SimpleNamespace(req_to_token=table),
                    token_to_kv_pool=pool,
                ),
                forward_batch_generation=forward_target,
            ),
            block_size=8, device="cpu", _target_tp_rank=1,
            _tree_candidate_ids=ids,
            _tree_scores=scores,
            _logged_wide_tree_verify=False,
            _target_logits_processor=None,
            _tp_sync=SimpleNamespace(sync=lambda *_: None),
            _draft_write_ids=lambda plan: plan.write_ids(translator, kind=IdSpaceKind.FULL),
            _append_target_hidden_to_draft_kv_by_loc=lambda **kw: materialized.append(kw),
            _make_next_draft_input_decode=lambda **kw: SimpleNamespace(**kw),
        )
        batch = SimpleNamespace(
            reqs=[object()] * 3, req_pool_indices=request_slots, seq_lens_cpu=prefixes
        )
        with patch.dict(os.environ, {"SGLANG_ENABLE_DFLASH_WIDE_TREE": "1"}, clear=True):
            worker._tree_config = config_module.dflash_tree_config(8)
        with (
            patch.dict(sys.modules, {"sglang.srt.speculative.dflash_tree": tree_module}),
            patch.object(tree_module.PackedDraftTree, "to_ragged_layout", return_value=None),
        ):
            result = worker_forward(
                worker, batch=batch, draft_input=None, anchors=anchors,
                prefix_lens=prefixes, on_publish=published.append,
            )
        expected_destination = table[request_slots[:, None], prefixes[:, None] + torch.arange(8)]
        expected_scratch = table[request_slots[:, None], prefixes[:, None] + 8 + torch.arange(16)]
        self.assertEqual(len(moves), 2)
        for (destination, source), kind in zip(moves, IdSpaceKind):
            self.assertEqual(destination.tolist(), (expected_destination.flatten() + kind.value * 1000).tolist())
            self.assertTrue(set(source.tolist()) <= set((expected_scratch.flatten() + kind.value * 1000).tolist()))
            self.assertTrue(set(source.tolist()).isdisjoint(destination.tolist()))
        self.assertEqual(batch.out_cache_loc.tolist(), [*expected_scratch.flatten().tolist(), *expected_destination.flatten().tolist()])
        self.assertEqual(result.next_token_ids.numel(), 24)
        self.assertEqual(result.speculative_num_draft_tokens, 8)
        self.assertEqual(result.accept_lens.tolist(), [1, 3, 8])
        self.assertEqual(result.next_draft_input.bonus_tokens.tolist(), [210] * 3)
        self.assertEqual(published[0].tolist(), [3, 12, 29])
        self.assertEqual(materialized[0]["commit_lens"].tolist(), [1, 3, 8])
        self.assertEqual(materialized[0]["target_hidden"].shape, (24, 1))


if __name__ == "__main__":
    unittest.main()
