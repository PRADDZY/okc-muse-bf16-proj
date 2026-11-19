"""Paired H200 diagnostic for DFlash target attention and tree KV commits."""

import argparse
import json
from pathlib import Path
import statistics
import time

import torch

from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
from sglang.srt.mem_cache.memory_pool import move_kv_cache_native
from sglang.srt.speculative import dflash_tree


BASE_WIDTH = 8
TREE_WIDTH = 16
Q_HEADS, KV_HEADS, HEAD_DIM = 16, 2, 64
FULL_LAYERS, SWA_LAYERS = 16, 46
WINDOW = 2048
FP8 = torch.float8_e4m3fn


def repeated_rows(rows, shape):
    return torch.randn((rows, *shape), device="cuda", dtype=torch.bfloat16).to(FP8)


def layer_bank(batch, prefix, count):
    stride = prefix + BASE_WIDTH + TREE_WIDTH
    pair_shape = (1, KV_HEADS, HEAD_DIM)
    keys = [repeated_rows(batch * stride, pair_shape) for _ in range(count)]
    values = [repeated_rows(batch * stride, pair_shape) for _ in range(count)]
    table = torch.arange(batch * stride, device="cuda").view(batch, stride)
    return keys, values, table


def graph_call(operation):
    operation()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        operation()
    return graph.replay


def elapsed_ms(operation):
    start = time.perf_counter()
    operation()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000


def compare_attention(tree, query, cache, metadata, scale, *, window):
    """Compare each packed row to a separate FA3 call with exactly its ancestors."""
    keys, values, table = cache
    count = table.shape[1] - BASE_WIDTH - TREE_WIDTH
    ids = table[:, count + BASE_WIDTH:].flatten()
    row_tables = []
    for row, request in enumerate(tree.owners.tolist()):
        ancestor_rows = tree.ancestors[row]
        context = torch.cat((table[request, :count], ids[ancestor_rows[ancestor_rows >= 0]]))
        row_tables.append(context[-WINDOW:] if window else context)
    lengths = torch.tensor([len(row) for row in row_tables], device="cuda", dtype=torch.int32)
    page_table = torch.nn.utils.rnn.pad_sequence(row_tables, batch_first=True).int()
    rows = query.shape[0]
    qstart = torch.arange(rows + 1, device="cuda", dtype=torch.int32)
    row_scale = scale[tree.owners]
    reference = flash_attn_with_kvcache(
        query, keys[0], values[0], page_table=page_table, cache_seqlens=lengths,
        cu_seqlens_q=qstart, max_seqlen_q=1, softmax_scale=HEAD_DIM ** -0.5,
        q_descale=row_scale, k_descale=row_scale, v_descale=row_scale,
    )
    actual = dflash_tree.flash_attention_tree(
        query, keys[0], values[0], tree, metadata, softmax_scale=HEAD_DIM ** -0.5,
        q_descale=scale, k_descale=scale, v_descale=scale,
    )
    actual, reference = actual.float(), reference.float()
    relative = ((actual - reference).norm() / reference.norm()).item()
    # The FP8 cascade can round probabilities differently from a single call.
    # Compare a sample to dense FP32 so the report distinguishes mask errors
    # from the precision of either FA3 path.
    dense_errors = []
    for row in range(min(4, rows)):
        visible = row_tables[row]
        key = keys[0].view(torch.uint8)[visible].view(FP8).float().squeeze(1)
        value = values[0].view(torch.uint8)[visible].view(FP8).float().squeeze(1)
        key = key.repeat_interleave(Q_HEADS // KV_HEADS, dim=1)
        value = value.repeat_interleave(Q_HEADS // KV_HEADS, dim=1)
        weights = torch.einsum("hd,thd->ht", query[row].float(), key) * HEAD_DIM ** -0.5
        dense = torch.einsum("ht,thd->hd", weights.softmax(-1), value)
        dense_errors.append({
            "single_call_relative": ((reference[row] - dense).norm() / dense.norm()).item(),
            "tree_relative": ((actual[row] - dense).norm() / dense.norm()).item(),
        })
    return {"relative_to_single_call": relative, "dense_sample": dense_errors, "passed": relative < 0.02}


def compare_load(batch, prefix, pairs):
    banks = (layer_bank(batch, prefix, FULL_LAYERS), layer_bank(batch, WINDOW, SWA_LAYERS))
    base_q = repeated_rows(batch * BASE_WIDTH, (Q_HEADS, HEAD_DIM))
    tree_q = repeated_rows(batch * TREE_WIDTH, (Q_HEADS, HEAD_DIM))
    qstart = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * BASE_WIDTH
    scale = torch.ones((batch, KV_HEADS), device="cuda", dtype=torch.float32)
    ids = torch.arange(7 * 16, device="cuda").view(1, 7, 16).expand(batch, -1, -1)
    scores = torch.randn(batch, 7, 16, 16, device="cuda")
    anchors = torch.arange(batch, device="cuda") + 1000
    scratch = []
    ordinary = []
    for (keys, values, table), window in zip(banks, (None, WINDOW)):
        n = table.shape[1] - BASE_WIDTH - TREE_WIDTH
        lens = torch.full((batch,), n, device="cuda", dtype=torch.int32)
        scratch.append((keys, values, table, lens, table[:, n + BASE_WIDTH:].flatten(), window))
        ordinary.append((keys, values, table[:, :n + BASE_WIDTH].int(), lens + BASE_WIDTH, window))

    def baseline():
        for keys, values, table, lengths, window in ordinary:
            for key, value in zip(keys, values):
                flash_attn_with_kvcache(
                    base_q, key, value, page_table=table, cache_seqlens=lengths,
                    cu_seqlens_q=qstart, max_seqlen_q=BASE_WIDTH, causal=True,
                    window_size=(-1, -1) if window is None else (window - 1, 0),
                    softmax_scale=HEAD_DIM ** -0.5,
                    q_descale=scale, k_descale=scale, v_descale=scale,
                )

    def build():
        return dflash_tree.build_packed_tree(
            ids, scores, anchors, total_rows=batch * TREE_WIDTH,
            max_nodes_per_request=TREE_WIDTH, fixed_budget=True,
        )

    tree = build()
    if not (tree.lengths == TREE_WIDTH).all().item():
        raise AssertionError("Unexpected verifier row allocation")
    errors = []
    for keys, values, table, lengths, places, window in scratch:
        metadata = dflash_tree.tree_attention_metadata(tree, lengths, table, places, window=window)
        errors.append(compare_attention(tree, tree_q, (keys, values, table), metadata, scale, window=window))
    # Synthetic predictions traverse a real branch in every request. Generate
    # them before timing since the logits projection is outside this diagnostic.
    rows = torch.arange(tree.tokens.numel(), device="cuda")
    first_child = torch.where(
        tree.parents[None, :] == rows[:, None], rows[None, :], rows.numel()
    ).min(dim=1).values
    predictions = torch.where(
        first_child < rows.numel(), tree.tokens[first_child.clamp_max(rows.numel() - 1)], -1
    )
    copy_banks = []
    for keys, values, table, _, places, _ in scratch:
        n = table.shape[1] - BASE_WIDTH - TREE_WIDTH
        copy_banks.append((
            [key.view(torch.uint8).squeeze(1) for key in keys],
            [value.view(torch.uint8).squeeze(1) for value in values],
            table[:, n:n + BASE_WIDTH].flatten(),
            places,
        ))

    def accepted_rows(tree):
        acceptance = dflash_tree.accept_tree_greedy(tree, predictions)
        return torch.where(acceptance.valid, acceptance.accepted_rows, tree.indptr[:-1, None]).long()

    def candidate():
        tree = build()
        for keys, values, table, lengths, places, window in scratch:
            metadata = dflash_tree.tree_attention_metadata(tree, lengths, table, places, window=window)
            for key, value in zip(keys, values):
                dflash_tree.flash_attention_tree(
                    tree_q, key, value, tree, metadata, softmax_scale=HEAD_DIM ** -0.5,
                    q_descale=scale, k_descale=scale, v_descale=scale,
                )
        accepted = accepted_rows(tree)
        for keys, values, destinations, places in copy_banks:
            move_kv_cache_native(keys, values, destinations, places[accepted].flatten())

    replay = graph_call(baseline)
    for _ in range(3):
        candidate()
    accepted = accepted_rows(tree)
    for keys, values, destinations, places in copy_banks:
        sources = places[accepted].flatten()
        if any(not torch.equal(layer[destinations], layer[sources]) for layer in keys + values):
            raise AssertionError("Tree KV commit changed the selected cache bytes")
    torch.cuda.synchronize()
    measurements = []
    for i in range(pairs):
        if i % 2:
            wide, stock = elapsed_ms(candidate), elapsed_ms(replay)
        else:
            stock, wide = elapsed_ms(replay), elapsed_ms(candidate)
        measurements.append((stock, wide))
    return {
        "batch": batch, "prefix": prefix, "attention_correctness": errors,
        "stock_graph_ms": statistics.median(s for s, _ in measurements),
        "tree_eager_ms": statistics.median(t for _, t in measurements),
        "paired_difference_ms": statistics.median(t - s for s, t in measurements),
        "pairs_ms": measurements,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1301)
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--prefix", type=int, default=74160)
    args = parser.parse_args()
    device = torch.cuda.get_device_name()
    if "H200" not in device:
        raise RuntimeError(f"Expected H200, got {device}")
    torch.manual_seed(args.seed)
    report = {"device": device, "seed": args.seed, "cases": []}
    with torch.inference_mode():
        for batch in (1, 4, 16, 32):
            case = compare_load(batch, args.prefix, args.pairs)
            report["cases"].append(case)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(case), flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
