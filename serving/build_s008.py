"""Export S008 from the pinned checkout; never modify that checkout."""
import argparse
from pathlib import Path

from serving import build_candidates as build


KERNEL = "python/sglang/kernels/ops/speculative/dflash.py"
MODEL = "python/sglang/srt/models/dflash.py"
WORKER = "python/sglang/srt/speculative/dflash_worker_v2.py"


def updates():
    kernel = build.stock(KERNEL)
    kernel = build.replace_once(kernel, """    tokens_ptr,
    q_ptr,
    slots: tl.constexpr,
    top_k: tl.constexpr,
):""", """    tokens_ptr,
    q_ptr,
    candidate_out_ptr,
    slots: tl.constexpr,
    top_k: tl.constexpr,
    COPY_CANDIDATES: tl.constexpr,
):""")
    kernel = build.replace_once(kernel, """        tl.store(q_ptr + base + offsets, probabilities)
        tl.store(tokens_ptr + row * slots + slot, tl.load(candidate_ptr + base + index))""", """        tl.store(q_ptr + base + offsets, probabilities)
        if COPY_CANDIDATES:
            candidates = tl.load(candidate_ptr + base + offsets)
            tl.store(candidate_out_ptr + base + offsets, candidates)
        tl.store(tokens_ptr + row * slots + slot, tl.load(candidate_ptr + base + index))""")
    before = "\ndef selector_walk_triton(\n"
    validation = '''
def _validate_selector_outputs(
    candidate_ids, scores, uniforms, temperatures, greedy_mask,
    tokens_out, q_out, candidate_ids_out,
):
    """Optional outputs must be contiguous, correctly typed and non-aliasing."""
    if tokens_out is None and q_out is None and candidate_ids_out is None:
        return
    batch, slots, top_k = candidate_ids.shape
    inputs = (candidate_ids, scores, uniforms, temperatures, greedy_mask)
    used_storage = {tensor.untyped_storage().data_ptr() for tensor in inputs}
    outputs = (
        (tokens_out, (batch, slots), torch.int64, "tokens_out"),
        (q_out, (batch, slots, top_k), torch.float32, "q_out"),
        (candidate_ids_out, tuple(candidate_ids.shape), candidate_ids.dtype,
         "candidate_ids_out"),
    )
    for output, shape, dtype, name in outputs:
        if output is None:
            continue
        if (output.shape != shape or output.dtype != dtype
                or output.device != scores.device or not output.is_contiguous()):
            raise ValueError(f"Invalid {name}: expected contiguous {shape} {dtype} on {scores.device}")
        storage = output.untyped_storage().data_ptr()
        if output.numel() and storage in used_storage:
            raise ValueError(f"{name} must not alias selector inputs or other outputs")
        used_storage.add(storage)


def selector_walk_triton(
'''
    kernel = build.replace_once(kernel, before, validation)
    kernel = build.replace_once(kernel, """    greedy_mask,
):
    batch, slots, top_k = candidate_ids.shape
    tokens = torch.empty((batch, slots), dtype=torch.int64, device=scores.device)
    q_rows = torch.empty(
        (batch, slots, top_k), dtype=torch.float32, device=scores.device
    )""", """    greedy_mask,
    tokens_out=None,
    q_out=None,
    candidate_ids_out=None,
):
    _validate_selector_outputs(
        candidate_ids, scores, uniforms, temperatures, greedy_mask,
        tokens_out, q_out, candidate_ids_out,
    )
    batch, slots, top_k = candidate_ids.shape
    tokens = tokens_out if tokens_out is not None else torch.empty(
        (batch, slots), dtype=torch.int64, device=scores.device
    )
    q_rows = q_out if q_out is not None else torch.empty(
        (batch, slots, top_k), dtype=torch.float32, device=scores.device
    )""")
    kernel = build.replace_once(kernel, """        tokens,
        q_rows,
        slots=slots,
        top_k=top_k,
        num_warps=1,""", """        tokens,
        q_rows,
        candidate_ids if candidate_ids_out is None else candidate_ids_out,
        slots=slots,
        top_k=top_k,
        COPY_CANDIDATES=candidate_ids_out is not None,
        num_warps=1,""")

    model = build.stock(MODEL)
    model = build.replace_once(model,
        "from sglang.kernels.ops.speculative.dflash import selector_walk_triton",
        "from sglang.kernels.ops.speculative.dflash import (\n"
        "    _validate_selector_outputs,\n    selector_walk_triton,\n)")
    model = build.replace_once(model, """        greedy_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:""", """        greedy_mask: torch.Tensor,
        tokens_out: Optional[torch.Tensor] = None,
        q_out: Optional[torch.Tensor] = None,
        candidate_ids_out: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:""")
    model = build.replace_once(model, """                greedy_mask=greedy_mask,
            )
        top_k = self.top_k""", """                greedy_mask=greedy_mask,
                tokens_out=tokens_out,
                q_out=q_out,
                candidate_ids_out=candidate_ids_out,
            )
        _validate_selector_outputs(
            candidate_ids, scores, uniforms, temperatures, greedy_mask,
            tokens_out, q_out, candidate_ids_out,
        )
        top_k = self.top_k""")
    model = build.replace_once(model, """        return tokens, q_rows


class DFlash2DraftModel""", """        if tokens_out is not None:
            tokens_out.copy_(tokens)
            tokens = tokens_out
        if q_out is not None:
            q_out.copy_(q_rows)
            q_rows = q_out
        if candidate_ids_out is not None:
            candidate_ids_out.copy_(candidate_ids)
        return tokens, q_rows


class DFlash2DraftModel""")

    worker = build.stock(WORKER)
    worker = build.replace_once(worker, """        tokens, q_rows = self.selector.sample_path(
            candidate_ids=candidate_ids,
            scores=scores,
            uniforms=self.uniforms[:bs].uniform_(),
            temperatures=self.temperatures[:bs],
            greedy_mask=self.greedy_mask[:bs],
        )
        self.out[: tokens.numel()].copy_(tokens.reshape(-1))
        self.candidate_out[:bs].copy_(candidate_ids)
        self.q_out[:bs].copy_(q_rows)""", """        self.selector.sample_path(
            candidate_ids=candidate_ids,
            scores=scores,
            uniforms=self.uniforms[:bs].uniform_(),
            temperatures=self.temperatures[:bs],
            greedy_mask=self.greedy_mask[:bs],
            tokens_out=self.out[: bs * (self.block_size - 1)].view(bs, self.block_size - 1),
            q_out=self.q_out[:bs],
            candidate_ids_out=self.candidate_out[:bs],
        )""")
    return {KERNEL: kernel, MODEL: model, WORKER: worker}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=build.SOURCE)
    args = parser.parse_args()
    build.SOURCE = args.source
    build.export("S008-selector-output", "selector", updates())


if __name__ == "__main__":
    main()
