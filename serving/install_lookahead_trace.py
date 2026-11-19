"""Instrument a disposable, pinned SGLang installation for DFlash2 replay.

Launch the instrumented copy with one GPU, CUDA graphs disabled, overlap
disabled, and SGLANG_LOOKAHEAD_TRACE_FILE set to a writable JSONL file. Native
/generate requests named lookahead-trace-<integer> advance one target token per
round. Other requests take the stock path, including server warmup.
"""

import argparse
import ast
import hashlib
import importlib.util
from pathlib import Path


WORKER = Path("srt/speculative/dflash_worker_v2.py")
SOURCE_SHA256 = "87a7f5808ea12bec0fb4abb8ffc0d2082963a79b5de9ab435063e0dfa8ce8431"

_TRACE_REQUEST = '''        self._lookahead_trace_request = None
        self._lookahead_trace_lattice = None
        trace_file = os.environ.get("SGLANG_LOOKAHEAD_TRACE_FILE")
        if trace_file:
            trace_requests = [
                req for req in batch.reqs if req.rid.startswith("lookahead-trace-")
            ]
            if trace_requests:
                if (
                    bs != 1
                    or len(batch.reqs) != 1
                    or get_parallel().tp_size != 1
                    or get_parallel().attn_dp_enabled
                    or not get_schedule().disable_overlap_schedule
                    or int(self.block_size) != 8
                    or not _is_all_greedy(batch.sampling_info)
                    or batch.has_grammar
                    or batch.return_logprob
                    or SIMULATE_ACC_LEN > 0
                    or not trace_requests[0].output_ids
                ):
                    raise RuntimeError(
                        "Lookahead trace requires serial, unmodified greedy DFlash2-8 "
                        "with overlap disabled, one GPU, and a committed anchor."
                    )
                request = trace_requests[0]
                prompt_index = request.rid.removeprefix("lookahead-trace-")
                if not prompt_index.isascii() or not prompt_index.isdecimal():
                    raise ValueError("Trace request ID must end in a decimal prompt index")
                self._lookahead_trace_request = (
                    trace_file,
                    int(prompt_index),
                    len(request.output_ids) - 1,
                    request.output_ids[-1],
                )

'''

_TRACE_LATTICE = '''        if self.__dict__.get("_lookahead_trace_request") is not None:
            self._lookahead_trace_lattice = candidate_ids, scores
'''

_TRACE_ACCEPT = '''            trace_request = self.__dict__.get("_lookahead_trace_request")
            if trace_request is not None:
                if self._lookahead_trace_lattice is None:
                    raise RuntimeError(
                        "Lookahead trace did not run the eager DFlash2 selector. "
                        "Disable CUDA graphs and use the trained DFlash2 checkpoint."
                    )
                trace_file, prompt_index, offset, anchor = trace_request
                candidate_ids, scores = self._lookahead_trace_lattice
                stock_chain = candidates[0].tolist()
                if stock_chain[0] != anchor:
                    raise RuntimeError("Trace anchor disagrees with committed request state")
                if candidate_ids.shape != (1, 7, 16) or scores.shape != (1, 7, 16, 16):
                    raise RuntimeError("Trace expected a seven-position, top-16 lattice")
                # Target row zero sees the anchor and none of the proposed tokens.
                # Return the one-token commit through the ordinary KV/state path.
                bonus = target_predict[:, 0].contiguous()
                accept_len = torch.zeros_like(bonus, dtype=torch.int32)
                out_tokens, commit_lens = _commit_accept(candidates, accept_len, bonus)
                record = {
                    "prompt_index": prompt_index,
                    "offset": offset,
                    "anchor": anchor,
                    "candidate_ids": candidate_ids[0].tolist(),
                    "scores": scores[0].tolist(),
                    "stock_tokens": stock_chain[1:],
                    "target_token": int(bonus[0].item()),
                }
                with open(trace_file, "a", encoding="utf-8") as trace_stream:
                    trace_stream.write(json.dumps(record, allow_nan=False) + "\\n")
                return accept_len, commit_lens, bonus, out_tokens, None
'''


def instrument(source: bytes) -> bytes:
    source = source.replace(b"\r\n", b"\n")
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("DFlash worker differs from the pinned SGLang v0.5.23 source")
    text = source.decode("utf-8")
    edits = (
        ("import logging\n", "import json\n", False),
        ("        # --- 1) Draft a fixed block with the draft model.\n", _TRACE_REQUEST, False),
        ("        # Clamped like DSpark so greedy rows don't divide by zero.\n", _TRACE_LATTICE, False),
        (
            "            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_GREEDY, target_predict)\n",
            _TRACE_ACCEPT,
            True,
        ),
    )
    for anchor, insertion, after in edits:
        if text.count(anchor) != 1:
            raise ValueError(f"Expected one insertion anchor: {anchor.strip()}")
        text = text.replace(anchor, anchor + insertion if after else insertion + anchor, 1)
    ast.parse(text)
    return text.encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, help="SGLang git root, default installed copy")
    args = parser.parse_args()
    if args.source_root is not None:
        target = args.source_root / "python" / "sglang" / WORKER
    else:
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            parser.error("Could not find the installed SGLang package")
        target = Path(spec.origin).resolve().parent / WORKER
    patched = instrument(target.read_bytes())
    target.write_bytes(patched)
    print(f"Installed lookahead trace into {target}")


if __name__ == "__main__":
    main()
