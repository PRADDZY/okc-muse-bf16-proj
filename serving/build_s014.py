"""Build the isolated DFlash paired-preload candidate on exact S007."""
import argparse
from pathlib import Path

from serving import build_candidates as build
from serving.foundation_candidates import export_foundation, parent_source

RUNNER = "python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py"
REGISTRY = "python/sglang/srt/model_executor/cuda_graph_buffer_registry.py"
INFO = "python/sglang/srt/speculative/dflash_info.py"
WORKER = "python/sglang/srt/speculative/dflash_worker_v2.py"
HELPER = "python/sglang/srt/model_executor/runner/dflash_preload.py"

HELPER_SOURCE = '''"""One-use lease for DFlash's immediate preload -> target forward pair.

This is not a general tensor-cache or identity-based copy elision. The caller
owns a serialized interval with no source/kernel writers between preload and
forward. Inference tensors have no version counter; the caller contract is
essential. Registry writers invalidate every lease, including shared buffers
written by another runner. Normal tensor versions add a defensive check.
"""
from contextlib import contextmanager

_write_generation = 0


def invalidate_shared_inputs():
    global _write_generation
    _write_generation += 1


def tensor_stamp(tensor):
    try:
        version = tensor._version
    except RuntimeError:
        version = None  # Inference tensors: only the audited caller may lease.
    return (id(tensor), tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()),
            tensor.dtype, tensor.device, version)


def planned_stamp(runner):
    return (runner.bs, runner.raw_bs, runner.raw_num_token, runner._replay_graph_key)


class DFlashPreload:
    def __init__(self, runner, batch, stream):
        self.batch = batch
        self.stream = stream
        self.generation = _write_generation
        self.planned = planned_stamp(runner)
        self.sources = (tensor_stamp(batch.input_ids), tensor_stamp(batch.positions))
        self.destinations = (tensor_stamp(runner.buffers.input_ids),
                             tensor_stamp(runner.buffers.positions))
        self.active = False

    def matches(self, runner, batch, stream):
        return (self.active and self.batch is batch and self.stream == stream
                and self.generation == _write_generation
                and self.planned == planned_stamp(runner)
                and self.sources == (tensor_stamp(batch.input_ids),
                                     tensor_stamp(batch.positions))
                and self.destinations == (tensor_stamp(runner.buffers.input_ids),
                                          tensor_stamp(runner.buffers.positions)))


@contextmanager
def paired_replay(runner, batch):
    lease = getattr(runner, "_dflash_preloaded_inputs", None) if runner else None
    if lease is not None and lease.batch is batch:
        lease.active = True
    try:
        yield
    finally:
        # Eager fallback and exceptions must not leave a reusable lease behind.
        if runner is not None:
            runner._dflash_preloaded_inputs = None


def consume_preload(runner, batch, stream):
    lease = runner._dflash_preloaded_inputs
    runner._dflash_preloaded_inputs = None
    return lease is not None and lease.matches(runner, batch, stream)
'''


def updates():
    replace = build.replace_once
    runner = parent_source(RUNNER)
    runner = replace(runner, "from sglang.srt.compilation import torch_compile_decoration\n",
        "from sglang.srt.model_executor.runner.dflash_preload import (\n"
        "    DFlashPreload, consume_preload, invalidate_shared_inputs,\n)\n"
        "from sglang.srt.compilation import torch_compile_decoration\n")
    runner = replace(runner, "        self.num_prefilled_input_skips = 0\n",
        "        self.num_prefilled_input_skips = 0\n"
        "        self._dflash_preloaded_inputs = None\n")
    before = "    def _copy_replay_inputs(self, forward_batch: ForwardBatch) -> None:\n"
    marker = '''    def mark_dflash_preloaded_inputs(self, forward_batch: ForwardBatch) -> None:
        self._dflash_preloaded_inputs = None
        # Only DFlashWorkerV2's immediate, serialized target pair is admitted.
        # DP, multiplexing, other workers and callers retain their original copies.
        if (
            self.model_runner.is_draft_worker
            or not self.model_runner.spec_algorithm.is_dflash()
            or get_parallel().attn_dp_enabled
            or self.enable_pdmux
            or self.enable_two_batch_overlap
            or self.pp_size != 1
            or self.ragged_verify_mode
            or self.model_runner.lora_manager is not None
            or not forward_batch.forward_mode.is_target_verify()
            or forward_batch.input_embeds is not None
            or forward_batch.input_ids.device.type != "cuda"
        ):
            return
        self._dflash_preloaded_inputs = DFlashPreload(
            self, forward_batch, torch.cuda.current_stream().cuda_stream
        )

'''
    runner = replace(runner, before, marker + before + '''        if self._dflash_preloaded_inputs is not None and consume_preload(
            self, forward_batch, torch.cuda.current_stream().cuda_stream
        ):
            self._prefilled_inputs = None
            return
        invalidate_shared_inputs()
''')
    # A fresh full load must retire any previous lease before writing the slots.
    runner = replace(runner, "        buffers = self.buffers\n        self._validate_capture_hidden_mode(forward_batch)\n",
        "        self._dflash_preloaded_inputs = None\n"
        "        buffers = self.buffers\n        self._validate_capture_hidden_mode(forward_batch)\n")

    registry = parent_source(REGISTRY)
    registry = replace(registry, "from sglang.srt.environ import envs\n",
        "from sglang.srt.environ import envs\n"
        "from sglang.srt.model_executor.runner.dflash_preload import invalidate_shared_inputs\n")
    registry = replace(registry, "        ctx = FillContext(\n",
        "        invalidate_shared_inputs()\n        ctx = FillContext(\n")
    registry = replace(registry, "        dsts: List[torch.Tensor] = []\n        srcs: List[torch.Tensor] = []\n",
        "        invalidate_shared_inputs()\n"
        "        dsts: List[torch.Tensor] = []\n        srcs: List[torch.Tensor] = []\n")

    info = parent_source(INFO)
    info = replace(info, "        defer_metadata_init: bool = False,\n",
        "        defer_metadata_init: bool = False,\n"
        "        reuse_preloaded_inputs: bool = False,\n")
    info = replace(info, "                verify_forward_batch\n            )\n        elif not batch.forward_mode.is_idle():\n",
        "                verify_forward_batch\n            )\n"
        "            if reuse_preloaded_inputs:\n"
        "                target_worker.model_runner.decode_cuda_graph_runner.mark_dflash_preloaded_inputs(\n"
        "                    verify_forward_batch\n                )\n"
        "        elif not batch.forward_mode.is_idle():\n")

    worker = parent_source(WORKER)
    worker = replace(worker, "from sglang.srt.model_executor.cuda_graph_config import Backend\n",
        "from sglang.srt.model_executor.cuda_graph_config import Backend\n"
        "from sglang.srt.model_executor.runner.dflash_preload import paired_replay\n")
    worker = replace(worker, "            defer_metadata_init=get_parallel().attn_dp_enabled,\n",
        "            defer_metadata_init=get_parallel().attn_dp_enabled,\n"
        "            reuse_preloaded_inputs=True,\n")
    begin = worker.index("        target_out = self.target_worker.forward_batch_generation(\n", worker.index("        verify_forward_batch, _ = verify_input.prepare_for_verify("))
    end = worker.index("        logits_output = target_out.logits_output\n", begin)
    original = worker[begin:end]
    worker = worker[:begin] + '''        # No source writers occur between prepare_for_verify and this call.
        # Keep the lease scoped to this one forward, including eager fallback.
        with paired_replay(
            self.target_worker.model_runner.decode_cuda_graph_runner,
            verify_forward_batch,
        ):
''' + "".join("    " + line if line.strip() else line for line in original.splitlines(True)) + worker[end:]
    return {RUNNER: runner, REGISTRY: registry, INFO: info, WORKER: worker,
            HELPER: HELPER_SOURCE}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    build.SOURCE = args.source
    export_foundation("S014-dflash-prefilled", "verify_preload", updates())


if __name__ == "__main__":
    main()
