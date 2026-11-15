"""S013: reuse zero-restoring Marlin locks on each warmed execution stream."""
import argparse
from pathlib import Path

from serving.build_candidates import replace_once
from serving.foundation_candidates import export_foundation, parent_source

MUSE = "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py"

WORKSPACE_METHOD = '''    def _marlin_workspace(self, device: torch.device) -> torch.Tensor:
        """Own locks per stream; cold captures and overlapping runners stay private.

        Non-atomic Marlin resets each used lock in barrier_release(last). Warmup
        initializes the cache before capture, so replay has no zero-fill node.
        Graphs sharing a capture stream follow the runner's serial replay contract.
        """
        from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
        from sglang.srt.runtime_context import get_disagg, get_exec

        try:
            overlap, disagg = get_exec().overlap, get_disagg()
        except ValueError:
            # Standalone callers without a published runner contract stay private.
            return marlin_make_workspace(device, max_blocks_per_sm=4)
        if (
            overlap.enable_two_batch_overlap
            or overlap.enable_single_batch_overlap
            or disagg.enable_pdmux
            or not getattr(self, "_marlin_workspace_reuse", True)
        ):
            return marlin_make_workspace(device, max_blocks_per_sm=4)
        stream = torch.cuda.current_stream(device)
        key = (device.index, stream.cuda_stream)
        cache = getattr(self, "_marlin_workspace_cache", None)
        if cache is not None and key in cache:
            return cache[key][1]
        workspace = marlin_make_workspace(device, max_blocks_per_sm=4)
        if not torch.cuda.is_current_stream_capturing():
            if cache is None:
                cache = {}
                self._marlin_workspace_cache = cache
            # Keep the stream alive too: a recycled CUDA handle must not inherit
            # scratch that may still belong to another captured execution.
            cache[key] = (stream, workspace)
        return workspace

'''


def updates():
    source = parent_source(MUSE)
    source = replace_once(source, "    def _marlin_expert_outputs(\n",
                          WORKSPACE_METHOD + "    def _marlin_expert_outputs(\n")
    source = replace_once(source,
        "        workspace = marlin_make_workspace(hidden_states.device, max_blocks_per_sm=4)\n",
        "        workspace = self._marlin_workspace(hidden_states.device)\n")
    return {MUSE: source}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.source is not None:
        from serving import build_candidates
        build_candidates.SOURCE = args.source
    export_foundation("S013-marlin-workspace", "marlin_workspace", updates())


if __name__ == "__main__":
    main()
