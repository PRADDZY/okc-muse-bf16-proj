"""Prepare a Hopper prefill unpooler prototype from the exact scored S037."""
from functools import lru_cache
import hashlib
import json

from serving import build_candidates as build
from serving.build_d042 import PARENT, PATCH_SHA
from serving.common import ROOT, write_json
from serving.compose_foundations import load_artifact, read_base_source

NAME = "S042-prefill-unpool-reduce-scatter"
MODEL = "python/sglang/srt/models/muse_spark.py"
FORWARD_RETURN = "        return self._reduce_and_unpool(output, already_reduced=ar_workspace is not None)\n"

PARTITION = """        if (
            ar_workspace is None
            and forward_batch is not None
            and forward_batch.forward_mode == ForwardMode.EXTEND
            and not is_cp_active(forward_batch)
            and not is_dp_attention_enabled()
        ):
            sharded = self._try_prefill_unpool_reduce_scatter(output)
            if sharded is not None:
                return sharded
"""

METHOD = """
    def _try_prefill_unpool_reduce_scatter(
        self, output: torch.Tensor
    ) -> Optional[torch.Tensor]:
        # Each rank projects its own reduced token rows at full output width.
        # Using an equal row count avoids padding the collective or introducing
        # rank-specific GEMM shapes. Reserve this path for large prefill GEMMs.
        if (
            self.tp_size != 8
            or self.ep_size != self.tp_size
            or self.moe_tp_size != 1
            or self.post_expert_proj is None
            or get_forward().sp_active
            or envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
            or output.ndim != 2
            or output.shape[0] < 512 * self.tp_size
            or output.shape[0] % self.tp_size
            or output.dtype != torch.bfloat16
            or not output.is_cuda
            or not output.is_contiguous()
            or torch.cuda.get_device_capability(output.device) != (9, 0)
        ):
            return None

        group = get_parallel().tp_group
        if group.world_size != self.tp_size:
            return None
        local = output.new_empty((output.shape[0] // group.world_size, output.shape[1]))
        group.reduce_scatter_tensor(local, output)
        projected = bf16_gemm_dispatch(local, self.post_expert_proj.weight, None)
        gathered = projected.new_empty((output.shape[0], projected.shape[1]))
        group.all_gather_into_tensor(gathered, projected)
        return gathered
"""


def candidate_source(source):
    source = build.replace_once(source,
        "from sglang.srt.model_executor.forward_batch_info import ForwardBatch\n",
        "from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode\n")
    return build.replace_once(source, FORWARD_RETURN, PARTITION + FORWARD_RETURN + METHOD)


def main():
    target = ROOT / "candidates" / NAME
    if target.exists():
        raise ValueError("Refusing to overwrite a frozen candidate")
    parent = load_artifact(ROOT / "candidates" / PARENT, lru_cache(maxsize=None)(read_base_source))
    if parent.manifest["patch_sha256"] != PATCH_SHA:
        raise ValueError("S042 requires the exact scored S037 source")
    sources = dict(parent.sources)
    sources[MODEL] = candidate_source(sources[MODEL])
    compile(sources[MODEL], MODEL, "exec")
    build.export(NAME, "prefill_unpool_reduce_scatter", sources)
    manifest = json.loads((target / "manifest.json").read_bytes())
    (target / "flags").write_bytes(parent.flags)
    manifest.update(source_parent={"candidate": PARENT, "patch_sha256": PATCH_SHA},
        flags_sha256=hashlib.sha256(parent.flags).hexdigest(),
        changed_from_parent=[MODEL], diagnostic_evidence="results/D042-run1.json",
        serving_promotion_eligible=False, tp8_validation="NOT_RUN",
        qualification="Verify native collectives, full-model outputs, and paired service timing on TP8.")
    write_json(target / "manifest.json", manifest)


if __name__ == "__main__":
    main()
