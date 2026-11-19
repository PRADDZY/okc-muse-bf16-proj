"""Build the S041/S042 composition with row-sharded Hopper prefill pooler."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

from serving import build_candidates as build
from serving.build_s041 import CPP, MUSE, WRAPPER, NAME as S041
from serving.build_s042 import MODEL, NAME as S042, candidate_source as unpool_source
from serving.build_d042 import PARENT, PATCH_SHA as PARENT_SHA
from serving.common import ROOT, write_json
from serving.compose_foundations import load_artifact, read_base_source, sha256


NAME = "S044-prefill-row-sharded-projections"
S041_SHA = "bf30078b116b11b8953c5937267f4083015c4331932d4ba37a790cbeb5121909"
S042_SHA = "058bd6008e0f62e6eee772238b7755dbbffa1b609ed8fbf0443cfb014df66e6d"
FLAGS_SHA = "83a26048e0200bafd32f4c575fb175caa64cd7a52f86f8a9ba577cbccf9953e2"

TP_EXPERT_CALL = """        output = self._forward_experts(
            hidden_states,
            router_input,
            ar_workspace=ar_workspace,
        )
"""

TP_PREFILL_EXPERT_CALL = """        output = self._forward_experts(
            hidden_states,
            router_input,
            ar_workspace=ar_workspace,
            prefill_pooler_shard=(
                forward_batch is not None
                and forward_batch.forward_mode == ForwardMode.EXTEND
                and not is_cp_active(forward_batch)
                and not is_dp_attention_enabled()
            ),
        )
"""

POOLER_DISPATCH = """        if self.pre_expert_proj is None:
            expert_input = hidden_states
"""

SHARDED_POOLER_DISPATCH = """        sharded_input = (
            self._try_prefill_pooler_all_gather(hidden_states)
            if prefill_pooler_shard
            else None
        )
        if sharded_input is not None:
            expert_input = sharded_input
        elif self.pre_expert_proj is None:
            expert_input = hidden_states
"""

METHOD = """    def _try_prefill_pooler_all_gather(
        self, hidden_states: torch.Tensor
    ) -> Optional[torch.Tensor]:
        # Each rank already has all token rows. Project a contiguous interval
        # at full feature width, then restore token order before expert norm.
        if (
            self.tp_size != 8
            or self.ep_size != self.tp_size
            or self.moe_tp_size != 1
            or self.pre_expert_proj is None
            or get_forward().sp_active
            or envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
            or hidden_states.ndim != 2
            or hidden_states.shape[0] < 512 * self.tp_size
            or hidden_states.shape[0] % self.tp_size
            or hidden_states.dtype != torch.bfloat16
            or self.pre_expert_proj.weight.dtype != torch.bfloat16
            or not hidden_states.is_cuda
            or not hidden_states.is_contiguous()
            or torch.cuda.get_device_capability(hidden_states.device) != (9, 0)
        ):
            return None

        group = get_parallel().tp_group
        if group.world_size != self.tp_size:
            return None
        rows = hidden_states.shape[0] // group.world_size
        local = hidden_states.narrow(0, group.rank_in_group * rows, rows)
        projected = bf16_gemm_dispatch(local, self.pre_expert_proj.weight, None)
        gathered = projected.new_empty((hidden_states.shape[0], projected.shape[1]))
        group.all_gather_into_tensor(gathered, projected)
        return gathered

"""


def add_pooler(source):
    source = build.replace_once(source, TP_EXPERT_CALL, TP_PREFILL_EXPERT_CALL)
    source = build.replace_once(source,
        "    def _forward_experts(\n",
        METHOD + "    def _forward_experts(\n")
    source = build.replace_once(source,
        "        ar_workspace=None,\n    ) -> torch.Tensor:\n",
        "        ar_workspace=None,\n        prefill_pooler_shard: bool = False,\n    ) -> torch.Tensor:\n")
    return build.replace_once(source, POOLER_DISPATCH, SHARDED_POOLER_DISPATCH)


def plan():
    read_base = lru_cache(None)(read_base_source)
    directory = ROOT / "candidates"
    parent = load_artifact(directory / PARENT, read_base)
    masked = load_artifact(directory / S041, read_base)
    unpool = load_artifact(directory / S042, read_base)
    for artifact, expected in ((parent, PARENT_SHA), (masked, S041_SHA), (unpool, S042_SHA)):
        if artifact.manifest["patch_sha256"] != expected or sha256(artifact.flags) != FLAGS_SHA:
            raise ValueError("Frozen patch or flags changed: " + artifact.manifest["name"])
        if artifact.sources.keys() != parent.sources.keys():
            raise ValueError("Candidate does not retain the S037 source inventory")
    masked_paths = {path for path, text in masked.sources.items() if text != parent.sources[path]}
    unpool_paths = {path for path, text in unpool.sources.items() if text != parent.sources[path]}
    if masked_paths != {CPP, MUSE, WRAPPER} or unpool_paths != {MODEL}:
        raise ValueError("S041 and S042 are no longer the expected disjoint edits")
    if unpool.sources[MODEL] != unpool_source(parent.sources[MODEL]):
        raise ValueError("S042 differs from the pinned unpooler implementation")

    sources = dict(masked.sources)
    sources[MODEL] = add_pooler(unpool.sources[MODEL])
    compile(sources[MODEL], MODEL, "exec")
    return parent, sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="SGLang repository containing the pinned base commit")
    args = parser.parse_args()
    if args.source_dir is not None:
        build.SOURCE = args.source_dir.resolve(strict=True)

    target = ROOT / "candidates" / NAME
    if target.exists():
        raise ValueError("Refusing to overwrite a frozen S044 artifact")
    parent, sources = plan()
    build.export(NAME, "prefill_projection_rows", sources)
    manifest = json.loads((target / "manifest.json").read_bytes())
    (target / "flags").write_bytes(parent.flags)
    manifest.update(
        source_parent={"candidate": PARENT, "patch_sha256": PARENT_SHA},
        constituents=[{"candidate": S041, "patch_sha256": S041_SHA},
                      {"candidate": S042, "patch_sha256": S042_SHA}],
        flags_sha256=FLAGS_SHA,
        changed_from_parent=sorted({CPP, MODEL, MUSE, WRAPPER}),
        diagnostic_evidence="results/D042-projection-rows-review.md",
        tp8_validation="NOT_RUN",
        serving_promotion_eligible=False,
        qualification="TP8 collectives, full-model correctness, peak memory and service timing required.",
    )
    write_json(target / "manifest.json", manifest)
    frozen = load_artifact(target)
    if frozen.sources != sources or sha256(frozen.flags) != FLAGS_SHA:
        raise ValueError("S044 export did not preserve source and flags")


if __name__ == "__main__":
    main()
