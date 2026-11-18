"""S041: skip remote-route zero stores only before the ID-masked finalizer."""
from functools import lru_cache
import hashlib
import json

from serving import build_candidates as build
from serving.common import ROOT, write_json
from serving.compose_foundations import load_artifact, read_base_source

NAME = "S041-skip-masked-remote-stores"
PARENT = "S037-grouped-loading-residency"
PARENT_SHA = "e3c19dcffdee69c332ade96ef520555620f261cb44c7ab3583ee4709a3462860"
CPP = "python/sglang/kernels/jit/csrc/moe/nvfp4_w4a16_sm90.cuh"
WRAPPER = "python/sglang/kernels/ops/moe/nvfp4_w4a16_sm90.py"
MUSE = "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py"


def plan():
    read_base = lru_cache(None)(read_base_source)
    parent = load_artifact(ROOT / "candidates" / PARENT, read_base)
    if parent.manifest["patch_sha256"] != PARENT_SHA:
        raise ValueError("S037 source identity changed")
    sources = dict(parent.sources)

    cpp = sources[CPP]
    cpp = build.replace_once(
        cpp,
        "    int64_t variant,\n    int64_t ctas) {\n  using namespace host;",
        "    int64_t variant,\n    int64_t ctas,\n    int64_t skip_nonlocal_zero_stores) {\n  using namespace host;",
    )
    cpp = build.replace_once(
        cpp,
        '  RuntimeCheck(out.has_value() == topk_weights.has_value(), "nvfp4_w4a16_sm90: out and topk_weights go together");',
        '  RuntimeCheck(out.has_value() == topk_weights.has_value(), "nvfp4_w4a16_sm90: out and topk_weights go together");\n'
        '  RuntimeCheck(skip_nonlocal_zero_stores == 0 || skip_nonlocal_zero_stores == 1,\n'
        '               "nvfp4_w4a16_sm90: skip_nonlocal_zero_stores must be boolean");\n'
        '  RuntimeCheck(!skip_nonlocal_zero_stores || !out.has_value(),\n'
        '               "nvfp4_w4a16_sm90: remote-store skipping is per-route output only");',
    )
    cpp = build.replace_once(
        cpp,
        "          static_cast<uint4*>(a.data_ptr()),\n"
        "          out.has_value() ? nullptr : static_cast<uint4*>(y.data_ptr()),\n"
        "          (int)h,",
        "          static_cast<uint4*>(a.data_ptr()),\n"
        "          (out.has_value() || skip_nonlocal_zero_stores)\n"
        "              ? nullptr\n"
        "              : static_cast<uint4*>(y.data_ptr()),\n"
        "          (int)h,",
    )
    sources[CPP] = cpp

    wrapper = sources[WRAPPER]
    wrapper = build.replace_once(
        wrapper,
        "    debug_delay_ns: int = 0,\n) -> torch.Tensor:",
        "    debug_delay_ns: int = 0,\n"
        "    skip_nonlocal_zero_stores: bool = False,\n"
        ") -> torch.Tensor:",
    )
    wrapper = build.replace_once(
        wrapper,
        "    Without: the per-route outputs [T * top_k, H] (row t * top_k + k, zeros for non-local routes), into ``out`` when\n"
        "    given.",
        "    Without: the per-route outputs [T * top_k, H] (row t * top_k + k, zeros for non-local routes by default),\n"
        "    into ``out`` when given. `skip_nonlocal_zero_stores=True` leaves those rows unspecified and is safe only\n"
        "    when the following finalizer masks them using the same `topk_ids`.",
    )
    wrapper = build.replace_once(
        wrapper,
        "        _VARIANTS[variant],\n        ctas,\n    )",
        "        _VARIANTS[variant],\n"
        "        ctas,\n"
        "        int(skip_nonlocal_zero_stores),\n"
        "    )",
    )
    sources[WRAPPER] = wrapper

    muse = sources[MUSE]
    muse = build.replace_once(
        muse,
        "                topk_weights=None,\n            )",
        "                topk_weights=None,\n"
        "                skip_nonlocal_zero_stores=bool(\n"
        "                    getattr(self, \"_s041_skip_nonlocal_zero_stores\", False)\n"
        "                ),\n"
        "            )",
    )
    muse = build.replace_once(
        muse,
        "        expert_outputs, local_topk_ids = self._marlin_expert_outputs(\n"
        "            hidden_states, topk_scores, topk_ids\n"
        "        )\n"
        "        if self._post_expert_norm is not post_expert_norm:\n"
        "            self.set_post_expert_norm(post_expert_norm)",
        "        if self._post_expert_norm is not post_expert_norm:\n"
        "            self.set_post_expert_norm(post_expert_norm)\n"
        "        # Remote rows are safe to leave untouched only when the fused\n"
        "        # finalizer below masks them with local_topk_ids. Keep the\n"
        "        # generic Marlin and identity-finalizer paths zero-initialized.\n"
        "        self._s041_skip_nonlocal_zero_stores = bool(\n"
        "            getattr(self, \"_s029_use_grouped\", False)\n"
        "            and self._post_expert_norm_weight is not None\n"
        "        )\n"
        "        try:\n"
        "            expert_outputs, local_topk_ids = self._marlin_expert_outputs(\n"
        "                hidden_states, topk_scores, topk_ids\n"
        "            )\n"
        "        finally:\n"
        "            self._s041_skip_nonlocal_zero_stores = False",
    )
    sources[MUSE] = muse
    for path in (CPP, WRAPPER, MUSE):
        if path.endswith(".py"):
            compile(sources[path], path, "exec")
    return parent, sources


def main():
    target = ROOT / "candidates" / NAME
    if target.exists():
        raise ValueError("Refusing to overwrite an existing S041 artifact")
    parent, sources = plan()
    build.export(NAME, "hopper_grouped_moe", sources)
    manifest = json.loads((target / "manifest.json").read_text())
    manifest.update(
        source_parent={"candidate": PARENT, "patch_sha256": PARENT_SHA},
        comparison_parent={"candidate": PARENT, "patch_sha256": PARENT_SHA},
        changed_from_parent=[CPP, MUSE, WRAPPER],
        unchanged_from_parent=[path for path in parent.sources if path not in (CPP, MUSE, WRAPPER)],
        validation_families=["hopper_grouped_moe"],
        mechanism=(
            "Avoid gather_k zero stores for nonlocal routed rows only when the production "
            "fused finalizer receives the same mapped IDs and skips those rows"
        ),
        benchmark_entry="bench_grouped_moe.py",
        qualification={
            "fresh_processes": 2,
            "seeds": [1301, 1302],
            "paired_blocks": 30,
            "minimum_member_ms": 20,
            "correctness": "masked output bitwise identical; poisoned remote rows remain unread; changed-route graph replay",
            "fallback": "zero-store default and generic Marlin paths remain unchanged",
        },
        official_score=None,
        serving_promotion_eligible=False,
        attempt_budget={"candidate_artifacts": 1, "fresh_processes": 2},
    )
    flags = parent.flags
    (target / "flags").write_bytes(flags)
    manifest["flags_sha256"] = hashlib.sha256(flags).hexdigest()
    write_json(target / "manifest.json", manifest)
    (target / "README.md").write_text(
        "# S041: skip masked remote-route zero stores\n\n"
        "Exact S037 plus one opt-in mode in the grouped NVFP4 kernel. The S037\n"
        "production path returns per-route rows and immediately runs\n"
        "`fused_post_expert_norm_weighted_sum` with mapped expert IDs. That Triton\n"
        "finalizer does not load rows whose IDs are negative. S041 therefore lets\n"
        "`gather_k` visit only local sorted rows in this path. The default wrapper\n"
        "still zeroes remote rows. The identity-normalization fallback and ordinary\n"
        "Marlin path retain their previous semantics.\n\n"
        "A GPU result is required before an OKC check. Promotion requires two fresh\n"
        "H200 processes, masked-output and graph-replay correctness, and paired\n"
        "component gain outside the A/A interval. Only the official serving check\n"
        "and scored ladder can establish a leaderboard gain.\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
