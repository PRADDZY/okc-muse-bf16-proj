"""S023: use the existing Muse finalize kernel for small BF16 batches."""
import ast
import hashlib
import json

from serving import build_candidates as build
from serving.common import ROOT, write_json
from serving.foundation_candidates import export_foundation, parent_source

NAME = "S023-bf16-finalize"
FINALIZE = "python/sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py"
BF16 = "python/sglang/srt/layers/muse_spark/muse_spark_bf16_moe.py"
PINNED_TEST = "test/registered/kernels/ops/moe/test_muse_spark_routing.py"


def candidate_source(source):
    """Remove only the token-count fallback; preserve the existing kernel."""
    tree = ast.parse(source)
    constant = next(n for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "_MIN_TOKENS_FOR_FUSED"
                            for t in n.targets))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                    and n.name == "fused_post_expert_norm_weighted_sum")
    fallback = next(n for n in function.body if isinstance(n, ast.If)
                    and "_MIN_TOKENS_FOR_FUSED" in ast.unparse(n.test))
    assert ast.literal_eval(constant.value) == 32
    assert ast.unparse(fallback.test) == (
        "tokens < _MIN_TOKENS_FOR_FUSED and slot_expert_ids is None and (not round_product)")
    lines = source.splitlines(keepends=True)
    for node in sorted((constant, fallback), key=lambda n: n.lineno, reverse=True):
        del lines[node.lineno - 1:node.end_lineno]
    return "".join(lines)


def main():
    export_foundation(NAME, "bf16_finalize", {FINALIZE: candidate_source(parent_source(FINALIZE))})
    target = ROOT / "candidates" / NAME
    manifest = json.loads((target / "manifest.json").read_text())
    manifest["benchmark_reference_files"] = [
        {"path": BF16, "stock_sha256": hashlib.sha256(build.stock(BF16).encode()).hexdigest()}]
    manifest["numerical_policy"] = {
        "source": PINNED_TEST,
        "source_sha256": hashlib.sha256(build.stock(PINNED_TEST).encode()).hexdigest(),
        "test": "test_post_expert_finalize_triton", "rtol": 0.02, "atol": 0.02,
        "reference": "independent FP32 normalization and top-k reduction",
        "additional": "exact unchanged kernel/structure, >=32 controls and candidate batch invariance; FP64 diagnostics",
        "limitation": "component tolerance is not proof of official greedy-token agreement"}
    manifest["benchmark_protocol"] = {
        "seeds": [1301, 1302], "fresh_processes": 2, "paired_blocks": 30,
        "minimum_member_ms": 20, "tokens": [1, 4, 8, 16, 31, 32, 33, 64],
        "routing": ["mixed", "skew", "local", "inactive"], "affected_layers": [0, 61],
        "topology": "one simulated local rank of EP8; no collectives",
        "parent_AA_tokens": [1, 8, 31, 32],
        "scope": "complete local BF16 experts and finalize; no router/pooler/unpooler"}
    manifest["harness_dependencies"] = ["bench_bf16_finalize.py", "bench_moe.py",
                                         "bench_workspace.py", "paired_timing.py"]
    manifest["harness_sha256"] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                                  for name in manifest["harness_dependencies"]}
    manifest["target_applicability"] = {
        "model": "meta-models/Muse-Spark-Open-816B-A42B-NVFP4",
        "revision": "6b5fa7bb2d5bcf422a01852ae562a8f7f52b55c3",
        "config_sha256": "439857095414fb030946020aea144b8d3545ce95b704893b341548db2e466567",
        "exclude_modules": ["layers.0.", "layers.61.", "self_attn", "lm_head"],
        "bf16_expert_layers": [0, 61], "total_sparse_layers": 62,
        "expert_hidden": 4096, "intermediate": 4096, "global_experts": 256,
        "local_experts": 32, "top_k": 8,
        "limitation": "synthetic weights; no eight-rank execution or service impact measured"}
    manifest["upstream_reference"] = "https://github.com/sgl-project/sglang/pull/50802"
    write_json(target / "manifest.json", manifest)


if __name__ == "__main__":
    main()
