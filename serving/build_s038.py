"""S038: admit Hopper at the existing, bounded small-token pooler call site."""
from functools import lru_cache
import hashlib
import json

from serving import build_candidates as build
from serving.common import ROOT, write_json
from serving.compose_foundations import load_artifact, read_base_source

NAME = "S038-hopper-small-pooler"
FAMILY = "pooler_hopper"
PARENT_NAME = "S034-grouped-fa3-reuse"
PARENT_PATCH_SHA256 = "8e56ac729ac956684110f95bd9f97a6c55d02c993cd914018f329f6d5d8f9684"
MODEL = "python/sglang/srt/models/muse_spark.py"
PARENT_MODEL_SHA256 = "53a80e0ffdd6ca87c26d8ac358c679628606016b17f59fb7bad77bb304cd2612"
CONFIG_NAME = "target-config-6b5fa7b.raw.json"
CONFIG_SHA256 = "439857095414fb030946020aea144b8d3545ce95b704893b341548db2e466567"
BEFORE = "                and torch.cuda.get_device_capability(hidden_states.device) == (10, 3)\n"
AFTER = "                and torch.cuda.get_device_capability(hidden_states.device) in ((9, 0), (10, 3))\n"
REFERENCES = (
    "python/sglang/kernels/ops/communication/muse_spark_all_gather.py",
    "python/sglang/srt/layers/communication/muse_spark_gemm_ag.py",
    "python/sglang/kernels/jit/csrc/muse_spark/all_gather.cuh",
    "python/sglang/srt/layers/quantization/unquant.py",
    "python/sglang/srt/layers/muse_spark/muse_spark_layers.py",
)
DEPENDENCIES = ("bench_pooler_hopper.py", "bench_moe.py", "paired_timing.py")


@lru_cache(maxsize=1)
def parent_artifact():
    artifact = load_artifact(ROOT / "candidates" / PARENT_NAME,
                             lru_cache(maxsize=None)(read_base_source))
    if artifact.manifest["patch_sha256"] != PARENT_PATCH_SHA256:
        raise ValueError("S038 requires the exact S034 source artifact")
    return artifact


def candidate_source(source):
    if hashlib.sha256(source.encode()).hexdigest() != PARENT_MODEL_SHA256:
        raise ValueError("S038 requires the exact S034 model source")
    return build.replace_once(source, BEFORE, AFTER)


def candidate_sources():
    sources = dict(parent_artifact().sources)
    sources[MODEL] = candidate_source(sources[MODEL])
    return sources


def main():
    target = ROOT / "candidates" / NAME
    if target.exists():
        raise ValueError("Refusing to overwrite an existing candidate: " + NAME)
    parent = parent_artifact()
    sources = candidate_sources()
    compile(sources[MODEL], MODEL, "exec")
    build.export(NAME, FAMILY, sources)
    comparison = {"candidate": PARENT_NAME, "patch_sha256": PARENT_PATCH_SHA256,
                  "official_score": None}
    manifest = json.loads((target / "manifest.json").read_text())
    manifest.update(comparison_parent=comparison, changed_from_parent=[MODEL],
        serving_promotion_eligible=False,
        numerical_policy={
            "version": "projection_empirical_bf16_ulp_v1",
            "gather": "exact numerical equality to concatenated serial shard GEMMs; signed zero is equivalent",
            "projection_empirical_max_bf16_ulps": 2,
            "reference": "same full-K BF16 dispatcher; FP64 diagnostics from the original BF16 inputs",
            "normalization": "actual pre-expert RMSNorm; FP64 and parent differences are diagnostic, not a new tolerance",
            "exceedance_state": "NUMERICAL_REVIEW_REQUIRED",
            "hard_failure": "shape/dtype/device mismatch, changed inputs/weights, nonfinite output, or gather mismatch",
            "limitation": "2 ULP is an upstream empirical envelope, not a bound for cancellation or a full-model quality pass",
            "source": "https://github.com/sgl-project/sglang/pull/45015",
            "source_head": "11e4fac074a62cc74d645a56ab51a06a306a27be"},
        benchmark_protocol={
            "seeds": [1301, 1302], "fresh_processes": 2,
            "paired_blocks": 30, "minimum_member_ms": 20,
            "timing_tokens": [1, 4, 8], "AA_tokens": [1, 8],
            "numerical_tokens": list(range(1, 9)),
            "numerical_distributions": ["random", "cancellation", "mixed_exponents", "sparse_power_of_two"],
            "changing_input_rounds": 3,
            "distinct_weights": 62, "weight_shape": [4096, 8192],
            "single_gpu_scope": "62 independent full pooler GEMMs versus one TP8 output shard each; no gather or normalization timing",
            "optional_tp8_scope": "62 pooler+native multicast gather+pre-expert norm stages; slowest rank per timing member",
            "does_not_measure": "full layer dependencies, router overlap, attention, experts, unpooler, DFlash or service"},
        harness_dependencies=list(DEPENDENCIES),
        harness_sha256={name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in DEPENDENCIES},
        benchmark_reference_files=[{"path": path, "stock_sha256": hashlib.sha256(build.stock(path).encode()).hexdigest()}
                                   for path in REFERENCES],
        target_config_sha256=CONFIG_SHA256,
        unchanged_from_parent=["all projection helpers and kernels", "unpooler", "workspace reservation", "launch flags"],
        optional_tp8_validation="UNEXECUTED")
    write_json(target / "manifest.json", manifest)
    write_json(target / "parents.json", {"comparison_parent": comparison, "status": "UNTESTED",
        "official_score": None, "changed_from_parent": [MODEL]})
    (target / "flags").write_bytes(parent.flags)
    config = (ROOT / "candidates" / PARENT_NAME / CONFIG_NAME).read_bytes()
    if hashlib.sha256(config).hexdigest() != CONFIG_SHA256:
        raise ValueError("Pinned target geometry identity mismatch")
    (target / CONFIG_NAME).write_bytes(config)
    (target / "README.md").write_text(
        "# S038 small-token Hopper pooler\n\n"
        "Exact parent: S034-grouped-fa3-reuse, patch `" + PARENT_PATCH_SHA256 + "`.\n\n"
        "Only the pooler caller's architecture predicate changes: SM90 joins SM103. "
        "The existing helper restricts Hopper to M<=8. Unpooler, kernels, weights, "
        "workspace reservation and launch flags are unchanged. The full parent patch is retained.\n\n"
        "The one-H200 harness reconstructs all eight full-K output shards for correctness, "
        "checks changing eager/captured inputs, and times a sequence of 62 distinct weights. "
        "It compares full projections with one output shard and excludes collectives/norm from timing. "
        "It never claims native-gather validation or a service speedup.\n\n"
        "Optional torchrun --nproc-per-node=8 executes actual multicast gathers and the pre-expert "
        "normalization, including shared-plane interleaving and changing replay inputs. "
        "That mode remains unexecuted until a real eight-H200 run.\n\n"
        "The 2-BF16-ULP parent comparison is an empirical screening envelope from PR45015. "
        "Exceedances are recorded as NUMERICAL_REVIEW_REQUIRED with promotion disabled; "
        "the harness does not relax its threshold. FP64 and following-norm diagnostics are reported. "
        "A completed diagnostic process can have status PASS while numerical_status requires review. "
        "Structural/native-gather failures fail the process. All timing rows remain promotion_eligible=false.\n\n"
        "CPU: python -B -m unittest serving.test_pooler_hopper -v\n\n"
        "One GPU (controller supplies setup and exact parent reference): "
        "python bench_pooler_hopper.py --family pooler_hopper --stock-root /tmp/okc/reference "
        "--seed 1301 --output /tmp/okc/session-1.json\n\n"
        "The root controller runs fresh seeds1301/1302, 30 alternating pairs of at least20ms, "
        "and parent A/A controls. No GPU or official action is performed by the builder.\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
