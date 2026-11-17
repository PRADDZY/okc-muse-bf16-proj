"""S040: reuse the invariant host token count in decode registry post-fill."""
from functools import lru_cache
import json

from serving import build_candidates as build
from serving import compose_foundations as compose
from serving.common import ROOT, write_json
from serving.host_count_support import REGISTRY, REFERENCES

NAME = "S040-host-count-fill"
FAMILY = "host_count"
PARENT = "S034-grouped-fa3-reuse"
PARENT_SHA = "8e56ac729ac956684110f95bd9f97a6c55d02c993cd914018f329f6d5d8f9684"
UPSTREAM = "https://github.com/sgl-project/sglang/pull/50032"
UPSTREAM_HEAD = "b0f5a7e3f469288855d48ed5a1c036d3fdeaccf9"
HARNESSES = ("bench_host_count.py", "host_count_support.py", "bench_moe.py", "paired_timing.py")


def registry_source(source):
    before = '''    if enable_num_token_non_padded:
        from sglang.srt.model_executor.forward_batch_info import (
            compute_local_num_token_non_padded,
        )'''
    after = before.replace("            compute_local_num_token_non_padded,\n",
                           "            compute_local_num_token_non_padded,\n"
                           "            compute_local_num_token_non_padded_cpu,\n")
    source = build.replace_once(source, before, after)
    before = '''            sharded = not enable_prefill_cp and attn_tp_sharded_fn(
                ctx.padded_num_tokens
            )
            buf.copy_(
                compute_local_num_token_non_padded('''
    after = '''            sharded = not enable_prefill_cp and attn_tp_sharded_fn(
                ctx.padded_num_tokens
            )
            if fb.global_num_token_non_padded_cpu is not None:
                buf.fill_(
                    compute_local_num_token_non_padded_cpu(
                        global_num_token_non_padded=fb.global_num_token_non_padded_cpu,
                        num_tokens_per_dp=ctx.padded_num_tokens,
                        sharded=sharded,
                    )
                )
                return
            buf.copy_(
                compute_local_num_token_non_padded('''
    return build.replace_once(source, before, after)


def plan():
    read_base = lru_cache(None)(compose.read_base_source)
    parent = compose.load_artifact(ROOT / "candidates" / PARENT, read_base)
    if parent.manifest["patch_sha256"] != PARENT_SHA:
        raise ValueError("S034 parent identity changed")
    if REGISTRY in parent.sources:
        raise ValueError("Parent unexpectedly changes count registry")
    return parent, {**parent.sources, REGISTRY: registry_source(read_base(REGISTRY))}


def main():
    target = ROOT / "candidates" / NAME
    if target.exists():
        raise ValueError("Refusing to overwrite existing S040 artifact")
    parent, sources = plan()
    build.export(NAME, FAMILY, sources)
    manifest = json.loads((target / "manifest.json").read_text())
    manifest.update(comparison_parent={"candidate": PARENT, "patch_sha256": PARENT_SHA},
        changed_from_parent=[REGISTRY], flags_sha256=compose.sha256(parent.flags),
        mechanism="Use existing host count twin to fill the live graph scalar; retain GPU-only and absent-global branches",
        benchmark_entry="bench_host_count.py", harness_dependencies=list(HARNESSES),
        harness_sha256={p: compose.sha256((ROOT / p).read_bytes()) for p in HARNESSES},
        benchmark_reference_files=[{"path": p, "stock_sha256": compose.sha256(compose.read_base_source(p).encode())}
                                   for p in REFERENCES],
        upstream_reference=UPSTREAM, upstream_head=UPSTREAM_HEAD,
        benchmark_timeout_seconds=600,
        benchmark_protocol={"fresh_process_seeds": [1301, 1302], "paired_blocks": 30,
            "minimum_member_ms": 20, "order": "alternating AB/BA", "AA_batches": [1, 16],
            "primary": "synchronized host wall of actual DFlash prepare/init_new, both runner loads, consumer graph, make_draft_input_v2",
            "excludes": "model compute, attention planning, allocator scheduling, acceptance and TP/EP collectives",
            "trace_gate": "post-fill three to one GPU operations; kernel/memcpy counts reported separately",
            "eligibility": "exact metadata, mutated replay and fallbacks; local gains exceed AA interval in both fresh processes; no official promotion"},
        attempt_budget={"measured_candidates": 1, "identified_bug_repairs": 1},
        promotion_eligible=False, promotion_status="SOURCE_ONLY_UNTESTED")
    write_json(target / "manifest.json", manifest)
    (target / "flags").write_bytes(parent.flags)
    (target / "README.md").write_text('''# S040: host-count metadata fill

Exact S034 parent plus one decode-registry change. When the existing invariant
CPU token count is available, compute the same bounded local count with the
existing CPU twin and fill the live graph buffer. Missing host counts retain
the original GPU subtract/clamp/copy; missing global counts retain local-copy
or no-write behavior. No output caching, sampling, precision, model or flags
change. This is only one small subset of upstream PR50032, whose full-bundle
GB300/DeepSeek result does not predict a Muse/H200 gain.

The harness invokes actual DFlashVerifyInput.prepare_for_verify,
ForwardBatch.init_new, DecodeCudaGraphRunner.load_batch twice and the actual
next-draft-input constructor. It captures a small consumer that reads live
metadata. Transformer compute, attention planning, scheduler and collectives
are excluded; the measured local preparation cycle is not a full verify cycle
or a serving score. All host work and real count H2D creation remain timed.
Two fresh processes and A/A controls are required. Any metadata mismatch,
fallback regression or missing trace reduction rejects this candidate. Source
tests alone establish neither runnable GPU status nor a performance gain.
''', encoding="utf-8", newline="\n")
    rebuilt = compose.load_artifact(target, lru_cache(None)(compose.read_base_source))
    if rebuilt.sources != sources or rebuilt.flags != parent.flags:
        raise ValueError("Export reconstruction mismatch")


if __name__ == "__main__":
    main()
