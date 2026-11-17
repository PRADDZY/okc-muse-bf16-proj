"""Source extraction and trace contracts for the S040 host-count screen.

This helper has no torch dependency. The submission contains only the registry
edit, not this benchmark machinery.
"""
import ast


REGISTRY = "python/sglang/srt/model_executor/cuda_graph_buffer_registry.py"
FORWARD = "python/sglang/srt/model_executor/forward_batch_info.py"
RUNNER = "python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py"
VERIFY = "python/sglang/srt/speculative/dflash_info.py"
DRAFT = "python/sglang/srt/speculative/draft_worker_common.py"
REFERENCES = (FORWARD, RUNNER, VERIFY, DRAFT,
              "python/sglang/srt/speculative/dflash_info_v2.py",
              "python/sglang/srt/speculative/spec_utils.py",
              "python/sglang/srt/speculative/spec_info.py",
              "python/sglang/srt/managers/schedule_batch.py",
              "python/sglang/srt/model_executor/model_runner.py",
              "python/sglang/srt/runtime_context.py",
              "python/sglang/srt/mem_cache/kv_index_translator.py",
              "python/sglang/srt/mem_cache/kv_loc_plan.py")


def function_from_source(source, name, namespace, *, class_name=None, nested=False):
    """Execute the exact selected AST, with postponed type annotations."""
    tree = ast.parse(source)
    body = tree.body
    if class_name:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == class_name).body
    nodes = ast.walk(ast.Module(body=body, type_ignores=[])) if nested else body
    matches = [n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one function {name}, got {len(matches)}")
    node = matches[0]
    node.decorator_list = []
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), node],
                        type_ignores=[])
    scope = dict(namespace)
    exec(compile(ast.fix_missing_locations(module), "<pinned-host-count>", "exec"), scope)
    return scope[name]


def metadata_trace_summary(events, label):
    """Count CPU operators and actual CUDA enqueue calls inside a post-fill span.

    Scalar copy can use a device memcpy rather than a kernel; both are GPU
    operations. Keep their separate counts instead of calling a memcpy a kernel.
    """
    spans = [e for e in events if e.get("name") == label and "dur" in e]
    if len(spans) != 1:
        raise ValueError(f"Expected one trace range {label}")
    span = spans[0]
    inside = [e for e in events if e.get("tid") == span.get("tid")
              and span["ts"] <= e.get("ts", -1) < span["ts"] + span["dur"]]
    operators = [e["name"] for e in inside if e.get("cat") == "cpu_op"]
    launches = [e["name"] for e in inside if e.get("cat") == "cuda_runtime"
                and ("cudaLaunchKernel" in e.get("name", "")
                     or "cudaLaunchCooperativeKernel" in e.get("name", ""))]
    copies = [e["name"] for e in inside if e.get("cat") == "cuda_runtime"
              and "cudaMemcpyAsync" in e.get("name", "")]
    return {"operators": operators, "kernel_enqueues": launches,
            "memcpy_enqueues": copies, "gpu_enqueues": len(launches) + len(copies)}


def assert_metadata_trace(parent, candidate):
    for name in ("aten::sub", "aten::clamp", "aten::copy_"):
        if parent["operators"].count(name) != 1:
            raise AssertionError(("Parent operator trace changed", name, parent))
    if candidate["operators"].count("aten::fill_") != 1:
        raise AssertionError(("Candidate did not fill", candidate))
    if any(x in candidate["operators"] for x in ("aten::sub", "aten::clamp", "aten::copy_")):
        raise AssertionError(("Candidate retained GPU count math/copy", candidate))
    if (parent["gpu_enqueues"], candidate["gpu_enqueues"]) != (3, 1):
        raise AssertionError(("Expected three to one GPU operations", parent, candidate))


def qualify_local(cases, controls):
    """Conservative local evidence gate; never a serving-score promotion."""
    if not controls:
        return False
    noise = max(abs(x) for c in controls for x in c["paired_bootstrap_95_percent"])
    return bool(cases) and all(c["paired_bootstrap_95_percent"][0] > noise for c in cases)
