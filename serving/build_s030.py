"""Build independent route-count buckets on the immutable S018 artifact."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import textwrap

from serving import build_candidates as build
from serving.common import ROOT, write_json

NAME = "S030-route-aware-tiles"
PARENT = "S018-ep-tile-correction"
PARENT_SHA = "7207378a7d17ad1e5e6344cb00f9b5082d0f8e903172b5b5da8a5407368dcf60"
HELPER = "python/sglang/kernels/ops/moe/marlin_route_buckets.py"
MUSE = build.MUSE


def parent_sources():
    directory = ROOT / "candidates" / PARENT
    manifest = json.loads((directory / "manifest.json").read_text())
    patch = (directory / "patch.diff").read_bytes()
    if hashlib.sha256(patch).hexdigest() != PARENT_SHA:
        raise ValueError("S018 source identity changed")
    workspace = ROOT / "private/s030/parent"
    workspace.mkdir(parents=True, exist_ok=True)
    if not (workspace / '.git').exists():
        subprocess.run(['git', 'init', '-q', str(workspace)], check=True, capture_output=True)
    for entry in manifest["files"]:
        path = workspace / entry["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if entry["stock_sha256"]:
            raw = build.stock(entry["path"]).encode()
            if hashlib.sha256(raw).hexdigest() != entry["stock_sha256"]:
                raise ValueError("Pinned base hash mismatch")
            path.write_bytes(raw)
        elif path.exists():
            path.unlink()
    subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "-"],
        cwd=workspace, input=patch, capture_output=True, check=True)
    result = {}
    for entry in manifest["files"]:
        raw = (workspace / entry["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["candidate_sha256"]:
            raise ValueError("Reconstructed S018 hash mismatch: " + entry['path'])
        result[entry["path"]] = raw.decode()
    return result


def candidate_source(source):
    start = source.index("    def _marlin_expert_outputs(")
    end = source.index("    def _forward_marlin(", start)
    fn = ast.parse(textwrap.dedent(source[start:end])).body[0]
    align_start = next(i for i, n in enumerate(fn.body) if isinstance(n, ast.For))
    workspace_index = next(i for i, n in enumerate(fn.body)
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "workspace" for t in n.targets))
    original_alignment = fn.body[align_start:workspace_index]
    original_alignment.extend(ast.parse(
        "route_tables = [(block_size_m, sorted_token_ids, expert_ids, num_tokens_post_padded)]").body)
    adaptive = ast.parse("""
if expert_map is not None and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16 and 32 <= num_tokens and num_tokens * topk <= 8192 and 1 <= self.num_local_experts <= 64:
    from sglang.kernels.ops.moe.marlin_route_buckets import marlin_route_buckets
    route_tables = marlin_route_buckets(local_topk_ids, self.num_local_experts)
else:
    pass
""").body[0]
    adaptive.orelse = original_alignment
    fn.body[align_start:workspace_index] = [adaptive]
    transformed = []
    for node in fn.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "moe_wna16_marlin_gemm":
            loop = ast.parse("for block_size_m, sorted_token_ids, expert_ids, num_tokens_post_padded in route_tables:\n    pass").body[0]
            loop.body = [node]
            transformed.append(loop)
        elif isinstance(node, ast.Return):
            # Preserve both GEMM operands, arithmetic options and final view.
            call = node.value.elts[0].func.value
            assert isinstance(call, ast.Call) and call.func.id == "moe_wna16_marlin_gemm"
            assignment = ast.Assign(targets=[ast.Name(id="cache3", ctx=ast.Store())], value=call)
            loop = ast.parse("for block_size_m, sorted_token_ids, expert_ids, num_tokens_post_padded in route_tables:\n    pass").body[0]
            loop.body = [assignment]
            transformed.extend([loop, *ast.parse("return cache3.view(num_tokens, topk, size_k), local_topk_ids").body])
        else:
            transformed.append(node)
    fn.body = transformed
    rendered = ast.unparse(ast.fix_missing_locations(fn))
    # Long source lines are barred by the official patch contract.
    rendered = rendered.replace(
        "if expert_map is not None and hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16 and (32 <= num_tokens) and (num_tokens * topk <= 8192) and (1 <= self.num_local_experts <= 64):",
        "if (expert_map is not None and hidden_states.is_cuda\n            and hidden_states.dtype == torch.bfloat16 and num_tokens >= 32\n            and num_tokens * topk <= 8192 and 1 <= self.num_local_experts <= 64):")
    lines = []
    for line in rendered.splitlines():
        if "= moe_wna16_marlin_gemm(" in line:
            statement = ast.parse(line.lstrip()).body[0]
            indent = line[:len(line) - len(line.lstrip())]
            call = statement.value
            arguments = [ast.unparse(value) for value in call.args]
            arguments += [key.arg + "=" + ast.unparse(key.value) for key in call.keywords]
            lines.append(indent + ast.unparse(statement.targets[0]) + " = moe_wna16_marlin_gemm(")
            lines.extend(indent + "    " + argument + "," for argument in arguments)
            lines.append(indent + ")")
        else:
            lines.append(line)
    return source[:start] + "\n".join("    " + line if line else "" for line in lines) + "\n\n" + source[end:]


def main():
    target = ROOT / "candidates" / NAME
    if (target / "decision.json").exists():
        raise ValueError("Do not overwrite a decided artifact")
    sources = parent_sources()
    sources[MUSE] = candidate_source(sources[MUSE])
    private_source = ROOT / "private/s030/candidate_moe.py"
    private_source.parent.mkdir(parents=True, exist_ok=True)
    private_source.write_text(sources[MUSE], encoding="utf-8")
    sources[HELPER] = (ROOT / "route_bucket_kernel.py").read_text()
    build.export(NAME, "route_buckets", sources)
    manifest = json.loads((target / "manifest.json").read_text())
    manifest.update(comparison_parent={"candidate": PARENT, "patch_sha256": PARENT_SHA,
        "official_job": "827ee8fe22654896", "official_score": None,
        "official_kind": "passing users16 check; no full score"},
        changed_from_parent=[MUSE, HELPER], promotion_eligible=False,
        numerical_policy="exact route ownership and repeatability; FP64 Marlin operand envelopes; whole-stage relative L2 <= 0.01; full-model gate required",
        benchmark_protocol={"seeds": [1301, 1302], "paired_blocks": 30,
            "minimum_member_ms": 20, "reference": PARENT,
            "measure": "histogram, stable packing, both GEMMs per bucket, shared activation and norm/combine"},
        harness_dependencies=["bench_route_buckets.py", "route_bucket_reference.py", "bench_moe.py",
            "bench_workspace.py", "bench_ep_tiles.py", "bench_ep_tiles_diagnostic.py",
            "marlin_operand_reference.py", "paired_timing.py"])
    manifest['harness_sha256'] = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in manifest['harness_dependencies']}
    write_json(target / "manifest.json", manifest)
    write_json(target / "parents.json", {"comparison_parent": manifest["comparison_parent"], "status": "UNTESTED"})
    (target / "flags").write_bytes((ROOT / "candidates" / PARENT / "flags").read_bytes())


if __name__ == "__main__":
    main()
