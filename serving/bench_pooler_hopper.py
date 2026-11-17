"""S038 projection diagnostics and cold-weight compute screen; never a serving score.

One GPU does not execute or simulate the native collective. Under torchrun with
eight H200s, the same harness additionally checks/times the actual gather and norm.
Imports are lazy so the source, policy and artifact contracts run on a CPU host.
"""
import argparse
import ast
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
from types import SimpleNamespace

FAMILY = "pooler_hopper"
MODEL = "python/sglang/srt/models/muse_spark.py"
HELPER = "python/sglang/srt/layers/communication/muse_spark_gemm_ag.py"
GATHER = "python/sglang/kernels/ops/communication/muse_spark_all_gather.py"
UNQUANT = "python/sglang/srt/layers/quantization/unquant.py"
PARENT_MODEL_SHA256 = "53a80e0ffdd6ca87c26d8ac358c679628606016b17f59fb7bad77bb304cd2612"
PARENT_PATCH_SHA256 = "8e56ac729ac956684110f95bd9f97a6c55d02c993cd914018f329f6d5d8f9684"
CONFIG_NAME = "target-config-6b5fa7b.raw.json"
CONFIG_SHA256 = "439857095414fb030946020aea144b8d3545ce95b704893b341548db2e466567"
BEFORE = "                and torch.cuda.get_device_capability(hidden_states.device) == (10, 3)\n"
AFTER = "                and torch.cuda.get_device_capability(hidden_states.device) in ((9, 0), (10, 3))\n"
TOKENS = (1, 4, 8)
NUMERICAL_TOKENS = tuple(range(1, 9))
DISTRIBUTIONS = ("random", "cancellation", "mixed_exponents", "sparse_power_of_two")
LAYERS, N, K, SHARDS = 62, 4096, 8192, 8
MAX_BF16_ULPS = 2


def screen_state(structural_ok, max_bf16_ulps, finite=True):
    if not structural_ok or not finite:
        return "STRUCTURAL_FAIL"
    if max_bf16_ulps > MAX_BF16_ULPS:
        return "NUMERICAL_REVIEW_REQUIRED"
    return "LOCAL_SCREEN_PASS_REQUIRES_TP8_AND_OFFICIAL"


def ordered_bf16_bits(bits):
    """Monotone signed integer encoding, with both zero signs mapped to zero."""
    unsigned = bits & 0xffff
    return -(unsigned & 0x7fff) if unsigned & 0x8000 else unsigned


def pooler_branch(source, namespace):
    """Compile only the actual model's pooler dispatch statement for contracts."""
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MuseSpark1xMoE")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_forward_experts")
    node = next(n for n in fn.body if isinstance(n, ast.If)
                and ast.unparse(n.test) == "self.pre_expert_proj is None")
    wrapper = ast.parse("def selected(self, hidden_states, sp_active):\n    pass\n").body[0]
    wrapper.body = [node, ast.Return(ast.Name("expert_input", ast.Load()))]
    scope = dict(namespace)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])), MODEL, "exec"), scope)
    return scope["selected"]


def source_attestation(stock_root, runtime_root, manifest):
    parent = (stock_root / MODEL).read_text()
    if hashlib.sha256(parent.encode()).hexdigest() != PARENT_MODEL_SHA256:
        raise ValueError("Reference root is not exact S034")
    if parent.count(BEFORE) != 1:
        raise ValueError("Pooler predicate is not unique")
    expected = parent.replace(BEFORE, AFTER)
    actual = (runtime_root / MODEL).read_text()
    if actual != expected:
        raise ValueError("Runtime S038 is not exactly the one-line S034 derivative")
    if manifest["comparison_parent"]["patch_sha256"] != PARENT_PATCH_SHA256:
        raise ValueError("Wrong comparison parent")
    records = {MODEL: hashlib.sha256(actual.encode()).hexdigest()}
    for entry in manifest["benchmark_reference_files"]:
        path = entry["path"]
        ref, live = (stock_root / path).read_bytes(), (runtime_root / path).read_bytes()
        if ref != live or hashlib.sha256(live).hexdigest() != entry["stock_sha256"]:
            raise ValueError("Unchanged benchmark dependency mismatch: " + path)
        records[path] = hashlib.sha256(live).hexdigest()
    return records


def error_metrics(actual, reference):
    import torch
    a, r = actual.double(), reference.double()
    delta = (a - r).abs()
    def ordered(value):
        bits = value.contiguous().view(torch.int16).to(torch.int32)
        return torch.where(bits < 0, -32768 - bits, bits)
    rounded = reference.to(torch.bfloat16)
    ulps = (ordered(actual) - ordered(rounded)).abs()
    return {"max_abs": float(delta.max()), "mean_abs": float(delta.mean()),
            "relative_l2": float(torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(r).clamp_min(1e-300)),
            "max_bf16_ulps": int(ulps.max()),
            "unequal_elements": int((actual != rounded).sum())}


def collective_assert(condition, message, group=None):
    if group is not None:
        import torch
        import torch.distributed as dist
        value = torch.tensor(int(condition), dtype=torch.int32, device="cuda")
        dist.all_reduce(value, op=dist.ReduceOp.MIN)
        condition = bool(value.item())
    if not condition:
        raise AssertionError(message)


def require_output(output, x, width, group=None):
    import torch
    collective_assert(output.shape == (x.shape[0], width) and output.dtype == torch.bfloat16
                      and output.device == x.device, "Projection structure changed", group)
    collective_assert(bool(torch.isfinite(output).all()), "Nonfinite projection/normalization output", group)


def capture_on_stream(fn, group=None):
    """Warm/capture on one stream; retain output tensors with their CUDA graph."""
    import torch
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    # Passing the actual capture stream also keeps communicator graph setup
    # and post-capture registration on the same stream as its kernel capture.
    with (group.graph_capture(stream=stream) if group is not None else nullcontext()):
        with torch.cuda.graph(graph, stream=stream):
            output = fn()
    torch.cuda.current_stream().wait_stream(stream)
    return graph, output


def make_fixture(m, distribution, seed):
    import torch
    gen = torch.Generator(device="cuda").manual_seed(seed)
    weight = torch.randn(N, K, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.02
    x = torch.randn(m, K, generator=gen, device="cuda", dtype=torch.bfloat16)
    if distribution == "cancellation":
        # Products cancel across the K half boundary; the last term keeps a
        # small, nonzero result. This deliberately probes ULP instability.
        weight[:, K // 2:] = weight[:, :K // 2]
        x[:, K // 2:] = -x[:, :K // 2]
        x[:, -1] *= 0.9921875
    elif distribution == "mixed_exponents":
        powers = (torch.arange(K, device="cuda") % 17 - 8).float()
        scale = torch.exp2(powers).to(torch.bfloat16)
        x *= scale
        weight *= torch.flip(scale, (0,))
    elif distribution == "sparse_power_of_two":
        x.zero_()
        rows = torch.arange(m, device="cuda")
        x[rows, (rows * 997 + seed) % K] = torch.exp2((rows % 7 - 3).float()).to(x.dtype)
    elif distribution != "random":
        raise ValueError(distribution)
    return x.contiguous(), weight.contiguous()


def precision_record(unquant, get_exec):
    import torch
    matmul = torch.backends.cuda.matmul
    return {"requested_bf16_backend": get_exec().kernel.bf16_gemm_backend,
        "initialized_bf16_backend": unquant.get_bf16_gemm_backend().value,
        "hopper_gemv_loaded": unquant._use_hopper_bf16_gemv is not None,
        "cutedsl_loaded": unquant._use_cutedsl_bf16_gemm is not None,
        "split_k_enabled": unquant._enable_bf16_splitk_gemm,
        "allow_bf16_reduced_precision_reduction": matmul.allow_bf16_reduced_precision_reduction,
        "allow_fp16_reduced_precision_reduction": matmul.allow_fp16_reduced_precision_reduction,
        "allow_tf32": matmul.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "precision_flags_modified_by_harness": False,
        "accumulation_claim": "preserved production dispatcher/settings; dtype alone does not certify every cuBLAS reduction"}


def make_norm(eps):
    import torch
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm
    norm = MuseSpark1xRMSNorm(N, eps=eps, zero_centered_gamma=True).cuda().bfloat16()
    norm.weight.copy_(torch.linspace(-0.125, 0.125, N, device="cuda", dtype=torch.bfloat16))
    norm.weight.requires_grad_(False)
    norm.precompute_effective_weight()
    return norm


def numerical_cases(args, report, save, dispatch, gemm_local, gemm_ag, norm, comm, group, graph_of):
    import torch
    import torch.distributed as dist
    from sglang.kernels.ops.communication.muse_spark_all_gather import gemm_ag_supported
    native = group is not None
    for m in NUMERICAL_TOKENS:
        for index, distribution in enumerate(DISTRIBUTIONS):
            x, weight = make_fixture(m, distribution, args.seed + 100 * m + index)
            if native:
                dist.broadcast(x, 0)
                dist.broadcast(weight, 0)
                collective_assert(gemm_ag_supported(comm, x, weight),
                                  "Production gather guard rejected the native fixture", group)
            weight_snapshot, weight_ptr = weight.clone(), weight.data_ptr()
            serial = lambda: torch.cat([gemm_local(SimpleNamespace(world_size=SHARDS, rank=r), x, weight)
                                       for r in range(SHARDS)], dim=-1)
            parent = lambda: dispatch(x, weight, None)
            candidate = (lambda: gemm_ag(comm, x, weight)) if native else serial
            parent_graph, parent_out = graph_of(parent)
            candidate_graph, candidate_out = graph_of(candidate)
            rounds = []
            for iteration in range(3):
                # Preserve the fixture distribution while changing live inputs.
                x.mul_(-0.5 if iteration % 2 == 0 else 2.0)
                input_copy = x.clone()
                eager_parent, eager_candidate = parent(), candidate()
                if native:
                    # Exercise the shared push plane between native gathers.
                    comm.custom_all_reduce(torch.full((m, K), 0.125, dtype=x.dtype, device=x.device))
                parent_graph.replay()
                candidate_graph.replay()
                torch.cuda.synchronize()
                shard_reference = serial()
                require_output(parent_out, x, N, group)
                require_output(candidate_out, x, N, group)
                exact = torch.equal(candidate_out, shard_reference)
                collective_assert(exact and torch.equal(eager_candidate, candidate_out)
                    and torch.equal(eager_parent, parent_out),
                    "Gather/replay differs from unchanged shard or parent computation", group)
                collective_assert(torch.equal(x, input_copy) and torch.equal(weight, weight_snapshot)
                    and weight.data_ptr() == weight_ptr, "Input or immutable weight ownership changed", group)
                oracle = x.double() @ weight.double().t()
                parent_norm, candidate_norm = norm(parent_out), norm(candidate_out)
                require_output(parent_norm, x, N, group)
                require_output(candidate_norm, x, N, group)
                oracle_norm = oracle * torch.rsqrt(oracle.square().mean(-1, keepdim=True) + norm.eps)
                oracle_norm *= norm._get_effective_weight().double()
                comparison = error_metrics(candidate_out, parent_out)
                rounds.append({"iteration": iteration,
                    "serial_shards_equal": exact,
                    "native_gather_equal": exact if native else "NOT_RUN",
                    "parent_candidate": comparison,
                    "parent_fp64": error_metrics(parent_out, oracle),
                    "candidate_fp64": error_metrics(candidate_out, oracle),
                    "following_norm_parent_candidate": error_metrics(candidate_norm, parent_norm),
                    "following_norm_parent_fp64": error_metrics(parent_norm, oracle_norm),
                    "following_norm_candidate_fp64": error_metrics(candidate_norm, oracle_norm),
                    "screen_state": screen_state(True, comparison["max_bf16_ulps"])})
            report["correctness_checks"].append({"tokens": m, "distribution": distribution, "rounds": rounds})
            save()
            del parent_graph, candidate_graph, parent_out, candidate_out, weight, weight_snapshot, x


def measure_sequence(parent, candidate, mutate, compare, graph_of, bench, group):
    """Validate each fresh pair outside events; never filter timings by gains."""
    import torch
    import torch.distributed as dist
    from paired_timing import timed_pair
    old, old_out = graph_of(parent)
    new, new_out = graph_of(candidate)
    checks = []
    def elapsed(graph, repeats):
        value = bench.elapsed_ms(graph, repeats)
        if group is not None:
            tensor = torch.tensor(value, dtype=torch.float64, device="cuda")
            dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
            value = tensor.item()
        return value
    trial = max(min(elapsed(old, 3), elapsed(new, 3)) / 3, 0.001)
    repeats = max(1, math.ceil(20 / trial))
    pairs, timings = [], []
    for index in range(30):
        mutate()
        order = (("stock", old), ("candidate", new)) if index % 2 == 0 else (("candidate", new), ("stock", old))
        times, block = timed_pair(order, repeats, 20, elapsed)
        pairs.append(times)
        timings.append(block)
        checks.append(compare(old_out, new_out))
    gains = [100 * (p["stock"] / p["candidate"] - 1) for p in pairs]
    return {"stock_us": statistics.median(p["stock"] for p in pairs),
        "candidate_us": statistics.median(p["candidate"] for p in pairs),
        "speedup_percent": statistics.median(gains), "paired_bootstrap_95_percent": bench.bootstrap(gains),
        "pairs": pairs, "timing_blocks": timings, "blocks": 30, "block_ms_target": 20,
        "initial_repeats_per_block": repeats, "correctness_comparisons": checks,
        "local_correctness_pass": all(c["max_bf16_ulps"] <= MAX_BF16_ULPS for c in checks),
        "promotion_eligible": False, "serving_promotion_eligible": False}


def timing_cases(args, report, save, dispatch, gemm_local, gemm_ag, norm, comm, group, graph_of, bench):
    import torch
    import torch.distributed as dist
    gen = torch.Generator(device="cuda").manual_seed(args.seed + 90000)
    weights = [torch.randn(N, K, generator=gen, device="cuda", dtype=torch.bfloat16) * 0.02 for _ in range(LAYERS)]
    if group is not None:
        for w in weights:
            dist.broadcast(w, 0)
    if len({w.data_ptr() for w in weights}) != LAYERS:
        raise AssertionError("Each layer must own distinct weights")
    report["weight_rotation"] = {"distinct_weight_tensors": LAYERS,
        "full_weight_bytes": sum(w.numel() * w.element_size() for w in weights),
        "candidate_shard_bytes_read_per_sequence": LAYERS * N * K * 2 // SHARDS,
        "cache_scope": "62 distinct weights per graph replay; no warm single-layer timing",
        "l2_cache_bytes_if_exposed": getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "L2_cache_size", None),
        "explicit_l2_flush": False,
        "weights_retained_full_precision": True}
    rank = group.rank_in_group if group is not None else 0
    lo, hi = rank * N // SHARDS, (rank + 1) * N // SHARDS
    for m in TOKENS:
        inputs = [torch.randn(m, K, generator=gen, device="cuda", dtype=torch.bfloat16) for _ in range(LAYERS)]
        def mutate():
            for x in inputs:
                x.normal_(generator=gen)
                if group is not None:
                    dist.broadcast(x, 0)
        if group is None:
            parent = lambda: tuple(dispatch(x, w, None)[:, lo:hi] for x, w in zip(inputs, weights))
            candidate = lambda: tuple(gemm_local(SimpleNamespace(world_size=SHARDS, rank=rank), x, w)
                                      for x, w in zip(inputs, weights))
        else:
            parent = lambda: tuple(norm(dispatch(x, w, None)) for x, w in zip(inputs, weights))
            candidate = lambda: tuple(norm(gemm_ag(comm, x, w)) for x, w in zip(inputs, weights))
        def compare(left, right, exact=False):
            maxima, max_abs = [], []
            for x, a, b in zip(inputs, left, right):
                width = N if group is not None else N // SHARDS
                require_output(a, x, width, group)
                require_output(b, x, width, group)
                if exact:
                    collective_assert(torch.equal(a, b), "Parent A/A changed output", group)
                metric = error_metrics(b, a)
                maxima.append(metric["max_bf16_ulps"])
                max_abs.append(metric["max_abs"])
            return {"max_bf16_ulps": max(maxima), "max_abs": max(max_abs),
                    "stage": "projection" if group is None else "projection_then_norm"}
        case = measure_sequence(parent, candidate, mutate, compare, graph_of, bench, group)
        case.update(name=f"pooler-m{m}-62-weights-" + ("compute-only" if group is None else "tp8-norm"),
            tokens=m, sequence_layers=LAYERS, reference="exact S034 projection dispatcher",
            measurement="full pooler vs one full-K output shard; no collective/norm" if group is None
                        else "pooler + actual multicast gather + pre-expert norm; 62 independent stages",
            correctness_gate="empirical 2 BF16 ULP projection screen; separate FP64/normalization diagnostics",
            collective_validation="NOT_RUN" if group is None else "PASS",
            official_score=None, numerical_status=screen_state(True, max(c["max_bf16_ulps"] for c in case["correctness_comparisons"])))
        if group is not None:
            # Normalization ULPs are diagnostics; the declared 2-ULP envelope
            # applies to the raw projection checks above, not an invented norm tolerance.
            case["correctness_gate"] = "exact native gather; following-norm differences diagnostic; raw projection envelope checked separately"
            case["local_correctness_pass"] = None
            case["numerical_status"] = "FOLLOWING_NORM_DIAGNOSTIC"
        report["cases"].append(case)
        save()
        if m in (1, 8):
            aa = measure_sequence(parent, parent, mutate, lambda a, b: compare(a, b, True), graph_of, bench, group)
            aa.update(name=f"parent-AA-m{m}-62-weights", tokens=m, sequence_layers=LAYERS,
                      correctness_gate="exact parent A/A", measurement="parent control; independent captures",
                      numerical_status="EXACT_CONTROL_PASS", official_score=None)
            report["cases"].append(aa)
            save()


def main():
    import torch
    import torch.distributed as dist
    import sglang
    import bench_moe as bench
    from sglang.srt.runtime_context import get_context, get_exec
    from sglang.srt.layers.quantization import unquant
    from sglang.srt.layers.communication.muse_spark_gemm_ag import gemm_ag, gemm_local
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(1301, 1302))
    parser.add_argument("--family", choices=(FAMILY,), default=FAMILY)
    args = parser.parse_args()
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    if world not in (1, 8):
        raise ValueError("Only one-GPU diagnostics or real TP8 are supported")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    report = {"status": "RUNNING", "family": FAMILY, "seed": args.seed, "cases": [],
        "correctness_checks": [], "device": torch.cuda.get_device_name(), "world_size": world,
        "physical_gpu_count_in_process": torch.cuda.device_count(), "official_score": None,
        "serving_promotion_eligible": False, "deployable": False,
        "native_gather_validation": "NOT_RUN" if world == 1 else "RUNNING",
        "reference": "exact S034", "scope": "component sequence, not full model or service",
        "numerical_policy": {"projection_empirical_max_bf16_ulps": MAX_BF16_ULPS,
            "source": "PR45015 head11e4fac074a62cc74d645a56ab51a06a306a27be",
            "exceedance": "NUMERICAL_REVIEW_REQUIRED; no threshold relaxation",
            "normalization_tolerance": None, "execution_PASS_is_not_numerical_qualification": True}}
    def save():
        if rank == 0:
            args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    save()
    group = None
    try:
        if "H200" not in report["device"] or torch.cuda.get_device_capability() != (9, 0):
            raise RuntimeError("This screen requires H200 SM90")
        manifest_path = args.stock_root.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        root = Path(sglang.__file__).resolve().parents[2]
        report["source_sha256"] = source_attestation(args.stock_root, root, manifest)
        config_bytes = (manifest_path.parent / CONFIG_NAME).read_bytes()
        if hashlib.sha256(config_bytes).hexdigest() != CONFIG_SHA256:
            raise ValueError("Target fixture hash mismatch")
        config = json.loads(config_bytes)["text_config"]
        if (config["num_hidden_layers"], config["moe_hidden_size"], config["hidden_size"]) != (LAYERS, N, K):
            raise ValueError("Unexpected target pooler geometry")
        with torch.inference_mode(), get_context().override_server_args():
            # Both arms use the same initialized runtime dispatcher. Do not
            # alter torch precision flags to manufacture agreement or a gain.
            unquant.initialize_bf16_gemm_config()
            report["precision"] = precision_record(unquant, get_exec)
            if report["precision"]["requested_bf16_backend"] != "auto":
                raise RuntimeError("Expected the pinned default BF16 backend")
            norm = make_norm(config["rms_norm_eps"])
            if world == 8:
                from sglang.srt.distributed.parallel_state import GroupCoordinator
                dist.init_process_group("nccl", timeout=timedelta(minutes=5))
                group = GroupCoordinator([list(range(world))], int(os.environ["LOCAL_RANK"]), "nccl",
                    use_pynccl=True, use_mscclpp=False, use_custom_allreduce=True,
                    use_torch_symm_mem_all_reduce=False, use_hpu_communicator=False,
                    use_xpu_communicator=False, group_name="s038-pooler")
                from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
                comm = group.ca_comm
                if not isinstance(comm, CustomAllReduceV2) or comm.disabled or not comm.has_multicast:
                    raise RuntimeError("Real TP8 multicast communicator is required")
                if comm.max_push_size < 8 * N * 2 or comm.config.num_push_blocks < 2:
                    raise RuntimeError("Existing production push capacity is insufficient")
                report["communicator"] = {"world_size": comm.world_size, "max_push_size": comm.max_push_size,
                    "has_multicast": comm.has_multicast, "workspace_resized_by_harness": False}
            else:
                comm = None
            graph_of = lambda fn: capture_on_stream(fn, group)
            numerical_cases(args, report, save, unquant.bf16_gemm_dispatch, gemm_local, gemm_ag,
                            norm, comm, group, graph_of)
            timing_cases(args, report, save, unquant.bf16_gemm_dispatch, gemm_local, gemm_ag,
                         norm, comm, group, graph_of, bench)
            observed = [r["parent_candidate"]["max_bf16_ulps"]
                        for c in report["correctness_checks"] for r in c["rounds"]]
            observed += [c["max_bf16_ulps"] for row in report["cases"]
                         if row["name"].endswith("compute-only") for c in row["correctness_comparisons"]]
            if group is not None:
                maximum = torch.tensor(max(observed), dtype=torch.int32, device="cuda")
                dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
                observed.append(int(maximum.item()))
            report["numerical_status"] = screen_state(True, max(observed))
            report["empirical_max_bf16_ulps"] = max(observed)
            report["numerical_screen_pass"] = max(observed) <= MAX_BF16_ULPS
            report["native_gather_validation"] = "PASS" if world == 8 else "NOT_RUN"
            report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            report["status"] = "PASS"
    except Exception as exc:
        report.update(status="FAIL", numerical_status="STRUCTURAL_FAIL",
                      error=type(exc).__name__ + ": " + str(exc)[-3000:])
        raise
    finally:
        save()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
