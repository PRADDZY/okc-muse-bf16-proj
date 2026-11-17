"""S039 actual cache lifecycle with pinned ancestry and fixed ratio-aware budgets.

No model weights. Native FULL/SWA/draft layouts, two real tree implementations,
real async host copies, exact live bytes and allocator recovery are required.
Timing covers cache work only, and cannot establish a full-serving score.
"""
import argparse
from dataclasses import asdict, replace
import gc
import hashlib
import json
from pathlib import Path
import statistics
import time
from unittest.mock import patch

if __package__:
    from serving import bench_window_free as legacy
    from serving.window_free_plan import BASELINE, STAGES, stage_plan
else:
    import bench_window_free as legacy
    from window_free_plan import BASELINE, STAGES, stage_plan

FAMILY = "window_free"
ANCHOR_SHA = "8e56ac729ac956684110f95bd9f97a6c55d02c993cd914018f329f6d5d8f9684"
SCENARIOS = (
    legacy.Scenario("window-boundaries", 4, 2049, 1023, chunk=2047),
    legacy.Scenario("production-chunk-pressure-4", 4, 24577, 8192,
                    chunk=16384, background_sessions=8),
    legacy.Scenario("shared-prefix-forks-4", 4, 8193, 4096, chunk=4095),
    legacy.Scenario("pressure-16", 16, 7169, 2048, background_sessions=20),
    legacy.Scenario("short-window-forks-32", 32, 1025, 512, growth=127, background_sessions=32),
    legacy.Scenario("production-chunk-host-load-abort", 4, 24577, 8192, chunk=16384,
                    force_host_roundtrip=True, abort_after_load=True),
)
PRODUCTION_PRESSURE_CASES = frozenset(c.name for c in SCENARIOS if c.chunk == 16384)


def require_mechanism(case, counters, parent_free_window):
    """A fired callback is not proof that the optimization freed any slots."""
    if case.name not in PRODUCTION_PRESSURE_CASES:
        return {"role": "small_chunk_control" if case.chunk <= legacy.WINDOW else "boundary_control",
                "requires_positive_freeing": False}
    for label in (("stock", "candidate") if parent_free_window else ("candidate",)):
        if counters[label]["window_free_tokens"] <= 0:
            raise AssertionError(f"{case.name}: {label} executed no actual out-of-window freeing")
    return {"role": "production_chunk_pressure", "requires_positive_freeing": True,
            "production_chunk_tokens": 16384,
            "candidate_freed_tokens": counters["candidate"]["window_free_tokens"]}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_identity(stock_root, artifact, manifest):
    import sglang
    root = Path(sglang.__file__).resolve().parents[2]
    plan = stage_plan(manifest["cache_plan"]["stage"])
    assert manifest["protocol_revision"] == 2, "Production-chunk protocol required"
    assert manifest["cache_plan"] == plan, "Cache plan differs from preregistration"
    ancestry = manifest["verified_s034_ancestry"]
    assert ancestry[-1]["candidate"] == "S034-grouped-fa3-reuse"
    assert ancestry[-1]["patch_sha256"] == ANCHOR_SHA
    assert digest((artifact / "patch.diff").read_bytes()) == manifest["patch_sha256"]
    assert digest((artifact / "flags").read_bytes()) == manifest["flags_sha256"]
    for name, expected in manifest["harness_sha256"].items():
        assert digest((Path(__file__).parent / name).read_bytes()) == expected, name
    hashes = {}
    for entry in manifest["files"]:
        path = entry["path"]
        value = digest((root / path).read_bytes())
        assert value == entry["candidate_sha256"], path
        hashes[path] = value
    for path, expected in manifest["preserved_parent_source_sha256"].items():
        assert digest((stock_root / path).read_bytes()) == expected, "Wrong comparison subsystem: " + path
        assert digest((root / path).read_bytes()) == expected, "Inherited implementation changed: " + path
    for entry in manifest["benchmark_reference_files"]:
        for base in (root, stock_root):
            assert digest((base / entry["path"]).read_bytes()) == entry["stock_sha256"], entry["path"]
    parent_hook = (stock_root / legacy.HOOK).read_text()
    candidate_hook = (root / legacy.HOOK).read_text()
    if plan["stage"] == "08":
        assert parent_hook.count("    (envs." + legacy.FLAG + ", False),\n") == 1
        assert parent_hook.replace("    (envs." + legacy.FLAG + ", False),\n", "", 1) == candidate_hook
    else:
        assert parent_hook == candidate_hook
    assert legacy.resolve_hook(stock_root / legacy.HOOK) == plan["parent"]["free_window"]
    assert legacy.resolve_hook(root / legacy.HOOK) == plan["candidate"]["free_window"]
    for explicit in (False, True):
        assert legacy.resolve_hook(stock_root / legacy.HOOK, explicit) == explicit
        assert legacy.resolve_hook(root / legacy.HOOK, explicit) == explicit
    for name, expected in manifest["benchmark_geometry"]["config_sha256"].items():
        assert digest((artifact / name).read_bytes()) == expected, name
    return {"candidate_sources": hashes, "s034_ancestry": ancestry,
            "comparison_parent": manifest["comparison_parent"], "runtime_hooks_verified": True}


class Lifecycle(legacy.Lifecycle):
    def __init__(self, case, core, geometry, plan):
        self.plan = plan
        super().__init__(replace(case, capacity=plan.local_full_capacity), core, geometry,
                         ratio=plan.ratio, host_gb=plan.local_host_gb)
        expected = {"full": (self.case.capacity + 1) * 4096,
                    "swa": (self.swa_capacity + 1) * 11776,
                    "draft": (self.case.capacity + 1) * 2560}
        assert self.pool_bytes == expected, "Actual GPU layout differs from native model geometry"
        entries = self.cache.host_pool_group.entry_map
        self.host_pools = {str(name): {"tokens": entry.host_pool.size,
            "logical_tokens": entry.host_pool.logical_size,
            "bytes_per_token": entry.host_pool.size_per_token,
            "allocated_bytes": entry.host_pool.size * entry.host_pool.size_per_token}
            for name, entry in entries.items()}
        # The draft host sidecar must use exactly the target anchor's tokens.
        from sglang.srt.mem_cache.hicache_storage import PoolName
        assert entries[PoolName.DRAFT].host_pool.logical_size == entries[PoolName.KV].host_pool.logical_size
        self.host_allocated_bytes = sum(v["allocated_bytes"] for v in self.host_pools.values())
        ideal = plan.allocation(8)["combined_host_bytes"]
        # Actual constructor reserves padding pages and splits by padded device
        # bytes. Preserve/record that arithmetic, rather than pretending exact
        # agreement with the ideal capacity model.
        assert abs(self.host_allocated_bytes - ideal) <= ideal * 0.001

    def run(self, free_window, check):
        if not check:
            return super().run(free_window, check)
        import sglang.srt.mem_cache.unified_cache.components.swa as component
        original = component.free_swa_out_of_window_slots
        trace = {"window_free_calls": 0, "window_free_tokens": 0}

        def traced(*args, **kwargs):
            before = self.allocator.swa_available_size()
            result = original(*args, **kwargs)
            trace["window_free_calls"] += 1
            trace["window_free_tokens"] += max(0, self.allocator.swa_available_size() - before)
            return result

        with patch.object(component, "free_swa_out_of_window_slots", traced):
            elapsed, counters = super().run(free_window, check)
        return elapsed, {**counters, **trace}


def paired_summary(pairs, counters, aa_interval, bootstrap):
    gains = [100 * (p["stock"] / p["candidate"] - 1) for p in pairs]
    interval = bootstrap(gains)
    aa_noise = max(abs(v) for v in aa_interval) if aa_interval is not None else None
    no_recompute = all(c["candidate"]["foreground_recompute_tokens"] <= c["stock"]["foreground_recompute_tokens"]
                       for c in counters)
    return {"stock_us": statistics.median(p["stock"] for p in pairs),
            "candidate_us": statistics.median(p["candidate"] for p in pairs),
            "speedup_percent": statistics.median(gains), "paired_bootstrap_95_percent": interval,
            "recompute_no_regression": no_recompute, "aa_noise_percent": aa_noise,
            "beats_aa_noise": aa_noise is not None and interval[0] > aa_noise,
            "complete_stage": "cache lifecycle and transfers; transformer recomputation absent"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1301)
    parser.add_argument("--family", default=FAMILY)
    parser.add_argument("--only", choices=[c.name for c in SCENARIOS])
    parser.add_argument("--blocks", type=int, default=7)
    parser.add_argument("--enable-conditional-stage", action="store_true",
                        help="Coordinator-only later-stage execution after preceding stage qualifies; does not grant promotion")
    args = parser.parse_args()
    import torch
    import bench_moe as timing
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    artifact = Path(__file__).parent
    if not (artifact / "manifest.json").exists():
        artifact = artifact / "candidates/S039-window-free-on-s034"
    manifest = json.loads((artifact / "manifest.json").read_text())
    stage = manifest["cache_plan"]["stage"]
    if stage != "08" and not args.enable_conditional_stage:
        parser.error("Later ratio stages are blocked until the coordinator qualifies the preceding stage")
    parent_plan, candidate_plan = STAGES[stage]
    report = {"status": "RUNNING", "family": args.family, "seed": args.seed,
        "candidate": manifest["name"], "patch_sha256": manifest["patch_sha256"],
        "flags_sha256": manifest["flags_sha256"], "device": torch.cuda.get_device_name(),
        "comparison_parent": manifest["comparison_parent"], "cache_plan": stage_plan(stage),
        "protocol_revision": manifest["protocol_revision"],
        "cases": [], "correctness_cases": [], "official_score": None, "promotion_eligible": False,
        "scope": "one rank, scaled cache pressure, no model computation or serving scheduler",
        "limitations": ["No eight-rank RAM proof or production32 long-window scheduling proof",
                        "Native window and KV cells retained; scaled request traces are synthetic",
                        "Timing omits KV generation/oracle and transformer recomputation; recompute tokens are mandatory",
                        "A/A controls cover repeated cache traces; production interlayer traffic and L2 state are absent"],
        "timing_clock": "synchronized perf_counter, production cache operations and actual host transfer completion",
        "numerical_gate": "exact raw live FULL/SWA/draft KV bytes and complete slot recovery",
        "runtime": {"page_size": 1, "unified_memory": False, "write_policy": "write_through",
                    "io_backend": "kernel", "layout": "page_first", "storage_backend": None}}

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    save()
    try:
        assert args.family == FAMILY and args.blocks >= 7
        assert "H200" in report["device"]
        report["source_identity"] = source_identity(args.stock_root, artifact, manifest)
        geometry = manifest["benchmark_geometry"]
        for core in ("python", "rust"):
            for case in SCENARIOS:
                if args.only and args.only != case.name:
                    continue
                fixtures = {}
                try:
                    fixtures["stock"] = Lifecycle(case, core, geometry, parent_plan)
                    # Identical capacities can reuse the same production fixture
                    # after a complete reset; different stages need distinct pools.
                    fixtures["candidate"] = (fixtures["stock"] if stage == "08" else
                                             Lifecycle(case, core, geometry, candidate_plan))
                    correct = {}
                    for label, plan in (("stock", parent_plan), ("candidate", candidate_plan)):
                        _, correct[label] = fixtures[label].run(plan.free_window, check=True)
                    assert all(v["allocation_failures"] == 0 and v["byte_checks"] > 0 for v in correct.values())
                    assert correct["candidate"]["foreground_recompute_tokens"] <= correct["stock"]["foreground_recompute_tokens"]
                    mechanism = require_mechanism(case, correct, parent_plan.free_window)
                    report["correctness_cases"].append({"name": case.name, "core": core, "status": "PASS",
                        "exact_raw_bytes": True, "counters": correct, "mechanism": mechanism,
                        "actual_pools": {k: {"device_bytes": f.pool_bytes, "host": f.host_pools} for k, f in fixtures.items()}})
                    save()
                    aa = None
                    for kind in ("parent_AA", "candidate"):
                        pairs, counters = [], []
                        for block in range(args.blocks):
                            order = ("stock", "candidate") if block % 2 == 0 else ("candidate", "stock")
                            pair, counts = {}, {}
                            for label in order:
                                is_candidate = label == "candidate" and kind != "parent_AA"
                                key = "candidate" if is_candidate else "stock"
                                plan = candidate_plan if is_candidate else parent_plan
                                pair[label], counts[label] = fixtures[key].run(plan.free_window, check=False)
                            pairs.append(pair)
                            counters.append(counts)
                        result = {"name": f"{kind}-{core}-{case.name}", "kind": kind, "core": core,
                            "scenario": asdict(case), "pairs": pairs, "counters": counters,
                            "local_correctness_pass": True, "promotion_eligible": False,
                            **paired_summary(pairs, counters, aa, timing.bootstrap)}
                        if kind == "parent_AA":
                            aa = result["paired_bootstrap_95_percent"]
                        assert result["recompute_no_regression"], "Foreground recomputation increased"
                        report["cases"].append(result)
                        timing.emit({k: v for k, v in result.items() if k not in ("pairs", "counters")})
                        save()
                finally:
                    # Environment scopes are nested by construction; unwind in
                    # reverse order so a ratio pair cannot leak a tree override.
                    for fixture in reversed(list({id(f): f for f in fixtures.values()}.values())):
                        fixture.close()
                    fixture = None
                    fixtures.clear()
                    gc.collect()
                    torch.cuda.empty_cache()
        assert report["cases"]
        observed = {(c["core"], c["name"]) for c in report["correctness_cases"]
                    if c["mechanism"]["requires_positive_freeing"]}
        expected = {(core, name) for core in ("python", "rust") for name in PRODUCTION_PRESSURE_CASES}
        report["mechanism_coverage_complete"] = observed == expected
        if not args.only:
            assert report["mechanism_coverage_complete"], "Production-chunk pressure coverage is incomplete"
        report["status"] = "PASS"
        report["next_action"] = "Coordinator reviews both fresh processes, A/A noise, all regressions, transfer and recompute counts; no automatic advancement"
    except Exception as exc:
        report.update(status="FAIL", error=type(exc).__name__ + ": " + str(exc)[-4000:])
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
