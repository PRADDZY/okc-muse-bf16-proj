"""CPU-only tests for Daytona benchmark dispatch and timing helpers."""

import json
from types import SimpleNamespace
import unittest

from tools.daytona_benchmark_helpers import (
    ag_plan_activation_gate,
    balanced_arm_orders,
    classify_raw_comparison,
    classify_target_screen,
    compare_effective_manifests,
    compare_manifest_arms,
    confidence_interval_within_bounds,
    cutlass_pooler256_activation_gate,
    dispatch_state_snapshot,
    ensure_workspace_capacity,
    effective_manifest,
    freeze_dispatch_state,
    jsonable,
    module_route_selector_snapshot,
    primitive_call_arguments,
    project_overhead_samples,
    paired_ratio_summary,
    record_replay_correctness,
    required_enabled_arm,
    required_enabled_arms,
    rs128_activation_gate,
    scored_samples_valid,
    validate_rs128_runner_options,
    validate_screening_runner_options,
    validity_summary,
)


class DaytonaBenchmarkHelperTests(unittest.TestCase):
    def test_composite_mismatch_fails_without_moving_resources(self):
        resource = object()
        left = {"chenwainuo": {"sel": {("pooler", 8): (1, resource, 2, 3, 4096)}}}
        right = {"chenwainuo": {"sel": {("pooler", 8): (2, resource, 2, 3, 4096)}}}
        self.assertNotEqual(dispatch_state_snapshot(left), dispatch_state_snapshot(right))
        with self.assertRaisesRegex(ValueError, "cannot safely freeze"):
            freeze_dispatch_state(left, right)
        self.assertIs(right["chenwainuo"]["sel"][("pooler", 8)][1], resource)

    def test_ag_plan_algorithm_is_attested(self):
        a = {"ag": {"plans": {("o", 256): ("tn", object(), SimpleNamespace(data=[1, 2]))}}}
        b = {"ag": {"plans": {("o", 256): ("tn", object(), SimpleNamespace(data=[1, 3]))}}}
        self.assertNotEqual(dispatch_state_snapshot(a), dispatch_state_snapshot(b))
        with self.assertRaises(ValueError):
            freeze_dispatch_state(a, b)

    def test_freeze_nested_vjeux_choices_preserves_local_resources(self):
        left = {"vjeux": {"choice": {("unpooler", 1): ("cgemv",)}, "packed": object()}}
        right_resource = object()
        right = {"vjeux": {"choice": {("unpooler", 1): ("sgemv",)}, "packed": right_resource}}
        record = freeze_dispatch_state(left, right)
        self.assertEqual(right["vjeux"]["choice"], left["vjeux"]["choice"])
        self.assertIs(right["vjeux"]["packed"], right_resource)
        self.assertIn("vjeux", record["nested"])

    def test_ag_plan_gate_rejects_fallback_and_wrong_mode(self):
        manifest = {"effective": {"per_shape_dispatch": {"scored:256:qkv_gate:normal": [{"function": "run"}]}}}
        state = {"ag": {"plans": {("qkv_gate", 256): ("rownn",)}}}
        self.assertTrue(ag_plan_activation_gate(state, manifest, "qkv_gate:256:rownn")["passed"])
        self.assertFalse(ag_plan_activation_gate(state, manifest, "qkv_gate:256:tn")["passed"])
        self.assertFalse(ag_plan_activation_gate({"ag": {"plans": {}}}, manifest, "qkv_gate:256:rownn")["passed"])
        self.assertFalse(ag_plan_activation_gate(state, {}, "qkv_gate:256:rownn")["passed"])

    def test_freeze_copies_all_dispatch_choices_but_keeps_module_resources(self):
        incumbent_plan = object()
        incumbent_lt = object()
        candidate_plan = object()
        candidate_lt = object()
        incumbent = {
            "choice": {("pooler", 16): ("torch",)},
            "choice_alt": {("pooler", 16): ("sk2",)},
            "combo_route_choices": {("pooler", 16): ("parent",)},
            "disabled": {("pooler", "wide", 64)},
            "klarge_lt": incumbent_lt,
            "klarge_plans": {("pooler", 128): incumbent_plan},
        }
        candidate = {
            "choice": {("pooler", 16): ("candidate",)},
            "choice_alt": {("pooler", 16): ("candidate_alt",)},
            "combo_route_choices": {("pooler", 16): ("candidate_route",)},
            "disabled": set(),
            "routes": frozenset({("pooler", 16)}),
            "rs128_routes": {("pooler", 128): object()},
            "rs128_dispatch": {("pooler", 128): {"variant": "d2s5hzwP", "ks": 7}},
            "klarge_lt": candidate_lt,
            "klarge_plans": {("pooler", 128): candidate_plan},
        }

        accounting = freeze_dispatch_state(incumbent, candidate)

        self.assertEqual(candidate["choice"], incumbent["choice"])
        self.assertEqual(candidate["choice_alt"], incumbent["choice_alt"])
        self.assertEqual(candidate["combo_route_choices"], incumbent["combo_route_choices"])
        self.assertEqual(candidate["disabled"], incumbent["disabled"])
        self.assertNotIn("routes", candidate)
        self.assertIn(("pooler", 128), candidate["rs128_routes"])
        self.assertEqual(candidate["rs128_dispatch"][("pooler", 128)]["ks"], 7)
        self.assertIs(candidate["klarge_lt"], candidate_lt)
        self.assertIs(candidate["klarge_plans"][("pooler", 128)], candidate_plan)
        self.assertEqual(accounting["copied"], [
            "choice", "choice_alt", "combo_route_choices", "disabled",
        ])
        self.assertEqual(accounting["removed"], ["routes"])
        self.assertEqual(accounting["preserved"], ["rs128_dispatch", "rs128_routes"])

    def test_static_fallback_state_is_frozen_and_snapshotted_safely(self):
        reference = {
            "sm90": True,
            "old_paths": False,
            "nsm": 132,
            "cut_layers": {"pooler", "unpooler"},
            "sk2": {"pooler:16": object(), "unpooler:16": object()},
            "router_f32": object(),
        }
        candidate = {
            "sm90": False,
            "old_paths": True,
            "nsm": 1,
            "cut_layers": set(),
            "sk2": {"pooler:16": object(), "unpooler:16": object()},
            "router_f32": object(),
            "klarge_lt": object(),
        }
        candidate_router_f32 = candidate["router_f32"]

        accounting = freeze_dispatch_state(reference, candidate)
        self.assertEqual(candidate["sm90"], True)
        self.assertEqual(candidate["old_paths"], False)
        self.assertEqual(candidate["nsm"], 132)
        self.assertEqual(candidate["cut_layers"], {"pooler", "unpooler"})
        self.assertIsNot(candidate["sk2"], reference["sk2"])
        self.assertIsNot(candidate["sk2"]["pooler:16"], reference["sk2"]["pooler:16"])
        self.assertIs(candidate["router_f32"], candidate_router_f32)
        self.assertIsNot(candidate["router_f32"], reference["router_f32"])
        self.assertIsNotNone(candidate["klarge_lt"])
        self.assertTrue({"sm90", "old_paths", "nsm", "cut_layers"}.issubset(
            accounting["copied"]))

        snapshot = dispatch_state_snapshot(candidate)
        manifest = effective_manifest({}, {}, snapshot, {}, {})
        effective_json = json.dumps(manifest["effective"], sort_keys=True)
        self.assertIn('"sm90": true', effective_json)
        self.assertIn('"old_paths": false', effective_json)
        self.assertIn('"nsm": 132', effective_json)
        self.assertEqual(snapshot["sk2"]["members"], ["pooler:16", "unpooler:16"])
        self.assertEqual(snapshot["router_f32"], {"present": True, "non_null": True})
        self.assertEqual(snapshot["klarge_lt"], {"present": True, "non_null": True})

        module_snapshot = module_route_selector_snapshot(SimpleNamespace(
            USE_SK2=True,
            ROUTE_ROUTER=[(32, "skinny"), (256, "wide")],
            TMA_CONFIGS={("pooler", 0): (1, 2, 8, 4)},
        ))
        self.assertEqual(module_snapshot, {
            "ROUTE_ROUTER": [[32, "skinny"], [256, "wide"]],
            "TMA_CONFIGS": {"pooler:0": [1, 2, 8, 4]},
            "USE_SK2": True,
        })
        self.assertEqual(json.dumps(jsonable(float("inf")), allow_nan=False),
                         '{"nonfinite_float": "inf"}')

    def test_required_manifest_comparison_fails_closed_when_arm_is_missing(self):
        result = compare_manifest_arms(
            {"candidate": {"effective": {}}}, "candidate", "aa_control", True)
        self.assertEqual(result["manifest_missing"], ["aa_control"])
        self.assertTrue(result["blocked"])
        self.assertFalse(result["undeclared_equal"])

    def test_required_aa_arm_must_remain_enabled_after_correctness(self):
        result = required_enabled_arm("aa_control", ["candidate"], required=True)
        self.assertFalse(result["passed"])
        self.assertFalse(result["enabled_after_correctness"])
        self.assertIn("did not pass correctness", result["reason"])
        optional = required_enabled_arm("aa_control", ["candidate"], required=False)
        self.assertTrue(optional["passed"])

    def test_required_comparison_arms_fail_closed_after_correctness(self):
        required = ["incumbent", "candidate", "control", "aa_control"]
        passed = required_enabled_arms(required, required)
        self.assertTrue(passed["passed"])
        self.assertEqual(passed["failures"], [])

        missing = required_enabled_arms(required, ["incumbent", "aa_control"])
        self.assertFalse(missing["passed"])
        self.assertEqual(missing["failures"], ["candidate", "control"])

    def test_rs128_runner_requires_aa_and_incumbent_controls(self):
        validate_rs128_runner_options(False, False, False)
        validate_rs128_runner_options(True, True, True)
        with self.assertRaisesRegex(ValueError, "requires --aa-control and --freeze-to-incumbent"):
            validate_rs128_runner_options(True, False, False)
        with self.assertRaisesRegex(ValueError, "requires --freeze-to-incumbent"):
            validate_rs128_runner_options(True, True, False)
        with self.assertRaisesRegex(ValueError, "requires --aa-control"):
            validate_rs128_runner_options(True, False, True)

    @staticmethod
    def _rs128_manifest():
        routes = {key: {"variant": "d2s5hzwP"} for key in (
            "qkv_gate:128", "pooler:128", "unpooler:128")}
        traces = {}
        for layer in ("qkv_gate", "pooler", "unpooler"):
            traces[f"scored:128:{layer}:normal"] = [
                {"function": "_rs128_run", "arguments": {"KS": 7}},
            ]
        return {"effective": {
            "declared_treatments": {"rs128_dispatch": routes},
            "per_shape_dispatch": traces,
        }}

    def test_rs128_activation_gate_requires_all_registered_routes_and_hits(self):
        result = rs128_activation_gate(self._rs128_manifest())
        self.assertTrue(result["required"])
        self.assertTrue(result["passed"])
        self.assertEqual(result["failures"], [])
        self.assertTrue(all(item["passed"] for item in result["routes"]))

    def test_rs128_activation_gate_rejects_missing_route_metadata(self):
        manifest = self._rs128_manifest()
        del manifest["effective"]["declared_treatments"]["rs128_dispatch"]["pooler:128"]

        result = rs128_activation_gate(manifest)

        self.assertFalse(result["passed"])
        self.assertEqual(result["failures"], ["pooler:128"])
        self.assertIn("route_not_registered", result["routes"][1]["reasons"])

    def test_rs128_activation_gate_rejects_missing_trace_hit(self):
        manifest = self._rs128_manifest()
        manifest["effective"]["per_shape_dispatch"]["scored:128:unpooler:normal"] = []

        result = rs128_activation_gate(manifest)

        self.assertFalse(result["passed"])
        self.assertEqual(result["failures"], ["unpooler:128"])
        self.assertIn("kernel_call_not_observed", result["routes"][2]["reasons"])

    def test_rs128_activation_gate_rejects_extra_declared_routes(self):
        manifest = self._rs128_manifest()
        manifest["effective"]["declared_treatments"]["rs128_dispatch"]["router:128"] = {
            "variant": "unexpected",
        }

        result = rs128_activation_gate(manifest)

        self.assertFalse(result["passed"])
        self.assertEqual(result["unexpected_route_keys"], ["router:128"])
        self.assertEqual(result["failures"], ["unexpected:router:128"])

    def test_rs128_activation_gate_is_opt_in_for_other_candidates(self):
        result = rs128_activation_gate({}, required=False)
        self.assertFalse(result["required"])
        self.assertTrue(result["passed"])
        self.assertEqual(result["routes"], [])

    def test_screening_options_require_controls_and_reject_diagnostic_modes(self):
        validate_screening_runner_options(False, False, False, False)
        validate_screening_runner_options(False, True, True, True)
        with self.assertRaisesRegex(ValueError, "requires --aa-control and --freeze-to-incumbent"):
            validate_screening_runner_options(False, True, False, False)
        with self.assertRaisesRegex(ValueError, "select only one"):
            validate_screening_runner_options(True, True, True, True)
        with self.assertRaisesRegex(ValueError, "full benchmark mode"):
            validate_screening_runner_options(False, True, True, True, diagnostic_mode=True)
        with self.assertRaisesRegex(ValueError, "full benchmark mode"):
            validate_screening_runner_options(True, False, True, True, diagnostic_mode=True)

    @staticmethod
    def _cutlass_manifest():
        return effective_manifest(
            {"file": "submission.pilot_cutlass64_forced.py", "sha256": "candidate"},
            {},
            {"dispatch_treatments": {"pooler:256": {"backend": "cutlass"}}},
            {},
            {"scored:256:pooler:normal": [{
                "function": "_run",
                "arguments": {"choice": ["cutlass"], "layer": "pooler", "m": 256},
            }]},
        )

    def test_cutlass_activation_gate_requires_exact_registered_treatment_and_hit(self):
        result = cutlass_pooler256_activation_gate(self._cutlass_manifest())
        self.assertTrue(result["required"])
        self.assertTrue(result["passed"])
        self.assertTrue(result["registered"])
        self.assertEqual(result["kernel_call_hits"], 1)
        self.assertEqual(result["unexpected_route_keys"], [])

    def test_cutlass_activation_gate_rejects_wrong_backend_and_extra_treatment(self):
        manifest = self._cutlass_manifest()
        manifest["effective"]["declared_treatments"]["dispatch_treatments"]["pooler:256"]["backend"] = "gq"
        manifest["effective"]["declared_treatments"]["dispatch_treatments"]["router:128"] = {
            "backend": "cutlass",
        }
        result = cutlass_pooler256_activation_gate(manifest)
        self.assertFalse(result["passed"])
        self.assertFalse(result["registered"])
        self.assertEqual(result["unexpected_route_keys"], ["router:128"])

    def test_cutlass_activation_gate_rejects_missing_treatment_registration(self):
        manifest = self._cutlass_manifest()
        del manifest["effective"]["declared_treatments"]["dispatch_treatments"]

        result = cutlass_pooler256_activation_gate(manifest)

        self.assertFalse(result["passed"])
        self.assertFalse(result["registered"])
        self.assertIn("cutlass_treatment_not_registered", result["failures"])

    def test_cutlass_activation_gate_rejects_missing_or_wrong_trace_hit(self):
        manifest = self._cutlass_manifest()
        manifest["effective"]["per_shape_dispatch"]["scored:256:pooler:normal"][0]["arguments"]["choice"] = ["gq"]
        result = cutlass_pooler256_activation_gate(manifest)
        self.assertFalse(result["passed"])
        self.assertIn("cutlass_kernel_call_not_observed", result["failures"])

    def test_cutlass_declared_difference_is_scoped_to_pooler256(self):
        candidate = self._cutlass_manifest()
        incumbent = effective_manifest(
            {"file": "submission.py", "sha256": "incumbent"}, {}, {}, {},
            {"scored:256:pooler:normal": [{
                "function": "_run",
                "arguments": {"choice": ["gq"], "layer": "pooler", "m": 256},
            }]},
        )
        result = compare_effective_manifests(
            incumbent, candidate, allow_declared_treatments=True)
        self.assertFalse(result["equal"])
        self.assertTrue(result["undeclared_equal"])
        self.assertTrue(result["declared_differences"])

        other_shape = effective_manifest(
            {"file": "candidate.py", "sha256": "candidate"}, {},
            {"dispatch_treatments": {"pooler:256": {"backend": "cutlass"}}}, {},
            {"scored:128:pooler:normal": [{
                "function": "_run", "arguments": {"choice": ["cutlass"]},
            }]},
        )
        result = compare_effective_manifests(
            incumbent, other_shape, allow_declared_treatments=True)
        self.assertFalse(result["undeclared_equal"])

    def test_workspace_capacity_replaces_small_workspace_and_preserves_attributes(self):
        class FakeWorkspace:
            def __init__(self, size, device="cuda:0", dtype="uint8"):
                self.size = size
                self.device = device
                self.dtype = dtype

            def numel(self):
                return self.size

        class FakePlan:
            def __init__(self, required, workspace):
                self.required_workspace = required
                self.workspace = workspace

        original = FakeWorkspace(3)
        plan = FakePlan(7, original)
        allocated = []

        def allocate(size, previous):
            allocated.append((size, previous.device, previous.dtype))
            return FakeWorkspace(size, previous.device, previous.dtype)

        accounting = ensure_workspace_capacity(plan, allocate)
        self.assertIsNot(plan.workspace, original)
        self.assertEqual(plan.workspace.numel(), 7)
        self.assertEqual((plan.workspace.device, plan.workspace.dtype), ("cuda:0", "uint8"))
        self.assertEqual(allocated, [(7, "cuda:0", "uint8")])
        self.assertEqual(accounting, {
            "required_numel": 7, "previous_numel": 3,
            "allocated_numel": 7, "replaced": True,
        })

        no_change = ensure_workspace_capacity(plan, allocate)
        self.assertFalse(no_change["replaced"])
        self.assertEqual(no_change["allocated_numel"], 7)

    def test_primitive_call_arguments_are_bounded_and_stable(self):
        class TensorLike:
            pass

        values = {
            "layer": "pooler",
            "m": 128,
            "cfg": {"tile": 15, "stages": 4},
            "state": {"huge": "ignored"},
            "x": TensorLike(),
            "long": "x" * 129,
        }
        self.assertEqual(primitive_call_arguments(values), {
            "cfg": {"stages": 4, "tile": 15},
            "layer": "pooler",
            "m": 128,
        })

    def test_candidate_rs128_treatment_is_declared_and_scoped(self):
        reference_state = {"choice": {("pooler", 128): ("torch",)}}
        route_objects = {("pooler", 128): object()}
        candidate_state = {
            "choice": {("pooler", 128): ("torch",)},
            "rs128_routes": route_objects,
            "rs128_dispatch": {
                ("pooler", 128): {
                    "variant": "d2s5hzwP", "nt": 128, "stages": 5,
                    "gs": 1, "ks": 7, "flags": 42999939,
                },
            },
        }
        freeze_dispatch_state(reference_state, candidate_state)
        self.assertIs(candidate_state["rs128_routes"], route_objects)
        snapshot = dispatch_state_snapshot(candidate_state)
        self.assertNotIn("rs128_routes", snapshot)
        self.assertIn("rs128_dispatch", snapshot)
        ref_manifest = effective_manifest(
            {"file": "submission.py", "sha256": "base"}, {},
            dispatch_state_snapshot(reference_state), {},
            {"scored:128:pooler:normal": [{"function": "_run_torch"}]},
        )
        candidate_manifest = effective_manifest(
            {"file": "candidate.py", "sha256": "candidate"}, {},
            dispatch_state_snapshot(candidate_state), {},
            {"scored:128:pooler:normal": [{"function": "run_rs128"}]},
        )
        result = compare_effective_manifests(
            ref_manifest, candidate_manifest, allow_declared_treatments=True)
        self.assertFalse(result["equal"])
        self.assertTrue(result["undeclared_equal"])
        self.assertTrue(result["declared_differences"])

        outside_scope = effective_manifest(
            {"file": "candidate.py", "sha256": "candidate"}, {},
            dispatch_state_snapshot(candidate_state), {},
            {"scored:16:pooler:normal": [{"function": "run_rs128"}]},
        )
        result = compare_effective_manifests(
            ref_manifest, outside_scope, allow_declared_treatments=True)
        self.assertFalse(result["undeclared_equal"])

    def test_iv_router24_is_removed_when_absent_from_reference(self):
        reference = {"choice": {("pooler", 24): ("torch",)}}
        target = {
            "choice": {("pooler", 24): ("torch",)},
            "iv_router24": (1, {"base4": 909522486, "pmax": 50}),
        }

        accounting = freeze_dispatch_state(reference, target)

        self.assertNotIn("iv_router24", target)
        self.assertIn("iv_router24", accounting["removed"])
        reference_manifest = effective_manifest(
            {}, {}, dispatch_state_snapshot(reference), {}, {})
        target_manifest = effective_manifest(
            {}, {}, dispatch_state_snapshot(target), {}, {})
        self.assertTrue(compare_effective_manifests(
            reference_manifest, target_manifest)["equal"])

    def test_iv_router24_selector_is_copied_with_opaque_tensors_shared(self):
        # Opaque objects stand in for tensors so this check remains Torch-free.
        tensor_c = object()
        tensor_l = object()
        tensor_tab = object()
        reference_selection = (0, {
            "C": tensor_c,
            "L": tensor_l,
            "base4": 909522486,
            "pmax": 50,
            "tab": tensor_tab,
        })
        target = {"iv_router24": (1, {"base4": 123, "pmax": 7})}
        reference = {"iv_router24": reference_selection}

        accounting = freeze_dispatch_state(reference, target)

        self.assertEqual(target["iv_router24"][0], 0)
        target_config = target["iv_router24"][1]
        self.assertEqual(target_config["base4"], 909522486)
        self.assertEqual(target_config["pmax"], 50)
        self.assertIsNot(target["iv_router24"], reference_selection)
        self.assertIsNot(target_config, reference_selection[1])
        self.assertIs(target_config["C"], tensor_c)
        self.assertIs(target_config["L"], tensor_l)
        self.assertIs(target_config["tab"], tensor_tab)
        self.assertIn("iv_router24", accounting["copied"])
        self.assertNotIn("iv_router24", accounting["preserved"])
        reference_manifest = effective_manifest(
            {}, {}, dispatch_state_snapshot(reference), {}, {})
        target_manifest = effective_manifest(
            {}, {}, dispatch_state_snapshot(target), {}, {})
        self.assertTrue(compare_effective_manifests(
            reference_manifest, target_manifest)["equal"])

    def test_manifest_equality_uses_effective_dispatch_and_reports_differences(self):
        dispatch = {"choice": {"pooler:16": ["torch"]}}
        plan_configs = {"pooler:128": {"mode": "nn", "tile": 15}}
        trace = {"scored:16:pooler": ["kernel_fn", "_run_torch"]}
        left = effective_manifest(
            {"file": "candidate.py", "sha256": "candidate-hash"},
            {"name": "kernel_fn", "sha256": "wrapper-hash"},
            dispatch,
            plan_configs,
            trace,
        )
        same_effective = effective_manifest(
            {"file": "aa.py", "sha256": "aa-hash"},
            {"name": "kernel_fn", "sha256": "other-wrapper-hash"},
            dispatch,
            plan_configs,
            trace,
        )
        self.assertTrue(compare_effective_manifests(left, same_effective)["equal"])

        different = effective_manifest(
            {"file": "aa.py", "sha256": "aa-hash"},
            {"name": "kernel_fn", "sha256": "other-wrapper-hash"},
            dispatch,
            {"pooler:128": {"mode": "nn", "tile": 18}},
            trace,
        )
        result = compare_effective_manifests(left, different)
        self.assertFalse(result["equal"])
        self.assertEqual(result["differences"][0]["path"], "effective.plan_configs.pooler:128.tile")

        different_call = effective_manifest(
            {"file": "aa.py", "sha256": "aa-hash"},
            {"name": "kernel_fn", "sha256": "other-wrapper-hash"},
            dispatch,
            plan_configs,
            {"scored:16:pooler": [{
                "function": "run_skinny",
                "arguments": {"m": 16, "cfg": [8, 16, 1, 4]},
            }]},
        )
        different_args = effective_manifest(
            {"file": "aa.py", "sha256": "aa-hash"},
            {"name": "kernel_fn", "sha256": "other-wrapper-hash"},
            dispatch,
            plan_configs,
            {"scored:16:pooler": [{
                "function": "run_skinny",
                "arguments": {"m": 16, "cfg": [4, 16, 1, 4]},
            }]},
        )
        self.assertFalse(compare_effective_manifests(
            different_call, different_args)["equal"])

    def test_overhead_projection_marks_nonpositive_samples_invalid_without_clamping(self):
        result = project_overhead_samples([4.1, 3.9, 5.0], 4.0)
        self.assertFalse(result["valid"])
        self.assertAlmostEqual(result["samples_us"][0], 0.1)
        self.assertIsNone(result["samples_us"][1])
        self.assertEqual(result["samples_us"][2], 1.0)
        self.assertEqual(result["invalid_sample_indices"], [1])
        self.assertIn("nonpositive", result["reason"])

        summary = validity_summary({
            "baseline": project_overhead_samples([4.1, 4.2], 4.0),
            "candidate": result,
        })
        self.assertFalse(summary["valid"])
        scored = scored_samples_valid([{
            "m": 16,
            "layer": "pooler",
            "adjusted_validity": summary,
        }])
        self.assertFalse(scored["valid"])
        self.assertEqual(scored["invalid_shapes"][0]["m"], 16)

        raw_result = classify_raw_comparison(
            {"low_95": 1.02, "high_95": 1.08}, aa_noise_gate_passed=True)
        self.assertEqual(raw_result["classification"], "candidate_gain")
        self.assertTrue(raw_result["conclusive"])
        self.assertTrue(raw_result["gain"])

    def test_aa_gate_requires_the_full_interval_inside_the_equivalence_band(self):
        self.assertTrue(confidence_interval_within_bounds(
            {"low_95": 0.995, "high_95": 1.005}, 0.995, 1.005))
        self.assertFalse(confidence_interval_within_bounds(
            {"low_95": 0.9949, "high_95": 1.001}, 0.995, 1.005))
        self.assertFalse(confidence_interval_within_bounds(
            {"low_95": 0.999, "high_95": 1.0051}, 0.995, 1.005))

    def test_target_screen_orders_balance_each_arm_across_positions(self):
        arms = ["incumbent", "candidate", "aa_control"]
        orders = balanced_arm_orders(arms, 20, seed=1234)
        self.assertEqual(orders, balanced_arm_orders(arms, 20, seed=1234))
        self.assertEqual(len(orders), 20)
        counts = {arm: [0, 0, 0] for arm in arms}
        for order in orders:
            self.assertEqual(set(order), set(arms))
            for position, arm in enumerate(order):
                counts[arm][position] += 1
        for position_counts in counts.values():
            self.assertLessEqual(max(position_counts) - min(position_counts), 1)

    def test_paired_target_screen_rejects_clear_slow_candidate(self):
        summary = paired_ratio_summary(
            [10.0] * 20, [11.0] * 20, seed=5, resamples=200)
        self.assertAlmostEqual(summary["median_ratio"], 10.0 / 11.0)
        decision = classify_target_screen(
            summary["bootstrap_95"], {"low_95": 0.999, "high_95": 1.001})
        self.assertEqual(decision["decision"], "reject_candidate_latency_over_1_05x")
        self.assertFalse(decision["passed"])

    def test_target_screen_advances_tiny_repeatable_gain_and_blocks_biased_aa(self):
        clean = classify_target_screen(
            {"low_95": 1.001, "high_95": 1.004},
            {"low_95": 0.999, "high_95": 1.001})
        self.assertTrue(clean["passed"])
        self.assertEqual(clean["decision"], "advance_to_full_30_shape_gate")
        noisy = classify_target_screen(
            {"low_95": 1.01, "high_95": 1.02},
            {"low_95": 0.992, "high_95": 0.999})
        self.assertFalse(noisy["passed"])
        self.assertEqual(noisy["decision"], "inconclusive_a_a_noise_gate_failed")

    def test_captured_graph_wrong_output_is_recorded_as_a_failure(self):
        gate = {"passed": True, "checked": 0, "failures": []}
        record_replay_correctness(
            gate, False, "candidate", 128, "pooler", 7, "max error exceeded")
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["checked"], 1)
        self.assertEqual(gate["failures"], [{
            "arm": "candidate", "m": 128, "layer": "pooler",
            "repetition": 7, "detail": "max error exceeded",
        }])

    def test_target_screen_rejects_route_mismatch(self):
        left = effective_manifest(
            {"file": "incumbent.py", "sha256": "same"},
            {"name": "kernel_fn", "sha256": "wrapper"},
            {"per_shape_dispatch": {"scored:128:pooler:normal": [{"function": "rq_run"}]}},
            {}, {},
        )
        right = effective_manifest(
            {"file": "candidate.py", "sha256": "different"},
            {"name": "kernel_fn", "sha256": "wrapper"},
            {"per_shape_dispatch": {"scored:128:pooler:normal": [{"function": "fallback_run"}]}},
            {}, {},
        )
        comparison = compare_effective_manifests(left, right)
        self.assertFalse(comparison["equal"])
        self.assertTrue(any("per_shape_dispatch" in item["path"]
                            for item in comparison["differences"]))


if __name__ == "__main__":
    unittest.main()
