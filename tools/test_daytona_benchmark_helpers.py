"""CPU-only tests for Daytona benchmark dispatch and timing helpers."""

import unittest

from tools.daytona_benchmark_helpers import (
    compare_effective_manifests,
    confidence_interval_within_bounds,
    dispatch_state_snapshot,
    effective_manifest,
    freeze_dispatch_state,
    project_overhead_samples,
    scored_samples_valid,
    validity_summary,
)


class DaytonaBenchmarkHelperTests(unittest.TestCase):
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

    def test_aa_gate_requires_the_full_interval_inside_the_equivalence_band(self):
        self.assertTrue(confidence_interval_within_bounds(
            {"low_95": 0.995, "high_95": 1.005}, 0.995, 1.005))
        self.assertFalse(confidence_interval_within_bounds(
            {"low_95": 0.9949, "high_95": 1.001}, 0.995, 1.005))
        self.assertFalse(confidence_interval_within_bounds(
            {"low_95": 0.999, "high_95": 1.0051}, 0.995, 1.005))


if __name__ == "__main__":
    unittest.main()
