"""A composite cannot silently receive the older norm-only combined screen."""
import unittest

from serving.run_experiment import selected_benchmark


class CompositeDispatchTests(unittest.TestCase):
    def test_composite_requires_declared_subsystem(self):
        manifest = {"family": "foundation_composite", "validation_families": ["selector", "marlin_workspace"]}
        with self.assertRaisesRegex(ValueError, "Unregistered"):
            selected_benchmark(manifest)
        with self.assertRaisesRegex(ValueError, "not a declared"):
            selected_benchmark(manifest, "norm")
        self.assertEqual(selected_benchmark(manifest, "selector"), "selector")
        self.assertEqual(selected_benchmark(manifest, "marlin_workspace"), "marlin_workspace")

    def test_ordinary_candidate_cannot_change_screen(self):
        manifest = {"family": "fa4_q"}
        self.assertEqual(selected_benchmark(manifest), "fa4_q")
        with self.assertRaises(ValueError):
            selected_benchmark(manifest, "norm")


if __name__ == "__main__":
    unittest.main()
