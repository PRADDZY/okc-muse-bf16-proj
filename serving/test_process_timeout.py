"""Bound experimental CUDA processes without altering existing run budgets."""
import ast
from pathlib import Path
import unittest


class ProcessTimeoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = (Path(__file__).parent / 'run_experiment.py').read_text()
        node = next(n for n in ast.parse(source).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'process_timeout_seconds')
        namespace = {}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'timeout', 'exec'), namespace)
        cls.resolve = staticmethod(namespace['process_timeout_seconds'])

    def test_legacy_budget_unchanged(self):
        self.assertEqual(self.resolve({}), 5400)

    def test_explicit_bounded_experiment(self):
        self.assertEqual(self.resolve({'benchmark_timeout_seconds': 600}), 600)
        self.assertEqual(self.resolve({'benchmark_timeout_seconds': 60}), 60)
        self.assertEqual(self.resolve({'benchmark_timeout_seconds': 5400}), 5400)

    def test_invalid_and_unbounded_values_rejected(self):
        for value in (0, 59, 5401, None, True, False, '600', 600.0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.resolve({'benchmark_timeout_seconds': value})


if __name__ == '__main__':
    unittest.main()
