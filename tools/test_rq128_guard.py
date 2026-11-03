import unittest
from tools.daytona_benchmark_helpers import unchanged_rq128_gate

class GuardTests(unittest.TestCase):
    def test_same_missing_and_changed(self):
        keys = [(layer, 128) for layer in ("qkv_gate", "pooler", "unpooler")]
        state = {"chenwainuo": {"rq": {k: {"i": 7, "KS": 4, "n": 8192} for k in keys}}}
        self.assertTrue(unchanged_rq128_gate(state, state, True)["passed"])
        self.assertFalse(unchanged_rq128_gate(state, {"chenwainuo": {"rq": {}}}, True)["passed"])
        changed = {"chenwainuo": {"rq": dict(state["chenwainuo"]["rq"])}}
        changed["chenwainuo"]["rq"][keys[0]] = {"i": 9, "KS": 4, "n": 8192}
        self.assertFalse(unchanged_rq128_gate(state, changed, True)["passed"])

if __name__ == "__main__": unittest.main()
