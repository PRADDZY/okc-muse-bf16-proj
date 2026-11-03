import unittest
from tools.daytona_benchmark_helpers import unchanged_rq128_gate

class GuardTests(unittest.TestCase):
    def test_same_missing_and_changed(self):
        keys = [(layer, 128) for layer in ("qkv_gate", "pooler", "unpooler")]
        state = {"chenwainuo": {"rq": {k: {"i": 7, "KS": 4, "n": 8192} for k in keys}}}
        manifest = {"effective": {"per_shape_dispatch": {f"scored:128:{layer}:normal": [{"function": "_rqcall"}] for layer, _ in keys}}}
        names = [str(i) for i in range(10)]
        self.assertTrue(unchanged_rq128_gate(state, state, True, manifest, names, names)["passed"])
        self.assertFalse(unchanged_rq128_gate(state, state, True, {}, names, names)["passed"])
        self.assertFalse(unchanged_rq128_gate(state, {"chenwainuo": {"rq": {}}}, True, manifest, names, names)["passed"])
        changed = {"chenwainuo": {"rq": dict(state["chenwainuo"]["rq"])}}
        changed["chenwainuo"]["rq"][keys[0]] = {"i": 9, "KS": 4, "n": 8192}
        self.assertFalse(unchanged_rq128_gate(state, changed, True, manifest, names, names)["passed"])
        shifted = {"chenwainuo": {"rq": {k: {"i": 9, "KS": 4, "n": 8192} for k in keys}}}
        shifted_names = names.copy(); shifted_names[9] = names[7]
        self.assertTrue(unchanged_rq128_gate(state, shifted, True, manifest, names, shifted_names)["passed"])
        self.assertFalse(unchanged_rq128_gate(state, shifted, True, manifest, names, None)["passed"])

if __name__ == "__main__": unittest.main()
