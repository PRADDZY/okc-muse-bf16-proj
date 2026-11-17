"""The source-derived launch check must not fake runtime success."""
import unittest

from serving.check_s034_production_contract import check


class ProductionContractTests(unittest.TestCase):
    def test_cached_judge_launch_is_config_eligible_but_not_runtime_certified(self):
        report = check()
        self.assertEqual(report["status"], "STATIC_CONFIG_ELIGIBLE_RUNTIME_UNVERIFIED")
        self.assertIsNone(report["actual_runtime_enabled"])
        self.assertFalse(report["actual_model_runner_instantiated"])
        self.assertEqual(report["raw_fields"]["kv_cache_dtype"], "auto")
        self.assertEqual(report["resolved_selected_fields"]["kv_cache_dtype"], "fp8_e4m3")
        self.assertEqual(report["resolved_selected_fields"]["speculative_eagle_topk"], 1)
        self.assertFalse(report["resolved_selected_fields"]["attn_dp_enabled"])
        self.assertEqual(report["resolved_selected_fields"]["speculative_draft_attention_backend"], "fa4")

    def test_real_dflash_resolution_overrides_nonone_requested_topk(self):
        report = check(extra_launch_args=("--speculative-eagle-topk", "4"))
        self.assertEqual(report["raw_fields"]["speculative_eagle_topk"], 4)
        self.assertEqual(report["resolved_selected_fields"]["speculative_eagle_topk"], 1)

    def test_disabling_launch_options_are_detected(self):
        for argv, key in ((["--attention-backend", "fa4"], "target_backend_unset_or_fa3"),
            (["--attn-dp-size", "2"], "scheduler_precompute_enabled_by_parallel_config"),
            (["--enable-two-batch-overlap"], "two_batch_overlap_disabled"),
            (["--enable-torch-compile"], "torch_compile_disabled"),
            (["--enable-pdmux"], "pdmux_disabled"),
            (["--enable-kv-cache-sharding"], "kv_sharding_disabled")):
            with self.subTest(argv=argv):
                report = check(extra_launch_args=argv)
                self.assertEqual(report["status"], "STATIC_CONFIG_BLOCKED")
                self.assertFalse(report["checks"][key])
                self.assertIsNone(report["actual_runtime_enabled"])


if __name__ == "__main__":
    unittest.main()
