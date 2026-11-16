"""Independent packing/ULP tests for the new diagnostic, not the old gate."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from bench_ep_tiles_diagnostic import numerical_metrics, selected_operand_bits
from marlin_operand_reference import (marlin_operand_bits, pack_marlin_codes_reference,
                                      process_nvfp4_scale_bytes_reference)


class DiagnosticTests(unittest.TestCase):
    def test_selected_real_k_columns_match_reference_repacker(self):
        rng = np.random.default_rng(26)
        for k, n in ((16, 64), (256, 128), (4096, 64)):
            codes = rng.integers(0, 16, (n, k), dtype=np.uint8)
            packed = pack_marlin_codes_reference(codes)
            raw_scales = rng.integers(24, 65, (n, k // 16), dtype=np.uint8)
            scales = process_nvfp4_scale_bytes_reference(raw_scales)
            columns = [n - 1, 0, n // 2, 3]
            actual = selected_operand_bits(packed, scales, k, n, columns)
            expected = marlin_operand_bits(packed, scales, k, n)[columns]
            np.testing.assert_array_equal(actual, expected)

    def test_ulp_order_handles_signs_zeros_and_cross_zero(self):
        a = torch.tensor([0x0000, 0x8000, 0x3f80, 0xbf80, 0x8001], dtype=torch.uint16).view(torch.bfloat16)
        b = torch.tensor([0x8000, 0x0000, 0x3f81, 0xbf81, 0x0001], dtype=torch.uint16).view(torch.bfloat16)
        report = numerical_metrics(a, b)
        self.assertEqual(report['max_bf16_ulps'], 2)
        self.assertEqual(report['ulp_histogram']['0'], 2)
        self.assertEqual(report['ulp_histogram']['1'], 2)
        self.assertEqual(report['ulp_histogram']['2'], 1)

    def test_invalid_column_is_rejected(self):
        with self.assertRaises(ValueError):
            selected_operand_bits(np.zeros(128, dtype=np.int32), np.zeros(64, dtype=np.uint8), 16, 64, [64])


if __name__ == '__main__':
    unittest.main()
