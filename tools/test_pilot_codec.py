import unittest

import numpy as np

from pilot_codec import pack, unpack


class CodecTests(unittest.TestCase):
    def test_all_bf16_patterns_round_trip(self):
        # Keep enough repeated values per tile to exercise the compressed path
        # and patch each possible bit pattern through an exception if needed.
        for start in range(0, 65536, 256):
            bits = np.full(8192, 0x3f80, dtype=np.uint16)
            bits[:256] = np.arange(start, start + 256, dtype=np.uint16)
            tile = pack(bits)
            self.assertIsNone(tile.raw)
            np.testing.assert_array_equal(unpack(tile), bits)

    def test_odd_tile_and_sparse_exceptions(self):
        bits = np.array([0x3f80, 0xbf80, 0x3f81, 0, 0x7f7f], dtype=np.uint16)
        np.testing.assert_array_equal(unpack(pack(bits)), bits)

    def test_compact_when_exponents_share_window(self):
        bits = np.full(8192, 0x3f80, dtype=np.uint16)
        tile = pack(bits)
        self.assertEqual(tile.positions.size, 0)
        self.assertEqual(tile.payload_bytes, bits.nbytes * 3 // 4)

    def test_reject_oversized_tile(self):
        with self.assertRaises(ValueError):
            pack(np.zeros(65537, dtype=np.uint16))

    def test_incompressible_tile_falls_back_to_exact_raw(self):
        bits = np.arange(65536, dtype=np.uint16)
        tile = pack(bits)
        self.assertIsNotNone(tile.raw)
        np.testing.assert_array_equal(unpack(tile), bits)


if __name__ == '__main__':
    unittest.main()
