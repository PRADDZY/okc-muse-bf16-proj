"""Validate QKV escape-to-MMA fragment mapping independent of CUDA."""
import unittest

class FragmentMapping(unittest.TestCase):
    def test_all_fragment_coordinates(self):
        seen = set()
        for row in range(8):
            for col in range(64):
                lane = row * 4 + (col % 8) // 2
                value = (col // 16) * 4 + ((col % 16) // 8) * 2 + col % 2
                self.assertEqual((lane // 4, 16 * (value // 4) + 8 * ((value // 2) % 2) + 2 * (lane % 4) + value % 2), (row, col))
                seen.add((lane, value))
        self.assertEqual(len(seen), 512)

    def test_restore_every_bf16_pattern_in_both_halves(self):
        for value in range(65536):
            for shift in (0, 16):
                original = 0xA55A5AA5
                result = (original & ~(0xffff << shift)) | (value << shift)
                self.assertEqual((result >> shift) & 0xffff, value)
                self.assertEqual((result >> (16 - shift)) & 0xffff, (original >> (16 - shift)) & 0xffff)

if __name__ == '__main__':
    unittest.main()
