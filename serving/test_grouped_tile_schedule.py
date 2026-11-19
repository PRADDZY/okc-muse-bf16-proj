import unittest
from collections import Counter
from pathlib import Path

from .grouped_tile_schedule import Tile, iter_tiles, transform_source


class TileScheduleTests(unittest.TestCase):
    def test_grouped_and_pair_cover_each_tile_and_put_dependencies_first(self):
        rb1, rb2 = 32, 16
        for counts in ([], [0] * 32, [1], [7], [8], [9], [16], [17], [12, 5, 1, 0, 0]):
            for paired in (False, True):
                for enabled in (False, True):
                    with self.subTest(counts=counts, paired=paired, enabled=enabled):
                        tiles = list(iter_tiles(counts, rb1, rb2, paired=paired, enable_windows=enabled))
                        expected = Counter(
                            Tile(expert, row, stage, block)
                            for expert, count in enumerate(counts)
                            for row in range(count)
                            for stage, blocks in ((1, rb1), (2, rb2))
                            for block in range(blocks)
                        )
                        self.assertEqual(expected, Counter(tiles))
                        produced = Counter()
                        for tile in tiles:
                            key = tile.expert, tile.token_tile
                            if tile.stage == 1:
                                produced[key] += 1
                            else:
                                self.assertEqual(produced[key], rb1)
                        if paired:
                            for first, second in zip(tiles[::2], tiles[1::2]):
                                self.assertEqual(first.expert, second.expert)
                                self.assertEqual(first.token_tile, second.token_tile)
                                self.assertEqual(first.stage, second.stage)
                                self.assertEqual(first.output_block % 2, 0)
                                self.assertEqual(first.output_block + 1, second.output_block)

    def test_small_work_keeps_original_expert_major_order(self):
        counts = [5, 2, 1, 0]
        for paired in (False, True):
            with self.subTest(paired=paired):
                self.assertEqual(
                    list(iter_tiles(counts, 32, 16, paired=paired, enable_windows=True)),
                    list(iter_tiles(counts, 32, 16, paired=paired, enable_windows=False)),
                )

    def test_first_fc2_claim_starts_before_second_window_is_produced(self):
        for paired in (False, True):
            tiles = list(iter_tiles([10, 1, 0], 32, 16, paired=paired, enable_windows=True))
            first_consumer = 8 * 32
            next_window = 8 * (32 + 16)
            self.assertEqual(tiles[first_consumer], Tile(0, 0, 2, 0))
            self.assertEqual(tiles[next_window], Tile(0, 8, 1, 0))

    def test_transform_exact_s037_header(self):
        from .profile_grouped_wait import instrument_source

        patch = Path(__file__).parent / "candidates/S037-grouped-loading-residency/patch.diff"
        changes = patch.read_text(encoding="utf-8")
        section = changes.split("+++ b/python/sglang/kernels/jit/csrc/moe/nvfp4_w4a16_sm90.cuh\n")[1]
        source = "\n".join(line[1:] for line in section.split("\ndiff --git")[0].splitlines() if line.startswith("+"))
        candidate = transform_source(source)
        self.assertIn("RB1 * kTokenTileWindow >= grid", candidate)
        self.assertIn("const int* starts = meta + m_jt0(E)", candidate)
        self.assertEqual(source.count("while (ld_acquire(&cnt1["), candidate.count("while (ld_acquire(&cnt1["))
        self.assertIn("if (blocked)", instrument_source(candidate))
        with self.assertRaises(ValueError):
            transform_source(candidate)


if __name__ == "__main__":
    unittest.main()
