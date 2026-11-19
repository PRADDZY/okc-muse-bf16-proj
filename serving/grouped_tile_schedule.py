"""Prepare the alternate S037 FC1/FC2 tile order for the isolated H200 comparison."""

from bisect import bisect_right
from itertools import accumulate
from typing import NamedTuple


TOKEN_TILE_WINDOW = 8


class Tile(NamedTuple):
    expert: int
    token_tile: int
    stage: int
    output_block: int


def iter_tiles(counts, rb1, rb2, *, paired, enable_windows):
    """CPU mirror of the claim order, including both CTA ranks of a pair."""
    if min(rb1, rb2) <= 0 or any(count < 0 for count in counts):
        raise ValueError("Invalid token or weight tile counts")
    pair_size = 2 if paired else 1
    if any(blocks % pair_size for blocks in (rb1, rb2)):
        raise ValueError("Both stages need even output block counts for CTA pairs")

    total_tiles = sum(counts)
    if not enable_windows or total_tiles <= TOKEN_TILE_WINDOW:
        # S037 groups by stage and expert, then iterates token tiles inside each block.
        for stage, blocks in ((1, rb1), (2, rb2)):
            for expert, count in enumerate(counts):
                for block in range(0, blocks, pair_size):
                    for row in range(count):
                        for rank in range(pair_size):
                            yield Tile(expert, row, stage, block + rank)
        return

    starts = list(accumulate(counts, initial=0))[:-1]
    blocks_per_window = TOKEN_TILE_WINDOW * (rb1 + rb2)
    for claim in range(0, total_tiles * (rb1 + rb2), pair_size):
        window, within = divmod(claim, blocks_per_window)
        first_tile = window * TOKEN_TILE_WINDOW
        window_tiles = min(TOKEN_TILE_WINDOW, total_tiles - first_tile)
        fc1_blocks = window_tiles * rb1
        if within < fc1_blocks:
            stage, blocks = 1, rb1
        else:
            stage, blocks = 2, rb2
            within -= fc1_blocks
        tile_in_window, block = divmod(within, blocks)
        global_tile = first_tile + tile_in_window
        expert = bisect_right(starts, global_tile) - 1
        for rank in range(pair_size):
            yield Tile(expert, global_tile - starts[expert], stage, block + rank)


def _replace(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Expected one anchor for {before!r} in the S037 header")
    return source.replace(before, after)


def transform_source(source):
    """Change tile numbering while leaving FC1's release and FC2's acquire intact."""
    source = _replace(
        source,
        "struct Shape {",
        f"inline constexpr int kTokenTileWindow = {TOKEN_TILE_WINDOW};\n\nstruct Shape {{",
    )
    source = _replace(
        source,
        "  int I, H;      // row strides of the intermediate and of the output\n};",
        "  int I, H;      // row strides of the intermediate and of the output\n"
        "  bool enable_tile_windows;\n};",
    )
    source = _replace(
        source,
        "  const Shape S{Ei, RB1, RB2, C1, C2, (int)i, (int)h};",
        "  const bool enable_tile_windows = r > kTokenTileWindow && RB1 * kTokenTileWindow >= grid;\n"
        "  const Shape S{Ei, RB1, RB2, C1, C2, (int)i, (int)h, enable_tile_windows};",
    )
    source = _replace(
        source,
        "  const int total1 = __ldg(meta + m_toff1(E) + E);\n  TileInfo o;",
        "  const int total1 = __ldg(meta + m_toff1(E) + E);\n"
        "  if (S.enable_tile_windows && total1 > kTokenTileWindow * S.RB1) {\n"
        "    // Claims in one window publish every FC1 block before its dependent FC2 blocks.\n"
        "    // The existing monotonically increasing counter assigns all dependencies first.\n"
        "    const int blocks_per_window = kTokenTileWindow * (S.RB1 + S.RB2);\n"
        "    const int window = t / blocks_per_window;\n"
        "    const int first_tile = window * kTokenTileWindow;\n"
        "    const int width = min(kTokenTileWindow, total1 / S.RB1 - first_tile);\n"
        "    const int fc1_blocks = width * S.RB1;\n"
        "    int within = t - window * blocks_per_window;\n"
        "    const bool fc1 = within < fc1_blocks;\n"
        "    const int blocks = fc1 ? S.RB1 : S.RB2;\n"
        "    if (!fc1) within -= fc1_blocks;\n"
        "    const int tile_in_window = within / blocks;\n"
        "    const int jt = first_tile + tile_in_window;\n"
        "    // Pair callers claim even indices and both FC block counts are even.\n"
        "    const int rb = within - tile_in_window * blocks + (crank < 0 ? 0 : crank);\n"
        "    const int* starts = meta + m_jt0(E);\n"
        "    // Empty trailing experts start at total1 / RB1, beyond every valid jt.\n"
        "    int experts_before_tile = 0;\n"
        "    for (int b = 0; b < E; b += 32) {\n"
        "      const int i = b + lane;\n"
        "      experts_before_tile += __popc(__ballot_sync(0xffffffffu, i < E && __ldg(starts + i) <= jt));\n"
        "    }\n"
        "    const int position = experts_before_tile - 1;\n"
        "    const int expert = __ldg(meta + m_perm(E) + position);\n"
        "    const int tile_in_expert = jt - __ldg(starts + position);\n"
        "    const int token_tile_rows = (__ldg(meta + m_info(E) + position) >> INFO_NTT_BITS) * 32;\n"
        "    const int row0 = __ldg(meta + m_start(E) + expert) + tile_in_expert * token_tile_rows;\n"
        "    const int rows = min(token_tile_rows, __ldg(meta + expert) - tile_in_expert * token_tile_rows);\n"
        "    return TileInfo{t, fc1 ? 1 : 2, expert, rb, row0, rows, jt};\n"
        "  }\n"
        "  TileInfo o;",
    )
    return _replace(
        source,
        "// GEMM2 tile waits for were all claimed (by running CTAs) before it.",
        "// GEMM2 tile waits for were all claimed (by running CTAs) before it, including within a tile window.",
    )
