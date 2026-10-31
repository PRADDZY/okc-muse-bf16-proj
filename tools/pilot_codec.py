"""CPU oracle for the proposed lossless BF16 tile format.

This is development code, not a challenge submission or a GPU implementation.
Input and output are uint16 arrays containing BF16 bit patterns.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class Tile:
    count: int
    base: int
    low: np.ndarray
    nibbles: np.ndarray
    positions: np.ndarray
    values: np.ndarray
    raw: np.ndarray | None = None

    @property
    def payload_bytes(self):
        if self.raw is not None:
            return self.raw.nbytes
        return sum(x.nbytes for x in (self.low, self.nibbles, self.positions, self.values))


def pack(bits):
    bits = np.asarray(bits, dtype=np.uint16).reshape(-1)
    if bits.size > 65536:
        raise ValueError('tile exceeds uint16 exception index capacity')
    high = bits >> 8
    exponent = high & 127
    hist = np.bincount(exponent.astype(np.int32), minlength=128)
    base = int(np.argmax(np.convolve(hist, np.ones(8, dtype=np.int32), mode='valid')))
    delta = exponent.astype(np.int32) - base
    escaped = (delta < 0) | (delta > 7)
    codes = ((high >> 7) << 3) | np.clip(delta, 0, 7).astype(np.uint16)
    if codes.size % 2:
        codes = np.pad(codes, (0, 1))
    nibbles = (codes[0::2] | (codes[1::2] << 4)).astype(np.uint8)
    positions = np.flatnonzero(escaped).astype(np.uint16)
    tile = Tile(bits.size, base, (bits & 255).astype(np.uint8), nibbles,
                positions, bits[positions].copy())
    # Account for the base, count, and exception count metadata as well.
    if tile.payload_bytes + 12 >= bits.nbytes:
        empty8 = np.empty(0, dtype=np.uint8)
        empty16 = np.empty(0, dtype=np.uint16)
        return Tile(bits.size, 0, empty8, empty8, empty16, empty16, bits.copy())
    return tile


def unpack(tile):
    if tile.raw is not None:
        return tile.raw.copy()
    codes = np.empty(tile.nibbles.size * 2, dtype=np.uint8)
    codes[0::2] = tile.nibbles & 15
    codes[1::2] = tile.nibbles >> 4
    codes = codes[:tile.count].astype(np.uint16)
    high = ((codes & 8) << 4) | ((codes & 7) + tile.base)
    bits = (high << 8) | tile.low.astype(np.uint16)
    bits[tile.positions] = tile.values
    return bits
