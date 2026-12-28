"""Experimental exact GF(2) byte tables and inline phase selection."""
from __future__ import annotations

import cmath
import math
import random


def row_tables(rows):
    """Convert row masks into column-XOR tables, up to eight input bits each."""
    width = len(rows)
    columns = [0] * width
    for i, row in enumerate(rows):
        mask = row
        while mask:
            bit = mask & -mask
            columns[bit.bit_length() - 1] ^= 1 << i
            mask ^= bit
    tables = []
    for start in range(0, width, 8):
        table = [0] * (1 << min(8, width - start))
        for value in range(1, len(table)):
            bit = value & -value
            table[value] = table[value ^ bit] ^ columns[start + bit.bit_length() - 1]
        tables.append(tuple(table))
    return tuple(tables)


def apply_tables(tables, x):
    result = 0
    for table in tables:
        result ^= table[x & 255]
        x >>= 8
    return result


def phase_inline(phase, terms, x):
    angle = math.fsum([phase] + [theta for mask, theta in terms
                                if (mask & x).bit_count() & 1])
    return cmath.exp(1j * angle)


def reference_parity(x):
    return x.bit_count() & 1


def reference_rows(rows, x):
    return sum(reference_parity(row & x) << i for i, row in enumerate(rows))


def reference_phase(phase, terms, x):
    angle = math.fsum([phase] + [theta for mask, theta in terms
                                if reference_parity(mask & x)])
    return cmath.exp(1j * angle)


def selfcheck():
    """Check exact integer maps and phase values at byte/word boundaries."""
    rng = random.Random(20261228)
    widths = (1, 7, 8, 9, 31, 32, 63, 64, 65, 127, 128, 129, 255, 256)
    maps = labels = 0
    for width in widths:
        for sample in range(8):
            rows = [1 << i for i in range(width)]
            if width > 1:
                for _ in range(4 * width):
                    a, b = rng.sample(range(width), 2)
                    rows[a] ^= rows[b]
            rows = tuple(rows)
            phase = rng.uniform(-math.pi, math.pi)
            masks = sorted({rng.getrandbits(width) for _ in range(96)} - {0})
            terms = tuple((m, rng.uniform(-1.0, 1.0)) for m in masks)
            tables = row_tables(rows)
            assert len(tables) == (width + 7) // 8
            assert sum(len(t) for t in tables) <= 256 * ((width + 7) // 8)
            for x in [0, (1 << width) - 1, 1 << (width - 1)] + [rng.getrandbits(width) for _ in range(64)]:
                assert apply_tables(tables, x) == reference_rows(rows, x)
                assert phase_inline(phase, terms, x) == reference_phase(phase, terms, x)
                labels += 1
            maps += 1
    return {"maps": maps, "labels": labels, "row_and_phase_checks": 2 * labels}
