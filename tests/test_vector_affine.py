import random

import numpy as np
import pytest

from tce_sparse_sim.affine import AffinePhase
from tce_sparse_sim.arrays import VectorAffine


def random_affine(width, rng):
    rows = [1 << i for i in range(width)]
    for _ in range(4 * width):
        a, b = rng.sample(range(width), 2)
        rows[b] ^= rows[a]
    masks = sorted({rng.randrange(1, 1 << width) for _ in range(40)})
    terms = tuple((m, rng.uniform(-3, 3)) for m in masks)
    return AffinePhase(width, tuple(rows), rng.randrange(1 << width), terms, rng.uniform(-3, 3))


@pytest.mark.parametrize("width", [2, 7, 33, 63, 64])
def test_block_matches_basis(width):
    rng = random.Random(1000 + width)
    for _ in range(5):
        ir = random_affine(width, rng)
        labels = [0, (1 << width) - 1, 1 << (width - 1)] + [rng.randrange(1 << width) for _ in range(40)]
        labels = list(dict.fromkeys(labels))
        out, values = VectorAffine(ir).apply(
            np.array(labels, dtype=np.uint64), np.ones(len(labels), dtype=np.complex128))
        for x, y, v in zip(labels, out.tolist(), values.tolist()):
            expected_y, expected_phase = ir.basis(x)
            assert y == expected_y
            assert abs(v - expected_phase) < 1e-12


def test_block_without_phase_terms():
    ir = AffinePhase(3, (1, 3, 4), 5, (), 0.25)
    out, values = VectorAffine(ir).apply(np.arange(8, dtype=np.uint64), np.ones(8, dtype=np.complex128))
    for x in range(8):
        y, phase = ir.basis(x)
        assert out[x] == y and abs(values[x] - phase) < 1e-12


def test_width_above_64_rejected():
    with pytest.raises(ValueError):
        VectorAffine(AffinePhase.identity(65))
