import cmath
import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._claude_vectorized_affine import VectorAffine, VectorProgram
from benchmarks._simulator_nonrepeated_scaling_cases import circuit, reference
from benchmarks._simulator_sparse_cases import circuit_from_record
from tce.algebraic_ir import AffinePhase
from tce.sparse_simulator import prepare_sparse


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


@pytest.mark.parametrize("seed,k,length", [(271828, 4, 64), (314159, 6, 128)])
def test_program_matches_original_and_reference(seed, k, length):
    case = circuit(seed, k, length)
    program = prepare_sparse(circuit_from_record(case), mode="hybrid", min_affine_run=4)
    original = program.run(0)
    state, peak = VectorProgram(program).run()
    assert peak == original.peak_support
    assert state.keys() == original.amplitudes.keys()
    assert max(abs(state[x] - original.amplitudes[x]) for x in state) < 1e-12
    expected = {x: complex(r, i) for x, r, i in reference(case)}
    assert state.keys() == expected.keys()
    assert max(abs(state[x] - expected[x]) for x in state) < 1e-9
