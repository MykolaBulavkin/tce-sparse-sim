import random

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from tce_sparse_sim import SupportLimitExceeded, prepare, prepare_sparse, simulate


def random_circuit(width, gates, seed, kinds=("h", "ry", "x", "cx", "ccx", "swap", "rz", "rzz", "p", "t", "s")):
    rng = random.Random(seed)
    q = QuantumCircuit(width)
    q.global_phase = rng.uniform(-1, 1)
    for _ in range(gates):
        kind = rng.choice(kinds)
        if kind in ("cx", "swap", "rzz") and width >= 2:
            a, b = rng.sample(range(width), 2)
            getattr(q, kind)(*(([rng.uniform(-2, 2)] if kind == "rzz" else []) + [a, b]))
        elif kind == "ccx" and width >= 3:
            q.ccx(*rng.sample(range(width), 3))
        elif kind in ("ry", "rz", "p"):
            getattr(q, kind)(rng.uniform(-2, 2), rng.randrange(width))
        elif kind in ("h", "x", "t", "s"):
            getattr(q, kind)(rng.randrange(width))
    return q


@pytest.mark.parametrize("threshold", [1, 8, 10 ** 9])
@pytest.mark.parametrize("seed", range(6))
def test_matches_qiskit_statevector(seed, threshold):
    width = 3 + seed
    q = random_circuit(width, 120, 4000 + seed)
    expected = Statevector(q).data
    result = simulate(q, threshold=threshold, max_support=1 << width)
    dense = np.zeros(1 << width, dtype=complex)
    for index, value in result.amplitudes.items():
        dense[index] = value
    assert np.allclose(dense, expected, atol=1e-10)
    assert abs(result.norm_squared - 1) < 1e-10


@pytest.mark.parametrize("threshold", [1, 8])
def test_initial_mapping_matches_scalar_program(threshold):
    q = random_circuit(70, 200, 77, kinds=("x", "cx", "ccx", "swap", "rz", "rzz", "p", "t", "s"))
    q.h(3); q.ry(0.4, 69)
    rng = random.Random(5)
    initial = {rng.getrandbits(70): complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(20)}
    scalar = prepare_sparse(q, mode="hybrid").run(initial, max_support=4096)
    result = simulate(q, initial, threshold=threshold)
    assert result.peak_support == scalar.peak_support
    assert result.amplitudes.keys() == scalar.amplitudes.keys()
    assert max(abs(result.amplitudes[x] - scalar.amplitudes[x]) for x in scalar.amplitudes) < 1e-12


def test_basis_initial_state_and_reuse():
    q = QuantumCircuit(130)
    q.cx(0, 129); q.x(64)
    program = prepare(q)
    assert program.run(1).amplitudes == {1 | 1 << 64 | 1 << 129: 1 + 0j}
    assert program.run(0).amplitudes == {1 << 64: 1 + 0j}


def test_support_limit_and_bad_inputs():
    q = QuantumCircuit(6)
    for i in range(6):
        q.h(i)
    with pytest.raises(SupportLimitExceeded):
        simulate(q, max_support=16)
    with pytest.raises(ValueError):
        simulate(q, initial=1 << 6)
    with pytest.raises(ValueError):
        simulate(q, initial={})
    with pytest.raises(ValueError):
        simulate(q, max_support=0)
