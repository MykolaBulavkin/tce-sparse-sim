"""The README example must keep working: one phase block built as a direct and as a cyclic circuit."""
import importlib.util
import math
import random
from pathlib import Path

import pytest
from qiskit.quantum_info import Statevector

SPEC = importlib.util.spec_from_file_location(
    "cyclic_phase_block", Path(__file__).resolve().parents[1] / "examples" / "cyclic_phase_block.py")
example = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(example)


@pytest.mark.parametrize("m", [1, 2, 3, 5, 8, 16, 31, 32, 33, 64, 100, 127])
def test_both_circuits_agree_on_sampled_inputs(m):
    report = example.check(m=m, basis_inputs=8, superposed=min(16, 4 ** m), seed=m)
    assert report["qubits"] == 2 * m + 1
    assert report["direct"] == {"cx": 2 * m * m, "cx_depth": 2 * m}
    assert report["cyclic"]["cx"] == example.cyclic_cx_formula(m)
    if m > 1:
        assert report["cyclic"]["cx_depth"] <= m + 5 + 4 * math.ceil(math.log2(m))


def test_counts_at_the_documented_size():
    theta = example.angles(64)
    direct, cyclic = example.direct(64, theta), example.cyclic(64, theta)
    assert (example.cx_count(direct), example.cx_depth(direct)) == (8192, 128)
    assert (example.cx_count(cyclic), example.cx_depth(cyclic)) == (4404, 87)


@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_every_basis_input_small(m):
    theta = example.angles(m, seed=10 + m)
    for build in (example.direct, example.cyclic):
        program = example.prepare(build(m, theta))
        for index in range(1 << (2 * m)):               # ancilla (top qubit) starts at 0
            (out, amplitude), = program.run(index).amplitudes.items()
            assert out == index
            assert abs(amplitude - example.phase(m, theta, index)) < 1e-12


def test_against_qiskit_dense_simulator():
    """Independent of this package: Qiskit's Statevector on a random state of the data qubits."""
    m, rng = 3, random.Random(7)
    theta = example.angles(m, seed=7)
    raw = [complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(1 << (2 * m))]
    norm = math.sqrt(sum(abs(v) ** 2 for v in raw))
    state = [v / norm for v in raw] + [0] * (1 << (2 * m))   # ancilla at 0
    dense = {name: Statevector(state).evolve(build(m, theta)).data
             for name, build in (("direct", example.direct), ("cyclic", example.cyclic))}
    sparse = example.prepare(example.cyclic(m, theta)).run({i: v for i, v in enumerate(state) if v}).amplitudes
    for index in range(1 << (2 * m + 1)):
        want = state[index] * example.phase(m, theta, index) if index < 1 << (2 * m) else 0
        assert abs(dense["direct"][index] - want) < 1e-12
        assert abs(dense["cyclic"][index] - want) < 1e-12
        assert abs(sparse.get(index, 0) - want) < 1e-12


@pytest.mark.parametrize("fault", ["angle", "ancilla", "swapped"])
def test_a_wrong_circuit_is_rejected(monkeypatch, fault):
    good = example.cyclic

    def broken(m, theta):
        changed = [row[:] for row in theta]
        if fault == "angle":
            changed[m // 2][m // 3] += 1e-6
        if fault == "swapped":
            changed[0][1], changed[1][0] = changed[1][0], changed[0][1]
        q = good(m, changed)
        if fault == "ancilla":
            q.cx(0, 2 * m)
        return q

    monkeypatch.setattr(example, "cyclic", broken)
    with pytest.raises(AssertionError):
        example.check(m=16, basis_inputs=50, superposed=16)
