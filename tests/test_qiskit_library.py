"""The library check must agree with Qiskit's own dense simulator, whatever Qiskit's adders do."""
import importlib.util
from pathlib import Path

import pytest
from qiskit import transpile
from qiskit.circuit.library import CDKMRippleCarryAdder, VBERippleCarryAdder
from qiskit.quantum_info import Statevector

from tce_sparse_sim import simulate

SPEC = importlib.util.spec_from_file_location(
    "qiskit_adders_check", Path(__file__).resolve().parents[1] / "examples" / "qiskit_adders_check.py")
lib = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lib)


@pytest.mark.parametrize("cls", [CDKMRippleCarryAdder, VBERippleCarryAdder])
@pytest.mark.parametrize("kind", ["full", "half", "fixed"])
@pytest.mark.parametrize("n", [1, 2, 3])
def test_same_output_as_dense_simulator_on_every_input(cls, kind, n):
    """No claim about the adder: only that this package and Statevector return the same state."""
    circuit = cls(n, kind=kind)
    flat = transpile(circuit, basis_gates=lib.BASIS, optimization_level=0)
    inputs = lib.register(circuit, "a") + lib.register(circuit, "b") + lib.register(circuit, "cin")
    for value in range(1 << len(inputs)):
        initial = lib.put(inputs, value)
        dense = Statevector.from_int(initial, 2 ** circuit.num_qubits).evolve(circuit).data
        (index, amplitude), = simulate(flat, initial).amplitudes.items()
        assert abs(dense[index] - 1) < 1e-9 and amplitude == 1


@pytest.mark.parametrize("cls,n", [(CDKMRippleCarryAdder, 100), (VBERippleCarryAdder, 80)])
@pytest.mark.parametrize("kind", ["full", "half"])
def test_full_and_half_adders_add_at_large_width(cls, n, kind):
    wrong, trials, example, _, _ = lib.check_adder(cls(n, kind=kind), trials=40, seed=n)
    assert wrong == 0, example


def test_large_width_verdict_matches_exhaustive_small_verdict_for_fixed_adders():
    """Whether Qiskit's fixed-width adders are right is Qiskit's matter; the two checks must agree."""
    for cls, n in ((CDKMRippleCarryAdder, 100), (VBERippleCarryAdder, 80)):
        make = lambda m: cls(m, kind="fixed")
        small_wrong = bool(lib.dense_cross_check(make, 2) or lib.dense_cross_check(make, 3))
        large_wrong = lib.check_adder(make(n), trials=60, seed=3)[0] > 0
        assert small_wrong == large_wrong
