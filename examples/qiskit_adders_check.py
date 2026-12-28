"""Check the ripple-carry adders of Qiskit's circuit library at 200-240 qubits.

Each adder is built by Qiskit, reduced to CX/CCX gates, compiled once, and run
on random inputs given as basis states. Every output is compared with integer
arithmetic: the sum register, the carry-out, the untouched first operand, and
that all helper qubits are back at zero.

Random inputs are a test, not a proof. A failure is cross-checked on the
smallest size with Qiskit's own dense simulator, so it does not rest on this
package alone.

Run:  python examples/qiskit_adders_check.py
"""
import random
import time

import qiskit
from qiskit import transpile
from qiskit.circuit.library import CDKMRippleCarryAdder, VBERippleCarryAdder
from qiskit.quantum_info import Statevector

from tce_sparse_sim import prepare

BASIS = ["cx", "ccx", "x"]


def register(circuit, name):
    found = [r for r in circuit.qregs if r.name == name]
    return [circuit.find_bit(q).index for q in found[0]] if found else []


def put(bits, value):
    return sum((value >> i & 1) << bit for i, bit in enumerate(bits))


def get(bits, index):
    return sum((index >> bit & 1) << i for i, bit in enumerate(bits))


def expected_output(circuit, a_value, b_value, carry_in):
    """Basis index the adder must return: a kept, b := sum, carry-out set, helpers zero."""
    a, b = register(circuit, "a"), register(circuit, "b")
    cin, cout = register(circuit, "cin"), register(circuit, "cout")
    total = a_value + b_value + carry_in
    n = len(a)
    return (put(a, a_value) | put(b, total % (1 << n)) | put(cin, carry_in)
            | put(cout, total >> n))


def check_adder(circuit, trials=200, seed=1):
    """Return (wrong outputs, trials, first counterexample or None, compile s, run s)."""
    rng = random.Random(seed)
    a, b, cin = register(circuit, "a"), register(circuit, "b"), register(circuit, "cin")
    n = len(a)
    start = time.perf_counter()
    program = prepare(transpile(circuit, basis_gates=BASIS, optimization_level=0))
    compile_seconds = time.perf_counter() - start
    wrong, example = 0, None
    start = time.perf_counter()
    for _ in range(trials):
        a_value, b_value = rng.getrandbits(n), rng.getrandbits(n)
        carry_in = rng.getrandbits(1) if cin else 0
        result = program.run(put(a, a_value) | put(b, b_value) | put(cin, carry_in))
        (index, amplitude), = result.amplitudes.items()
        if index != expected_output(circuit, a_value, b_value, carry_in) or amplitude != 1:
            wrong += 1
            example = example or (a_value, b_value, carry_in, get(b, index))
    return wrong, trials, example, compile_seconds, time.perf_counter() - start


def dense_cross_check(make, n=2):
    """All inputs at a tiny size with Qiskit's Statevector; returns wrong (a, b, got) triples."""
    circuit = make(n)
    a, b = register(circuit, "a"), register(circuit, "b")
    wrong = []
    for a_value in range(1 << n):
        for b_value in range(1 << n):
            state = Statevector.from_int(put(a, a_value) | put(b, b_value),
                                         2 ** circuit.num_qubits).evolve(circuit)
            index = max(range(len(state.data)), key=lambda i: abs(state.data[i]))
            if index != expected_output(circuit, a_value, b_value, 0):
                wrong.append((a_value, b_value, get(b, index)))
    return wrong


CASES = [
    ("CDKMRippleCarryAdder", CDKMRippleCarryAdder, 100),
    ("VBERippleCarryAdder", VBERippleCarryAdder, 80),
]


def main():
    print(f"Qiskit {qiskit.__version__}")
    for name, cls, n in CASES:
        for kind in ("full", "half", "fixed"):
            circuit = cls(n, kind=kind)
            wrong, trials, example, compile_seconds, run_seconds = check_adder(circuit)
            verdict = "all correct" if not wrong else f"{wrong} of {trials} WRONG"
            print(f"{name}({n}, kind={kind!r}): {circuit.num_qubits} qubits, "
                  f"compile {compile_seconds * 1e3:.0f} ms, {trials} sums in "
                  f"{run_seconds * 1e3:.0f} ms: {verdict}")
            if wrong:
                small = dense_cross_check(lambda m: cls(m, kind=kind))
                print(f"    cross-check with Qiskit Statevector, 2-bit adder, all 16 inputs: "
                      f"{len(small)} wrong, e.g. a, b, result = {small[:3]}")


if __name__ == "__main__":
    main()
