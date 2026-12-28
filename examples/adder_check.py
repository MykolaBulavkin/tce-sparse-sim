"""Check a 100-bit ripple-carry adder on 202 qubits.

A dense state-vector simulator would need 2**202 amplitudes for this circuit.
The adder uses only CX and CCX gates, so a sparse simulator keeps a basis input
as a single basis state, and a superposition of 64 inputs as 64 amplitudes.
Random inputs are checked, not all inputs: this is a test, not a proof.

The adder is the Cuccaro ripple-carry construction (arXiv:quant-ph/0410184):
qubit 0 is the incoming carry, then pairs (b_i, a_i), then one carry-out
qubit. After the circuit, register b holds a + b and the last qubit the carry.
The expected answers are computed with ordinary Python integers.

Run:  python examples/adder_check.py
"""
import random
import time

from qiskit import QuantumCircuit

from tce_sparse_sim import prepare


def adder(n):
    """Cuccaro adder on 2n + 2 qubits: |c0=0, (b_i, a_i)..., z> -> b := a + b."""
    q = QuantumCircuit(2 * n + 2)
    b = [1 + 2 * i for i in range(n)]
    a = [2 + 2 * i for i in range(n)]
    carry = [0] + a[:-1]
    for i in range(n):                      # MAJ
        q.cx(a[i], b[i])
        q.cx(a[i], carry[i])
        q.ccx(carry[i], b[i], a[i])
    q.cx(a[-1], 2 * n + 1)
    for i in reversed(range(n)):            # UMA
        q.ccx(carry[i], b[i], a[i])
        q.cx(a[i], carry[i])
        q.cx(carry[i], b[i])
    return q


def encode(n, a, b):
    """Basis index with a and b written into their registers."""
    return sum(((a >> i & 1) << (2 + 2 * i)) | ((b >> i & 1) << (1 + 2 * i)) for i in range(n))


def decode(n, index):
    a = sum((index >> (2 + 2 * i) & 1) << i for i in range(n))
    total = sum((index >> (1 + 2 * i) & 1) << i for i in range(n)) | (index >> (2 * n + 1) & 1) << n
    return a, total, index & 1


def check(n=100, pairs=200, superposed_bits=6, seed=1):
    rng = random.Random(seed)
    circuit = adder(n)
    start = time.perf_counter()
    program = prepare(circuit)              # compile once
    compile_seconds = time.perf_counter() - start

    # 1. Classical inputs: one basis state in, one basis state out.
    start = time.perf_counter()
    for _ in range(pairs):
        a, b = rng.getrandbits(n), rng.getrandbits(n)
        result = program.run(encode(n, a, b))
        (index, amplitude), = result.amplitudes.items()
        assert decode(n, index) == (a, a + b, 0) and amplitude == 1
    basis_seconds = time.perf_counter() - start

    # 2. A superposition of 2**superposed_bits values of a, all added to one b.
    b = rng.getrandbits(n)
    high = rng.getrandbits(n) >> superposed_bits << superposed_bits
    weight = 2 ** (-superposed_bits / 2)
    initial = {encode(n, high | low, b): weight for low in range(1 << superposed_bits)}
    start = time.perf_counter()
    result = program.run(initial)
    superposition_seconds = time.perf_counter() - start
    assert len(result.amplitudes) == 1 << superposed_bits
    seen = set()
    for index, amplitude in result.amplitudes.items():
        a, total, carry_in = decode(n, index)
        assert total == a + b and carry_in == 0 and a >> superposed_bits << superposed_bits == high
        assert abs(amplitude - weight) < 1e-12
        seen.add(a)
    assert len(seen) == 1 << superposed_bits
    return {"qubits": circuit.num_qubits, "gates": len(circuit.data), "pairs": pairs,
            "superposed_inputs": 1 << superposed_bits, "compile_seconds": compile_seconds,
            "basis_seconds": basis_seconds, "superposition_seconds": superposition_seconds}


if __name__ == "__main__":
    report = check()
    print(f"{report['qubits']} qubits, {report['gates']} gates")
    print(f"compile once: {report['compile_seconds'] * 1e3:.0f} ms")
    print(f"{report['pairs']} random sums checked: {report['basis_seconds'] * 1e3:.0f} ms")
    print(f"superposition of {report['superposed_inputs']} inputs checked: "
          f"{report['superposition_seconds'] * 1e3:.1f} ms")
