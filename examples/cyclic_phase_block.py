"""Check that two circuits for one 64 x 64 phase block agree, on 129 qubits.

The block is the diagonal operator on two m-bit registers a and b

    |a, b>  ->  exp(i * sum over i, j of theta[i][j] * (a_i XOR b_j)) |a, b>

with m * m independent angles. Two circuits of CX and phase gates are built:

  direct  for every pair: CX(a_i, b_j), phase on b_j, CX(a_i, b_j). No ancilla,
          2 m^2 CX, CX depth 2m when the pairs are taken in rounds.
  cyclic  the schedule of Theorem 1 in "Cyclic parity schedules and depth bounds
          for restored bipartite phase layers" (https://doi.org/10.5281/zenodo.25721325).
          Register a is rewritten as differences of neighbouring bits, one clean
          ancilla closes the cycle, and every b_j then walks through all a_i with
          one CX per step: m^2 + m + 4 + 2 F(m) CX, where F(r) = r - 1 + F(r // 2).

At m = 64 that is 8192 CX at depth 128 against 4404 CX at depth 87, plus one
ancilla. The example checks that the two circuits act alike on random basis
inputs and on a sparse superposition, that the phase is the one in the formula
above, and that the data and the ancilla come back unchanged.

This is a test on sampled inputs, not a proof that the circuits are equal, and
it says nothing about speed on hardware or in this simulator. The counts are
for CX gates only, with all-to-all connectivity. What the note does and does
not claim about the construction is stated in the note itself.

Run:  python examples/cyclic_phase_block.py
"""
import cmath
import math
import random
import time

from qiskit import QuantumCircuit

from tce_sparse_sim import prepare


def angles(m, seed=1):
    """theta[i][j] is the phase applied when a_i XOR b_j = 1."""
    rng = random.Random(seed)
    return [[rng.uniform(-math.pi, math.pi) for _ in range(m)] for _ in range(m)]


def direct(m, theta):
    """Qubits: a_i -> i, b_j -> m + j, and one idle qubit so both circuits have the same width."""
    q = QuantumCircuit(2 * m + 1)
    for t in range(m):                      # round t: m disjoint pairs
        for j in range(m):
            i = (j + t) % m
            q.cx(i, m + j)
            q.p(theta[i][j], m + j)
            q.cx(i, m + j)
    return q


def prefix_xor(wires):
    """CX pairs turning (x_0, x_1, ...) into the running XORs (x_0, x_0^x_1, ...)."""
    if len(wires) < 2:
        return []
    even = [(wires[i], wires[i + 1]) for i in range(0, len(wires) - 1, 2)]
    odd = [(wires[i], wires[i + 1]) for i in range(1, len(wires) - 1, 2)]
    return even + prefix_xor(wires[1::2]) + odd


def cyclic(m, theta):
    """Same qubits as `direct`; qubit 2m is the clean ancilla."""
    q = QuantumCircuit(2 * m + 1)
    z = 2 * m
    for j in range(m):                      # b_j := b_j ^ a_j
        q.cx(j, m + j)
        q.p(theta[j][j], m + j)
    ladder = prefix_xor(list(range(m)))
    if m > 1:
        q.cx(0, z)                          # ancilla := a_0 ^ a_{m-1}
        q.cx(m - 1, z)
        for u, v in reversed(ladder):       # wire i now holds a_i ^ a_{i-1}, for i >= 1
            q.cx(u, v)
        for t in range(1, m):               # round t moves b_j from a_{j+t-1} on to a_{j+t}
            for j in range(m):
                i = (j + t) % m
                q.cx(z if i == 0 else i, m + j)
                q.p(theta[i][j], m + j)
        for u, v in ladder:                 # back from differences to a_0 ... a_{m-1}
            q.cx(u, v)
        q.cx(m - 1, z)
        q.cx(0, z)
    for j in range(m):                      # b_j ^ a_{j-1}  ->  b_j
        q.cx((j - 1) % m, m + j)
    return q


def cx_count(q):
    return q.count_ops().get("cx", 0)


def cx_depth(q):
    return q.depth(lambda inst: inst.operation.name == "cx")


def cyclic_cx_formula(m):
    if m == 1:
        return 2
    f, r = 0, m
    while r > 1:
        f += r - 1
        r //= 2
    return m * m + m + 4 + 2 * f


def phase(m, theta, index):
    """exp(i * sum theta[i][j] * (a_i XOR b_j)) for the basis state `index`."""
    a = [index >> i & 1 for i in range(m)]
    b = [index >> (m + j) & 1 for j in range(m)]
    return cmath.exp(1j * math.fsum(theta[i][j] for i in range(m) for j in range(m) if a[i] != b[j]))


def check(m=64, basis_inputs=200, superposed=64, seed=1, tolerance=1e-9):
    rng = random.Random(seed)
    theta = angles(m, seed)
    circuits = {"direct": direct(m, theta), "cyclic": cyclic(m, theta)}
    report = {"m": m, "qubits": 2 * m + 1, "basis_inputs": basis_inputs, "superposed_inputs": superposed}
    for name, q in circuits.items():
        report[name] = {"cx": cx_count(q), "cx_depth": cx_depth(q)}
    assert report["direct"]["cx"] == 2 * m * m and report["direct"]["cx_depth"] == 2 * m
    assert report["cyclic"]["cx"] == cyclic_cx_formula(m)

    start = time.perf_counter()
    programs = {name: prepare(q) for name, q in circuits.items()}
    report["compile_seconds"] = time.perf_counter() - start

    # 1. Basis inputs with the ancilla at 0: the same basis state must come back
    #    (data and ancilla restored) with the phase of the formula, from both circuits.
    worst = 0.0
    start = time.perf_counter()
    for _ in range(basis_inputs):
        index = rng.getrandbits(2 * m)
        want = phase(m, theta, index)
        for program in programs.values():
            (out, amplitude), = program.run(index).amplitudes.items()
            assert out == index
            worst = max(worst, abs(amplitude - want))
    report["basis_seconds"] = time.perf_counter() - start

    # 2. One sparse superposition of random basis states with random complex amplitudes.
    indices = set()
    while len(indices) < min(superposed, 1 << (2 * m)):
        indices.add(rng.getrandbits(2 * m))
    raw = {index: complex(rng.gauss(0, 1), rng.gauss(0, 1)) for index in sorted(indices)}
    norm = math.sqrt(sum(abs(v) ** 2 for v in raw.values()))
    initial = {index: v / norm for index, v in raw.items()}
    start = time.perf_counter()
    results = {name: program.run(initial).amplitudes for name, program in programs.items()}
    report["superposition_seconds"] = time.perf_counter() - start
    for amplitudes in results.values():
        assert set(amplitudes) == set(initial)
    for index, value in initial.items():
        want = value * phase(m, theta, index)
        worst = max(worst, abs(results["direct"][index] - results["cyclic"][index]),
                    abs(results["direct"][index] - want), abs(results["cyclic"][index] - want))
    assert worst < tolerance, worst
    report["largest_deviation"] = worst
    return report


if __name__ == "__main__":
    r = check()
    print(f"{r['qubits']} qubits, {r['m']} x {r['m']} phase block")
    for name in ("direct", "cyclic"):
        print(f"{name}: {r[name]['cx']} CX, CX depth {r[name]['cx_depth']}")
    print(f"compile both once: {r['compile_seconds'] * 1e3:.0f} ms")
    print(f"{r['basis_inputs']} random basis inputs, both circuits: {r['basis_seconds'] * 1e3:.0f} ms")
    print(f"superposition of {r['superposed_inputs']} basis states, both circuits: "
          f"{r['superposition_seconds'] * 1e3:.1f} ms")
    print(f"largest deviation from the expected amplitude: {r['largest_deviation']:.1e}")
