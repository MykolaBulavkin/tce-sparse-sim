"""Independent check of MQT Bench's algorithm-level arithmetic circuits with tce-sparse-sim.

Every circuit comes from ``mqt.bench.get_benchmark(name, BenchmarkLevel.ALG, size, ...)``.

The map that is checked, on the inputs listed below and nowhere else:

  adders        |a, b, cin, cout=0, helper=0>  ->  |a, (a+b+cin) mod 2^n, cin, carry, helper=0>
  multipliers   |a, b, out=0, helper=0>        ->  |a, b, a*b, helper=0>

The adders work in place: register b is overwritten by the sum, a and the carry-in are kept.
The carry-out, the product register and every helper qubit start at zero; other starting values
are not tested.  Benchmarks without a carry-in, carry-out or helper simply lack that register.

How a circuit is prepared.  The terminal measurements are validated and split off: the only
classical register must be ``result``, each of its bits must be written exactly once, by a
measurement of a distinct qubit, and no gate may follow a measurement; anything else is
reported as a failure.  The measured qubits must be the sum bits, least significant first,
then the carry-out (adders), or the product bits (multipliers).  The remaining gates are
expanded to their definitions until each acts on at most three qubits.  Global phases of the
circuit and of every expanded definition are kept.

Three ways of running a circuit:

  A. tce-sparse-sim on the expanded gates: exact sparse amplitudes;
  B. a plain classical bit simulation, where the circuit consists only of X, CX, CCX, SWAP and
     multi-controlled X gates when expanded no further than that.  It checks the permutation of
     basis labels only and says nothing about phases;
  C. Qiskit's dense Statevector on the unexpanded gates, for every input of the smallest
     sizes.  It does not use the expansion of A, so an error in the expansion shows up as a
     disagreement between A and C.

Phase convention.  One common global phase for the whole map is allowed; it is measured on
the first input and reported.  Every other input, and every term of a superposition, must
carry exactly that phase.  Where A and C both run, their common phases must agree.

What A compares for every tested input: the output is one basis state, namely the expected
one; its amplitude is the common phase within 1e-9; the squared norm outside it is below
1e-12.  For random complex superpositions of tested inputs the output must be the
corresponding superposition of expected outputs (largest amplitude deviation 1e-9, residual
norm 1e-8).  These are checks of individual states, not a bound on an operator norm, and
structured and random inputs are a test, not a proof.  Only the smallest sizes get every input.

A known discrepancy always counts as a failure, also when another part of the check could not
be completed.  A circuit for which no checker covered the whole planned input set is reported
as not checkable, never as passed.  Deliberately broken circuits must be reported as wrong.

MQT Bench is not a dependency of this package.  Tested with:

    pip install "mqt.bench==2.4.0" "mqt.core==4.3.0" "qiskit==2.6.3" "numpy==2.6.0"

Run from a clone of this repository (a few minutes; most of it is the Fourier-based circuits):

    python examples/mqt_bench_arithmetic_check.py --out mqt_bench_results.json | tee mqt_bench_output.txt

``--quick`` uses 100 instead of 1000 random inputs per wide circuit.
"""
from __future__ import annotations

import argparse
import cmath
import importlib.metadata as metadata
import json
import platform
import random
import sys
import time
import warnings

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from mqt.bench import BenchmarkLevel, get_benchmark
from tce_sparse_sim import prepare
from tce_sparse_sim.program import SupportLimitExceeded

KEEP = {"x", "cx", "ccx", "swap", "h", "p", "cp", "rz", "z", "s", "sdg", "t", "tdg", "rccx",
        "cz", "ccz", "mcphase", "sx", "sxdg", "y", "u", "u1", "u2", "u3", "cu1"}
CLASSICAL = {"x", "cx", "ccx", "mcx", "c3x", "c4x", "swap"}
TOL = 1e-9          # amplitude of the expected basis state, and each amplitude of a superposition
LEAK_TOL = 1e-12    # squared norm outside the expected basis state
RESIDUAL_TOL = 1e-8  # 2-norm of (output - expected output) for a superposition
DENSE_TOL = 1e-7    # the same amplitude test with Qiskit's dense simulator
PHASE_TOL = 1e-7    # agreement of the common phases found by tce-sparse-sim and by the dense simulator


class ReadoutError(ValueError):
    """The measurements do not have the form this check knows how to remove."""


def split_readout(circuit):
    """Return (gates only, measured qubit for result[0], result[1], ...); raise ReadoutError otherwise.

    Accepted: one classical register named ``result``; after the last gate only barriers and
    measurements; every bit of ``result`` written exactly once; every measured qubit distinct.
    """
    if [r.name for r in circuit.cregs] != ["result"] or circuit.num_clbits != len(circuit.cregs[0]):
        raise ReadoutError("expected exactly one classical register named 'result'")
    body = QuantumCircuit(circuit.num_qubits, global_phase=circuit.global_phase)
    destination = {}
    seen_measurement = False
    for inst in circuit.data:
        op = inst.operation
        wires = [circuit.find_bit(q).index for q in inst.qubits]
        if op.name == "barrier":
            continue
        if op.name == "measure":
            seen_measurement = True
            clbit = circuit.find_bit(inst.clbits[0]).index
            if clbit in destination:
                raise ReadoutError(f"result[{clbit}] is written more than once")
            if wires[0] in destination.values():
                raise ReadoutError(f"qubit {wires[0]} is measured more than once")
            destination[clbit] = wires[0]
            continue
        if inst.clbits or getattr(op, "condition", None) is not None:
            raise ReadoutError("classical operation other than a measurement: " + op.name)
        if seen_measurement:
            raise ReadoutError("gate after a measurement: " + op.name)
        body.append(op, wires)
    if sorted(destination) != list(range(circuit.num_clbits)):
        raise ReadoutError("not every bit of 'result' is measured")
    return body, [destination[i] for i in range(circuit.num_clbits)]


def gates_only(circuit):
    """Lenient fallback after a ReadoutError: every gate, no classical instruction."""
    body = QuantumCircuit(circuit.num_qubits, global_phase=circuit.global_phase)
    for inst in circuit.data:
        if inst.operation.name != "barrier" and not inst.clbits:
            body.append(inst.operation, [circuit.find_bit(q).index for q in inst.qubits])
    return body


def expand(body):
    """Gates of at most three qubits; the phase of the circuit and of every expanded definition is kept."""
    out = QuantumCircuit(body.num_qubits)
    phase = [float(body.global_phase)]

    def visit(c, wires):
        for inst in c.data:
            op = inst.operation
            ws = [wires[c.find_bit(q).index] for q in inst.qubits]
            if op.name == "barrier":
                continue
            if len(ws) <= 3 and (op.name in KEEP or op.definition is None):
                out.append(op, ws)      # a kept gate carries its own phase in its matrix
            elif op.definition is None:
                raise ValueError("gate without definition: " + op.name)
            else:
                phase[0] += float(op.definition.global_phase)
                visit(op.definition, ws)

    visit(body, list(range(body.num_qubits)))
    out.global_phase = phase[0]
    return out


def classical_ops(body):
    """Permutation gates [("cx", controls + [target]) | ("swap", [p, q])], or None if a gate is not one.

    Only the action on basis labels is represented.  Phases, including global phases of
    expanded definitions, are outside what this representation can check.
    """
    ops = []

    def visit(c, wires):
        for inst in c.data:
            op = inst.operation
            ws = [wires[c.find_bit(q).index] for q in inst.qubits]
            if op.name == "barrier":
                continue
            if op.name in CLASSICAL:
                controls = len(ws) - 1
                if op.name != "swap" and controls and getattr(op, "ctrl_state", (1 << controls) - 1) != (1 << controls) - 1:
                    return False
                ops.append(("swap", ws) if op.name == "swap" else ("cx", ws))
            elif op.definition is None or not visit(op.definition, ws):
                return False
        return True

    return ops if visit(body, list(range(body.num_qubits))) else None


def by_name(circuit, name):
    found = [r for r in circuit.qregs if r.name == name]
    return [circuit.find_bit(q).index for q in found[0]] if found else []


def adder_layout(name, circuit):
    """Wire lists a, b, cin, cout, helper for an adder benchmark."""
    q = circuit.num_qubits
    if name in ("cdkm_ripple_carry_adder", "vbe_ripple_carry_adder", "draper_qft_adder"):
        lay = {k: by_name(circuit, k) for k in ("a", "b", "cin", "cout")}
        lay["helper"] = by_name(circuit, "help") + by_name(circuit, "helper")
    elif name == "full_adder":
        n = q // 2 - 1
        lay = {"cin": [0], "a": list(range(1, n + 1)), "b": list(range(n + 1, 2 * n + 1)), "cout": [2 * n + 1], "helper": []}
    elif name == "half_adder":
        n = (q - 1) // 2
        lay = {"cin": [], "a": list(range(n)), "b": list(range(n, 2 * n)), "cout": [2 * n], "helper": []}
    elif name == "modular_adder":
        n = q // 2
        lay = {"cin": [], "a": list(range(n)), "b": list(range(n, 2 * n)), "cout": [], "helper": []}
    else:
        raise ValueError(name)
    if sorted(sum(lay.values(), [])) != list(range(q)):
        raise ValueError("layout does not cover the circuit")
    return lay


def multiplier_layout(name, circuit):
    q = circuit.num_qubits
    if name == "multiplier":
        n = q // 4
        lay = {"a": list(range(n)), "b": list(range(n, 2 * n)), "out": list(range(2 * n, 4 * n)), "helper": []}
    else:
        lay = {k: by_name(circuit, k) for k in ("a", "b", "out")}
        lay["helper"] = by_name(circuit, "helper")
    if sorted(sum(lay.values(), [])) != list(range(q)):
        raise ValueError("layout does not cover the circuit")
    return lay


def put(bits, value):
    return sum((value >> i & 1) << bit for i, bit in enumerate(bits))


def get(bits, index):
    return sum((index >> bit & 1) << i for i, bit in enumerate(bits))


class Case:
    """One benchmark circuit with its register layout and its integer specification."""

    def __init__(self, name, size, kind=None, source=None):
        self.name, self.size, self.kind = name, size, kind
        kwargs = {"kind": kind} if kind else {}
        self.source = source if source is not None else get_benchmark(name, BenchmarkLevel.ALG, size, **kwargs)
        self.readout_error = None
        try:
            self.body, self.measured = split_readout(self.source)
        except ReadoutError as exc:
            self.readout_error = str(exc)
            self.body, self.measured = gates_only(self.source), None
        self.circuit = expand(self.body)
        self.multiplier = "multiplier" in name
        if self.multiplier:
            self.lay = multiplier_layout(name, self.source)
            self.expected_measured = self.lay["out"]
        else:
            self.lay = adder_layout(name, self.source)
            self.expected_measured = self.lay["b"] + self.lay["cout"]
        self.n = len(self.lay["a"])
        self.label = name + (f"[{kind}]" if kind else "") + f" size {size}"
        self.ops = {}
        for inst in self.circuit.data:
            self.ops[inst.operation.name] = self.ops.get(inst.operation.name, 0) + 1

    def readout(self):
        ok = self.readout_error is None and self.measured == self.expected_measured
        error = self.readout_error or (None if ok else "result does not measure the expected qubits in order")
        return {"ok": ok, "error": error}

    def has_cin(self):
        return not self.multiplier and bool(self.lay["cin"])

    def encode(self, a, b, cin=0):
        if self.multiplier:
            return put(self.lay["a"], a) | put(self.lay["b"], b)
        return put(self.lay["a"], a) | put(self.lay["b"], b) | put(self.lay["cin"], cin)

    def expect(self, a, b, cin=0):
        if self.multiplier:
            return put(self.lay["a"], a) | put(self.lay["b"], b) | put(self.lay["out"], a * b)
        total = a + b + cin
        index = put(self.lay["a"], a) | put(self.lay["cin"], cin) | put(self.lay["b"], total % (1 << self.n))
        return index | put(self.lay["cout"], total >> self.n)

    def describe(self, index):
        if self.multiplier:
            return {"a": get(self.lay["a"], index), "b": get(self.lay["b"], index),
                    "out": get(self.lay["out"], index), "helper": get(self.lay["helper"], index)}
        return {"a": get(self.lay["a"], index), "b": get(self.lay["b"], index), "cin": get(self.lay["cin"], index),
                "cout": get(self.lay["cout"], index), "helper": get(self.lay["helper"], index)}

    def variant(self, *, circuit=None, body=None, measured=None):
        """A copy with a replaced expanded circuit, unexpanded body or measurement list (for controls)."""
        other = Case.__new__(Case)
        other.__dict__.update(self.__dict__)
        if body is not None:
            other.body = body
            other.circuit = expand(body)
        if circuit is not None:
            other.circuit = circuit
        if measured is not None:
            other.measured = measured
        return other


def structured_inputs(case):
    """Carry chains of every kind of length, overflow and wrap-around, alternating patterns."""
    n = case.n
    top = (1 << n) - 1
    alt = sum(1 << i for i in range(0, n, 2))
    pairs = {(0, 0), (top, 0), (0, top), (top, 1), (1, top), (top, top), (alt, top ^ alt), (alt, alt),
             (top ^ alt, top ^ alt), (1 << (n - 1), 1 << (n - 1)), (top, top ^ 1)}
    starts = sorted({0, 1, n // 3, n // 2, max(0, n - 2)})
    for i in starts:
        for j in sorted({i + 1, (i + n) // 2, n - 1, n}):
            if i < j <= n:
                # a carry is generated at bit i and propagates through bits i..j-1
                pairs.add((((1 << j) - 1) & ~((1 << i) - 1), 1 << i))
                pairs.add((1 << i, ((1 << j) - 1) & ~((1 << i) - 1)))
    for k in sorted({1, 2, n // 4, n // 2, n - 1, n}):
        if 1 <= k <= n:
            pairs.add(((1 << k) - 1, 1))
    cins = (0, 1) if case.has_cin() else (0,)
    return [(a & top, b & top, c) for a, b in sorted(pairs) for c in cins]


def all_inputs(case):
    cins = (0, 1) if case.has_cin() else (0,)
    return [(a, b, c) for a in range(1 << case.n) for b in range(1 << case.n) for c in cins]


def check_basis(case, program, inputs, max_support):
    """Run basis inputs one by one.  What was found before a support limit is kept."""
    wrong = phase_errors = helper = done = 0
    first = stopped = common = None
    peak = 1
    leak_max = 0.0
    for a, b, c in inputs:
        try:
            result = program.run(case.encode(a, b, c), max_support=max_support)
        except SupportLimitExceeded as exc:
            stopped = "SupportLimitExceeded: " + str(exc)
            break
        done += 1
        peak = max(peak, result.peak_support)
        want = case.expect(a, b, c)
        amplitude = result.amplitudes.get(want, 0)
        leak = sum(abs(v) ** 2 for i, v in result.amplitudes.items() if i != want)
        leak_max = max(leak_max, leak)
        if abs(abs(amplitude) - 1) > TOL or leak > LEAK_TOL:
            wrong += 1
            got = max(result.amplitudes, key=lambda i: abs(result.amplitudes[i]))
            helper += bool(get(case.lay["helper"], got))
            first = first or {"kind": "wrong output", "input": {"a": a, "b": b, "cin": c}, "got": case.describe(got),
                              "want": case.describe(want), "squared_norm_elsewhere": float(leak)}
            continue
        if common is None:
            common = amplitude / abs(amplitude)
        if abs(amplitude - common) > TOL:
            phase_errors += 1
            first = first or {"kind": "phase differs from the common phase", "input": {"a": a, "b": b, "cin": c},
                              "amplitude": [amplitude.real, amplitude.imag], "common_phase": cmath.phase(common)}
    return {"planned": len(inputs), "inputs": done, "complete": done == len(inputs), "stopped": stopped,
            "wrong_output": wrong, "wrong_phase": phase_errors, "helper_not_zero": helper,
            "largest_squared_norm_elsewhere": float(leak_max), "common_phase": None if common is None else cmath.phase(common),
            "peak_support": peak, "first_failure": first}


def check_superposition(case, program, inputs, rng, max_support, common_phase, repeats=4, terms=64):
    """Random complex superpositions of basis inputs: each output keeps its input amplitude."""
    factor = cmath.exp(1j * common_phase)
    worst = residual_max = 0.0
    wrong = done = 0
    stopped = None
    for _ in range(repeats):
        chosen = {}
        pool = list(inputs)
        rng.shuffle(pool)
        for a, b, c in pool[:terms]:
            chosen[case.encode(a, b, c)] = (a, b, c)
        raw = {x: rng.uniform(0.5, 1.5) * cmath.exp(2j * cmath.pi * rng.random()) for x in chosen}
        norm = sum(abs(v) ** 2 for v in raw.values()) ** 0.5
        state = {x: v / norm for x, v in raw.items()}
        try:
            result = program.run(state, max_support=max_support)
        except SupportLimitExceeded as exc:
            stopped = "SupportLimitExceeded: " + str(exc)
            break
        done += 1
        want = {case.expect(*chosen[x]): v * factor for x, v in state.items()}
        keys = set(want) | set(result.amplitudes)
        differences = [abs(result.amplitudes.get(i, 0) - want.get(i, 0)) for i in keys]
        deviation, residual = max(differences), sum(d * d for d in differences) ** 0.5
        worst, residual_max = max(worst, deviation), max(residual_max, residual)
        wrong += bool(deviation > TOL or residual > RESIDUAL_TOL)
    return {"planned": repeats, "superpositions": done, "complete": done == repeats, "stopped": stopped,
            "terms_each": min(terms, len(inputs)), "wrong": wrong, "largest_deviation": float(worst),
            "largest_residual_norm": float(residual_max)}


def check_classical(case, ops, inputs):
    """All inputs at once: bit k of each wire's integer is that wire's value on input k.  Labels only."""
    width = case.body.num_qubits
    ones = (1 << len(inputs)) - 1
    rows = [0] * width
    want = [0] * width
    for k, (a, b, c) in enumerate(inputs):
        x, y = case.encode(a, b, c), case.expect(a, b, c)
        for w in range(width):
            rows[w] |= (x >> w & 1) << k
            want[w] |= (y >> w & 1) << k
    for kind, ws in ops:
        if kind == "swap":
            rows[ws[0]], rows[ws[1]] = rows[ws[1]], rows[ws[0]]
        else:
            control = ones
            for w in ws[:-1]:
                control &= rows[w]
            rows[ws[-1]] ^= control
    differ = 0
    for w in range(width):
        differ |= rows[w] ^ want[w]
    helper = 0
    for w in case.lay["helper"]:
        helper |= rows[w]
    first = None
    if differ:
        k = (differ & -differ).bit_length() - 1
        got = sum((rows[w] >> k & 1) << w for w in range(width))
        a, b, c = inputs[k]
        first = {"input": {"a": a, "b": b, "cin": c}, "got": case.describe(got), "want": case.describe(case.expect(a, b, c))}
    return {"inputs": len(inputs), "complete": True, "gates": len(ops), "wrong_output": bin(differ).count("1"),
            "helper_not_zero": bin(helper).count("1"), "first_failure": first, "checks": "basis labels only, no phases"}


def dense_all_inputs(case):
    """Every input with Qiskit's Statevector on the unexpanded gates (independent of expand())."""
    width = case.body.num_qubits
    wrong = count = 0
    common = None
    for a, b, c in all_inputs(case):
        state = Statevector.from_int(case.encode(a, b, c), 2 ** width).evolve(case.body)
        amplitude = complex(state.data[case.expect(a, b, c)])
        count += 1
        if abs(abs(amplitude) - 1) > DENSE_TOL:
            wrong += 1
            continue
        if common is None:
            common = amplitude / abs(amplitude)
        wrong += bool(abs(amplitude - common) > DENSE_TOL)
    return {"inputs": count, "complete": True, "wrong": wrong, "common_phase": None if common is None else cmath.phase(common)}


def classify(row):
    """(status, list of known discrepancies).  A discrepancy wins over missing coverage."""
    failures = []
    if not row["readout"]["ok"]:
        failures.append("readout: " + row["readout"]["error"])
    sb, sp = row.get("sparse_basis") or {}, row.get("sparse_superposition") or {}
    if sb.get("wrong_output") or sb.get("wrong_phase"):
        failures.append("sparse basis inputs")
    if sp.get("wrong"):
        failures.append("sparse superpositions")
    if (row.get("classical") or {}).get("wrong_output"):
        failures.append("classical bit simulation")
    dense = row.get("dense_cross_check") or {}
    if dense.get("wrong"):
        failures.append("dense simulator")
    if sb.get("common_phase") is not None and dense.get("common_phase") is not None:
        if abs(cmath.exp(1j * sb["common_phase"]) - cmath.exp(1j * dense["common_phase"])) > PHASE_TOL:
            failures.append("global phase differs between the expanded and the unexpanded circuit")
    covered = [name for name, part in (("tce-sparse-sim", sb), ("classical", row.get("classical") or {}), ("dense", dense))
               if part.get("complete") and part.get("inputs")]
    status = "failed" if failures else ("checked" if covered else "not checkable")
    return status, failures, covered


def run_case(name, size, kind, rng, *, randoms, exhaustive_bits, dense_bits, max_support=4096, terms=64, case=None):
    start = time.perf_counter()
    case = case or Case(name, size, kind)
    row = {"benchmark": name, "kind": kind, "size": size, "qubits": case.circuit.num_qubits, "operand_bits": case.n,
           "gates": case.ops, "expanded_global_phase": float(case.circuit.global_phase), "readout": case.readout()}
    if case.n <= exhaustive_bits:
        inputs = all_inputs(case)
        row["mode"] = "every input"
    else:
        cins = (0, 1) if case.has_cin() else (0,)
        inputs = structured_inputs(case) + [(rng.getrandbits(case.n), rng.getrandbits(case.n), rng.choice(cins))
                                            for _ in range(randoms)]
        row["mode"] = "structured and random inputs"
    # A. tce-sparse-sim on the expanded gates
    t0 = time.perf_counter()
    program = prepare(case.circuit)
    row["compile_seconds"] = round(time.perf_counter() - t0, 3)
    row["sparse_basis"] = check_basis(case, program, inputs, max_support)
    if row["sparse_basis"]["common_phase"] is not None:
        row["sparse_superposition"] = check_superposition(case, program, inputs, rng, max_support,
                                                          row["sparse_basis"]["common_phase"], terms=terms)
    # B. classical bit simulation of the unexpanded permutation gates (labels only)
    ops = classical_ops(case.body)
    if ops is not None:
        row["classical"] = check_classical(case, ops, inputs)
    # C. dense state vector on the unexpanded gates, every input of the smallest sizes
    if case.n <= dense_bits and case.body.num_qubits <= 14:
        row["dense_cross_check"] = dense_all_inputs(case)
    row["status"], row["failures"], row["full_input_set_checked_by"] = classify(row)
    row["passed"] = row["status"] == "checked"
    row["seconds"] = round(time.perf_counter() - start, 2)
    return row


def negative_controls(rng):
    """Broken circuits at full width that the same checks must report."""
    rows = []
    for name, size, kind in (("cdkm_ripple_carry_adder", 240, "full"), ("vbe_ripple_carry_adder", 239, "fixed"),
                             ("modular_adder", 240, None)):
        case = Case(name, size, kind)
        middle = len(case.circuit.data) // 2
        target = next(i for i in range(middle, len(case.circuit.data)) if case.circuit.data[i].operation.name == "cx")
        for label in ("one gate removed", "one cx reversed"):
            broken = QuantumCircuit(case.circuit.num_qubits, global_phase=case.circuit.global_phase)
            for i, inst in enumerate(case.circuit.data):
                if i == target and label == "one gate removed":
                    continue
                if i == target:
                    broken.append(inst.operation, [inst.qubits[1], inst.qubits[0]])
                else:
                    broken.append(inst.operation, inst.qubits)
            inputs = structured_inputs(case) + [(rng.getrandbits(case.n), rng.getrandbits(case.n), 0) for _ in range(200)]
            basis = check_basis(case.variant(circuit=broken), prepare(broken), inputs, 4096)
            reported = basis["wrong_output"] + basis["wrong_phase"]
            rows.append({"circuit": case.label, "mutation": label, "inputs": basis["inputs"],
                         "reported_wrong": reported, "detected": reported > 0})
    # Qiskit's own fixed-width VBE adder, which MQT Bench no longer uses
    from qiskit.circuit.library import VBERippleCarryAdder
    source = VBERippleCarryAdder(80, kind="fixed")
    case = Case.__new__(Case)
    case.name, case.size, case.kind, case.multiplier = "qiskit VBERippleCarryAdder", source.num_qubits, "fixed", False
    case.source, case.body = source, gates_only(source)
    case.circuit = expand(case.body)
    case.lay = {"a": by_name(source, "a"), "b": by_name(source, "b"), "cin": [], "cout": [], "helper": by_name(source, "helper")}
    case.n = 80
    inputs = structured_inputs(case) + [(rng.getrandbits(80), rng.getrandbits(80), 0) for _ in range(200)]
    basis = check_basis(case, prepare(case.circuit), inputs, 4096)
    rows.append({"circuit": f"Qiskit {metadata.version('qiskit')} VBERippleCarryAdder(80, kind='fixed'), 239 qubits",
                 "mutation": "none (upstream circuit as is)", "inputs": basis["inputs"],
                 "reported_wrong": basis["wrong_output"], "detected": basis["wrong_output"] > 0,
                 "first_failure": basis["first_failure"]})
    return rows


FULL_WIDTH = [  # (benchmark, kind, sizes): the smallest sizes are checked on every input
    ("cdkm_ripple_carry_adder", "full", [4, 6, 8, 202, 240, 256]),
    ("cdkm_ripple_carry_adder", "half", [4, 6, 8, 202, 240, 256]),
    ("cdkm_ripple_carry_adder", "fixed", [3, 5, 7, 201, 239, 255]),
    ("vbe_ripple_carry_adder", "full", [4, 7, 10, 202, 238, 256]),
    ("vbe_ripple_carry_adder", "half", [3, 6, 9, 201, 237, 255]),
    ("vbe_ripple_carry_adder", "fixed", [2, 5, 8, 203, 239, 254]),
    ("full_adder", None, [4, 6, 8, 202, 240, 256]),
    ("half_adder", None, [3, 5, 7, 9, 21, 41, 201, 239, 255]),
    ("modular_adder", None, [2, 4, 6, 202, 240, 256]),
]
DENSE_STATE = [  # Fourier-based: the state is dense on the result register, so width is limited
    ("draper_qft_adder", "fixed", [2, 4, 6, 12, 20, 24, 28]),
    ("draper_qft_adder", "half", [3, 5, 7, 13, 21, 25, 29]),
    ("multiplier", None, [4, 8, 12, 16, 20, 24]),
    ("rg_qft_multiplier", None, [4, 8, 12, 16, 20, 24]),
    # controlled ripple-carry additions written with H, T and controlled-phase gates: branches that
    # cancel leave rounding residue, so the sparse state grows although the true state has one amplitude
    ("hrs_cumulative_multiplier", None, [5, 9, 13, 17, 21, 41]),
]


def describe_row(row):
    parts = []
    sb, sp, cl = row["sparse_basis"], row.get("sparse_superposition"), row.get("classical")
    text = (f"sparse: {sb['inputs']} of {sb['planned']} basis inputs, {sb['wrong_output']} wrong, {sb['wrong_phase']} off the "
            f"common phase, {sb['helper_not_zero']} helper not zero, peak support {sb['peak_support']}")
    if sb["common_phase"] is not None:
        text += f", common phase {sb['common_phase']:+.3f} rad"
    if sb["stopped"]:
        text += " (stopped: " + sb["stopped"].split(":", 1)[1].strip() + ")"
    parts.append(text)
    if sp:
        text = (f"{sp['superpositions']} of {sp['planned']} superpositions of {sp['terms_each']}, {sp['wrong']} wrong, "
                f"largest deviation {sp['largest_deviation']:.1e}")
        parts.append(text + (" (stopped: support limit)" if sp["stopped"] else ""))
    if cl:
        parts.append(f"classical labels: {cl['inputs']} inputs, {cl['wrong_output']} wrong, {cl['helper_not_zero']} helper not zero")
    if "dense_cross_check" in row:
        d = row["dense_cross_check"]
        parts.append(f"dense: {d['inputs'] - d['wrong']}/{d['inputs']}")
    parts.append("readout ok" if row["readout"]["ok"] else "READOUT WRONG: " + row["readout"]["error"])
    verdict = {"checked": "all correct", "failed": "FAILED (" + "; ".join(row["failures"]) + ")",
               "not checkable": "NOT CHECKABLE HERE"}[row["status"]]
    label = f"{row['benchmark']}{'[' + row['kind'] + ']' if row['kind'] else ''} {row['qubits']} qubits, {row['operand_bits']}-bit operands"
    return f"  {label} [{row['mode']}]: " + "; ".join(parts) + f"; {row['seconds']} s: {verdict}"


def summarize(rows, controls):
    count = lambda status: sum(r["status"] == status for r in rows)
    checked = [r for r in rows if r["status"] == "checked"]
    return {"circuits": len(rows), "checked": count("checked"), "failed": count("failed"), "not_checkable": count("not checkable"),
            "sparse_basis_runs": sum(r["sparse_basis"]["inputs"] for r in rows),
            "sparse_superpositions": sum((r.get("sparse_superposition") or {}).get("superpositions", 0) for r in rows),
            "classical_inputs": sum(r["classical"]["inputs"] for r in rows if r.get("classical")),
            "dense_inputs": sum(r["dense_cross_check"]["inputs"] for r in rows if "dense_cross_check" in r),
            "widest_checked_qubits": max((r["qubits"] for r in checked), default=0),
            "negative_controls_detected": sum(c["detected"] for c in controls), "negative_controls": len(controls)}


def exit_code(summary):
    """Nonzero for any known discrepancy or any negative control that was not detected."""
    return 0 if summary["failed"] == 0 and summary["negative_controls_detected"] == summary["negative_controls"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=None, help="write every per-circuit record to this JSON file")
    parser.add_argument("--quick", action="store_true", help="100 instead of 1000 random inputs per wide circuit")
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore", DeprecationWarning)   # Qiskit's deprecated adder classes, used as a control
    rng = random.Random(20261228)
    randoms = 100 if args.quick else 1000
    versions = {p: metadata.version(p) for p in ("mqt.bench", "mqt.core", "qiskit", "numpy", "tce-sparse-sim")}
    print("Python", platform.python_version(), platform.system(), platform.machine(), versions)
    rows = []
    for group, title, limit in ((FULL_WIDTH, "Reversible adders: up to 256 qubits", 4096),
                                (DENSE_STATE, "Fourier-based adders, multipliers and the cumulative multiplier: "
                                              "as wide as a sparse state allows", 1 << 17)):
        print("\n" + title)
        for name, kind, sizes in group:
            for size in sizes:
                wide = group is FULL_WIDTH
                row = run_case(name, size, kind, rng, randoms=randoms if wide else 24,
                               exhaustive_bits=3 if "multiplier" not in name else 2,
                               dense_bits=3 if "multiplier" not in name else 2, max_support=limit,
                               terms=64 if wide else 4)
                rows.append(row)
                print(describe_row(row), flush=True)
    print("\nNegative controls (each must be detected)")
    controls = negative_controls(rng)
    for c in controls:
        print(f"  {c['circuit']}, {c['mutation']}: {c['reported_wrong']} of {c['inputs']} inputs reported wrong: "
              f"{'detected' if c['detected'] else 'NOT DETECTED'}")
    summary = summarize(rows, controls)
    print("\nMQT_BENCH_ARITHMETIC_CHECK_DONE " + json.dumps(summary, sort_keys=True))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"versions": versions, "python": platform.python_version(), "platform": platform.platform(),
                       "seed": 20261228, "quick": args.quick, "summary": summary, "rows": rows,
                       "negative_controls": controls}, f, indent=1)
    return exit_code(summary)


if __name__ == "__main__":
    sys.exit(main())
