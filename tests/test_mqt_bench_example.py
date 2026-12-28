"""The MQT Bench check must agree with Qiskit's dense simulator and must notice broken circuits.

Skipped where MQT Bench is not installed (it is not a dependency of this package).
"""
import cmath
import importlib.util
import random
from pathlib import Path

import pytest

pytest.importorskip("mqt.bench")

from qiskit import ClassicalRegister, QuantumCircuit  # noqa: E402

from tce_sparse_sim import prepare  # noqa: E402
from tce_sparse_sim.program import SparseResult, SupportLimitExceeded  # noqa: E402

SPEC = importlib.util.spec_from_file_location(
    "mqt_bench_arithmetic_check", Path(__file__).resolve().parents[1] / "examples" / "mqt_bench_arithmetic_check.py")
lib = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(lib)

SMALL = [("cdkm_ripple_carry_adder", "full", 8), ("cdkm_ripple_carry_adder", "half", 8), ("cdkm_ripple_carry_adder", "fixed", 7),
         ("vbe_ripple_carry_adder", "full", 10), ("vbe_ripple_carry_adder", "half", 9), ("vbe_ripple_carry_adder", "fixed", 8),
         ("full_adder", None, 8), ("half_adder", None, 7), ("modular_adder", None, 6),
         ("draper_qft_adder", "fixed", 6), ("draper_qft_adder", "half", 7),
         ("multiplier", None, 8), ("rg_qft_multiplier", None, 8), ("hrs_cumulative_multiplier", None, 9)]


def run(name, size, kind, seed=1, **kwargs):
    options = {"randoms": 40, "exhaustive_bits": 3, "dense_bits": 3, **kwargs}
    return lib.run_case(name, size, kind, random.Random(seed), **options)


def with_readout(body, measured, like):
    """The gates of `body` on the quantum registers of `like`, then a barrier and measurements into result."""
    circuit = QuantumCircuit(*like.qregs, global_phase=body.global_phase)
    for inst in body.data:
        circuit.append(inst.operation, [body.find_bit(q).index for q in inst.qubits])
    circuit.add_register(ClassicalRegister(len(measured), "result"))
    circuit.barrier()
    circuit.measure(measured, list(range(len(measured))))
    return circuit


# --- the circuits MQT Bench generates ---------------------------------------------------------

@pytest.mark.parametrize("name,kind,size", SMALL)
def test_every_input_of_a_small_circuit_three_ways(name, kind, size):
    row = run(name, size, kind, randoms=0, max_support=1 << 12, terms=4)
    assert row["mode"] == "every input" and row["readout"]["ok"]
    basis, dense = row["sparse_basis"], row["dense_cross_check"]
    assert basis["complete"] and basis["wrong_output"] == 0 and basis["wrong_phase"] == 0
    assert row["sparse_superposition"]["complete"] and row["sparse_superposition"]["wrong"] == 0
    assert dense["wrong"] == 0 and dense["inputs"] == basis["inputs"]
    assert abs(cmath.exp(1j * basis["common_phase"]) - cmath.exp(1j * dense["common_phase"])) < 1e-9
    assert row["status"] == "checked" and row["failures"] == []


@pytest.mark.parametrize("name,kind,size", [("cdkm_ripple_carry_adder", "full", 240), ("vbe_ripple_carry_adder", "fixed", 239),
                                            ("full_adder", None, 240), ("modular_adder", None, 240)])
def test_wide_circuits_on_carry_chains_and_random_inputs(name, kind, size):
    row = run(name, size, kind, seed=2)
    assert row["status"] == "checked" and row["sparse_basis"]["peak_support"] == 1
    assert row["sparse_basis"]["complete"] and row["sparse_superposition"]["largest_deviation"] == 0


def test_wide_half_adder_is_covered_by_the_classical_check_only():
    row = run("half_adder", 239, None, seed=3)
    assert not row["sparse_basis"]["complete"] and row["sparse_basis"]["stopped"]
    assert row["classical"]["wrong_output"] == 0 and row["full_input_set_checked_by"] == ["classical"]
    assert row["status"] == "checked"


def test_structured_inputs_contain_long_carry_chains_and_overflow():
    case = lib.Case("cdkm_ripple_carry_adder", 240, "full")
    inputs = lib.structured_inputs(case)
    top = (1 << case.n) - 1
    assert (top, 1, 0) in inputs and (top, top, 1) in inputs
    assert sum(a + b + c > top for a, b, c in inputs) >= 10


def test_expected_map_overwrites_b_and_keeps_a_and_carry_in():
    case = lib.Case("cdkm_ripple_carry_adder", 8, "full")       # 3-bit operands
    out = case.describe(case.expect(5, 6, 1))
    assert out == {"a": 5, "b": (5 + 6 + 1) % 8, "cin": 1, "cout": 1, "helper": 0}
    product = lib.Case("multiplier", 8)
    assert product.describe(product.expect(3, 2)) == {"a": 3, "b": 2, "out": 6, "helper": 0}


# --- arithmetic controls ----------------------------------------------------------------------

@pytest.mark.parametrize("name,kind,size", [("cdkm_ripple_carry_adder", "full", 240), ("vbe_ripple_carry_adder", "fixed", 239)])
def test_a_removed_gate_is_reported_by_both_checkers(name, kind, size):
    case = lib.Case(name, size, kind)
    inputs = lib.structured_inputs(case)
    middle = len(case.circuit.data) // 2
    broken = QuantumCircuit(case.circuit.num_qubits)
    for i, inst in enumerate(case.circuit.data):
        if i != middle:
            broken.append(inst.operation, inst.qubits)
    sparse = lib.check_basis(case.variant(circuit=broken), prepare(broken), inputs, 4096)
    assert sparse["wrong_output"] > 0 and sparse["complete"]
    ops = lib.classical_ops(case.body)
    assert lib.check_classical(case, ops, inputs)["wrong_output"] == 0
    assert lib.check_classical(case, ops[:middle] + ops[middle + 1:], inputs)["wrong_output"] > 0


def test_full_width_negative_controls_are_all_detected():
    controls = lib.negative_controls(random.Random(4))
    assert len(controls) == 7 and all(c["detected"] for c in controls)


# --- phase, cleanup and readout controls ------------------------------------------------------

@pytest.mark.parametrize("size", [8, 240])
def test_a_z_gate_on_a_kept_operand_is_a_phase_failure_not_an_output_failure(size):
    case = lib.Case("cdkm_ripple_carry_adder", size, "full")
    body = case.body.copy()
    body.z(case.lay["a"][0])
    mutant = case.variant(body=body)
    inputs = lib.all_inputs(case) if size == 8 else lib.structured_inputs(case)
    basis = lib.check_basis(mutant, prepare(mutant.circuit), inputs, 4096)
    assert basis["wrong_output"] == 0 and basis["wrong_phase"] > 0          # every label is still right
    superposition = lib.check_superposition(mutant, prepare(mutant.circuit), inputs, random.Random(5), 4096, 0.0)
    assert superposition["wrong"] == superposition["superpositions"] == 4
    assert lib.classical_ops(body) is None                                   # the label check cannot be applied
    row = lib.run_case(case.name, size, "full", random.Random(5), randoms=10, exhaustive_bits=3, dense_bits=3, case=mutant)
    assert row["status"] == "failed"
    if size == 8:
        assert row["dense_cross_check"]["wrong"] > 0


@pytest.mark.parametrize("name,kind,size,register", [("cdkm_ripple_carry_adder", "half", 240, "helper"),
                                                     ("vbe_ripple_carry_adder", "fixed", 239, "helper")])
def test_a_helper_left_dirty_is_reported_by_both_checkers(name, kind, size, register):
    case = lib.Case(name, size, kind)
    wire = case.lay[register][-1]
    body = case.body.copy()
    body.x(wire)
    mutant = case.variant(body=body)
    inputs = lib.structured_inputs(case)
    basis = lib.check_basis(mutant, prepare(mutant.circuit), inputs, 4096)
    assert basis["wrong_output"] == len(inputs) == basis["helper_not_zero"]
    classical = lib.check_classical(mutant, lib.classical_ops(body), inputs)
    assert classical["wrong_output"] == len(inputs) == classical["helper_not_zero"]


def test_swapped_measurement_wiring_is_a_failure():
    case = lib.Case("vbe_ripple_carry_adder", 10, "full")
    assert case.readout() == {"ok": True, "error": None}
    wrong = list(case.measured)
    wrong[0], wrong[1] = wrong[1], wrong[0]
    tampered = lib.Case("vbe_ripple_carry_adder", 10, "full", source=with_readout(case.body, wrong, case.source))
    assert not tampered.readout()["ok"]
    row = lib.run_case("vbe_ripple_carry_adder", 10, "full", random.Random(6), randoms=0, exhaustive_bits=3,
                       dense_bits=3, case=tampered)
    assert row["sparse_basis"]["wrong_output"] == 0 and row["status"] == "failed" and "readout" in row["failures"][0]


def test_readout_that_is_not_a_plain_terminal_measurement_is_rejected():
    def circuit(register="result", bits=2):
        c = QuantumCircuit(3)
        c.add_register(ClassicalRegister(bits, register))
        c.cx(0, 1)
        return c

    good = circuit()
    good.measure([1, 2], [0, 1])
    body, measured = lib.split_readout(good)
    assert measured == [1, 2] and [i.operation.name for i in body.data] == ["cx"]

    cases = {}
    c = circuit(); c.measure(1, 0); c.measure(2, 0); cases["written more than once"] = c
    c = circuit(); c.measure(1, 0); c.measure(1, 1); cases["measured more than once"] = c
    c = circuit(); c.measure(1, 0); cases["not every bit"] = c
    c = circuit(); c.measure(1, 0); c.x(0); c.measure(2, 1); cases["gate after a measurement"] = c
    c = circuit(register="other"); c.measure([1, 2], [0, 1]); cases["named 'result'"] = c
    c = circuit(); c.add_register(ClassicalRegister(1, "extra")); c.measure([1, 2], [0, 1]); cases["exactly one classical register"] = c
    for message, bad in cases.items():
        with pytest.raises(lib.ReadoutError, match=message):
            lib.split_readout(bad)
    # a rejected readout makes the case fail instead of being silently stripped
    source = cases["gate after a measurement"]
    with pytest.raises(lib.ReadoutError):
        lib.split_readout(source)
    case = lib.Case("vbe_ripple_carry_adder", 10, "full")
    broken = with_readout(case.body, case.measured, case.source)
    broken.x(0)                                                              # a gate after the measurements
    assert "gate after a measurement" in lib.Case("vbe_ripple_carry_adder", 10, "full", source=broken).readout()["error"]


def test_global_phases_are_kept_once_and_compared_with_the_unexpanded_circuit():
    case = lib.Case("cdkm_ripple_carry_adder", 8, "full")
    # top-level phase 0.3 and the whole adder inside a definition with phase 0.4
    inner = case.body.copy()
    inner.global_phase = 0.4
    outer = QuantumCircuit(inner.num_qubits, global_phase=0.3)
    outer.append(inner.to_gate(label="adder"), range(inner.num_qubits))
    for _ in range(4):                    # SX four times is the identity; its definition carries a phase
        outer.sx(0)
    shifted = lib.Case("cdkm_ripple_carry_adder", 8, "full", source=with_readout(outer, case.measured, case.source))
    assert shifted.circuit.global_phase == pytest.approx(0.7)
    assert [i.operation.name for i in shifted.circuit.data].count("sx") == 4
    row = lib.run_case("cdkm_ripple_carry_adder", 8, "full", random.Random(7), randoms=0, exhaustive_bits=3,
                       dense_bits=3, case=shifted)
    assert row["sparse_basis"]["common_phase"] == pytest.approx(0.7)
    assert row["dense_cross_check"]["common_phase"] == pytest.approx(0.7)
    assert row["sparse_basis"]["wrong_phase"] == 0 and row["status"] == "checked"   # a common phase is allowed
    # an expansion that loses the phase is caught by the comparison with the unexpanded circuit
    dropped = shifted.circuit.copy()
    dropped.global_phase = 0.0
    lossy = shifted.variant(circuit=dropped)
    row = lib.run_case("cdkm_ripple_carry_adder", 8, "full", random.Random(7), randoms=0, exhaustive_bits=3,
                       dense_bits=3, case=lossy)
    assert row["sparse_basis"]["wrong_output"] == 0 and row["dense_cross_check"]["wrong"] == 0
    assert row["status"] == "failed" and "global phase" in row["failures"][0]


def test_dense_reference_does_not_use_the_expanded_circuit():
    case = lib.Case("vbe_ripple_carry_adder", 8, "fixed")
    broken = QuantumCircuit(case.circuit.num_qubits)
    for inst in case.circuit.data[:-1]:
        broken.append(inst.operation, inst.qubits)
    mutant = case.variant(circuit=broken)                                    # body untouched
    assert lib.dense_all_inputs(mutant)["wrong"] == 0
    assert lib.check_basis(mutant, prepare(broken), lib.all_inputs(case), 4096)["wrong_output"] > 0


# --- a known failure must survive missing coverage --------------------------------------------

class WrongThenOutOfSupport:
    """First input: a wrong basis state.  Second input: the support limit."""

    def __init__(self):
        self.calls = 0

    def run(self, initial, *, max_support=4096):
        self.calls += 1
        if self.calls == 1:
            return SparseResult({0: 1 + 0j} if initial else {1: 1 + 0j}, 1)
        raise SupportLimitExceeded("step 7: support 5000 exceeds 4096")


def test_a_wrong_input_found_before_the_support_limit_is_kept(monkeypatch):
    case = lib.Case("modular_adder", 240, None)                              # no classical and no dense route
    inputs = lib.structured_inputs(case)
    basis = lib.check_basis(case, WrongThenOutOfSupport(), inputs, 4096)
    assert basis["inputs"] == 1 and basis["planned"] == len(inputs) and not basis["complete"]
    assert basis["wrong_output"] == 1 and basis["first_failure"]["kind"] == "wrong output" and basis["stopped"]
    monkeypatch.setattr(lib, "prepare", lambda circuit: WrongThenOutOfSupport())
    row = run("modular_adder", 240, None, seed=8)
    assert row["status"] == "failed" and row["failures"] == ["sparse basis inputs"] and not row["passed"]
    assert row["full_input_set_checked_by"] == []


def test_an_incomplete_run_without_a_failure_is_not_checkable_and_never_passed():
    row = run("hrs_cumulative_multiplier", 41, None, seed=9, randoms=4, max_support=4096, terms=4)
    basis = row["sparse_basis"]
    assert not basis["complete"] and basis["inputs"] < basis["planned"] and basis["wrong_output"] == 0
    assert row["status"] == "not checkable" and not row["passed"] and row["full_input_set_checked_by"] == []


def test_a_wrong_readout_on_a_circuit_that_cannot_be_checked_is_a_failure():
    case = lib.Case("hrs_cumulative_multiplier", 41, None)
    wrong = list(case.measured)
    wrong[0], wrong[-1] = wrong[-1], wrong[0]
    row = lib.run_case("hrs_cumulative_multiplier", 41, None, random.Random(10), randoms=4, exhaustive_bits=2,
                       dense_bits=2, max_support=4096, terms=4, case=case.variant(measured=wrong))
    assert not row["sparse_basis"]["complete"] and row["status"] == "failed"


def test_classification_and_exit_code():
    ok = {"ok": True, "error": None}
    partial = {"planned": 10, "inputs": 3, "complete": False, "wrong_output": 0, "wrong_phase": 0, "common_phase": 0.0}
    assert lib.classify({"readout": ok, "sparse_basis": partial})[0] == "not checkable"
    assert lib.classify({"readout": ok, "sparse_basis": {**partial, "wrong_phase": 1}})[0] == "failed"
    assert lib.classify({"readout": ok, "sparse_basis": partial, "dense_cross_check":
                         {"inputs": 16, "complete": True, "wrong": 0, "common_phase": 0.0}}) == ("checked", [], ["dense"])
    assert lib.classify({"readout": ok, "sparse_basis": partial, "dense_cross_check":
                         {"inputs": 16, "complete": True, "wrong": 0, "common_phase": 1.0}})[0] == "failed"
    assert lib.classify({"readout": ok, "sparse_basis": partial, "classical":
                         {"inputs": 10, "complete": True, "wrong_output": 2}})[0] == "failed"
    base = {"failed": 0, "negative_controls": 7, "negative_controls_detected": 7}
    assert lib.exit_code(base) == 0
    assert lib.exit_code({**base, "failed": 1}) == 1 and lib.exit_code({**base, "negative_controls_detected": 6}) == 1
    rows = [{"status": "failed", "qubits": 41, "sparse_basis": {"inputs": 1}},
            {"status": "not checkable", "qubits": 41, "sparse_basis": {"inputs": 2}}]
    summary = lib.summarize(rows, [{"detected": True}])
    assert summary["failed"] == 1 and summary["not_checkable"] == 1 and summary["checked"] == 0
    assert lib.exit_code(summary) == 1


def test_importing_the_example_does_not_silence_warnings():
    import ast
    tree = ast.parse(Path(lib.__file__).read_text())
    top_level_calls = [node.value.func for node in tree.body if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)]
    assert not any(isinstance(f, ast.Attribute) and getattr(f.value, "id", "") == "warnings" for f in top_level_calls)
