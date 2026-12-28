import gzip
import json
import sys
from pathlib import Path

import pytest
from qiskit import QuantumCircuit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks._claude_array_state import ArrayMonomial, ArrayProgram
from benchmarks._simulator_sparse_cases import circuit_from_record, fresh_program
from tce.sparse_simulator import SupportLimitExceeded, prepare_sparse

CASES = {c["case_id"]: c for c in json.load(gzip.open(
    ROOT / "research/simulator_sparse_v1/inputs.json.gz"))["cases"]}


def compare(circuit, min_affine_run=4):
    program = prepare_sparse(circuit, mode="hybrid", min_affine_run=min_affine_run)
    original = program.run(0)
    state, peak = ArrayProgram(program).run()
    assert peak == original.peak_support
    assert state.keys() == original.amplitudes.keys()
    assert max(abs(state[x] - original.amplitudes[x]) for x in state) < 1e-12
    return state


@pytest.mark.parametrize("family", ["nonrepeated_monomial", "fragmented_monomial", "bounded_interference"])
@pytest.mark.parametrize("width", [3, 17, 64])
@pytest.mark.parametrize("min_run", [1, 4])
def test_families_match_original(family, width, min_run):
    operations, phase, _ = fresh_program(family, width, 12345 + width,
                                         preparation_qubits=3, block_length=40, blocks=3)
    circuit = circuit_from_record({"width": width, "global_phase": phase, "operations": operations})
    compare(circuit, min_run)


def test_every_local_gate_kind_and_top_bit():
    q = QuantumCircuit(64)
    q.h(0); q.h(63); q.ry(0.7, 5)
    q.x(63); q.cx(0, 63); q.cx(63, 1); q.ccx(0, 63, 2); q.ccx(1, 2, 63)
    q.swap(5, 63); q.rz(0.3, 63); q.p(-0.4, 0); q.rzz(0.9, 5, 63); q.t(2); q.sdg(1)
    q.rx(0.2, 63); q.ccx(5, 0, 1); q.swap(0, 2)
    compare(q, 1)
    compare(q, 100)  # no affine blocks: every gate is a local step


@pytest.mark.parametrize("case_id", sorted(c for c, v in CASES.items() if v["width"] <= 64))
def test_frozen_cases_match_reference(case_id):
    case = CASES[case_id]
    program = prepare_sparse(circuit_from_record(case), mode="hybrid", min_affine_run=4)
    try:
        program.run(0)
    except SupportLimitExceeded:
        with pytest.raises(SupportLimitExceeded):
            ArrayProgram(program).run()
        return
    state, _ = ArrayProgram(program).run()
    expected = {x: complex(r, i) for x, r, i in case["expected_sparse_state"]}
    assert state.keys() == expected.keys()
    assert max(abs(state[x] - expected[x]) for x in state) < 1e-9


def test_width_above_64_rejected():
    program = prepare_sparse(QuantumCircuit(65), mode="hybrid")
    with pytest.raises(ValueError):
        ArrayProgram(program)


def test_non_monomial_step_rejected_by_array_monomial():
    q = QuantumCircuit(1); q.h(0)
    step = prepare_sparse(q, mode="direct").steps[0]
    with pytest.raises(ValueError):
        ArrayMonomial(step)
