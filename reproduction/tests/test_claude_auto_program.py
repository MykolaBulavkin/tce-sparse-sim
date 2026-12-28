import gzip
import json
import sys
from pathlib import Path

import pytest
from qiskit import QuantumCircuit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks._claude_auto_program import AutoProgram
from benchmarks._simulator_sparse_cases import circuit_from_record, fresh_program
from tce.sparse_simulator import SupportLimitExceeded, prepare_sparse

CASES = {c["case_id"]: c for c in json.load(gzip.open(
    ROOT / "research/simulator_sparse_v1/inputs.json.gz"))["cases"]}


@pytest.mark.parametrize("threshold", [1, 2, 9, 64, 10 ** 9])
@pytest.mark.parametrize("width", [5, 64, 65, 200])
@pytest.mark.parametrize("family", ["nonrepeated_monomial", "fragmented_monomial", "bounded_interference"])
def test_matches_original_for_any_threshold(threshold, width, family):
    operations, phase, _ = fresh_program(family, width, 777 + width, preparation_qubits=4,
                                         block_length=30, blocks=3)
    program = prepare_sparse(circuit_from_record(
        {"width": width, "global_phase": phase, "operations": operations}), mode="hybrid", min_affine_run=4)
    original = program.run(0)
    auto = AutoProgram(program, threshold=threshold)
    state, peak = auto.run()
    assert peak == original.peak_support
    assert state.keys() == original.amplitudes.keys()
    assert max(abs(state[x] - original.amplitudes[x]) for x in state) < 1e-12
    if threshold == 10 ** 9:
        assert auto.last_array_steps == 0
        assert list(state.items()) == list(original.amplitudes.items())  # pure scalar path: bit identical


@pytest.mark.parametrize("case_id", sorted(CASES))
def test_frozen_cases_match_reference(case_id):
    case = CASES[case_id]
    program = prepare_sparse(circuit_from_record(case), mode="hybrid", min_affine_run=4)
    try:
        program.run(0)
    except SupportLimitExceeded:
        with pytest.raises(SupportLimitExceeded):
            AutoProgram(program).run()
        return
    state, _ = AutoProgram(program).run()
    expected = {x: complex(r, i) for x, r, i in case["expected_sparse_state"]}
    assert state.keys() == expected.keys()
    assert max(abs(state[x] - expected[x]) for x in state) < 1e-9


def test_support_two_stays_scalar_by_default():
    q = QuantumCircuit(256)
    q.h(0)
    for i in range(1, 256):
        q.cx(0, i)
    for i in range(256):
        q.rz(0.1 * (i % 7 + 1), i)
    auto = AutoProgram(prepare_sparse(q, mode="hybrid", min_affine_run=4))
    state, peak = auto.run()
    assert peak == 2 and len(state) == 2 and auto.last_array_steps == 0


@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_threshold_validation(bad):
    with pytest.raises(ValueError):
        AutoProgram(prepare_sparse(QuantumCircuit(2), mode="hybrid"), threshold=bad)
