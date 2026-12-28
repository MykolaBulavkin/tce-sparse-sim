import sys
from pathlib import Path

import pytest
from qiskit import QuantumCircuit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks._claude_array_adapters import array_path, array_selfcheck, check_array_structure
from benchmarks._simulator_sparse_backends import _canonical_sparse
from benchmarks._simulator_sparse_cases import circuit_from_record, fresh_program
from tce.sparse_simulator import prepare_sparse


def test_selfcheck_passes():
    result = array_selfcheck()
    assert result["affine_fixtures"] == 64 and result["monomial_gates"] > 40
    assert result["max_abs_error"] < 1e-10


@pytest.mark.parametrize("width", [8, 64, 65, 256])
@pytest.mark.parametrize("family", ["nonrepeated_monomial", "fragmented_monomial", "bounded_interference"])
def test_adapter_contract(width, family):
    operations, phase, _ = fresh_program(family, width, 99 + width, preparation_qubits=3,
                                         block_length=30, blocks=2)
    program = prepare_sparse(circuit_from_record(
        {"width": width, "global_phase": phase, "operations": operations}), mode="hybrid", min_affine_run=4)
    invoke, info, candidate = array_path(program)
    check_array_structure(program, candidate)
    assert info["array_path"] == ("single_word" if width <= 64 else "multi_word")
    values, run_seconds, extract_seconds, peak = invoke()
    original = program.run(0)
    expected = _canonical_sparse(original.amplitudes.items(), width)
    assert peak == original.peak_support and run_seconds >= 0 and extract_seconds >= 0
    assert [v[0] for v in values] == [v[0] for v in expected]
    assert max(abs(complex(a[1], a[2]) - complex(b[1], b[2])) for a, b in zip(values, expected)) < 1e-12


def test_workspace_guard():
    q = QuantumCircuit(4)
    for _ in range(4):
        q.cx(0, 1)
    program = prepare_sparse(q, mode="hybrid", min_affine_run=4)
    with pytest.raises(ValueError):
        array_path(program, support=1 << 22)
